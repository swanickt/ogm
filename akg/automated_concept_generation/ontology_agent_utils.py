"""
Agent Utilities for LLM-Guided Ontology Generation & Patching
=============================================================
Helper functions for file handling, message construction, pretty-printing,
metamodel extraction from existing OGM scripts, patch previews, etc.

Key Concepts & Purpose:
-----------------------
- Produces agent-ready user messages from prompts + attachments (PDFs as binary, structured text inline).
- Loads existing OGM scripts, exports the relevant ontology to TTL, parses to an `akg.parser` Metamodel` and runs post-processing for safe downstream use.
- Pretty-prints `OntologySchema` / `OntologyPatchSchema` for human review.
- Generates live LibCST patch previews (with preview version bump + docstring update).

Main Components:
----------------
- **find_ogm_ontology**: Import an OGM module safely, export to TTL, parse to metamodel.
- **create_binary_files**: Turn local files into agent message parts (binary or inline).
- **build_generation_messages / build_patch_messages**: Compose user prompt + attachments.
- **output_generation_review / output_patch_review**: Write JSON, pretty text, and preview script(s).
- **pretty_print_ontology_schema / pretty_print_ontology_patch_schema**: Readable review files.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import sys
import warnings
from pathlib import Path
from typing import List, Optional, Tuple, Union
from uuid import uuid4

import pandas as pd
import libcst as cst
from pydantic_ai.messages import BinaryContent, ModelMessage, ModelRequest, \
    SystemPromptPart, UserPromptPart

from akg.automated_concept_generation.metamodel_summarizer import metamodel_to_summary
from akg.automated_concept_generation.modify_ogm_script import OGMPatchApplier, bump_for_preview, get_owl_version_info, set_owl_version_info, upsert_class_docstring_bump
from akg.automated_concept_generation.ontology_schema import ClassDefinition, DatatypePropertyDefinition, ObjectPropertyDefinition, OntologyPatchSchema, OntologySchema, ClassExtension
from akg.automated_concept_generation.LLM_schema_to_parser_metamodels import ontology_schema_to_metamodel
from akg.ogm import BaseOntology, KnowledgeGraph
from akg.parser.metamodels import Metamodel
from akg.parser.dump_metamodel_to_ogm_classes import dump_to_py
from akg.parser.load_ontology import load_ontology_graph
from akg.parser.metamodel_post_processor import post_process_metamodel
from akg.parser.parsing_helpers import extract_complete_ontology

# ==========================================================
# ==================== Small Path Helpers ==================
# ==========================================================

def _path_rel_to_akg4pyscf(path: str | Path) -> str:
    """
    Return the path relative to the 'akg4pyscf' directory if present.
    Otherwise return the absolute path string.
    """
    path = Path(path).resolve()
    parts = list(path.parts)
    if "akg4pyscf" in parts:
        akg_index = parts.index("akg4pyscf")
        rel = Path(*parts[akg_index:])  # includes 'akg4pyscf'
        return str(rel)
    else:
        return str(path)

def merge_unique_paths(existing: List[str], new_paths: List[str]) -> List[str]:
    """Return a stable list with unique, non-empty paths (preserve order)."""
    seen = set()
    out: List[str] = []
    for p in existing + new_paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out

def default_agent_dir() -> Path:
    """Create (or reuse) a run-scoped agent review directory in the current working dir."""
    p = Path.cwd() / f"ontology_agent_files_{uuid4().hex[:6]}"
    p.mkdir(exist_ok=True)
    return p

# ==========================================================
# ==================== Patch Specific Helpers ==============
# ==========================================================

def _clear_ogm_registries() -> None:
    """
    Defensive cleanup before/after importing an OGM script.
    Keeps the current process free of stale class/property registrations.
    """
    try:
        if hasattr(KnowledgeGraph, "class_lookup"):
            KnowledgeGraph.class_lookup.clear()
        if hasattr(KnowledgeGraph, "property_lookup"):
            KnowledgeGraph.property_lookup.clear()
        if hasattr(BaseOntology, "class_lookup"):
            BaseOntology.class_lookup.clear()
    except Exception:
        # Never make cleanup fatal
        pass

def list_ogm_ontologies(script_path: str | Path) -> list[str]:
    """
    Import an OGM script in-process, discover all subclasses of BaseOntology,
    and return their class names (sorted, unique). Does NOT export TTL.

    NOTE:
        - This executes the target Python file; any top-level code will run.
    """
    script_path = Path(script_path).resolve()
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")

    # Make relative imports in the target script behave as if run from its folder
    script_dir = script_path.parent
    old_cwd = os.getcwd()
    added_sys_path = False
    module_name = f"_temp_ogm_{script_path.stem}_{uuid4().hex[:8]}"

    # Start from a clean OGM registry to avoid stale classes/properties
    _clear_ogm_registries()

    module_loaded = False
    try:
        os.chdir(script_dir)
        sys.path.insert(0, str(script_dir))
        added_sys_path = True

        # Import the module
        spec = importlib.util.spec_from_file_location(module_name, str(script_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to create module spec for {script_path}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        module_loaded = True

        # Execute the module
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            raise ImportError(f"Failed to execute module {script_path}: {e}") from e

        # Collect BaseOntology subclasses defined in this module
        found = []
        for name, obj in module.__dict__.items():
            if isinstance(obj, type) and issubclass(obj, BaseOntology) and obj is not BaseOntology:
                # Heuristic: only include classes actually defined in this module
                if getattr(obj, "__module__", None) == module.__name__:
                    found.append(name)

        return sorted(set(found))

    finally:
        # Reset OGM state so later runs start clean
        _clear_ogm_registries()

        # Remove temp module and env tweaks
        if module_loaded and module_name in sys.modules:
            del sys.modules[module_name]
        sys.modules.pop(module_name, None)
        if added_sys_path:
            try: sys.path.remove(str(script_dir))
            except ValueError: pass
        try: os.chdir(old_cwd)
        except Exception: pass

def find_ogm_ontology(script_path: str | Path, ontology_class_name: str, tmpdir: Path, keep_ttl: bool = False) -> Metamodel:
    """
    Import an OGM script in-process, find the requested BaseOntology subclass,
    export it to TTL, parse it, and return the post-processed Metamodel.

    Note:
      - This executes the target Python file; any top-level code will run.
      - We clear OGM registries before AND after import to avoid cross-run bleed.
    """
    script_path = Path(script_path).resolve()
    if not script_path.exists():
        raise FileNotFoundError(f"Script not found: {script_path}")

    tmpdir = Path(tmpdir).resolve()
    tmpdir.mkdir(parents=True, exist_ok=True)

    # Make relative imports in the target script behave as if run from its folder
    script_dir = script_path.parent
    old_cwd = os.getcwd()
    added_sys_path = False

    # Unique names/paths so we don't collide with other runs
    module_name = f"_temp_ogm_{script_path.stem}_{uuid4().hex[:8]}"
    out_ttl = tmpdir / f"{ontology_class_name}_export_{uuid4().hex[:8]}.ttl"

    # Start from a clean OGM registry to avoid stale classes/properties
    _clear_ogm_registries()

    module_loaded = False
    try:
        os.chdir(script_dir)
        sys.path.insert(0, str(script_dir))
        added_sys_path = True

        # Import the module
        spec = importlib.util.spec_from_file_location(module_name, str(script_path))
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to create module spec for {script_path}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        module_loaded = True

        # Execute the module
        try:
            spec.loader.exec_module(module)
        except Exception as e:
            raise ImportError(f"Failed to execute module {script_path}: {e}") from e

        # Find the ontology class
        OntologyCls = getattr(module, ontology_class_name, None)
        if OntologyCls is None:
            raise ImportError(
                f"Class '{ontology_class_name}' not found in {script_path}. "
                f"Available: {[k for k in dir(module) if not k.startswith('_')]}"
            )

        # Verify it's actually a BaseOntology subclass
        if not (isinstance(OntologyCls, type) and issubclass(OntologyCls, BaseOntology)):
            candidates = sorted(
                n for n, o in module.__dict__.items()
                if isinstance(o, type) and issubclass(o, BaseOntology)
            )
            raise ImportError(
                f"'{ontology_class_name}' is not a BaseOntology subclass or missing. "
                f"Candidates: {candidates or 'none'}"
            )

        # Export to OWL (suppress warnings)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # ignore all warnings
            OntologyCls.export_to_owl(str(out_ttl), format="ttl")

        if not out_ttl.exists():
            raise RuntimeError(f"export_to_owl() did not create expected file: {out_ttl}")

        # Parse the OWL file and extract metamodel
        graph = load_ontology_graph(str(out_ttl), rdf_format="turtle")
        metamodel = extract_complete_ontology(graph)
        post_process_metamodel(metamodel)
        return metamodel

    finally:
        # Reset OGM state so later runs start clean
        _clear_ogm_registries()

        # Remove temp module and env tweaks
        if module_loaded and module_name in sys.modules:
            del sys.modules[module_name]
        sys.modules.pop(module_name, None)
        if added_sys_path:
            try: sys.path.remove(str(script_dir))
            except ValueError: pass
        try: os.chdir(old_cwd)
        except Exception: pass

        # Drop the temporary TTL
        if out_ttl.exists() and not keep_ttl:
            try: out_ttl.unlink()
            except Exception: pass

# ==========================================================
# ==================== User Input File Helpers =============
# ==========================================================



_SUPPORTED_FILE_TYPES = {"application/pdf"}

_EXT_TO_MIME = {
    ".pdf": "application/pdf",
    ".txt": "text/plain",
    ".csv": "text/csv",
    ".md": "text/markdown",
    ".html": "text/html",
    ".json": "application/json",
    ".jsonl": "application/x-ndjson",
    ".yaml": "application/x-yaml",
    ".yml": "application/x-yaml",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".xls": "application/vnd.ms-excel",
}

_EXT_TO_FENCE = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".java": "java",
    ".c": "c",
    ".r": "r",
    ".json": "json",
    ".jsonl": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".sql": "sql",
    ".ttl": "ttl",
    ".xml": "xml",
    ".rdf": "xml",
    ".owl": "xml",
    ".md": "markdown",
    ".html": "html",
    ".sh": "bash",
    ".csv": "",
    ".txt": "",
}

def _inline_text_block(name: str, fence: str, text: str, truncated: bool) -> str:
    header = f"[INLINE FILE] This is file {name}\n\n"
    if truncated:
        header += " [truncated]"
    body = f"```{fence}\n{text}\n```" if fence else text
    return header + body

def _read_structured_text(p: Path, suffix: str, max_rows: int = 300, max_cols: int = 40) -> str:
    """Best-effort reader for common structured files to improve inline context quality."""
    if suffix == ".csv":
        try:
            df = pd.read_csv(p)
            if len(df) > max_rows:
                df = df.head(max_rows)
            if df.shape[1] > max_cols:
                df = df.iloc[:, :max_cols]
            return df.to_string(index=False)
        except Exception:
            pass
    if suffix == ".json":
        try:
            data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            return json.dumps(data, ensure_ascii=False, indent=2)
        except Exception:
            pass
    if suffix == ".jsonl":
        try:
            lines = [
                json.loads(line)
                for line in p.read_text(encoding="utf-8", errors="replace").splitlines()
                if line.strip()
            ][:max_rows]
            return "\n".join(json.dumps(x, ensure_ascii=False) for x in lines)
        except Exception:
            pass
    if suffix in (".yaml", ".yml"):
        return p.read_text(encoding="utf-8", errors="replace")
    if suffix in (".xlsx", ".xls"):
        try:
            xls = pd.ExcelFile(p)
            parts = []
            for sheet in xls.sheet_names[:10]:  # cap sheets
                df = pd.read_excel(xls, sheet_name=sheet)
                if len(df) > max_rows:
                    df = df.head(max_rows)
                if df.shape[1] > max_cols:
                    df = df.iloc[:, :max_cols]
                parts.append(f"=== Sheet: {sheet} ===\n{df.to_string(index=False)}")
            return "\n\n".join(parts)
        except Exception:
            pass
    # fallback
    return p.read_text(encoding="utf-8", errors="replace")

def _inline_block_for_file(path: Path, max_chars: int = 200_000) -> str:
    """
    Build a single inlined file block with an explicit marker so the history
    cleaner can remove it deterministically later.
    """
    suffix = path.suffix.lower()
    fence = _EXT_TO_FENCE.get(suffix, "")
    try:
        text = _read_structured_text(path, suffix)
    except Exception as e:
        warnings.warn(f"Could not parse {path.name} as structured text: {e}")
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            text = path.read_bytes().decode("utf-8", errors="replace")

    truncated = False
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[...truncated...]"
        truncated = True
        warnings.warn(f"File {path.name} was truncated due to length.")

    header = f"[INLINE FILE] This is file {path.name}"
    if truncated:
        header += "  [truncated]"
    body = f"```{fence}\n{text}\n```" if fence else text
    return f"{header}\n\n{body}"

def build_mixed_user_parts(input_paths: List[str]) -> List[Union[str, BinaryContent]]:
    """
    Return a single-turn list of message parts:
      • UserPromptPart(prompt_text)
      • For each non-PDF: "This is inline file <filename>\n\n```...```")
      • For each PDF: BinaryContent(...)
    """
    parts = []
    for p in sorted(map(Path, input_paths), key=lambda x: x.name.lower()):
        if not p.exists():
            raise FileNotFoundError(f"Attachment not found: {p}")
        suffix = p.suffix.lower()
        mime = _EXT_TO_MIME.get(suffix)
        if mime in _SUPPORTED_FILE_TYPES:
            data = p.read_bytes()
            parts.append(BinaryContent(data=data, media_type="application/pdf"))
        else:
            parts.append(_inline_block_for_file(p))
    return parts

def create_binary_files(user_message: str, files: List[Union[str, Path]]) -> Tuple[str, Optional[List[BinaryContent]]]:
    """
    Convert a list of file paths to agent message parts:
    - PDFs -> `BinaryContent` (true binary attachments).
    - Everything else -> inline text (prettified where possible).
    """
    pdfs: List[Union[str, BinaryContent]] = []
    text_parts: List[str] = []
    MAX_INLINE = 200_000  # safeguard

    for p in sorted(map(Path, files), key=lambda x: x.name.lower()):
        if not p.exists():
            raise FileNotFoundError(f"Attachment not found: {p}")
        suffix = p.suffix.lower()
        mime = _EXT_TO_MIME.get(suffix)

        # PDFs → actual binary attachment (OpenAI-accepted)
        if mime in _SUPPORTED_FILE_TYPES:
            # parts.append(f"[INLINE FILE] This is file {p.name}")
            data = p.read_bytes()
            pdfs.append(BinaryContent(data=data, media_type="application/pdf"))
            continue

        # Inline everything else as text (with smart loaders)
        try:
            text = _read_structured_text(p, suffix)
        except Exception as e:
            warnings.warn(f"Could not parse {p.name} as structured text: {e}")
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except Exception:
                text = p.read_bytes().decode("utf-8", errors="replace")

        truncated = False
        if len(text) > MAX_INLINE:
            text = text[:MAX_INLINE] + "\n\n[...truncated...]"
            truncated = True
            warnings.warn(f"File {p.name} was truncated due to length.")

        fence = _EXT_TO_FENCE.get(suffix, "")
        text_parts.append(_inline_text_block(p.name, fence, text, truncated))

    user_message = user_message + "".join(text_parts)

    return user_message, pdfs


# ==========================================================
# ==================== Message History Cleansing ===========
# ==========================================================

_IMPORTANT_NOTE_PATTERN = re.compile(
    r"\n+IMPORTANT:\s*The data/information.*?(?:\n{1,3})", flags=re.IGNORECASE | re.DOTALL
)

def _strip_inline_file_blocks(text: str, filenames: List[str]) -> str:
    """
    Remove any inline blocks previously inserted for a known filename:

        This is file NAME
        [truncated]
        ```fence
        ...content...
        ```

    Also removes the earlier IMPORTANT banner if present.
    """
    if not text:
        return text
    cleaned = text
    if "[INLINE FILE] This is file " in cleaned:
        for name in filenames:
            cleaned = re.sub(
                rf"^\[INLINE FILE\]\s+This is file\s+{re.escape(Path(name).name)}\n(?:\s*\[truncated\]\s*)?"
                r"(?:\n```.*?\n.*?\n```)?\n?",
                "",
                cleaned,
                flags=re.MULTILINE | re.DOTALL,
            )
    cleaned = _IMPORTANT_NOTE_PATTERN.sub("\n", cleaned)
    return cleaned

# def clean_history_remove_input_files(history: List[ModelMessage], input_file_paths: List[str]) -> List[ModelMessage]:
#     """
#     Return a copy of the history with:
#       • all BinaryContent (PDFs) stripped from prior user turns,
#       • all previously inlined non-PDF file blocks removed,
#       • a tiny placeholder added to user turns so the narrative remains coherent,
#       • and a compact system note listing the files that will be re-attached.
#     """
#     filenames = [Path(p).name for p in (input_file_paths or [])]
#     cleaned: List[ModelMessage] = []
#
#     for node in history or []:
#         if isinstance(node, ModelRequest):
#             new_parts = []
#             for part in node.parts:
#                 if isinstance(part, BinaryContent):
#                     continue
#                 if isinstance(part, UserPromptPart):
#                     content = part.content
#                     if isinstance(content, str):
#                         text = _strip_inline_file_blocks(content, filenames)
#                         if filenames:
#                             text = text.rstrip() + "\n\n[[Attached input files omitted from history: " + ", ".join(filenames) + "]]"
#                         new_parts.append(UserPromptPart(content=text))
#                     else:
#                         safe_items = []
#                         for item in content or []:
#                             if isinstance(item, BinaryContent):
#                                 continue
#                             elif isinstance(item, str) and item.startswith("\n\nIMPORTANT: The data/information for your produced"):
#                                 continue
#                             elif isinstance(item, str) and item.startswith("[INLINE FILE] This is file "):
#                                 continue
#                             else:
#                                 safe_items.append(item)
#                         if filenames:
#                             safe_items.append(f"[[Attached input files omitted from history: {', '.join(filenames)}]]")
#                         new_parts.append(UserPromptPart(content=safe_items))
#                 else:
#                     new_parts.append(part)
#             cleaned.append(ModelRequest(parts=new_parts, kind=node.kind))
#         else:
#             cleaned.append(node)
#
#     return cleaned

def clean_history_remove_input_files(
        history: List[ModelMessage],
        input_file_paths: List[str]
) -> List[ModelMessage]:
    """
    Return a new history with files removed from user messages.
    Only modifies ModelRequest messages with UserPromptPart.
    """
    filenames = [Path(p).name for p in (input_file_paths or [])]
    cleaned: List[ModelMessage] = []

    for message in history or []:
        if isinstance(message, ModelRequest):
            # Only process ModelRequest messages
            new_parts = []
            needs_file_note = False

            for part in message.parts:
                if isinstance(part, UserPromptPart):
                    content = part.content

                    if isinstance(content, str):
                        cleaned_text = _strip_inline_file_blocks(content,
                                                                 filenames)
                        new_parts.append(UserPromptPart(content=cleaned_text))
                        needs_file_note = True

                    elif isinstance(content, list):
                        # Filter out BinaryContent and clean strings
                        safe_items = []
                        for item in content:
                            if not isinstance(item, BinaryContent):
                                if isinstance(item, str):
                                    cleaned_item = _strip_inline_file_blocks(
                                        item, filenames)
                                    if cleaned_item.strip():
                                        safe_items.append(cleaned_item)
                                else:
                                    safe_items.append(item)

                        # Consolidate into a single string if possible
                        if all(isinstance(item, str) for item in safe_items):
                            combined_content = '\n\n'.join(safe_items)
                            new_parts.append(
                                UserPromptPart(content=combined_content))
                        else:
                            new_parts.append(UserPromptPart(content=safe_items))
                        needs_file_note = True

                elif not isinstance(part, BinaryContent):
                    # Keep all non-BinaryContent parts as-is
                    new_parts.append(part)

            # Add file omission note to the last UserPromptPart if needed
            if needs_file_note and filenames and new_parts:
                for i in range(len(new_parts) - 1, -1, -1):
                    if isinstance(new_parts[i], UserPromptPart):
                        if isinstance(new_parts[i].content, str):
                            new_parts[i] = UserPromptPart(
                                content=new_parts[i].content +
                                        f"\n\n[[Attached input files omitted from history: {', '.join(filenames)}]]"
                            )
                        elif isinstance(new_parts[i].content, list):
                            new_content = list(new_parts[i].content)
                            new_content.append(
                                f"[[Attached input files omitted from history: {', '.join(filenames)}]]")
                            new_parts[i] = UserPromptPart(content=new_content)
                        break

            # Recreate ModelRequest with cleaned parts
            cleaned.append(ModelRequest(parts=new_parts))

        else:
            # IMPORTANT: Keep all other message types unchanged
            # This includes ModelResponse, ToolReturn, etc.
            cleaned.append(message)

    return cleaned

# ==========================================================
# ==================== Message Construction ================
# ==========================================================

def build_generation_messages(user_prompt: str, input_file_paths: List[str], ontology_name: Optional[str], ontology_domain: Optional[str]) -> List[Union[str, BinaryContent]]:
    """Compose the generation user message and attach files."""
    preface = "The requirements for my ontology are as follows:\n\n"
    if ontology_name:
        preface += f"Ontology name (required): {ontology_name}\n\n"
    if ontology_domain:
        preface += f"My ontology belongs to the domain: {ontology_domain}\n\n"
    preface += f"Specifications:\n{user_prompt}"
    messages = [preface]
    if input_file_paths:
       messages.append("\n\nIMPORTANT: The data/information for your produced ontology should come from the following files!\n\n")
       messages.extend(build_mixed_user_parts(input_file_paths))
    return messages


def build_patch_messages(user_prompt: str, input_file_paths: List[str], ontology_name: Optional[str], metamodel: Metamodel) -> List[Union[str, BinaryContent]]:
    """Compose the patch user message with a TBox summary and attach files."""
    max_summary_chars = 120000
    summary_obj = metamodel_to_summary(metamodel).model_dump()
    summary_text = json.dumps(summary_obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    truncated = False
    if len(summary_text) > max_summary_chars:
        summary_text = summary_text[:max_summary_chars] + "\n\n[...summary truncated...]"
        truncated = True

    preface = f"You are to propose a patch for the existing ontology: {ontology_name}."
    preface += "\nHere is a summary of the current ontology (TBox) schema:\n"
    preface += "\n```json\n" + summary_text + "\n```"
    if truncated:
        preface += "\nNOTE: Summary was truncated for brevity; rely on attached evidence and tools; be precise.\n"

    preface += f"User request for changes:\n{user_prompt}\n"
    messages = [preface]
    if input_file_paths:
       messages.append("\n\nIMPORTANT: The data/information for your produced patch should come from the following files!\n\n")
       messages.extend(build_mixed_user_parts(input_file_paths))
    return messages

def build_refinement_user_turn(refinement_text: str, input_file_paths: List[str]) -> List[Union[str, BinaryContent]]:
    """
    Build the next user turn: we re-inline non-PDFs and re-attach PDFs
    as separate parts (same policy as initial turn).
    """
    messages = [refinement_text]
    if input_file_paths:
        messages.append("Input files available again this run:")
        messages.extend(build_mixed_user_parts(input_file_paths))
    return messages

# ==========================================================
# ==================== Review File Generation ==============
# ==========================================================

def output_generation_review(schema: OntologySchema, iteration: int, review_path: Path, pretty_path: Path, script_path: Path):
    """
    Write the JSON schema, pretty text, and a preview OGM script for review.
    """
    # Delete previous iteration
    Path(f"{review_path}_{iteration - 1}.json").unlink(missing_ok=True)
    Path(f"{pretty_path}_{iteration - 1}.txt").unlink(missing_ok=True)
    Path(f"{script_path}_{iteration - 1}.py").unlink(missing_ok=True)

    with open(f"{review_path}_{iteration}.json", "w", encoding="utf-8") as f:
        f.write(schema.model_dump_json(indent=3))
    pretty_print_ontology_schema(schema, str(f"{pretty_path}_{iteration}.txt"))

    iteration_metamodel = ontology_schema_to_metamodel(schema)
    ordered_ontology_data, sorted_instances_and_classes = post_process_metamodel(iteration_metamodel)
    dump_to_py(iteration_metamodel, ordered_ontology_data, sorted_instances_and_classes, "mock_input.ttl", f"{script_path}_{iteration}.py", fresh_llm_generation=True)

    # Ensure a dev version during review
    out_py = Path(f"{script_path}_{iteration}.py")
    try:
        mod = cst.parse_module(out_py.read_text(encoding="utf-8"))
        ontology_name = schema.name  # this is your BaseOntology class name
        mod = set_owl_version_info(mod, ontology_name, f'0.0.1-dev{iteration}')
        out_py.write_text(mod.code, encoding="utf-8")
    except Exception as e:
        print(f"[warn] Could not apply dev-version bump to preview: {e}")

    return f"{review_path}_{iteration}.json", f"{pretty_path}_{iteration}.txt", f"{script_path}_{iteration}.py"

def output_patch_review(patch_schema: OntologyPatchSchema, iteration: int, ontology_name: str, metamodel: Metamodel, review_path: Path, pretty_path: Path, script_path: Path, source_code: str):
    """
    Write the JSON patch, pretty text, and a preview patched OGM script (when possible).
    """

    prev_py = Path(f"{script_path}_{iteration - 1}.py")
    prev_version = None
    if iteration > 1 and prev_py.exists():
        try:
            prev_mod = cst.parse_module(prev_py.read_text(encoding="utf-8"))
            prev_version = get_owl_version_info(prev_mod, ontology_name)
        except Exception:
            pass

    # Delete previous iteration
    Path(f"{review_path}_{iteration - 1}.json").unlink(missing_ok=True)
    Path(f"{pretty_path}_{iteration - 1}.txt").unlink(missing_ok=True)
    Path(f"{script_path}_{iteration - 1}.py").unlink(missing_ok=True)

    with open(f"{review_path}_{iteration}.json", "w", encoding="utf-8") as f:
        f.write(patch_schema.model_dump_json(indent=3))
    pretty_print_ontology_patch_schema(patch_schema, ontology_name, str(f"{pretty_path}_{iteration}.txt"))

    try:
        applier = OGMPatchApplier(patch_schema, ontology_name, metamodel)
        patch_code = applier.apply_to_source(source_code, insert_after=None,)

        mod = cst.parse_module(patch_code)
        cur = prev_version or get_owl_version_info(mod, ontology_name) or "0.0.1"

        try:
            new_ver = bump_for_preview(cur)
            mod = set_owl_version_info(mod, ontology_name, new_ver)
            mod = upsert_class_docstring_bump(mod, ontology_name, new_ver)
            if isinstance(mod, tuple):
                mod = mod[0]
            patch_code = mod.code

        except ValueError:
            pass

        with open(f"{script_path}_{iteration}.py", "w", encoding="utf-8") as f:
            f.write(patch_code)
        preview_file = f"{script_path}_{iteration}.py"

        return f"{review_path}_{iteration}.json", f"{pretty_path}_{iteration}.txt", preview_file, patch_code

    except Exception as e:
        # If preview generation fails, still continue review on JSON
        preview_file = None
        print(f"[warn] Could not render script preview for iteration {iteration}: {e}")

    return f"{review_path}_{iteration}.json", f"{pretty_path}_{iteration}.txt", preview_file, None


# ==========================================================
# ==================== Pretty Printing =====================
# ==========================================================

def _format_inheritance_tree(schema: OntologySchema) -> list[str]:
    """Format the inheritance hierarchy as a tree."""

    lines = []

    # Build inheritance graph
    children = {}  # parent -> list of children
    all_classes = {cls.name for cls in schema.classes}
    roots = set(all_classes)  # Classes with no parents (set is reduced as we discover parent-child relationships)

    for cls in schema.classes:
        for parent in cls.superclasses:
            if parent in children:
                children[parent].append(cls.name)
            else:
                children[parent] = [cls.name]
            roots.discard(cls.name)  # Remove from roots since it has a parent

    def format_tree(class_name: str, prefix: str = "", is_last: bool = True) -> list[str]:
        """Recursively format the inheritance tree."""
        tree_lines = []
        connector = "└── " if is_last else "├── "
        tree_lines.append(f"  {prefix}{connector}{class_name}")

        class_children = children.get(class_name, [])
        if class_children:
            # Sort children for consistent output
            class_children.sort()
            for i, child in enumerate(class_children):
                is_child_last = (i == len(class_children) - 1)
                child_prefix = prefix + ("    " if is_last else "│   ")
                child_lines = format_tree(child, child_prefix, is_child_last)
                tree_lines.extend(child_lines)

        return tree_lines

    # Format each root and its descendants
    sorted_roots = sorted(roots)
    for i, root in enumerate(sorted_roots):
        root_lines = format_tree(root, "", i == len(sorted_roots) - 1)
        lines.extend(root_lines)

    return lines

def _format_class(cls: ClassDefinition) -> list[str]:
    """Format a single class definition."""
    lines = []

    # Class name with inheritance
    inheritance_str = ""
    if cls.superclasses:
        inheritance_str = f" ⊆ {', '.join(cls.superclasses)}"

    lines.append(f"• {cls.name}{inheritance_str}")

    if cls.label:
        lines.append(f"    - Label: {cls.label}")
    if cls.comment:
        lines.append(f"    - Comment: {cls.comment}")

    if cls.object_properties:
        obj_props_str = ', '.join(cls.object_properties)
        lines.append(f"    - Object Properties: {obj_props_str}")

    if cls.datatype_properties:
        data_props_str = ', '.join(cls.datatype_properties)
        lines.append(f"    - Datatype Properties: {data_props_str}")

    if cls.property_usage_restrictions:
        lines.append("    - Constraints:")
        for usage in cls.property_usage_restrictions:
            constraint_parts = []

            if usage.exact_cardinality is not None:
                constraint_parts.append(f"exactly {usage.exact_cardinality}")
            else:
                if usage.min_cardinality is not None:
                    constraint_parts.append(f"min {usage.min_cardinality}")
                if usage.max_cardinality is not None:
                    constraint_parts.append(f"max {usage.max_cardinality}")

            if usage.range_override:
                if isinstance(usage.range_override, list):
                    range_str = f"[{', '.join(usage.range_override)}]"
                else:
                    range_str = usage.range_override
                constraint_parts.append(f"range: {range_str}")

            constraint_text = ', '.join(constraint_parts) if constraint_parts else "none"
            lines.append(f"        • {usage.property_name}: {constraint_text}")

    return lines

def _format_object_property(prop: ObjectPropertyDefinition) -> list[str]:
    """Format a single object property definition."""

    lines = []

    # Range formatting
    if isinstance(prop.range, list):
        range_str = f"[{', '.join(prop.range)}]"
    else:
        range_str = prop.range

    # Transitivity indicator
    transitive_str = " (transitive)" if prop.is_transitive else ""

    lines.append("")
    lines.append(f"• {prop.name}{transitive_str} -> {range_str}")

    if prop.label:
        lines.append(f"    - Label: {prop.label}")
    if prop.comment:
        lines.append(f"    - Comment: {prop.comment}")

    return lines

def _format_datatype_property(prop: DatatypePropertyDefinition) -> list[str]:
    """Format a single datatype property definition."""

    lines = []

    # Range formatting
    if isinstance(prop.datatype_range, list):
        range_str = f"[{', '.join(prop.datatype_range)}]"
    else:
        range_str = prop.datatype_range

    lines.append("")
    lines.append(f"• {prop.name} -> {range_str}")

    if prop.label:
        lines.append(f"    - Label: {prop.label}")
    if prop.comment:
        lines.append(f"    - Comment: {prop.comment}")

    # Show string facets if they exist
    if prop.string_facets:
        facet_parts = []
        if prop.string_facets.pattern:
            facet_parts.append(f"pattern: {prop.string_facets.pattern}")
        if prop.string_facets.length:
            facet_parts.append(f"length: {prop.string_facets.length}")
        if prop.string_facets.minLength:
            facet_parts.append(f"minLength: {prop.string_facets.minLength}")
        if prop.string_facets.maxLength:
            facet_parts.append(f"maxLength: {prop.string_facets.maxLength}")

        if facet_parts:
            lines.append(f"    - String constraints: {', '.join(facet_parts)}")

    # Show numeric facets if they exist
    if prop.numeric_facets:
        facet_parts = []
        if prop.numeric_facets.minInclusive is not None:
            facet_parts.append(f"min value (inclusive): {prop.numeric_facets.minInclusive}")
        if prop.numeric_facets.maxInclusive is not None:
            facet_parts.append(f"max value (inclusive): {prop.numeric_facets.maxInclusive}")
        if prop.numeric_facets.minExclusive is not None:
            facet_parts.append(f"min value (exclusive): {prop.numeric_facets.minExclusive}")
        if prop.numeric_facets.maxExclusive is not None:
            facet_parts.append(f"max value (exclusive): {prop.numeric_facets.maxExclusive}")

        if facet_parts:
            lines.append(f"    - Numeric constraints: {', '.join(facet_parts)}")

    return lines

def _format_ontology_schema_for_print(schema: OntologySchema) -> List[str]:

    lines = []

    # Header
    lines.append("=" * 80)
    lines.append(f"ONTOLOGY SCHEMA: {schema.name}")
    lines.append("=" * 80)

    # Description
    if schema.comment:
        lines.append("")
        lines.append("======== DESCRIPTION/COMMENT ========")
        lines.append(f"• {schema.comment}")

    # Summary statistics
    total_properties = len(schema.object_properties) + len(schema.datatype_properties)

    lines.append("")
    lines.append("======== SUMMARY STATISTICS ========")
    lines.append(f"• Classes: {len(schema.classes)}")
    lines.append(f"• Object Properties: {len(schema.object_properties)}")
    lines.append(f"• Datatype Properties: {len(schema.datatype_properties)}")
    lines.append(f"• Total Properties: {total_properties}")

    # Inheritance tree if inheritance exists
    if any(cls.superclasses for cls in schema.classes):
        lines.append("")
        lines.append("======== CLASS INHERITANCE TREE ========\n")
        tree_lines = _format_inheritance_tree(schema)
        lines.extend(tree_lines)

    # Classes section
    if schema.classes:
        lines.append("")
        lines.append(f"======== CLASSES ({len(schema.classes)}) ========")

        classes_to_show = schema.classes

        for i, cls in enumerate(classes_to_show):
            class_lines = _format_class(cls)
            lines.extend(class_lines)

            # Add spacing between classes except for the last one
            if i < len(classes_to_show) - 1:
                lines.append("")

    # Object Properties section
    if schema.object_properties:
        lines.append("")
        lines.append(f"======== OBJECT PROPERTIES ({len(schema.object_properties)}) ========")

        props_to_show = schema.object_properties

        for prop in props_to_show:
            prop_lines = _format_object_property(prop)
            lines.extend(prop_lines)

    # Datatype Properties section
    if schema.datatype_properties:
        lines.append("")
        lines.append(f"======== DATATYPE PROPERTIES ({len(schema.datatype_properties)}) ========")

        props_to_show =  schema.datatype_properties

        for prop in props_to_show:
            prop_lines = _format_datatype_property(prop)
            lines.extend(prop_lines)

    return lines

def pretty_print_ontology_schema(schema: OntologySchema, output_path: str):
    lines = _format_ontology_schema_for_print(schema)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def _format_ontology_patch_schema_for_print(schema: OntologyPatchSchema, ontology_name: str) -> List[str]:
    lines = []

    # Header
    lines.append("=" * 80)
    lines.append(f"ONTOLOGY PATCH FOR: {ontology_name}")
    lines.append("=" * 80)

    # Description
    if schema.patch_description:
        lines.append("")
        lines.append("======== PATCH DESCRIPTION ========")
        lines.append(f"{schema.patch_description}")

    # Summary statistics
    total_properties = len(schema.add_object_properties) + len(schema.add_datatype_properties)

    lines.append("")
    lines.append("======== SUMMARY STATISTICS ========")
    lines.append(f"• Existing Classes Modified: {len(schema.extend_classes)}")
    lines.append(f"• New Classes: {len(schema.add_classes)}")
    lines.append(f"• New Object Properties: {len(schema.add_object_properties)}")
    lines.append(f"• New Datatype Properties: {len(schema.add_datatype_properties)}")
    lines.append(f"• Total Number of New Properties: {total_properties}")

    # Classes section
    if schema.add_classes:
        lines.append("")
        lines.append(f"======== NEW CLASSES ({len(schema.add_classes)}) ========")

        classes_to_show = schema.add_classes

        for i, cls in enumerate(classes_to_show):
            class_lines = _format_class(cls)
            lines.extend(class_lines)

            # Add spacing between classes except for the last one
            if i < len(classes_to_show) - 1:
                lines.append("")

    # Object Properties section
    if schema.add_object_properties:
        lines.append("")
        lines.append(f"======== NEW OBJECT PROPERTIES ({len(schema.add_object_properties)}) ========")

        props_to_show = schema.add_object_properties

        for prop in props_to_show:
            prop_lines = _format_object_property(prop)
            lines.extend(prop_lines)

    # Datatype Properties section
    if schema.add_datatype_properties:
        lines.append("")
        lines.append(f"======== DATATYPE PROPERTIES ({len(schema.add_datatype_properties)}) ========")

        props_to_show =  schema.add_datatype_properties

        for prop in props_to_show:
            prop_lines = _format_datatype_property(prop)
            lines.extend(prop_lines)

    # Datatype Properties section
    if schema.extend_classes:
        lines.append("")
        lines.append(f"======== CHANGES TO EXISTING CLASSES ({len(schema.extend_classes)}) ========")

        for cls in schema.extend_classes:
            lines.extend(_format_class_extension(cls))

    return lines

def _format_class_extension(cls: ClassExtension) -> list[str]:
    """Format a single class extension."""
    lines = []

    lines.append(f"• {cls.class_name}:")

    if cls.add_labels:
        lines.append(f"    - New Labels: {cls.add_labels}")
    if cls.add_comments:
        lines.append(f"    - New Comments: {cls.add_comments}")

    if cls.add_object_properties:
        obj_props_str = ', '.join(cls.add_object_properties)
        lines.append(f"    - Added Object Properties: {obj_props_str}")

    if cls.add_datatype_properties:
        data_props_str = ', '.join(cls.add_datatype_properties)
        lines.append(f"    - Added Datatype Properties: {data_props_str}")

    if cls.property_usage_restrictions:
        lines.append("    - Constraints:")
        for usage in cls.property_usage_restrictions:
            constraint_parts = []

            if usage.exact_cardinality is not None:
                constraint_parts.append(f"exactly {usage.exact_cardinality}")
            else:
                if usage.min_cardinality is not None:
                    constraint_parts.append(f"min {usage.min_cardinality}")
                if usage.max_cardinality is not None:
                    constraint_parts.append(f"max {usage.max_cardinality}")

            if usage.range_override:
                if isinstance(usage.range_override, list):
                    range_str = f"[{', '.join(usage.range_override)}]"
                else:
                    range_str = usage.range_override
                constraint_parts.append(f"range: {range_str}")

            constraint_text = ', '.join(constraint_parts) if constraint_parts else "none"
            lines.append(f"        • {usage.property_name}: {constraint_text}")

    return lines

def pretty_print_ontology_patch_schema(schema: OntologyPatchSchema, ontology_name: str, output_path: str):
    lines = _format_ontology_patch_schema_for_print(schema, ontology_name)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

