import json
import keyword
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple, Union

import pandas as pd
from PyPDF2 import PdfMerger
from pydantic_ai import BinaryContent

from akg.automated_concept_generation.ontology_schema import ClassDefinition, DatatypePropertyDefinition, ObjectPropertyDefinition, OntologySchema

# ======== Prompt Formatting Utilities ========

@dataclass
class UserRequirements:
    """Simple requirements structure for context throughout the agent run."""
    description: str
    ontology_name: Optional[str] = None
    agent_decides_name: bool = False
    input_files: List[str] = field(default_factory=list)
    domain: Optional[str] = None

def _create_file_prompt(input_file_paths: List[str], tmpdir: Path) -> Optional[Tuple[str, BinaryContent | None]]:
    pdf_files = [f for f in input_file_paths if f.lower().endswith('.pdf')]
    non_pdf_files = [f for f in input_file_paths if not f.lower().endswith('.pdf')]

    merged_pdf_path = tmpdir / f"merged_pdf_inputs_{os.getpid()}.pdf"
    if pdf_files:
        _merge_pdfs(pdf_files, str(merged_pdf_path))
        pdf_bytes = Path(merged_pdf_path).read_bytes()
        binary_pdf = BinaryContent(data=pdf_bytes, media_type="application/pdf")
    else:
        binary_pdf = None

    merged_string = _concat_text_files(non_pdf_files)

    if binary_pdf and not merged_string:
        string_prompt = "\n\nIMPORTANT: All data/information for your produced ontology must come from the attached pdf!"
        return (string_prompt, binary_pdf)
    elif binary_pdf and merged_string:
        string_prompt = "\n\nIMPORTANT: All data/information for your produced ontology must come from the following files and attached pdf!\n\n"
        string_prompt += f"{merged_string}"
        return (string_prompt, binary_pdf)
    elif merged_string and not binary_pdf:
        string_prompt = "\n\nIMPORTANT: All data/information for your produced ontology must come from the following files!\n\n"
        string_prompt += f"{merged_string}"
        return (string_prompt, binary_pdf)
    else:
        return None

def _concat_text_files(input_file_paths: List[str]) -> str:
    merged_strs = []
    for path in input_file_paths:
        p = Path(path)
        suffix = p.suffix.lower()
        if suffix != ".pdf":
            file_type = { # for non-pdf files
                ".py": "python",
                ".ttl": "turtle",
                ".n3": "turtle",
                ".nt": "turtle",
                ".rdf": "xml",
                ".rdfs": "xml",
                ".owl": "xml",
                ".csv": "csv",
                ".json": "json",
                ".jsonld": "json",
                ".js": "javascript",
                ".ts": "typescript",
                ".trig": "turtle",
                ".java": "java",
                ".c": "c",
                ".r": "r",
                ".html": "html",
                ".xml": "xml",
                ".md": "markdown",
                ".markdown": "markdown",
                ".ipynb": "notebook",
                ".sh": "bash",
                ".bash": "bash",
                ".dockerfile": "dockerfile",
                ".makefile": "makefile",
                ".latex": "latex",
                ".tex": "latex",
                ".log": "text",
                ".out": "text",
                ".err": "text",
                ".xlsx": "xlsx",
                ".trace": "text",
                ".debug": "text",
                ".txt": "text"
            }.get(suffix, "text")

            try:
                if suffix == ".xlsx":
                    # Read all sheets
                    excel_file = pd.ExcelFile(path)
                    text_parts = []
                    for sheet_name in excel_file.sheet_names:
                        df = pd.read_excel(excel_file, sheet_name=sheet_name)
                        text_parts.append(f"=== Sheet: {sheet_name} ===")
                        text_parts.append(df.to_string(index=False))
                    text = "\n\n".join(text_parts)

                elif suffix == ".csv":
                    df = pd.read_csv(path)
                    text = df.to_string(index=False)

                elif suffix == ".json":
                    with open(path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                    text = json.dumps(data, indent=2, ensure_ascii=False)
                else:
                    text = p.read_text(encoding='utf-8', errors='ignore')
            except Exception as e:
                print(f"Warning: could not read {p}: {e}")
                continue

            header = f"\n===== {p.name} ({file_type}) =====\n"
            code_block = f"```{file_type}\n{text}\n```"
            merged_strs.append(header + code_block)
    return "\n\n".join(merged_strs)

def user_message_builder(user_requirements: UserRequirements, tmpdir: Path) -> List[Union[str, BinaryContent]]:
    user_message = "The requirements for my ontology are as follows:\n\n"
    user_message += f"You are to define a new ontology for the following context:\n{user_requirements.description}"
    if user_requirements.domain:
        user_message += f"\n\nDomain: {user_requirements.domain}"
    if user_requirements.ontology_name:
        user_message += f"\n\nOntology name (required): {user_requirements.ontology_name}"

    file_prompt = _create_file_prompt(user_requirements.input_files, tmpdir)
    if file_prompt:
        user_message += file_prompt[0]
        binary_pdf = file_prompt[1]
        if binary_pdf is not None:
            return [user_message, binary_pdf]
    return [user_message]

# ======== User Input Utilities ========

def _validate_ontology_name(name: str) -> Optional[str]:
    if not name:
        return None
    if not name.isidentifier() or keyword.iskeyword(name):
        return f"'{name}' is not a valid Python identifier."
    return None

def collect_user_requirements(tmpdir: Path) -> UserRequirements:
    """
    Asks the user for their ontology requirements via CLI.
    Returns: (requirements_text, ontology_class_name, input_file_paths)
    """
    print("===== Ontology Generator =====")
    print(f"All temporary review files will be stored in: {_path_rel_to_akg(tmpdir)}")

    use_file = input("\n>>> Do you want to load the description/prompt for your desired ontology from a file?\n(use this option for multi-line descriptions) (y/n):\n> ").strip().lower()

    if use_file == "y":
        file_path = input("\n>>> Enter the path to your prompt/requirements file:\n> ").strip()
        try:
            requirements = Path(file_path).read_text(encoding="utf-8").strip()
        except Exception as e:
            print(f"\n>>> Could not read file: {e}")
            requirements = ""
    else:
        requirements = ""
        while not requirements:
            requirements = input("\n>>> Give a description/prompt for your desired ontology (natural language):\n> ").strip()

    # Ontology name collection with validation
    while True:
        ontology_name = input("\nEnter the desired ontology class name (e.g. MyDomainOntology) [optional].\nLeave blank if you want the agent to decide:\n> ").strip()

        error = _validate_ontology_name(ontology_name)
        if error:
            print(f"Invalid ontology name: {error}")
            continue
        break

    ontology_name = ontology_name or None
    agent_decides_name = ontology_name is None

    # Optional domain
    domain = input("\n>>> If you wish, enter the relevant domain (e.g., chemistry, finance) [optional]:\n>").strip() or None

    found_files = []
    missing_files = []

    while True:
        # Only prompt if no files have been given yet, or some were missing
        if not found_files:
            file_paths_str = input("\n>>> Enter paths to any input files/data (comma separated, without enclosing quotes), or leave blank if none:\n> ")
        elif missing_files:
            file_paths_str = input(f"\n>>> Enter additional file paths to try again for missing files ({missing_files}), or leave blank to proceed:\n> ")
        else:
            break

        # Handle empty input (user is done)
        if not file_paths_str.strip():
            if missing_files != []:
                print(f"\n>>> Unlocated Files: {missing_files}")
                proceed = input("\n>>> Proceed without these files? (y/n): ").strip().lower()
                if proceed == "y":
                    break
                else:
                    continue
            else:
                break

        new_paths = [fp.strip() for fp in file_paths_str.split(",") if fp.strip()]
        # For first prompt, consider all files. For later, only check missing
        to_check = new_paths if not found_files else [fp for fp in new_paths if fp in missing_files]
        now_found = [fp for fp in to_check if Path(fp).exists()]
        now_missing = [fp for fp in to_check if not Path(fp).exists()]

        # Update accumulators
        found_files += now_found
        # Remove duplicates
        found_files = list(dict.fromkeys(found_files))
        # For missing, combine previous misses and new ones, minus any found this round
        missing_files = [fp for fp in (missing_files + now_missing) if fp not in found_files]

        if now_found:
            print(f">>> Found files: {[_path_rel_to_akg(fp) for fp in now_found]}")
        if now_missing:
            print(f">>> Unlocated Files: {[_path_rel_to_akg(fp) for fp in now_missing]}")

    # # Show summary to user:
    # print("\nSummary of the inputs for the ontology generation agent:")
    # print(f"- Ontology description: {requirements}")
    # print(f"- Ontology name: {ontology_name or '(agent will decide)'}")
    # print(f"- Domain: {domain or '(none)'}")
    # print(f"- Input files: {found_files or '(none)'}\n")

    return UserRequirements(
        description=requirements,
        ontology_name=ontology_name if ontology_name else None,
        agent_decides_name=agent_decides_name,
        input_files=found_files,
        domain=domain
    )


def _merge_pdfs(pdf_paths: List[str], output_pdf_path: str):
    merger = PdfMerger()
    for pdf in pdf_paths:
        merger.append(pdf)
    merger.write(output_pdf_path)
    merger.close()

def _path_rel_to_akg(path: str | Path) -> str:
    """
    Returns the path relative to the 'akg' directory.
    If 'akg' is not found, returns the original path as string.
    """
    path = Path(path).resolve()
    parts = list(path.parts)
    if "akg4pyscf" in parts:
        akg_index = parts.index("akg4pyscf")
        rel = Path(*parts[akg_index:])  # includes 'akg4pyscf'
        return str(rel)
    else:
        return str(path)

# ======== Utilities for Displaying Ontology Schema  ========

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
