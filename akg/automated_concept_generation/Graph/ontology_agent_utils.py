import importlib
import os
import sys
import textwrap
import warnings
from pathlib import Path
from typing import List
from uuid import uuid4

from akg.parser.metamodels import Metamodel
from akg.parser.parsing_helpers import extract_complete_ontology
from akg.parser.metamodel_post_processor import \
    post_process_metamodel
from akg.parser.parsing_helpers import extract_complete_ontology
from akg.parser.metamodel_post_processor import post_process_metamodel
from akg.ogm import BaseOntology, KnowledgeGraph
from akg.parser.load_ontology import load_ontology_graph

def _path_rel_to_akg4pyscf(path: str | Path) -> str:
    """
    Returns the path relative to the 'akg4pyscf' directory.
    If 'akg4pyscf' is not found, returns the original path as string.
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
    seen = set()
    out: List[str] = []
    for p in existing + new_paths:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out

def default_agent_dir() -> Path:
    p = Path.cwd() / f"ontology_agent_files_{os.getpid()}"
    p.mkdir(exist_ok=True)
    return p

### Patch Specific Helpers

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

def find_ogm_ontology(script_path: str | Path, ontology_class_name: str, tmpdir: Path, keep_ttl: bool = False) -> Metamodel:
    """
    Import an OGM script in-process, find the requested ontology class,
    export it to TTL, parse it, and return the Metamodel.

    Note:
      - This executes the target Python file.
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
        if out_ttl.exists() and keep_ttl:
            try: out_ttl.unlink()
            except Exception: pass
