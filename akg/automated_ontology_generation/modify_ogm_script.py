"""
LibCST Patcher for OGM Ontology Modules
=======================================

Modify OGM scripts (safe, structural updates via LibCST).

This module takes an existing, human-edited OGM script and splices in changes
produced by the LLM pipeline in `akg/automated_ontology_generation` (through a Metamodel patch),
while preserving the original formatting and comments as much as possible.

What this module does
---------------------
Applies an `OntologyPatchSchema` to an existing OGM-based Python module by:
1) Merging the patch into the current metamodel
2) Dumping a canonical NEW Python file (explicit property style)
3) Extracting only the necessary nodes (classes, property classes, field annotations, decorators, imports) from the NEW module.
4) Splicing them into the OLD module:
  - Unifies imports (dedupe; merge compatible "from ... import ...").
  - Inserts new object/datatype property classes.
  - Inserts new ontology classes; extends existing classes with new fields.
  - Upserts @<Ontology>.irirefs(...) keyword args for newly added fields.
5) Validates the final result by parsing it with the stdlib `ast` (sanity check).

High-level flow
---------------
1) OGMPatchApplier.apply_to_source(...) or apply_patch_hybrid(...)
2) Apply patch to Metamodel -> post_process_metamodel(...) -> dump canonical NEW file
3) Build indices    of OLD and NEW modules (index_module(...))
4) Splice: classes, fields, decorators, imports (CSTPatchApplier transformer)
5) Validate with ast.parse -> return/emit updated source

Key LibCST references:
----------------------
- Docs: https://libcst.readthedocs.io/en/latest/index.html
- PDF:  https://libcst.readthedocs.io/_/downloads/en/latest/pdf/
"""

from __future__ import annotations

import ast
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple, cast
import re

import libcst as cst

from akg.automated_ontology_generation.modify_ogm_import_resolution import (
    ImportSig,
    import_signature,
    merge_importfrom_nodes,
    merge_import_nodes,
    import_signature_from_small,
)
from akg.automated_ontology_generation.ontology_schema import OntologyPatchSchema
from akg.automated_ontology_generation.LLM_schema_to_parser_metamodels import (
    apply_ontology_patch,
)
from akg.parser.metamodel_post_processor import post_process_metamodel
from akg.parser.dump_metamodel_to_ogm_classes import dump_to_py
from akg.parser.metamodels import Metamodel


# ==========================================================
# =============== Data Structures & Helpers ================
# ==========================================================


@dataclass
class PropertySymbol:
    """
    Factory-created property symbol assignment.

    Represents a line like:
        givenName = Ontology.create_datatype_property("givenName")

    Attributes
    ----------
    node:
        The `libcst.Assign` node for the assignment.
    name:
        The symbol on the LHS.
    kind:
        Either "object" or "datatype".
    """

    node: cst.Assign  # the "name = Ontology.create_*_property('name')" assign
    name: str  # LHS symbol name
    kind: Literal["object", "datatype"]


@dataclass
class ClassInformation:
    """
    Snapshot of a class as parsed by LibCST.

    For OGM property classes, `is_property` is `True` and `property_kind` is set accordingly.
    """

    node: cst.ClassDef  # actual LibCST node
    name: str
    bases: List[
        str
    ]  # list of base class expressions as strings (e.g. ["BaseOntology"])
    docstring: Optional[str]
    props: Dict[
        str, cst.AnnAssign
    ]  # keys are property names and values are exact cst.AnnAssign nodes (e.g., givenName: Annotated[str, Field(...)] = None)
    decorators: List[cst.Decorator]  # full decorator nodes
    irirefs_kwargs: Dict[
        str, str
    ]  # field_name -> property_class_name (from @ontology.irirefs)
    is_property: bool
    property_kind: Optional[
        Literal["object", "datatype"]
    ]  # None for concept/type classes


# Snapshot of the whole Python module as parsed by LibCST
@dataclass
class ModuleIndex:
    """
    Snapshot of the whole module for quick lookups during patching.
    """

    module: cst.Module  # the root node for the module
    classes: Dict[str, ClassInformation]
    class_order: List[str]  # the order class definitions appear in the file
    imports: List[
        cst.SimpleStatementLine
    ]  # the list of import statements (SimpleStatementLine nodes)
    object_properties: Dict[str, ClassInformation]
    datatype_properties: Dict[str, ClassInformation]
    object_property_symbols: Dict[str, PropertySymbol]  # factory-based in this module
    datatype_property_symbols: Dict[str, PropertySymbol]  # factory-based in this module


def _is_factory_call_to(call: cst.Call, ontology_name: str, method: str) -> bool:
    """
    Return True if the call is exactly `<OntologyName>.<method>(...)`.
    - In LibCST, function calls are `cst.Call`; the callable is on
    `call.func`, which can be a `Name` or an `Attribute` (for dotted lookups).
    """
    # match: OntologyName.create_datatype_property(...)  /  OntologyName.create_object_property(...)
    func = call.func
    return (
        isinstance(func, cst.Attribute)
        and isinstance(func.value, cst.Name)
        and func.value.value == ontology_name
        and isinstance(func.attr, cst.Name)
        and func.attr.value == method
    )


def _is_any_factory_call(call: cst.Call) -> Optional[Literal["object", "datatype"]]:
    """
    Looser check for factory methods when we don't know the ontology class name.
    Returns "object"/"datatype" if the attribute name matches the expected
    factories; otherwise None.
    """
    if not isinstance(call.func, cst.Attribute) or not isinstance(
        call.func.attr, cst.Name
    ):
        return None
    m = call.func.attr.value
    if m == "create_object_property":
        return "object"
    if m == "create_datatype_property":
        return "datatype"
    return None


def _read_text(p: Path) -> str:
    return p.read_text(encoding="utf-8")


def _write_text(p: Path, s: str) -> None:
    p.write_text(s, encoding="utf-8")


def _ensure_trailing_nl(s: str) -> str:
    return s if s.endswith("\n") else s + "\n"


def _to_name(x) -> Optional[str]:
    """
    Best-effort to get a string "name" from either a plain string or an object
    with a `.name` attribute. Returns None if not available.
    """
    return x if isinstance(x, str) else getattr(x, "name", None)


def _literal_str_value(ss: cst.SimpleString) -> Optional[str]:
    """
    Given a SimpleString node (a string literal in code), returns its evaluated Python string.
    (e.g., ast.literal_eval('"a\\nb"') → "a\nb")
    """
    try:
        return ast.literal_eval(ss.value)
    except Exception:
        return None


def _is_irirefs_for_ontology(dec: cst.Decorator, ontology_name: str) -> bool:
    """
    Accept only: `@<OntologyName>.irirefs(...)` decorators.
    - decorators are `cst.Decorator`; the thing being called is a
    `cst.Call`, whose `.func` can be an `Attribute` like `Ontology.irirefs`.
    """
    if not isinstance(dec.decorator, cst.Call):
        return False
    func = dec.decorator.func
    return (
        isinstance(func, cst.Attribute)
        and isinstance(func.attr, cst.Name)
        and func.attr.value == "irirefs"
        and isinstance(func.value, cst.Name)
        and func.value.value == ontology_name
    )


# -------------------------- indexing --------------------------

# take a parsed LibCST module and build a ModuleIndex object
def index_module(mod: cst.Module, ontology_name: str) -> ModuleIndex:
    """
    Parse a module into an easy-to-query index for patching.

    Collects:
        - Top-level classes (including their bases, docstring, annotated fields)
        - Factory-created property symbols (`name = Ontology.create_*_property(...)`)
        - Import statements (one per `SimpleStatementLine`)

    Why this matters:
        For LibCST, patching is easier and safer if we first build a read-only
        “map” of the old and new modules, then splice using that map rather than
        doing ad-hoc searches each time.
    """
    # Initialize accumulators
    classes: dict[str, ClassInformation] = {}
    order: list[str] = []
    imports: list[cst.SimpleStatementLine] = []

    object_properties: Dict[str, ClassInformation] = {}
    datatype_properties: Dict[str, ClassInformation] = {}
    object_property_symbols: Dict[str, PropertySymbol] = {}
    datatype_property_symbols: Dict[str, PropertySymbol] = {}

    kind_map = infer_property_kinds(mod)

    # iterate over every top-level statement in the module's body (nodes like SimpleStatementLine, ClassDef, FunctionDef, etc.)
    for stmt in mod.body:
        # -------- imports (lives on SimpleStatementLine) --------
        if isinstance(stmt, cst.SimpleStatementLine):
            if any(isinstance(s, (cst.Import, cst.ImportFrom)) for s in stmt.body):
                imports.append(stmt)

            # Detect: name = OntologyName.create_*_property(...)
            if len(stmt.body) == 1 and isinstance(stmt.body[0], cst.Assign):
                assign = stmt.body[0]
                if len(assign.targets) == 1 and isinstance(
                    assign.targets[0].target, cst.Name
                ):
                    lhs = assign.targets[0].target.value
                    if isinstance(assign.value, cst.Call):
                        kind: Optional[Literal["object", "datatype"]] = None
                        # Prefer strict match with this module's ontology_name
                        if _is_factory_call_to(
                            assign.value, ontology_name, "create_object_property"
                        ):
                            kind = "object"
                        elif _is_factory_call_to(
                            assign.value, ontology_name, "create_datatype_property"
                        ):
                            kind = "datatype"
                        else:
                            # Fallback: looser match (if old file uses a different ontology base)
                            kind = _is_any_factory_call(assign.value)

                        if kind == "object":
                            object_property_symbols[lhs] = PropertySymbol(
                                assign, lhs, "object"
                            )
                        elif kind == "datatype":
                            datatype_property_symbols[lhs] = PropertySymbol(
                                assign, lhs, "datatype"
                            )

        # ------------------------------ classes ------------------------------
        elif isinstance(stmt, cst.ClassDef):  # top-level class definition in LibCST
            # grab class name and record its position in the file
            name = stmt.name.value
            order.append(name)

            # Collect the base classes as exact source strings
            bases_src = [mod.code_for_node(arg.value).strip() for arg in stmt.bases]
            k = kind_map.get(name)
            is_prop = k in ("object", "datatype")
            kind = cast(Optional[Literal["object", "datatype"]], k)

            # Docstring (if the first statement inside the class is a lone string literal expression, that’s the docstring)
            docstring: Optional[str] = None
            if stmt.body.body:
                first = stmt.body.body[0]
                if (
                    isinstance(first, cst.SimpleStatementLine)
                    and len(first.body) == 1
                    and isinstance(first.body[0], cst.Expr)
                    and isinstance(first.body[0].value, cst.SimpleString)
                ):
                    docstring = (
                        _literal_str_value(first.body[0].value) or ""
                    )  # default to empty string if something goes wrong

            # Scan the class body for annotated class attributes (AnnAssign)
            props: Dict[str, cst.AnnAssign] = {}
            for b in stmt.body.body:
                if isinstance(b, cst.SimpleStatementLine):
                    for small in b.body:
                        if isinstance(small, cst.AnnAssign) and isinstance(
                            small.target, cst.Name
                        ):
                            props[small.target.value] = small

            # decorators & @<ontology>.irirefs(...) kwargs
            decorators = list(stmt.decorators or [])
            irirefs_kwargs: dict[str, str] = {}
            for dec in decorators:
                if _is_irirefs_for_ontology(dec, ontology_name):
                    call = cast(cst.Call, dec.decorator)
                    for arg in call.args:
                        if arg.keyword is None:
                            continue  # skip positional args
                        key = arg.keyword.value  # `Name.value` -> str
                        # Accept only a bare identifier as the value (the property class name)
                        if isinstance(arg.value, cst.Name):
                            irirefs_kwargs[key] = arg.value.value

            # build a ClassInformation snapshot for this class
            info = ClassInformation(
                node=stmt,
                name=name,
                bases=bases_src,
                docstring=docstring,
                props=props,
                decorators=decorators,
                irirefs_kwargs=irirefs_kwargs,
                is_property=is_prop,
                property_kind=kind,
            )
            classes[name] = info
            if kind == "object":
                object_properties[name] = info
            elif kind == "datatype":
                datatype_properties[name] = info

    # wrap up everything we discovered
    return ModuleIndex(
        module=mod,
        classes=classes,
        class_order=order,
        imports=imports,
        object_properties=object_properties,
        datatype_properties=datatype_properties,
        object_property_symbols=object_property_symbols,
        datatype_property_symbols=datatype_property_symbols,
    )


def _last_segment_from_iri(iri: str) -> str:
    s = iri.rstrip("/#")
    for sep in ("/", "#", ":"):
        if sep in s:
            s = s.split(sep)[-1]
    return s


_OBJECT_PROP_ROOTS = {"ObjectProperty", "TransitiveProperty"}
_DATATYPE_PROP_ROOTS = {"DatatypeProperty"}


def _last_ident(expr: cst.BaseExpression) -> str:
    """
    Return the rightmost identifier of a Name/Attribute chain (e.g., A.B.C -> 'C').
    """
    if isinstance(expr, cst.Name):
        return expr.value
    if isinstance(expr, cst.Attribute) and isinstance(expr.attr, cst.Name):
        return expr.attr.value
    return ""


def _gather_direct_bases_map(mod: cst.Module) -> Dict[str, List[str]]:
    """Top-level class name -> list of base class simple identifiers (last token)."""
    out: Dict[str, List[str]] = {}
    for stmt in mod.body:
        if isinstance(stmt, cst.ClassDef):
            out[stmt.name.value] = [_last_ident(arg.value) for arg in stmt.bases]
    return out


def _resolve_property_kind(
    name: str, bases_map: Dict[str, List[str]], memo: Dict[str, Optional[str]]
) -> Optional[str]:
    """
    Return "object", "datatype", or None by walking superclasses transitively.
    """
    if name in memo:
        return memo[name]
    memo[name] = None  # pessimistic default, avoids cycles
    for base in bases_map.get(name, []):
        # direct roots
        if base in _OBJECT_PROP_ROOTS:
            memo[name] = "object"
            return "object"
        if base in _DATATYPE_PROP_ROOTS:
            memo[name] = "datatype"
            return "datatype"
        # recurse up user-defined classes
        kind = _resolve_property_kind(base, bases_map, memo)
        if kind in ("object", "datatype"):
            memo[name] = kind
            return kind
    return None


def infer_property_kinds(mod: cst.Module) -> Dict[str, Optional[str]]:
    """
    Build a map: class_name -> "object" | "datatype" | None
    honoring inheritance chains.
    """
    bases_map = _gather_direct_bases_map(mod)
    memo: Dict[str, Optional[str]] = {}
    for cls_name in bases_map.keys():
        _resolve_property_kind(cls_name, bases_map, memo)
    return memo


def resolve_ontology_identity(metamodel, requested: Optional[str]) -> Tuple[str, str]:
    """
    Return (decorator_class_name, root_iri_string), given a metamodel and a user request
    (python class name, IRI, prefix, or last segment). Falls back deterministically.
    """
    if not metamodel.ontologies:
        raise ValueError("Metamodel has no ontologies.")

    candidates = list(metamodel.ontologies.items())  # (iri_key, OntologyInfo)

    if requested:
        # 1) python_name
        for iri_key, ont in candidates:
            if getattr(ont, "python_name", None) == requested:
                return ont.python_name, iri_key
        # 2) exact IRI match
        for iri_key, ont in candidates:
            if iri_key == requested:
                deco = getattr(ont, "python_name", None) or _last_segment_from_iri(
                    iri_key
                )
                return deco, iri_key
        # 3) namespace_iri
        for iri_key, ont in candidates:
            if getattr(ont, "namespace_iri", None) == requested:
                deco = getattr(ont, "python_name", None) or _last_segment_from_iri(
                    iri_key
                )
                return deco, iri_key
        # 4) last segment of iri or namespace
        for iri_key, ont in candidates:
            if _last_segment_from_iri(iri_key) == requested:
                deco = getattr(ont, "python_name", None) or requested
                return deco, iri_key
            ns = getattr(ont, "namespace_iri", None)
            if isinstance(ns, str) and _last_segment_from_iri(ns) == requested:
                deco = getattr(ont, "python_name", None) or requested
                return deco, iri_key
        # 5) prefix
        for iri_key, ont in candidates:
            if getattr(ont, "prefix", None) == requested:
                deco = getattr(ont, "python_name", None) or _last_segment_from_iri(
                    iri_key
                )
                return deco, iri_key

    iri_key, ont = min(candidates, key=lambda kv: kv[0])  # Smallest IRI
    deco = getattr(ont, "python_name", None) or _last_segment_from_iri(iri_key)
    return deco, iri_key


def detect_decorator_target_from_old_module(mod: cst.Module) -> Optional[str]:
    """
    If any class in `mod` is decorated with `@X.irirefs(...)`, return that `X`.
    This lets us preserve the original ontology class name used for decorators
    (e.g., if the file uses `@Chem.irirefs` instead of a default).
    """
    for stmt in mod.body:
        if isinstance(stmt, cst.ClassDef) and stmt.decorators:
            for dec in stmt.decorators:
                if isinstance(dec.decorator, cst.Call) and isinstance(
                    dec.decorator.func, cst.Attribute
                ):
                    func = dec.decorator.func
                    if isinstance(func.attr, cst.Name) and func.attr.value == "irirefs":
                        if isinstance(func.value, cst.Name):
                            return func.value.value
    return None


def _retarget_irirefs_decorator(cls: cst.ClassDef, target_name: str) -> cst.ClassDef:
    """
    Rewrite any `@X.irirefs(...)` on `cls` so `X` becomes `target_name`.
    - we rebuild only the decorator expression; the arguments are
    preserved verbatim by LibCST.
    """
    if not cls.decorators:
        return cls
    new_decs = []
    for dec in cls.decorators:
        d = dec
        if isinstance(dec.decorator, cst.Call) and isinstance(
            dec.decorator.func, cst.Attribute
        ):
            func = dec.decorator.func
            # Match *.irirefs
            if isinstance(func.attr, cst.Name) and func.attr.value == "irirefs":
                # Replace the base (left side) with Name(target_name)
                d = dec.with_changes(
                    decorator=dec.decorator.with_changes(
                        func=cst.Attribute(value=cst.Name(target_name), attr=func.attr)
                    )
                )
        new_decs.append(d)
    return cls.with_changes(decorators=new_decs)


def _retarget_rdfs_is_defined_by(cls: cst.ClassDef, target_name: str) -> cst.ClassDef:
    """
    Inside `cls`, rewrite `rdfs_isDefinedBy = <Something>` so the RHS is a bare
    `Name(target_name)`. If no such assignment is present, return `cls` unchanged.
    """
    new_body: list[cst.CSTNode] = []
    changed = False

    for node in cls.body.body:
        if (
            isinstance(node, cst.SimpleStatementLine)
            and len(node.body) == 1
            and isinstance(node.body[0], cst.Assign)
        ):
            assign: cst.Assign = node.body[0]
            # Only handle a simple 'Name = value' on the LHS
            if (
                len(assign.targets) == 1
                and isinstance(assign.targets[0].target, cst.Name)
                and assign.targets[0].target.value == "rdfs_isDefinedBy"
            ):
                # Replace the value with Name(target_name)
                new_assign = assign.with_changes(value=cst.Name(target_name))
                new_body.append(node.with_changes(body=(new_assign,)))
                changed = True
                continue

        new_body.append(node)

    return (
        cls
        if not changed
        else cls.with_changes(body=cls.body.with_changes(body=tuple(new_body)))
    )


# ==========================================================
# =============== Version Info Helpers =====================
# ==========================================================

DEV_RE = re.compile(r"^(?P<maj>\d+)\.(?P<min>\d+)\.(?P<pat>\d+)(?:-dev(?P<dev>\d+))?$")


def parse_version(s: str) -> Tuple[int, int, int, Optional[int]]:
    m = DEV_RE.match(s.strip())
    if not m:
        raise ValueError(f"Bad owl_versionInfo: {s!r}")
    return (
        int(m["maj"]),
        int(m["min"]),
        int(m["pat"]),
        int(m["dev"]) if m["dev"] else None,
    )


def bump_for_preview(cur: str) -> str:
    M, m, p, dev = parse_version(cur)
    if dev is None:
        return f"{M}.{m}.{p+1}-dev1"
    return f"{M}.{m}.{p}-dev{dev+1}"


def finalize_version_info(cur: str) -> str:
    M, m, p, _ = parse_version(cur)
    return f"{M}.{m}.{p}"


def _make_string_like(
    new_version: str, prefer_from: Optional[cst.BaseExpression]
) -> cst.SimpleString:
    quote = '"'
    if isinstance(prefer_from, cst.SimpleString):
        v = prefer_from.value
        if v.startswith(("'", '"')):
            quote = v[0]
    return cst.SimpleString(f"{quote}{new_version}{quote}")


def set_owl_version_info(
    mod: cst.Module, ontology_class_name: str, new_version: str
) -> cst.Module:
    """
    Update or insert `owl_versionInfo` assignment inside the given ontology class.
    Handles both plain `Assign` and `AnnAssign` styles.
    """
    body = list(mod.body)
    for i, node in enumerate(body):
        if isinstance(node, cst.ClassDef) and node.name.value == ontology_class_name:
            cls_items = list(node.body.body)
            found_idx: Optional[int] = None

            for j, b in enumerate(cls_items):
                if isinstance(b, cst.SimpleStatementLine) and len(b.body) == 1:
                    small = b.body[0]

                    # Case A: plain assignment -> owl_versionInfo = "..."
                    if isinstance(small, cst.Assign):
                        if (
                            len(small.targets) == 1
                            and isinstance(small.targets[0].target, cst.Name)
                            and small.targets[0].target.value == "owl_versionInfo"
                        ):
                            new_val = _make_string_like(new_version, small.value)
                            new_assign = small.with_changes(value=new_val)
                            cls_items[j] = b.with_changes(body=(new_assign,))
                            found_idx = j
                            break

                    # Case B: annotated assignment -> owl_versionInfo: ClassVar[str] = "..."
                    if (
                        isinstance(small, cst.AnnAssign)
                        and isinstance(small.target, cst.Name)
                        and small.target.value == "owl_versionInfo"
                    ):
                        # If there was no default value before, add one (rare). Otherwise replace it.
                        if small.value is None:
                            new_val = _make_string_like(new_version, None)
                            new_ann = small.with_changes(
                                value=new_val, equal=cst.AssignEqual()
                            )
                        else:
                            new_val = _make_string_like(new_version, small.value)
                            new_ann = small.with_changes(value=new_val)
                        cls_items[j] = b.with_changes(body=(new_ann,))
                        found_idx = j
                        break

            if found_idx is None:
                # not found -> insert a new annotated or plain assignment.
                # Choose a plain assignment to keep it simple, or emit annotated if you prefer.
                insert_at = 0
                if cls_items and isinstance(cls_items[0], cst.SimpleStatementLine):
                    only = cls_items[0].body[0]
                    if isinstance(only, cst.Expr) and isinstance(
                        only.value, cst.SimpleString
                    ):
                        insert_at = 1
                new_line = cst.parse_statement(f'owl_versionInfo = "{new_version}"')
                cls_items[insert_at:insert_at] = [new_line]
            else:
                # (optional) If duplicates exist below/above, drop them
                cls_items = _dedupe_version_lines(cls_items, keep_index=found_idx)

            new_cls = node.with_changes(
                body=node.body.with_changes(body=tuple(cls_items))
            )
            body[i] = new_cls
            return mod.with_changes(body=tuple(body))

    return mod


def _dedupe_version_lines(
    items: list[cst.CSTNode], keep_index: int
) -> list[cst.CSTNode]:
    out = []
    for idx, b in enumerate(items):
        if not (isinstance(b, cst.SimpleStatementLine) and len(b.body) == 1):
            out.append(b)
            continue
        small = b.body[0]
        is_ver = (
            isinstance(small, cst.Assign)
            and len(small.targets) == 1
            and isinstance(small.targets[0].target, cst.Name)
            and small.targets[0].target.value == "owl_versionInfo"
        ) or (
            isinstance(small, cst.AnnAssign)
            and isinstance(small.target, cst.Name)
            and small.target.value == "owl_versionInfo"
        )
        if is_ver and idx != keep_index:
            # drop duplicates
            continue
        out.append(b)
    return out


def get_owl_version_info(mod: cst.Module, ontology_class_name: str) -> Optional[str]:
    """Return the string value of `owl_versionInfo` inside the ontology class, if present."""
    for node in mod.body:
        if isinstance(node, cst.ClassDef) and node.name.value == ontology_class_name:
            for b in node.body.body:
                if not (isinstance(b, cst.SimpleStatementLine) and len(b.body) == 1):
                    continue
                small = b.body[0]

                if isinstance(small, cst.Assign):
                    if (
                        len(small.targets) == 1
                        and isinstance(small.targets[0].target, cst.Name)
                        and small.targets[0].target.value == "owl_versionInfo"
                        and isinstance(small.value, cst.SimpleString)
                    ):
                        try:
                            return ast.literal_eval(small.value.value)
                        except Exception:
                            return None

                if (
                    isinstance(small, cst.AnnAssign)
                    and isinstance(small.target, cst.Name)
                    and small.target.value == "owl_versionInfo"
                    and isinstance(small.value, cst.SimpleString)
                ):
                    try:
                        return ast.literal_eval(small.value.value)
                    except Exception:
                        return None
    return None


def _build_bump_content(version: str) -> str:
    """Return the single content line (no quotes, no leading spaces)."""
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    return f"Updated by Ontology Agent at {timestamp} to version: {version}"


def _to_safe_triple_quoted(text: str) -> cst.SimpleString:
    """Choose a triple-quote style and wrap without adding extra leading blanks."""
    if '"""' not in text:
        return cst.SimpleString(f'"""\n    {text}\n    """')
    if "'''" not in text:
        return cst.SimpleString(f"'''\n    {text}\n    '''")
    # Rare: escape both kinds minimally
    esc = text.replace('"""', '\\"""').replace("'''", "\\'''")
    return cst.SimpleString(f'"""\n    {esc}\n    """')


def _normalize_doc_lines(lines: list[str]) -> list[str]:
    """Strip outer blank lines and collapse multiple internal blanks to one."""
    # Trim whitespace on each line (but keep intentional internal spaces)
    lines = [ln.rstrip() for ln in lines]

    # Drop leading blanks
    while lines and lines[0].strip() == "":
        lines.pop(0)
    # Drop trailing blanks
    while lines and lines[-1].strip() == "":
        lines.pop()
    # Collapse runs of blank lines
    out = []
    prev_blank = False
    for ln in lines:
        is_blank = ln.strip() == ""
        if is_blank and prev_blank:
            continue
        out.append(ln)
        prev_blank = is_blank
    return out


def upsert_class_docstring_bump(
    mod: cst.Module, class_name: str, new_version: str
) -> cst.Module:
    """
    Insert or update the ontology class docstring with exactly one blank line
    before the 'Updated by ...' line (if there is other content), and no leading gap.
    """
    bump_line = _build_bump_content(new_version)

    class DocstringBumpTransformer(cst.CSTTransformer):
        def leave_ClassDef(
            self, original_node: cst.ClassDef, updated_node: cst.ClassDef
        ) -> cst.ClassDef:
            if original_node.name.value != class_name:
                return updated_node

            body_items = list(updated_node.body.body)

            # Detect existing docstring
            has_doc = (
                body_items
                and isinstance(body_items[0], cst.SimpleStatementLine)
                and len(body_items[0].body) == 1
                and isinstance(body_items[0].body[0], cst.Expr)
                and isinstance(body_items[0].body[0].value, cst.SimpleString)
            )

            if has_doc:
                try:
                    current_text = ast.literal_eval(body_items[0].body[0].value.value)
                except Exception:
                    current_text = ""

                # Remove prior bump lines
                kept = [
                    ln
                    for ln in (current_text.splitlines() or [])
                    if not ln.strip().startswith("Updated by Ontology Agent at")
                ]
                kept = _normalize_doc_lines(kept)

                # Ensure exactly one blank line before bump if there is other content
                if kept:
                    kept.append("")  # one blank line
                kept.append(bump_line)

                new_text = "\n".join(kept)
                new_doc = _to_safe_triple_quoted(new_text)
                new_stmt = cst.SimpleStatementLine(body=(cst.Expr(value=new_doc),))
                body_items[0] = new_stmt
            else:
                # Fresh docstring: just the bump, no leading blank
                new_doc = _to_safe_triple_quoted(bump_line)
                new_stmt = cst.SimpleStatementLine(body=(cst.Expr(value=new_doc),))
                body_items.insert(0, new_stmt)

            new_block = updated_node.body.with_changes(body=tuple(body_items))
            return updated_node.with_changes(body=new_block)

    return mod.visit(DocstringBumpTransformer())


# ==========================================================
# ============= Extraction from NEW script (CST) ===========
# ==========================================================


@dataclass
class ExtractionResult:
    new_classes: Dict[str, cst.ClassDef]  # includes OGM property classes
    new_property_classes: Dict[
        str, cst.ClassDef
    ]  # property classes to insert (explicit style)
    class_extensions: Dict[
        str, List[cst.AnnAssign]
    ]  # class -> new/updated props (AnnAssign)


def extract_from_generated(
    new_ix: ModuleIndex, patch: OntologyPatchSchema
) -> ExtractionResult:
    """
    Identify nodes to splice from the freshly generated module:
      - New concept classes,
      - New property classes,
      - Fields to add to existing classes.
    """
    new_classes: Dict[str, cst.ClassDef] = {}
    new_property_classes: Dict[str, cst.ClassDef] = {}
    class_extensions: Dict[str, List[cst.AnnAssign]] = {}

    # 1) New classes by name
    for add_cls in getattr(patch, "add_classes", None) or []:
        nm = add_cls.name
        if nm in new_ix.classes:
            new_classes[nm] = new_ix.classes[
                nm
            ].node  # take the exact cst.ClassDef node and store it

    # 2) New property classes (explicit property style)
    for prop in getattr(patch, "add_object_properties", []) or []:
        nm = getattr(prop, "name", prop)
        if isinstance(nm, str) and nm in new_ix.object_properties:
            new_property_classes[nm] = new_ix.object_properties[nm].node

    for prop in getattr(patch, "add_datatype_properties", []) or []:
        nm = getattr(prop, "name", prop)
        if isinstance(nm, str) and nm in new_ix.datatype_properties:
            new_property_classes[nm] = new_ix.datatype_properties[nm].node

    # 2) Property extensions (object + datatype)
    #    For each target class, pick the named properties from the NEW class’ AnnAssigns.
    property_names_by_class = {}
    for ext in getattr(patch, "extend_classes", []):
        cls_name = ext.class_name
        add_obj = [_to_name(p) for p in getattr(ext, "add_object_properties", [])]
        add_dt = [_to_name(p) for p in getattr(ext, "add_datatype_properties", [])]
        names = [
            n for n in (add_obj + add_dt) if isinstance(n, str)
        ]  # both object property and datatype property names requested by the patch
        property_names_by_class[cls_name] = names

    for (
        cls_name,
        prop_names,
    ) in property_names_by_class.items():  # for each class that needs extending
        if not prop_names:
            continue
        if cls_name not in new_ix.classes:
            continue
        src_info = new_ix.classes[cls_name]  # looking up the classes source info
        collected: List[cst.AnnAssign] = []
        for (
            pn
        ) in (
            prop_names
        ):  # for each requested prop name, fetch the exact annotation node (AnnAssign)
            node = src_info.props.get(pn)
            if node is not None:
                collected.append(node)
        if collected:
            class_extensions[cls_name] = collected

    return ExtractionResult(
        new_classes=new_classes,
        new_property_classes=new_property_classes,
        class_extensions=class_extensions,
    )


# ==========================================================
# ===================== CST patcher ========================
# ==========================================================


class CSTPatchApplier(cst.CSTTransformer):
    """
    Splice nodes from the NEW (generated) module into the OLD module.

    What this does:
        1) Unifies imports (including optional `from __future__ import annotations`)
        2) Inserts new property classes (object/datatype)
        3) Inserts new concept classes
        4) Extends existing classes with new `AnnAssign` fields
        5) Upserts `@<Ontology>.irirefs(...)` kwargs for newly added fields

    Why a transformer?
        LibCST is immutable; visitors/transformers return new trees rather than
        mutating existing nodes. That makes changes explicit and safe.
    """

    def __init__(
        self,
        old_module: ModuleIndex,
        new_module: ModuleIndex,
        extracted: ExtractionResult,
        ontology_name: str,
        insert_after: Optional[Dict[str, str]] = None,
    ):
        self.old_module = old_module
        self.new_module = new_module
        self.extracted = extracted
        self.ontology_name = ontology_name
        self.insert_after = insert_after or {}

    # -------------------------- import logic --------------------------

    @staticmethod
    def _imports_insert_point(mod: cst.Module) -> int:
        """Return the index where imports should be inserted (after docstring and future imports)."""
        idx = 0
        body = list(mod.body)
        # skip module docstring
        if (
            body
            and isinstance(body[0], cst.SimpleStatementLine)
            and len(body[0].body) == 1
        ):
            only = body[0].body[0]
            if isinstance(only, cst.Expr) and isinstance(only.value, cst.SimpleString):
                idx = 1
        # then skip __future__ imports
        while idx < len(body):
            stmt = body[idx]
            if isinstance(stmt, cst.SimpleStatementLine) and mod.code_for_node(
                stmt
            ).strip().startswith("from __future__ import"):
                idx += 1
            else:
                break
        return idx

    def _build_irirefs_decorator(
        self, ontology_name: str, pairs: dict[str, str]
    ) -> cst.Decorator:
        """
        Build a pretty, multiline decorator like:

        @Ontology.irirefs(
            a=a,
            b=b,
        )
        """
        lines = [f"@{ontology_name}.irirefs("]
        for k, v in sorted(pairs.items()):
            lines.append(f"    {k}={v},")
        lines.append(")")
        src = "\n".join(lines) + "\nclass _Tmp: pass\n"
        mod = cst.parse_module(src)
        cls = mod.body[0]
        assert isinstance(cls, cst.ClassDef) and cls.decorators
        return cls.decorators[0]

    def _union_imports(self, mod: cst.Module) -> cst.Module:
        """
        Union imports from the NEW module into the OLD one, merging compatible
        `from ... import ...` lines and top-level `import ...` lines. This keeps
        diffs small and avoids duplicate imports.

        - Each physical line is a `SimpleStatementLine` containing one or more
          “small statements” (semicolon-separated).
        - We canonicalize each import into a hashable signature before merge.
        """
        old_body = list(mod.body)

        # 1) Ensure future annotations if requested
        new_intro_lines: List[cst.SimpleStatementLine] = []
        have_future = False
        for stmt in old_body:
            if not (
                isinstance(stmt, cst.SimpleStatementLine)
                and len(stmt.body) == 1
                and isinstance(stmt.body[0], cst.ImportFrom)
            ):
                continue
            sig = import_signature(stmt)
            if (
                sig
                and sig.kind == "from"
                and sig.level == 0
                and sig.module == "__future__"
            ):
                if any(a.name == "annotations" for a in sig.aliases):
                    have_future = True
                    break
        if not have_future:
            # Harmless on modern Python; simplifies downstream typing.
            new_intro_lines.append(cst.parse_statement("from __future__ import annotations"))  # type: ignore[arg-type]

        # 2) Build signature index for OLD imports (by full stmt index)
        def _collect_imports(
            body: List[cst.CSTNode],
        ) -> List[Tuple[int, cst.SimpleStatementLine, ImportSig]]:
            """
            out: only returns merge targets (single small-statement lines).
            NOTE: only returns merge targets (single small-statement lines).
            We don’t merge into semicolon lines to avoid surprising rewrites.
            Those still contribute to dedupe via _collect_import_sigs.
            """
            out: List[Tuple[int, cst.SimpleStatementLine, ImportSig]] = []
            for i, stmt in enumerate(body):
                if isinstance(stmt, cst.SimpleStatementLine) and len(stmt.body) == 1:
                    sig = import_signature(stmt)
                    if sig:
                        out.append((i, stmt, sig))
            return out

        def _collect_import_sigs(body: list[cst.CSTNode]) -> set[ImportSig]:
            """
            Collect signatures for ALL import small statements, including those in
            semicolon lines. Use ONLY for dedupe checks, not for merge targets.
            """
            sigs: set[ImportSig] = set()
            for stmt in body:
                if not isinstance(stmt, cst.SimpleStatementLine):
                    continue
                if len(stmt.body) == 1:
                    sig = import_signature(stmt)
                    if sig:
                        sigs.add(sig)
                else:
                    # harvest each small statement on the line
                    for small in stmt.body:
                        if isinstance(small, (cst.Import, cst.ImportFrom)):
                            sig = import_signature_from_small(
                                small
                            )  # re-use your helper
                            if sig:
                                sigs.add(sig)
            return sigs

        def _split_import_line_to_singletons(
            line: cst.SimpleStatementLine,
        ) -> list[cst.SimpleStatementLine]:
            """
            If `line` contains multiple small statements (semicolon-separated),
            return one SimpleStatementLine per import/import-from small statement.
            Otherwise return [line].
            """
            if len(line.body) == 1:
                return [line]

            singles: list[cst.SimpleStatementLine] = []
            for small in line.body:
                if isinstance(small, (cst.Import, cst.ImportFrom)):
                    singles.append(cst.SimpleStatementLine(body=(small,)))
            return singles

        old_imps = _collect_imports(old_body)  # merge targets
        old_sig_set: set[ImportSig] = _collect_import_sigs(old_body)  # dedupe set

        # 3) Process NEW imports
        queued_new: list[cst.SimpleStatementLine] = []
        body_changed = False

        for line in self.new_module.imports:
            for new_imp in _split_import_line_to_singletons(line):
                new_sig = import_signature(new_imp)
                if not new_sig:
                    continue

                # exact duplicate? skip
                if new_sig in old_sig_set:
                    continue

                # try to MERGE with an existing "from" import with same (level,module)
                if isinstance(new_imp.body[0], cst.ImportFrom):
                    merged = False
                    for i, stmt, sig in _collect_imports(old_body):
                        if sig.kind == "from" and (sig.level, sig.module) == (
                            new_sig.level,
                            new_sig.module,
                        ):
                            maybe = merge_importfrom_nodes(stmt.body[0], new_imp.body[0])  # type: ignore[arg-type]
                            if maybe is not None:
                                old_body[i] = stmt.with_changes(body=(maybe,))
                                body_changed = True
                                # refresh indices/signatures after mutation
                                old_imps = _collect_imports(old_body)
                                old_sig_set = _collect_import_sigs(old_body)
                                merged = True
                                break
                    if merged:
                        continue  # merged; do not insert a new line

                # try to MERGE with an existing top-level `import ...`
                if isinstance(new_imp.body[0], cst.Import):
                    merged = False
                    for i, stmt, sig in _collect_imports(old_body):
                        if sig.kind == "import":
                            maybe = merge_import_nodes(stmt.body[0], new_imp.body[0])  # type: ignore[arg-type]
                            if maybe is not None:
                                old_body[i] = stmt.with_changes(body=(maybe,))
                                body_changed = True
                                old_imps = _collect_imports(old_body)
                                old_sig_set = _collect_import_sigs(old_body)
                                merged = True
                                break
                    if merged:
                        continue

                # not mergeable → queue this new import line for insertion
                queued_new.append(new_imp)

        # -- 4) If we have intro lines or queued inserts/merges, rebuild module body
        if new_intro_lines or queued_new or body_changed:
            insert_at = self._imports_insert_point(mod)
            new_body = (
                list(old_body[:insert_at])
                + new_intro_lines
                + queued_new
                + list(old_body[insert_at:])
            )
            return mod.with_changes(body=tuple(new_body))

        return mod

    # -------------------------- placement helpers --------------------------

    @staticmethod
    def _class_index_map(body: List[cst.CSTNode]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for i, stmt in enumerate(body):
            if isinstance(stmt, cst.ClassDef):
                out[stmt.name.value] = i
        return out

    def _choose_property_insert_position_by_kind(
        self,
        mod: cst.Module,
        body: List[cst.CSTNode],
        kind: Literal["object", "datatype"],
    ) -> int:
        """
        Insert after the last property of the same kind (class-based or factory-based),
        else after the other kind's last, else after last class, else after imports.
        """
        last_class = -1
        last_obj = -1
        last_dt = -1

        # helper: mark a candidate index as object/datatype section tail
        def _mark(i: int, k: Literal["object", "datatype"]):
            nonlocal last_obj, last_dt
            if k == "object":
                last_obj = max(last_obj, i)
            else:
                last_dt = max(last_dt, i)

        for i, node in enumerate(body):
            if isinstance(node, cst.ClassDef):
                last_class = i
                nm = node.name.value
                info = self.old_module.classes.get(nm)
                if (
                    info
                    and info.is_property
                    and info.property_kind in ("object", "datatype")
                ):
                    _mark(i, info.property_kind)  # class-based property
            elif (
                isinstance(node, cst.SimpleStatementLine)
                and len(node.body) == 1
                and isinstance(node.body[0], cst.Assign)
            ):
                assign = node.body[0]
                if isinstance(assign.value, cst.Call):
                    k = _is_any_factory_call(assign.value)
                    if k is not None:
                        _mark(i, k)  # factory-based property

        if kind == "object" and last_obj >= 0:
            return last_obj + 1
        if kind == "datatype" and last_dt >= 0:
            return last_dt + 1
        other = last_dt if kind == "object" else last_obj
        if other >= 0:
            return other + 1
        if last_class >= 0:
            return last_class + 1
        return self._imports_insert_point(mod)

    def _upsert_irirefs_kw(
        self, cls: cst.ClassDef, pairs: Dict[str, str]
    ) -> cst.ClassDef:
        """
        Merge or insert an `@<Ontology>.irirefs(...)` decorator with the given
        keyword args (field_name = property_class_name).
        Result is re-pretty-printed to a multi-line decorator for readability.
        """
        decs = list(cls.decorators or [])
        target_i = None
        for i, dec in enumerate(decs):
            if _is_irirefs_for_ontology(dec, self.ontology_name):
                target_i = i
                break

        if target_i is None:
            # Create brand-new pretty decorator
            new_dec = self._build_irirefs_decorator(self.ontology_name, pairs)
            return cls.with_changes(decorators=[new_dec] + list(cls.decorators or []))

        # Merge with existing: collect existing kw -> value (Names only), then rebuild pretty
        dec = decs[target_i]
        call = cast(cst.Call, dec.decorator)
        merged: Dict[str, str] = {}
        for arg in call.args:
            if arg.keyword is not None and isinstance(arg.value, cst.Name):
                merged[arg.keyword.value] = arg.value.value
        merged.update(pairs)

        new_dec = self._build_irirefs_decorator(self.ontology_name, merged)
        decs[target_i] = new_dec
        return cls.with_changes(decorators=decs)

    def leave_Module(
        self, original_node: cst.Module, updated_node: cst.Module
    ) -> cst.Module:
        mod = updated_node

        # imports
        mod = self._union_imports(
            mod
        )  # Ensure the old file contains any imports that exist in the newly generated file
        body = list(mod.body)
        idx_map = self._class_index_map(body)

        # 1) insert property classes
        for nm, node in self.extracted.new_property_classes.items():
            if nm in idx_map:
                continue

            if nm in self.new_module.object_properties:
                kind: Literal["object", "datatype"] = "object"
            elif nm in self.new_module.datatype_properties:
                kind = "datatype"
            else:
                # Fallback: infer from bases right on the node we are inserting (rare edge)
                bases_text = " ".join(
                    [
                        self.new_module.module.code_for_node(arg.value)
                        for arg in node.bases
                    ]
                )
                kind = (
                    "object"
                    if "ObjectProperty" in bases_text
                    or "TransitiveProperty" in bases_text
                    else "datatype"
                )

            node = _retarget_irirefs_decorator(node, self.ontology_name)
            node = _retarget_rdfs_is_defined_by(node, self.ontology_name)
            pos = self._choose_property_insert_position_by_kind(
                mod, body, cast(Literal["object", "datatype"], kind)
            )
            body.insert(pos, node)
            idx_map = self._class_index_map(body)

        # 2) insert concept classes (optionally place after a given class)
        for nm, node in self.extracted.new_classes.items():
            if nm in idx_map:
                continue
            node = _retarget_irirefs_decorator(node, self.ontology_name)
            node = _retarget_rdfs_is_defined_by(node, self.ontology_name)
            after = self.insert_after.get(nm)
            if after and after in idx_map:
                pos = idx_map[after] + 1
            else:
                pos = (
                    max(idx_map.values()) + 1
                    if idx_map
                    else self._imports_insert_point(mod)
                )
            body.insert(pos, node)
            idx_map = self._class_index_map(body)

        mod = mod.with_changes(body=tuple(body))
        return mod

    def leave_ClassDef(
        self, original_node: cst.ClassDef, updated_node: cst.ClassDef
    ) -> cst.CSTNode:
        cls_name = updated_node.name.value
        new_fields = self.extracted.class_extensions.get(cls_name)
        if not new_fields:
            return updated_node

        # existing AnnAssigns (by name)
        existing: Dict[str, cst.AnnAssign] = {}
        for stmt in updated_node.body.body:
            if isinstance(stmt, cst.SimpleStatementLine):
                for small in stmt.body:
                    if isinstance(small, cst.AnnAssign) and isinstance(
                        small.target, cst.Name
                    ):
                        existing[small.target.value] = small

        body_items: List[cst.CSTNode] = list(updated_node.body.body)
        added_field_names: List[str] = []

        # replace if exists; else insert before first method
        for new_prop in new_fields:
            assert isinstance(new_prop.target, cst.Name)
            pname = new_prop.target.value
            if pname in existing:
                # replacement
                old = existing[pname]
                new_lineup: List[cst.CSTNode] = []
                for b in body_items:
                    if isinstance(b, cst.SimpleStatementLine):
                        repl = []
                        changed = False
                        for small in b.body:
                            if small is old:
                                repl.append(new_prop)
                                changed = True
                            else:
                                repl.append(small)
                        new_lineup.append(
                            b.with_changes(body=tuple(repl)) if changed else b
                        )
                    else:
                        new_lineup.append(b)
                body_items = new_lineup
            else:
                # insertion
                insert_at = len(body_items)
                for i, b in enumerate(body_items):
                    if isinstance(b, cst.FunctionDef):
                        insert_at = i
                        break
                body_items.insert(insert_at, cst.SimpleStatementLine(body=(new_prop,)))
                added_field_names.append(pname)

        cls_after_fields = updated_node.with_changes(
            body=updated_node.body.with_changes(body=tuple(body_items))
        )

        # Upsert @<ontology>.irirefs keywords for newly added fields with known property classes
        pairs: Dict[str, str] = {}
        prop_name_candidates = (
            set(self.extracted.new_property_classes.keys())
            | set(self.new_module.object_properties.keys())
            | set(self.new_module.datatype_properties.keys())
            | set(self.old_module.object_property_symbols.keys())
            | set(self.old_module.datatype_property_symbols.keys())
        )
        for fn in added_field_names:
            if fn in prop_name_candidates:
                pairs[fn] = fn
        if pairs:
            cls_after_fields = self._upsert_irirefs_kw(cls_after_fields, pairs)

        return cls_after_fields


# ==========================================================
# ============= Apply Patch to Metamodel ===================
# ==========================================================


class OGMPatchApplier:
    """
    High-level “hybrid” patch pipeline:
        1) Apply patch to the current metamodel
        2) Post-process and dump a NEW canonical Python module (explicit property style)
        3) Extract only the newly needed nodes from NEW
        4) Splice them into OLD (classes, fields, decorators, and imports)
        5) Validate the result with `ast.parse`
    """

    def __init__(self, patch: OntologyPatchSchema, ontology_name: str, metamodel):
        self.patch = patch
        self.requested_ontology_name = ontology_name
        self.metamodel = metamodel

        # Resolve both the decorator name and the root IRI
        self.decorator_name, self.root_iri = resolve_ontology_identity(
            self.metamodel, self.requested_ontology_name
        )

    def _dedupe_patch_against_metamodel(self) -> None:
        """
        Remove properties from the patch that already exist in the metamodel.
        """
        existing = set(self.metamodel.properties.keys())

        def _filter(props):
            kept, skipped = [], []
            for p in props or []:
                (skipped if p.name in existing else kept).append(p)
            return kept, skipped

        self.patch.add_object_properties, dup_obj = _filter(
            self.patch.add_object_properties
        )
        self.patch.add_datatype_properties, dup_dt = _filter(
            self.patch.add_datatype_properties
        )
        if dup_obj or dup_dt:
            print(
                f"[info] Skipping already-existing properties: "
                f"{[p.name for p in dup_obj + dup_dt]}"
            )

    def _dump_from_metamodel(self) -> str:
        """
        Merge patch into the metamodel, run post-processing, and render a NEW
        canonical module (explicit property classes). Returns the source code.
        """
        self._dedupe_patch_against_metamodel()
        merged = apply_ontology_patch(self.metamodel, self.patch, self.root_iri)
        ordered_data, sorted_items = post_process_metamodel(merged)

        with tempfile.NamedTemporaryFile(mode="w+", suffix=".py", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            dump_to_py(
                merged,
                ordered_data,
                sorted_items,
                "patched.ttl",
                str(tmp_path),
                property_style="explicit",  # crucial for property classes
            )
            code = _read_text(tmp_path)
        try:
            tmp_path.unlink()
        except Exception:
            pass
        return _ensure_trailing_nl(code)

    def apply_to_source(
        self, old_source: str, insert_after: Optional[Dict[str, str]] = None
    ) -> str:
        new_code = self._dump_from_metamodel()

        old_mod = cst.parse_module(_ensure_trailing_nl(old_source))
        new_mod = cst.parse_module(new_code)

        # Prefer the decorator name already used in the OLD file, if present
        # (so we don’t switch decorator base accidentally)
        old_decorator_name = (
            detect_decorator_target_from_old_module(old_mod) or self.decorator_name
        )

        old_ix = index_module(old_mod, old_decorator_name)
        new_ix = index_module(new_mod, self.decorator_name)

        extracted = extract_from_generated(new_ix, self.patch)

        transformer = CSTPatchApplier(
            old_module=old_ix,
            new_module=new_ix,
            extracted=extracted,
            ontology_name=old_decorator_name,
            insert_after=insert_after,
        )
        patched_mod = old_mod.visit(transformer)
        patched_src = patched_mod.code

        # Basic syntax validation
        try:
            ast.parse(patched_src)
        except SyntaxError as e:
            raise RuntimeError(f"Patched file does not parse: {e}") from e

        return patched_src


# ==========================================================
# ============= Convenience Entry Point ====================
# ==========================================================


def apply_patch_hybrid(
    script_path: Path,
    patch: OntologyPatchSchema,
    ontology_name: str,
    metamodel: Metamodel,
    output_path: Optional[Path] = None,
    insert_after: Optional[Dict[str, str]] = None,
) -> Path:
    """
    Convenience wrapper that reads the OLD file, applies the hybrid patch
    strategy (see `OGMPatchApplier`), writes the result, and returns the path.
    """
    script_path = Path(script_path)
    old_src = _read_text(script_path)

    applier = OGMPatchApplier(patch, ontology_name, metamodel)

    new_src = applier.apply_to_source(old_src, insert_after=insert_after)

    out = Path(output_path) if output_path is not None else script_path
    _write_text(out, new_src)
    print(f"Patched file written: {out}")
    return out
