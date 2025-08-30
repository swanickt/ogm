import asyncio
import importlib
import json
import shutil
import sys
import textwrap
import types
from dataclasses import MISSING
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rdflib import Graph

from akg.automated_ontology_generation import ontology_agent_utils as oautils

from akg.automated_ontology_generation.ontology_schema import (
    OntologyPatchSchema,
    OntologySchema,
)
from akg.parser.metamodels import (
    ClassInfo,
    InstanceInfo,
    Metamodel,
    OntologyInfo,
    PropertyInfo,
    TypeInfo,
)

import libcst as cst

# ==========================================================
# ========== Helpers for test_ontology_schema.py ===========
# ==========================================================


class MockMetamodel:
    def __init__(self, ontologies, classes, properties):
        self.ontologies = list(ontologies)
        self.classes = list(classes)
        self.properties = list(properties)


def make_mock_ontology_schema(has_props: bool) -> dict:
    """
    Build a dict suitable for OntologySchema.model_validate that passes
    all earlier validators (inheritance, ranges, refs, etc.).
    """
    data = {
        "name": "PipeTest",
        "classes": [
            {"name": "X"},
        ],
        "object_properties": [],
        "datatype_properties": [],
        "comment": None,
    }
    if has_props:
        # Declare a global object prop and a datatype prop; the class uses them
        data["object_properties"] = [{"name": "hasX", "range": "X"}]
        data["datatype_properties"] = [{"name": "value", "datatype_range": "int"}]
        # Add usage to the class
        data["classes"][0]["object_properties"] = ["hasX"]
        data["classes"][0]["datatype_properties"] = ["value"]
    return data


def install_metamodel_pipeline(
    monkeypatch,
    *,
    metamodel: MockMetamodel,
    ordered_data: list | tuple,
    raise_in: str | None = None,
):
    """
    Install fake pipeline modules so the OntologySchema validator imports them.
    - metamodel: object returned by ontology_schema_to_metamodel
    - ordered_data: first element of the tuple returned by post_process_metamodel
    - raise_in: "convert" | "post" | None
    """
    # Fake converter module
    mod_convert = types.ModuleType(
        "akg.automated_ontology_generation.LLM_schema_to_parser_metamodels"
    )

    def _conv(_schema):
        if raise_in == "convert":
            raise RuntimeError("converter failed!")
        return metamodel

    mod_convert.ontology_schema_to_metamodel = _conv

    # Fake post-processor module
    mod_post = types.ModuleType("akg.parser.metamodel_post_processor")

    def _post(mm):
        if raise_in == "post":
            raise ValueError("post process failed!")
        # The real returns: (ordered_ontology_data, sorted_instances_and_classes)
        return ordered_data, ("instances", "classes")

    mod_post.post_process_metamodel = _post

    # Publish into sys.modules at the exact import paths the validator uses
    monkeypatch.setitem(
        sys.modules,
        "akg.automated_ontology_generation.LLM_schema_to_parser_metamodels",
        mod_convert,
    )
    monkeypatch.setitem(
        sys.modules,
        "akg.parser.metamodel_post_processor",
        mod_post,
    )


# ==========================================================
# ========= Helpers for test_metamodel_summarizer.py =======
# ==========================================================


class _FakeOntologyInfo:
    def __init__(
        self,
        *,
        python_name: str | None,
        namespace_iri: str | None,
        comments: list[str] | None = None,
        labels: list[str] | None = None,
    ):
        self.python_name = python_name
        self.namespace_iri = namespace_iri
        self.comments = comments
        self.labels = labels


class _FakeTypeRef:
    def __init__(self, name: str):
        self.name = name


class _FakePropertyInfo:
    def __init__(
        self,
        *,
        name: str,
        is_object_property: bool = False,
        is_datatype_property: bool = False,
        is_transitive: bool = False,
        is_defined_by: str | None = None,  # ontology namespace IRI
        domains: list[str] | None = None,
        ranges: list[_FakeTypeRef] | None = None,
        comments: list[str] | None = None,
    ):
        self.name = name
        self.is_object_property = is_object_property
        self.is_datatype_property = is_datatype_property
        self.is_transitive = is_transitive
        self.is_defined_by = is_defined_by
        self.domains = domains or []
        self.ranges = ranges
        self.comments = comments


class _FakeRestriction:
    def __init__(self, on_property: str | None):
        self.on_property = on_property


class _FakeClassInfo:
    def __init__(
        self,
        *,
        name: str,
        is_defined_by: str | None = None,  # ontology namespace IRI
        superclasses: list[str] | None = None,
        properties: list[str] | None = None,
        restrictions: list[_FakeRestriction] | None = None,
        comments: list[str] | None = None,
    ):
        self.name = name
        self.is_defined_by = is_defined_by
        self.superclasses = superclasses or []
        self.properties = properties or []
        self.restrictions = restrictions or []
        self.comments = comments


class _FakeMetamodel:
    """
    Matches the attributes accessed by metamodel_summarizer:
      - ontologies: dict[str, OntologyInfo]
      - properties: dict[str, PropertyInfo]
      - classes: dict[str, ClassInfo]
    """

    def __init__(self, *, ontologies: dict, properties: dict, classes: dict):
        self.ontologies = ontologies
        self.properties = properties
        self.classes = classes


# Factory helpers for readability in tests
def mk_ontology(*, pyname: str | None, iri: str | None, comments=None, labels=None):
    return _FakeOntologyInfo(
        python_name=pyname, namespace_iri=iri, comments=comments, labels=labels
    )


def mk_obj_prop(
    *,
    name: str,
    iri: str | None,
    domains=None,
    ranges=None,
    transitive: bool = False,
    comments=None,
):
    return _FakePropertyInfo(
        name=name,
        is_object_property=True,
        is_transitive=transitive,
        is_defined_by=iri,
        domains=list(domains or []),
        ranges=[_FakeTypeRef(r) for r in (ranges or [])]
        if ranges is not None
        else None,
        comments=comments,
    )


def mk_dt_prop(*, name: str, iri: str | None, domains=None, ranges=None, comments=None):
    return _FakePropertyInfo(
        name=name,
        is_datatype_property=True,
        is_defined_by=iri,
        domains=list(domains or []),
        ranges=[_FakeTypeRef(r) for r in (ranges or [])]
        if ranges is not None
        else None,
        comments=comments,
    )


def mk_class(
    *,
    name: str,
    iri: str | None,
    superclasses=None,
    props=None,
    restricted=None,
    comments=None,
):
    return _FakeClassInfo(
        name=name,
        is_defined_by=iri,
        superclasses=list(superclasses or []),
        properties=list(props or []),
        restrictions=[_FakeRestriction(p) for p in (restricted or [])],
        comments=comments,
    )


def mk_metamodel(*, ontologies: dict, properties: dict, classes: dict):
    return _FakeMetamodel(ontologies=ontologies, properties=properties, classes=classes)


TINY_TTL = """
@prefix ex:  <http://example.org/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix owl:  <http://www.w3.org/2002/07/owl#> .
@prefix xsd:  <http://www.w3.org/2001/XMLSchema#> .

ex:  a owl:Ontology ;
     rdfs:label "Example Ontology" .

# Classes
ex:Molecule a owl:Class ; rdfs:label "Molecule" .
ex:Atom     a owl:Class ; rdfs:label "Atom" .

# Object property
ex:hasAtom a owl:ObjectProperty ;
  rdfs:domain ex:Molecule ;
  rdfs:range  ex:Atom ;
  rdfs:label "has atom" .

# Datatype property
ex:symbol a owl:DatatypeProperty ;
  rdfs:domain ex:Atom ;
  rdfs:range  xsd:string ;
  rdfs:label "symbol" .
"""


def _parse_ttl_to_graph(ttl: str) -> Graph:
    g = Graph()
    g.parse(data=ttl, format="turtle")
    return g


# ==========================================================
# == Helpers for test_LLM_schema_to_parser_metamodels.py ===
# ==========================================================


class _FakePropertyUsageRestriction:
    def __init__(
        self,
        *,
        property_name: str,
        range_override=None,  # str | list[str] | None
        min_cardinality=None,
        max_cardinality=None,
        exact_cardinality=None,
    ):
        self.property_name = property_name
        self.range_override = range_override
        self.min_cardinality = min_cardinality
        self.max_cardinality = max_cardinality
        self.exact_cardinality = exact_cardinality


class _FakeClass:
    def __init__(
        self,
        *,
        name: str,
        object_properties=None,
        datatype_properties=None,
        property_usage_restrictions=None,
        superclasses=None,  # only used by _sort_patch_classes_by_inheritance
    ):
        self.name = name
        self.object_properties = list(object_properties or [])
        self.datatype_properties = list(datatype_properties or [])
        self.property_usage_restrictions = list(property_usage_restrictions or [])
        self.superclasses = list(superclasses or [])


class _FakeSchema:
    def __init__(self, classes):
        self.classes = classes


def _ns_classes_dict(names):
    """Helper to build a SimpleNamespace with a .classes dict containing given names."""
    return SimpleNamespace(classes={name: object() for name in names})


BASE_IRI = "https://akg/Base"


def _base_metamodel():
    # Ontology
    ont = OntologyInfo(
        python_name="Base",
        namespace="Base",
        namespace_iri=BASE_IRI,
        base_url="https://akg/",
        owl_version_info="0.0.1",
        comments=[],
    )

    # Properties
    knows = PropertyInfo(
        name="knows",
        iri=f"{BASE_IRI}/knows",
        is_object_property=True,
        is_datatype_property=False,
        domains=[],
        ranges=[TypeInfo(name="Existing", is_datatype=False)],
        labels=["knows"],
        comments=[],
        is_defined_by=BASE_IRI,
        is_transitive=False,
    )
    age = PropertyInfo(
        name="age",
        iri=f"{BASE_IRI}/age",
        is_object_property=False,
        is_datatype_property=True,
        domains=[],
        ranges=[TypeInfo(name="int", is_datatype=True)],
        labels=["age"],
        comments=[],
        is_defined_by=BASE_IRI,
    )

    # Classes
    cls_existing = ClassInfo(
        name="Existing",
        iri=f"{BASE_IRI}/Existing",
        superclasses=[],
        labels=[],
        comments=[],
        is_defined_by=BASE_IRI,
        properties=[],
        restrictions=[],
    )
    cls_Y = ClassInfo(
        name="Y",
        iri=f"{BASE_IRI}/Y",
        superclasses=[],
        labels=[],
        comments=[],
        is_defined_by=BASE_IRI,
        properties=[],
        restrictions=[],
    )

    instances = {
        "keep": InstanceInfo(
            name="keep",
            iri=f"{BASE_IRI}#keep",
            types=["Existing"],  # must be a list of class names
        )
    }

    mm = Metamodel(
        ontologies={BASE_IRI: ont},
        classes={"Existing": cls_existing, "Y": cls_Y},
        properties={"knows": knows, "age": age},
        instances=instances,
    )
    return mm


def _patch(
    add_obj=None,
    add_dt=None,
    add_classes=None,
    extend_classes=None,
):
    return OntologyPatchSchema(
        add_object_properties=list(add_obj or []),
        add_datatype_properties=list(add_dt or []),
        add_classes=list(add_classes or []),
        extend_classes=list(extend_classes or []),
    )


def _install_fake_postprocessor(monkeypatch, func):
    """
    Inject a fake module at akg.parser.metamodel_post_processor with a
    post_process_metamodel = func.
    """
    akg_mod = sys.modules.get("akg") or types.ModuleType("akg")
    parser_mod = sys.modules.get("akg.parser") or types.ModuleType("akg.parser")
    # Pretend it's a package
    if not hasattr(parser_mod, "__path__"):
        parser_mod.__path__ = []

    fake = types.ModuleType("akg.parser.metamodel_post_processor")
    fake.post_process_metamodel = func

    monkeypatch.setitem(sys.modules, "akg", akg_mod)
    monkeypatch.setitem(sys.modules, "akg.parser", parser_mod)
    monkeypatch.setitem(sys.modules, "akg.parser.metamodel_post_processor", fake)


# ==========================================================
# ======== Helpers for test_ontology_agent_utils.py ========
# ==========================================================


class _DummyKG:
    pass


class _DummyBaseOnt:
    pass


def _write_file(p: Path, content: str):
    p.write_text(textwrap.dedent(content), encoding="utf-8")


def _write(p: Path, s: str, binary: bool = False):
    p.parent.mkdir(parents=True, exist_ok=True)
    if binary:
        p.write_bytes(s if isinstance(s, (bytes, bytearray)) else bytes(s, "utf-8"))
    else:
        p.write_text(s, encoding="utf-8")


class _FakeMetamodelSummary:
    """Minimal stand-in with .model_dump()."""

    def __init__(self, payload: Any):
        self._p = payload

    def model_dump(self):
        return self._p


class _DummyOntologySchema:
    def __init__(self, name="Ont", payload=None):
        self.name = name
        self._payload = payload or {"ok": True}

    def model_dump_json(self, indent=3):
        return json.dumps(self._payload, indent=indent)


class _DummyPatchSchema:
    def __init__(self, payload=None):
        self._payload = payload or {"patch": True}

    def model_dump_json(self, indent=3):
        return json.dumps(self._payload, indent=indent)


def _touch_prev_iteration_files(base: Path, iter_minus_one: int):
    (base.parent / f"{base.name}_{iter_minus_one}.json").write_text(
        "old json", encoding="utf-8"
    )
    (base.parent / f"pretty_{iter_minus_one}.txt").write_text(
        "old pretty", encoding="utf-8"
    )
    (base.parent / f"script_{iter_minus_one}.py").write_text(
        "# old script", encoding="utf-8"
    )


def _ontology_schema(classes):
    # Minimal, valid OntologySchema for these tests
    return OntologySchema(
        name="TestOnt",
        classes=classes,
        object_properties=[],
        datatype_properties=[],
        comment=None,
    )


def _obj_prop(**kw):
    """
    Make a duck-typed object for ObjectPropertyDefinition.
    Required attrs used by formatter:
      - name: str
      - range: str | list[str]
      - is_transitive: bool
      - label: Optional[str]
      - comment: Optional[str]
    """
    defaults = dict(
        name="rel",
        range="Target",
        is_transitive=False,
        label=None,
        comment=None,
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)


def _dt_prop(**kw):
    """
    Make a duck-typed object for DatatypePropertyDefinition.
    Required attrs used by formatter:
      - name: str
      - datatype_range: str | list[str]
      - label: Optional[str]
      - comment: Optional[str]
      - string_facets: Optional[obj with pattern,length,minLength,maxLength]
      - numeric_facets: Optional[obj with minInclusive,maxInclusive,minExclusive,maxExclusive]
    """
    defaults = dict(
        name="attr",
        datatype_range="xsd:string",
        label=None,
        comment=None,
        string_facets=None,
        numeric_facets=None,
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)


def _schema_ns(
    *,
    name="Ont",
    comment=None,
    classes=None,
    obj_props=None,
    dt_props=None,
):
    return SimpleNamespace(
        name=name,
        comment=comment,
        classes=classes or [],
        object_properties=obj_props or [],
        datatype_properties=dt_props or [],
    )


def _class_ext_ns(
    *,
    class_name="C",
    add_labels=None,
    add_comments=None,
    add_object_properties=None,
    add_datatype_properties=None,
    property_usage_restrictions=None,
):
    return SimpleNamespace(
        class_name=class_name,
        add_labels=add_labels or [],
        add_comments=add_comments or [],
        add_object_properties=add_object_properties or [],
        add_datatype_properties=add_datatype_properties or [],
        property_usage_restrictions=property_usage_restrictions or [],
    )


class _FakePathList(list):
    """sys.path replacement that raises on remove() to hit ValueError cleanup branches."""

    def insert(self, idx, obj):
        super().insert(idx, obj)

    def remove(self, obj):
        raise ValueError("boom remove")


class _UUIDFixed:
    def __init__(self, hexval):
        self.hex = hexval


# ==========================================================
# ===== Helpers for test_modify_ogm_import_resolution.py ===
# ==========================================================


def _first_stmt_line(code: str) -> cst.SimpleStatementLine:
    """
    Parse code and return the first SimpleStatementLine node.
    """
    mod = cst.parse_module(code)
    assert mod.body, "empty module"
    stmt = mod.body[0]
    assert isinstance(stmt, cst.SimpleStatementLine)
    return stmt


def _first_small_stmt(code: str) -> cst.BaseSmallStatement:
    """
    Parse code and return the first BaseSmallStatement (inside the first SimpleStatementLine).
    """
    line = _first_stmt_line(code)
    assert line.body, "no small statements in line"
    return line.body[0]


def _render_stmt(stmt: cst.BaseSmallStatement) -> str:
    """Wrap a small statement into a module and return its code (one line)."""
    mod = cst.Module([cst.SimpleStatementLine([stmt])])
    return mod.code  # includes trailing newline


# ==========================================================
# ========== Helpers for test_modify_ogm_script.py =========
# ==========================================================


def pm(src: str) -> cst.Module:
    """Parse a Python module from a possibly-indented string."""
    return cst.parse_module(textwrap.dedent(src))


def strip(src: str) -> str:
    """Trim leading/trailing whitespace from multi-line samples in assertions."""
    return src.strip("\n ").replace("\r\n", "\n")


class _FakeOnt:
    def __init__(self, *, python_name=None, namespace_iri=None, prefix=None):
        self.python_name = python_name
        self.namespace_iri = namespace_iri
        self.prefix = prefix


class _FakeMM:
    def __init__(self, ontologies):
        self.ontologies = ontologies  # dict[str, _FakeOnt]


def _mm_with(**kwargs):
    return _FakeMM(ontologies=kwargs)


def _render(mod: cst.Module) -> str:
    return mod.code


def _norm_docstring(text: str) -> list[str]:
    """
    Normalize triple-quoted class docstrings for assertions:
    - remove common leading indentation (textwrap.dedent)
    - strip leading/trailing blank lines
    - left-strip indentation on non-blank content lines
    """
    dedented = textwrap.dedent(text)
    lines = dedented.splitlines()

    # drop outer blanks
    while lines and lines[0].strip() == "":
        lines.pop(0)
    while lines and lines[-1].strip() == "":
        lines.pop()

    # left-strip only non-blank lines
    norm = [ln.lstrip() if ln.strip() else "" for ln in lines]
    return norm


GEN_SRC = """
    from typing import Annotated, ClassVar

    class ObjectProperty: pass
    class TransitiveProperty(ObjectProperty): pass
    class DatatypeProperty: pass
    class BaseOntology: pass

    @Ont.irirefs(givenName=GivenName, hasPart=HasPart)
    class Person(BaseOntology):
        givenName: Annotated[str, Field()] = None
        hasPart: Annotated["HasPart", Field()] = None
        age: Annotated[int, Field()] = None

    class Address(BaseOntology):
        street: Annotated[str, Field()] = None

    class Order(BaseOntology):
        orderId: Annotated[str, Field()] = None

    # property classes (explicit style)
    class GivenName(DatatypeProperty): pass
    class HasPart(ObjectProperty): pass
    class Related(TransitiveProperty): pass
"""


def _build_patch(
    *,
    add_classes=(),
    add_object_properties=(),
    add_datatype_properties=(),
    extend_classes=(),
):
    """
    Construct a SimpleNamespace that quacks like OntologyPatchSchema
    for the attributes used by extract_from_generated.
    """
    return SimpleNamespace(
        add_classes=list(add_classes),
        add_object_properties=list(add_object_properties),
        add_datatype_properties=list(add_datatype_properties),
        extend_classes=list(extend_classes),
    )


def _strip_future_annotations(s: str) -> str:
    lines = s.splitlines()
    return "\n".join(
        ln for ln in lines if ln.strip() != "from __future__ import annotations"
    )


def _mk_patch(
    add_classes=(),
    obj_props=None,
    dt_props=None,
    extends=(),
    *,
    # Back-compat synonyms used across different tests:
    add_obj=None,
    add_dt=None,
    extend_classes=None,
):
    """
    Build a 'patch-like' SimpleNamespace with the attributes OGMPatchApplier expects.

    Accepts both (obj_props/dt_props) and (add_obj/add_dt).
    Accepts either:
      - extends=[(class_name, obj_names, dt_names), ...]
      - extend_classes=[Ext(...), ...] where Ext has .class_name,
        .add_object_properties, .add_datatype_properties.
    """

    # normalize synonyms
    if add_obj is not None:
        obj_props = add_obj
    if add_dt is not None:
        dt_props = dt_props if dt_props is not None else add_dt
    # default empties
    obj_props = list(obj_props or [])
    dt_props = list(dt_props or [])

    # allow both tuple-style and object-style extend specs
    if extend_classes is not None and not extends:
        norm_exts = []
        for ext in extend_classes:
            if hasattr(ext, "class_name"):
                norm_exts.append(
                    (
                        ext.class_name,
                        list(getattr(ext, "add_object_properties", []) or []),
                        list(getattr(ext, "add_datatype_properties", []) or []),
                    )
                )
            else:
                norm_exts.append(ext)
        extends = norm_exts

    # Reuse your existing builder for property items
    obj_items, dt_items = _mk_patch_props(obj_props, dt_props)

    class Ext:
        def __init__(self, cn, obj, dt):
            self.class_name = cn
            self.add_object_properties = list(obj)
            self.add_datatype_properties = list(dt)

    return SimpleNamespace(
        add_classes=[SimpleNamespace(name=n) for n in add_classes],
        add_object_properties=obj_items,
        add_datatype_properties=dt_items,
        extend_classes=[Ext(cn, o, d) for (cn, o, d) in extends],
    )


# ==========================================================
# ========== Helpers for test_ontology_agent.py ============
# ==========================================================

MOD_NAME = "akg.automated_ontology_generation.ontology_agent"


@pytest.fixture
def _reload_with_env(monkeypatch, tmp_path):
    """
    Reload ontology_agent with controlled env, stubs, and tmp artifact dir.

    Usage:
        oa, logfire_stub = _reload_with_env(
            token=None,                 # or "LOGFIRE_TOKEN"
            api_key=None,               # or "sk-..."
            stub_openai_model=True,     # avoid real OpenAI client & imports
            stub_dotenv=True,           # make load_dotenv() a no-op
            stub_logfire=True,          # accepted & ignored (we always stub)
        )
    """

    def _helper(
        *,
        token=None,
        api_key=None,
        stub_openai_model=True,
        stub_dotenv=True,
        **_ignored,
    ):
        # ----- environment -----
        if token is None:
            monkeypatch.delenv("LOGFIRE_WRITE_TOKEN", raising=False)
        else:
            monkeypatch.setenv("LOGFIRE_WRITE_TOKEN", token)

        if api_key is None:
            monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        else:
            monkeypatch.setenv("OPENAI_API_KEY", api_key)

        # ----- stub dotenv so load_dotenv() is a no-op -----
        if stub_dotenv:
            dotenv_stub = types.ModuleType("dotenv")
            dotenv_stub.load_dotenv = lambda *a, **k: None
            sys.modules["dotenv"] = dotenv_stub

        # ----- stub logfire (so import succeeds and we can assert calls) -----
        logfire_stub = types.ModuleType("logfire")
        logfire_stub._configured = False
        logfire_stub._instrumented = False

        def _configure(*, token, console=False):
            logfire_stub._configured = True
            logfire_stub._configure_args = {"token": token, "console": console}

        def _instrument_pydantic_ai(*_a, **_k):
            logfire_stub._instrumented = True

        logfire_stub.configure = _configure
        logfire_stub.instrument_pydantic_ai = _instrument_pydantic_ai
        sys.modules["logfire"] = logfire_stub

        # ----- stub pydantic-ai model inference BEFORE importing ontology_agent -----
        if stub_openai_model:
            import pydantic_ai.models as _models

            class _DummyModel:
                # minimal placeholder; Agent won't call methods in these tests
                pass

            def _fake_infer_model(_model):
                # Ignore the provided model and return a harmless dummy
                return _DummyModel()

            monkeypatch.setattr(_models, "infer_model", _fake_infer_model, raising=True)

            # Also neuter OpenAIResponsesModel in case code constructs one directly
            try:
                import pydantic_ai.models.openai as _openai_models

                class _FakeResponsesModel:
                    def __init__(self, *a, **k):
                        pass

                monkeypatch.setattr(
                    _openai_models,
                    "OpenAIResponsesModel",
                    _FakeResponsesModel,
                    raising=True,
                )
            except Exception:
                # Different pydantic-ai versions may place this elsewhere; it's fine to skip
                pass

        # ----- ensure a clean import of the SUT -----
        for name in list(sys.modules):
            if name == MOD_NAME or name.startswith(MOD_NAME + "."):
                sys.modules.pop(name, None)

        oa = importlib.import_module(MOD_NAME)

        # ----- redirect agent artifact dir to pytest tmp_path -----
        # Patch the dataclass field default_factory so *new* state objects use tmp_path
        f = oa.OntologyGenerationState.__dataclass_fields__["agent_files_directory"]

        def _tmp_agent_dir():
            p = tmp_path / "agent_files"
            p.mkdir(parents=True, exist_ok=True)
            return p

        f.default = MISSING
        f.default_factory = _tmp_agent_dir

        monkeypatch.setattr(oautils, "default_agent_dir", _tmp_agent_dir, raising=False)

        return oa, logfire_stub

    return _helper


@pytest.fixture(autouse=True)
def _no_cwd_agent_folders_autoclean(tmp_path):
    """
    If anything creates ontology_agent_files_* in CWD,
    clean them up after the test so this dir stays tidy.
    """
    cwd = Path.cwd()
    before = {
        p
        for p in cwd.iterdir()
        if p.is_dir() and p.name.startswith("ontology_agent_files_")
    }
    yield
    after = [
        p
        for p in cwd.iterdir()
        if p.is_dir() and p.name.startswith("ontology_agent_files_")
    ]
    for p in after:
        if p not in before:
            shutil.rmtree(p, ignore_errors=True)


def _mk_prop(name, *, is_object, payload):
    class P:
        def __init__(self, nm, is_obj, data):
            self.name = nm
            self.is_object_property = is_obj
            self._data = data

        def model_dump(self, exclude_none=True, exclude_defaults=True):
            return dict(self._data)

    return P(name, is_object, payload)


def _mk_patch_props(object_props=(), datatype_props=()):
    # items only need .name and .model_dump(...)
    class Item:
        def __init__(self, nm, data):
            self.name = nm
            self._data = data

        def model_dump(self, exclude_none=True, exclude_defaults=True):
            return dict(self._data)

    return (
        [Item(nm, {"source": "patch_obj"}) for nm in object_props],
        [Item(nm, {"source": "patch_dt"}) for nm in datatype_props],
    )


class PromptStub:
    """Queue-based stub for rich.prompt.Prompt.ask"""

    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def ask(self, prompt=None, **kwargs):
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        if not self.answers:
            raise AssertionError("PromptStub: no more queued answers")
        return self.answers.pop(0)


def arun(coro):
    # simple, safe wrapper for these tests
    return asyncio.run(coro)
