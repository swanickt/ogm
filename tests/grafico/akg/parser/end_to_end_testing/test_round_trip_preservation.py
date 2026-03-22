"""
End-to-end round-trip test that verifies exporting an OGM/Python module to OWL and
then re-parsing that OWL through the grafico.akg.parser pipeline produces a regenerated Python module which,
when re-exported to OWL, yields an RDF graph isomorphic to the original.

Steps:
1) import the OGM module and call export_to_owl() on the relevant ontology → first .ttl file
2) Run that .ttl through the parser → regenerated .py
3) Import regenerated module, call export_to_owl() on relevant ontology → second .ttl
4) Load both graphs from the .ttl files, and normalize them (remove dc:date, sort owl:unionOf lists)
5) Assert they are isomorphic (and if not, emit a graph_diff)
"""

import importlib.util
import inspect
import sys
from pathlib import Path
from typing import Tuple
from uuid import uuid4

import pytest
from rdflib import BNode, Graph
from rdflib.collection import Collection
from rdflib.compare import graph_diff, isomorphic
from rdflib.namespace import DC, OWL, RDF

from grafico.akg.ogm import BaseOntology
from grafico.akg.parser.load_ontology import load_ontology_graph
from grafico.akg.parser.ontology_to_ogm import convert_ontology_to_ogm

THIS_DIR = Path(__file__).parent.resolve()


# -----------------------------------------------------------------------------
# Graph normalizer
# -----------------------------------------------------------------------------
def normalize_graph(g: Graph) -> None:
    """
    In-place normalization of an RDFLib Graph for deterministic comparison:
     1) Remove all dc:date triples.
     2) Canonicalize every owl:unionOf list by sorting its members lexicographically.
    """
    # 1) Strip out timestamps
    for s, p, o in list(g.triples((None, DC.date, None))):
        g.remove((s, p, o))

    # 2) For each owl:unionOf, re-write its list in sorted order
    for subj, old_head in list(g.subject_objects(OWL.unionOf)):
        # (a) read the existing members
        members = list(Collection(g, old_head))

        # (b) delete the old list structure (all rdf:first / rdf:rest triples)
        bnodes = {old_head}
        bnodes |= {
            o
            for o in g.transitive_objects(old_head, predicate=RDF.rest)
            if isinstance(o, BNode)
        }
        for b in bnodes:
            for pp, oo in list(g.predicate_objects(b)):
                g.remove((b, pp, oo))

        # (c) detach the old head pointer
        g.remove((subj, OWL.unionOf, old_head))

        # (d) build a new sorted list
        new_head = BNode()
        Collection(g, new_head, sorted(members, key=lambda uri: str(uri)))

        # (e) re-attach it
        g.add((subj, OWL.unionOf, new_head))


def import_module_isolated(path: Path):
    """
    Dynamically import a .py file under a fresh module name.
    Returns the loaded module.
    """
    name = f"{path.stem}_{uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def infer_ontology_cls_name(py_path: Path) -> str:
    """
    Load py_path under a throw-away module name, and return the one
    class in it that subclasses BaseOntology.
    """
    mod = import_module_isolated(py_path)
    for name, obj in vars(mod).items():
        if (
            inspect.isclass(obj)
            and issubclass(obj, BaseOntology)
            and obj is not BaseOntology
        ):
            return name
    raise RuntimeError(f"No BaseOntology subclass found in {py_path!r}")


def call_export_to_owl_file(
    script_path: Path, ontology_cls_name: str, tmp_path: Path, fmt: str = "ttl"
) -> Tuple[Path, Graph]:
    """
    Import script_path as a fresh module, find its ontology class, and export to .ttl under tmp_path.
    Also return the in-memory RDFLib graph object produced by this ontology when calling the export_to_graph() method.
    """
    module = import_module_isolated(script_path)
    OntologyCls = getattr(module, ontology_cls_name, None)
    if OntologyCls is None:
        raise ImportError(f"No class named {ontology_cls_name!r} in {script_path.name}")
    # export
    out = tmp_path / f"{ontology_cls_name}_export.{fmt}"
    OntologyCls.export_to_owl(str(out), fmt)
    if not out.exists():
        raise RuntimeError(f"{ontology_cls_name}.export_to_owl() did not produce {out}")

    graph = OntologyCls.export_to_graph()
    return out, graph


def roundtrip_owl_isomorphism_check(
    original_py: Path, ontology_cls_name: str, tmp_path: Path, fmt: str = "ttl"
):
    # 1) Original → TTL #1
    first_ttl, first_graph = call_export_to_owl_file(
        original_py, ontology_cls_name, tmp_path, fmt
    )

    # 2) TTL #1 → regenerated Python
    convert_ontology_to_ogm(
        str(first_ttl),
        rdf_format=None,
        output_file=None,  # will default to .py alongside first_ttl script name
        property_style="explicit",
        print_process=False,
    )
    regenerated_py = first_ttl.with_suffix(".py")
    assert regenerated_py.exists(), f"dump_to_py did not create {regenerated_py}"

    regenerated_ontology_name = infer_ontology_cls_name(regenerated_py)
    # 3) regenerated Python → TTL #2
    second_ttl, second_graph = call_export_to_owl_file(
        regenerated_py, regenerated_ontology_name, tmp_path, fmt
    )

    # 4) Load both graphs and compare
    g1 = load_ontology_graph(str(first_ttl))
    g2 = load_ontology_graph(str(second_ttl))

    normalize_graph(g1)
    normalize_graph(g2)
    normalize_graph(first_graph)
    normalize_graph(second_graph)

    if (not isomorphic(g1, g2)) or (not isomorphic(first_graph, second_graph)):
        _, only1, only2 = graph_diff(first_graph, second_graph)
        msg = []
        if len(only1):
            msg.append("Triples only in first export:\n" + only1.serialize(format=fmt))
        if len(only2):
            msg.append("Triples only in second export:\n" + only2.serialize(format=fmt))
        pytest.fail("\n\n".join(msg))

    if not isomorphic(g1, first_graph):
        _, only1, only2 = graph_diff(g1, first_graph)
        msg = []
        if len(only1):
            msg.append("Triples only in first export:\n" + only1.serialize(format=fmt))
        if len(only2):
            msg.append("Triples only in second export:\n" + only2.serialize(format=fmt))
        pytest.fail("\n\n".join(msg))

    if not isomorphic(g2, second_graph):
        _, only1, only2 = graph_diff(g2, second_graph)
        msg = []
        if len(only1):
            msg.append("Triples only in first export:\n" + only1.serialize(format=fmt))
        if len(only2):
            msg.append("Triples only in second export:\n" + only2.serialize(format=fmt))
        pytest.fail("\n\n".join(msg))


@pytest.mark.parametrize(
    "script_py,cls_name",
    [
        (THIS_DIR / "ogm_scripts_for_testing/ontopyscf.py", "PyscfOntology"),
        (
            THIS_DIR / "ogm_scripts_for_testing/ontoresearchgroup.py",
            "ontoresearchgroup",
        ),
        (THIS_DIR / "ogm_scripts_for_testing/ontofruit.py", "ontofruit"),
        (THIS_DIR / "ogm_scripts_for_testing/datatypes_ontology.py", "test"),
        (
            THIS_DIR / "ogm_scripts_for_testing/sample-tbox-template-input-6.py",
            "TestTBox_owl",
        ),
        # add more modules+classes here
    ],
)
def test_round_trip_preservation(tmp_path: Path, script_py, cls_name):
    BaseOntology.set_dev_mode()
    for i in range(10):
        roundtrip_owl_isomorphism_check(script_py, cls_name, tmp_path)
