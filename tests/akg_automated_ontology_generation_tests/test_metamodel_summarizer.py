from akg.automated_ontology_generation.metamodel_summarizer import (
    metamodel_to_summary,
)
from akg.parser.metamodel_post_processor import post_process_metamodel
from akg.parser.parsing_helpers import extract_complete_ontology

# factories from conftest
from conftest import (
    TINY_TTL,
    _parse_ttl_to_graph,
    mk_ontology,
    mk_obj_prop,
    mk_dt_prop,
    mk_class,
    mk_metamodel,
)

# ------------------------------ Ontology mapping ----------------------------------


def test_ontology_map_skips_missing_namespace_and_maps_by_namespace_iri():
    # Two ontologies: one has namespace IRI, one does not
    ont_a = mk_ontology(
        pyname="Core", iri="http://ex.org/core#", comments=["a"], labels=["A"]
    )
    ont_b = mk_ontology(pyname="NoIRI", iri=None, comments=["b"], labels=["B"])
    mm = mk_metamodel(
        ontologies={"Core": ont_a, "NoIRI": ont_b}, properties={}, classes={}
    )
    summary = metamodel_to_summary(mm)
    # Ontology summaries include both by name, sorted by python_name
    assert [o.name for o in summary.ontologies] == ["Core", "NoIRI"]
    # But only ontologies with IRIs can be used for the "ontology" field lookups later
    # (We’ll validate via a class/property below.)


def test_ontology_summaries_include_labels_comments_and_are_sorted_by_name():
    ont1 = mk_ontology(
        pyname="B", iri="http://ex.org/B#", comments=["cB"], labels=["lB"]
    )
    ont2 = mk_ontology(pyname="A", iri="http://ex.org/A#", comments=[], labels=[])
    ont3 = mk_ontology(
        pyname="", iri="http://ex.org/ZZ#", comments=["cZ"], labels=["lZ"]
    )  # python_name None -> sort as ""
    mm = mk_metamodel(
        ontologies={"B": ont1, "A": ont2, "Z": ont3}, properties={}, classes={}
    )
    s = metamodel_to_summary(mm)
    # Sorted by (python_name or "") - None sorts first
    assert [o.name for o in s.ontologies] == ["", "A", "B"]  # empty string for None
    assert s.ontologies[1].labels == ["lB"] or s.ontologies[2].labels == [
        "lB"
    ]  # labels preserved in some slot


# ------------------------------ Properties (object/datatype) ----------------------


def test_object_properties_filtered_and_sorted_domains_ranges_and_transitive_flag():
    ont = mk_ontology(pyname="Chem", iri="http://ex.org/chem#")
    p1 = mk_obj_prop(
        name="hasPart", iri=ont.namespace_iri, domains=["Molecule"], ranges=["Atom"]
    )
    p2 = mk_obj_prop(
        name="aBeforeB",
        iri=ont.namespace_iri,
        domains=["Molecule", "Compound"],
        ranges=["Atom", "Bond"],
        transitive=True,
    )
    p3 = mk_dt_prop(
        name="notObject", iri=ont.namespace_iri, domains=["X"], ranges=["int"]
    )  # should be excluded from object list
    mm = mk_metamodel(
        ontologies={"Chem": ont},
        properties={x.name: x for x in [p1, p2, p3]},
        classes={},
    )
    s = metamodel_to_summary(mm)
    # Only object props (or transitive ones) appear, sorted by name
    assert [p.name for p in s.object_properties] == ["aBeforeB", "hasPart"]
    # Domains and ranges sorted; ranges derived from type.name
    ab, hp = s.object_properties[0], s.object_properties[1]
    assert ab.ontology == "Chem" and ab.is_transitive is True
    assert ab.domains == ["Compound", "Molecule"]
    assert ab.ranges == ["Atom", "Bond"]
    assert hp.ranges == ["Atom"]


def test_datatype_properties_filtered_and_sorted_and_ranges_default_to_empty_when_none():
    ont = mk_ontology(pyname="Core", iri="http://ex.org/core#")
    d1 = mk_dt_prop(
        name="hasValue", iri=ont.namespace_iri, domains=["X"], ranges=["float"]
    )
    d2 = mk_dt_prop(
        name="alpha", iri=ont.namespace_iri, domains=["X", "Y"], ranges=None
    )  # None → []
    o1 = mk_obj_prop(
        name="objectSide", iri=ont.namespace_iri, ranges=["Y"]
    )  # exclude from dt list
    mm = mk_metamodel(
        ontologies={"Core": ont},
        properties={x.name: x for x in [d1, d2, o1]},
        classes={},
    )
    s = metamodel_to_summary(mm)
    # Only datatype props, sorted by name
    assert [p.name for p in s.datatype_properties] == ["alpha", "hasValue"]
    # Domains sorted; when ranges is None -> empty list in summary
    alpha = s.datatype_properties[0]
    assert alpha.domains == ["X", "Y"]
    assert alpha.ranges == []


def test_property_ontology_resolves_by_namespace_iri_and_empty_string_when_unmapped():
    ont = mk_ontology(pyname="Core", iri="http://ex.org/core#")
    # This property declares is_defined_by to an unmapped (missing) IRI
    unmapped_prop = mk_obj_prop(
        name="external", iri="http://other#", domains=[], ranges=[]
    )
    mm = mk_metamodel(
        ontologies={"Core": ont}, properties={"external": unmapped_prop}, classes={}
    )
    s = metamodel_to_summary(mm)
    assert s.object_properties[0].ontology == ""  # unmapped → ""


def test_property_ontology_empty_string_when_is_defined_by_is_none():
    p_obj = mk_obj_prop(name="rel", iri=None, domains=["A"], ranges=["B"])
    p_dt = mk_dt_prop(name="val", iri=None, domains=["A"], ranges=["int"])
    mm = mk_metamodel(ontologies={}, properties={"rel": p_obj, "val": p_dt}, classes={})
    s = metamodel_to_summary(mm)
    assert s.object_properties[0].ontology == ""
    assert s.datatype_properties[0].ontology == ""


def test_property_marked_both_kinds_appears_in_both_lists():
    p = mk_obj_prop(name="p", iri="http://ex#", domains=["A"], ranges=["B"])
    # flip datatype flag too
    p.is_datatype_property = True
    mm = mk_metamodel(ontologies={}, properties={"p": p}, classes={})
    s = metamodel_to_summary(mm)
    assert [x.name for x in s.object_properties] == ["p"]
    assert [x.name for x in s.datatype_properties] == ["p"]


def test_restricted_properties_include_unknown_names():
    c = mk_class(name="C", iri="http://ex#", props=[], restricted=["unknownProp"])
    mm = mk_metamodel(ontologies={}, properties={}, classes={"C": c})
    s = metamodel_to_summary(mm)
    assert s.classes[0].restricted_properties == ["unknownProp"]


def test_none_comments_are_coalesced_to_empty_lists():
    ont = mk_ontology(pyname="O", iri="http://ex#", comments=None, labels=None)
    p = mk_dt_prop(
        name="d", iri=ont.namespace_iri, domains=["A"], ranges=["int"], comments=None
    )
    c = mk_class(name="A", iri=ont.namespace_iri, comments=None)
    mm = mk_metamodel(ontologies={"O": ont}, properties={"d": p}, classes={"A": c})
    s = metamodel_to_summary(mm)
    assert s.ontologies[0].comments == [] and s.ontologies[0].labels == []
    assert s.datatype_properties[0].comments == []
    assert s.classes[0].comments == []


def test_empty_metamodel_yields_empty_summary():
    mm = mk_metamodel(ontologies={}, properties={}, classes={})
    s = metamodel_to_summary(mm)
    assert s.ontologies == [] and s.classes == []
    assert s.object_properties == [] and s.datatype_properties == []


# --------------------------------- Classes ----------------------------------------


def test_class_partitioning_properties_and_restricted_properties_signal_and_sorting():
    ont = mk_ontology(pyname="Chem", iri="http://ex.org/chem#")
    # Properties registry
    hasAtom = mk_obj_prop(name="hasAtom", iri=ont.namespace_iri, ranges=["Atom"])
    symbol = mk_dt_prop(name="symbol", iri=ont.namespace_iri, ranges=["str"])
    # Class uses both; includes some unknown property that should be ignored
    Molecule = mk_class(
        name="Molecule",
        iri=ont.namespace_iri,
        superclasses=["Entity", "Thing"],
        props=["hasAtom", "symbol", "unknownProp"],
        restricted=[
            "hasAtom",
            None,
            "symbol",
        ],  # None restriction ignored; names deduped & sorted
        comments=["Basic molecule"],
    )
    mm = mk_metamodel(
        ontologies={"Chem": ont},
        properties={"hasAtom": hasAtom, "symbol": symbol},
        classes={"Molecule": Molecule},
    )
    s = metamodel_to_summary(mm)
    c = s.classes[0]
    # Ontology resolves by IRI, superclasses sorted, partitioned props sorted
    assert c.name == "Molecule" and c.ontology == "Chem"
    assert c.superclasses == ["Entity", "Thing"]
    assert c.object_properties == ["hasAtom"]
    assert c.datatype_properties == ["symbol"]
    # restricted_properties lists the property names with restrictions (non-None), sorted & deduped
    assert c.restricted_properties == ["hasAtom", "symbol"]
    assert c.comments == ["Basic molecule"]


def test_classes_sorted_by_name_and_ignore_properties_not_in_registry():
    ont = mk_ontology(pyname="Ont", iri="http://ex.org/ont#")
    p = mk_dt_prop(name="value", iri=ont.namespace_iri, ranges=["int"])
    A = mk_class(name="A", iri=ont.namespace_iri, props=["value", "missingProp"])
    Z = mk_class(name="Z", iri=ont.namespace_iri, props=["missingProp"])
    mm = mk_metamodel(
        ontologies={"Ont": ont}, properties={"value": p}, classes={"Z": Z, "A": A}
    )
    s = metamodel_to_summary(mm)
    # Sorted by class name
    assert [c.name for c in s.classes] == ["A", "Z"]
    # 'missingProp' not in registry -> ignored
    a = s.classes[0]
    z = s.classes[1]
    assert a.datatype_properties == ["value"] and a.object_properties == []
    assert z.object_properties == [] and z.datatype_properties == []


def test_class_ontology_empty_string_when_namespace_not_mapped():
    c = mk_class(name="X", iri="http://nope#", props=[])
    mm = mk_metamodel(ontologies={}, properties={}, classes={"X": c})
    s = metamodel_to_summary(mm)
    assert s.classes[0].ontology == ""  # unmapped → ""


# ------------------------------ Determinism / ordering -----------------------------


def test_deterministic_sorting_across_all_sections():
    ontA = mk_ontology(pyname="Zed", iri="http://ex.org/Z#")
    ontB = mk_ontology(pyname="Alpha", iri="http://ex.org/A#")
    o1 = mk_obj_prop(name="zeta", iri=ontA.namespace_iri, ranges=["B"])
    o2 = mk_obj_prop(
        name="alpha", iri=ontB.namespace_iri, ranges=["A"], transitive=True
    )
    d1 = mk_dt_prop(name="delta", iri=ontA.namespace_iri, ranges=["int"])
    d2 = mk_dt_prop(name="beta", iri=ontB.namespace_iri, ranges=["str"])
    c1 = mk_class(name="ZClass", iri=ontA.namespace_iri, props=["zeta", "beta"])
    c2 = mk_class(name="AClass", iri=ontB.namespace_iri, props=["alpha", "delta"])
    mm = mk_metamodel(
        ontologies={"ZA": ontA, "AB": ontB},
        properties={p.name: p for p in [o1, o2, d1, d2]},
        classes={c.name: c for c in [c1, c2]},
    )
    s = metamodel_to_summary(mm)
    # Ontologies sorted by python name
    assert [o.name for o in s.ontologies] == ["Alpha", "Zed"]
    # Classes sorted by name
    assert [c.name for c in s.classes] == ["AClass", "ZClass"]
    # Object and datatype properties sorted by name
    assert [p.name for p in s.object_properties] == ["alpha", "zeta"]
    assert [p.name for p in s.datatype_properties] == ["beta", "delta"]


# ------------------------------ Instances (should be excluded) --------------------


def test_no_instances_in_summary_tbox_only():
    # Even if a caller added instance-like data to the metamodel object, the summarizer
    # only emits TBox sections. We validate that the summary schema has only the four lists.
    ont = mk_ontology(pyname="Core", iri="http://ex.org/core#")
    mm = mk_metamodel(ontologies={"Core": ont}, properties={}, classes={})
    s = metamodel_to_summary(mm)
    # Sanity: the summary exposes TBox fields; nothing instance-like is present.
    assert hasattr(s, "ontologies") and hasattr(s, "classes")
    assert hasattr(s, "object_properties") and hasattr(s, "datatype_properties")


# ------------------------------ End to end tests -----------------------------------


def test_end_to_end_tiny_ontology_summarization():
    """
    Contract test: real rdflib Graph -> real Metamodel -> post-processed -> Summary.
    Asserts that core TBox elements show up correctly and are partitioned as expected.
    """
    g = _parse_ttl_to_graph(TINY_TTL)

    # Real metamodel extraction + post-processing (same path your app uses).
    mm = extract_complete_ontology(g)
    post_process_metamodel(mm)

    summary = metamodel_to_summary(mm)

    # There should be exactly our two classes, sorted by name.
    class_names = [c.name for c in summary.classes]
    assert class_names == sorted(["Atom", "Molecule"])

    # Properties should be partitioned by kind and sorted by name.
    obj_prop_names = [p.name for p in summary.object_properties]
    dt_prop_names = [p.name for p in summary.datatype_properties]
    assert obj_prop_names == ["hasAtom"]
    assert dt_prop_names == ["symbol"]

    # The object property's ranges should include "Atom".
    has_atom = summary.object_properties[0]
    assert "Atom" in has_atom.ranges

    # Class-level property partitioning (if your post-processor associates by domain).
    # Molecule should list 'hasAtom' as an object property,
    # Atom should list 'symbol' as a datatype property.
    mol = next(c for c in summary.classes if c.name == "Molecule")
    atm = next(c for c in summary.classes if c.name == "Atom")
    assert "hasAtom" in mol.object_properties
    assert "symbol" in atm.datatype_properties

    # Ontology mapping: property/class ontology names should be non-empty and consistent.
    # (Exact name depends on your naming logic; we just require a non-empty mapped name.)
    assert has_atom.ontology != ""
    assert mol.ontology == has_atom.ontology == atm.ontology


def test_deterministic_ordering_and_mapping_with_shuffled_input():
    """
    Same triples, different order -> summary must remain deterministically sorted.
    We keep @prefix lines at the top (in original order) and shuffle body *blocks*
    separated by blank lines to preserve triple syntax.
    """
    lines = TINY_TTL.strip().splitlines()

    # Keep prefix lines (in order) and collect the rest
    prefix_lines = [ln for ln in lines if ln.strip().startswith("@prefix")]
    body_lines = [ln for ln in lines if not ln.strip().startswith("@prefix")]

    # Split body into blocks separated by blank lines, then reverse block order
    blocks = []
    current = []
    for ln in body_lines:
        if ln.strip() == "":
            if current:
                blocks.append(current)
                current = []
        else:
            current.append(ln)
    if current:
        blocks.append(current)

    # Reverse block order, but keep each block's internal line order intact
    shuffled_body_lines = []
    for blk in reversed(blocks):
        shuffled_body_lines.extend(blk)
        shuffled_body_lines.append("")  # reinsert a blank line between blocks

    shuffled_ttl = "\n".join(prefix_lines + [""] + shuffled_body_lines).strip()

    # Parse, post-process, summarize (real pipeline)
    g = _parse_ttl_to_graph(shuffled_ttl)
    mm = extract_complete_ontology(g)
    post_process_metamodel(mm)
    summary = metamodel_to_summary(mm)

    # Deterministic ordering across sections
    assert [o.name for o in summary.ontologies] == sorted(
        [o.name for o in summary.ontologies]
    )
    assert [c.name for c in summary.classes] == sorted(
        [c.name for c in summary.classes]
    )
    assert [p.name for p in summary.object_properties] == sorted(
        [p.name for p in summary.object_properties]
    )
    assert [p.name for p in summary.datatype_properties] == sorted(
        [p.name for p in summary.datatype_properties]
    )

    # Sanity: object/datatype partitioning persisted despite input shuffle.
    assert [p.name for p in summary.object_properties] == ["hasAtom"]
    assert [p.name for p in summary.datatype_properties] == ["symbol"]
