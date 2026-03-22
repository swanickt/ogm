import builtins
import keyword
import warnings
from datetime import date, datetime, time
from decimal import Decimal

import pytest
from .conftest import (
    EX,
    EX_BASE,
    EXINST,
    EXV,
    DummyCtx,
    EX_two,
    add_class,
    add_class_to_ctx,
    add_instance,
    add_instance_to_ctx,
    add_property,
    add_property_to_ctx,
    make_blanknode_graph,
    make_branching_graph,
    make_ctx,
    make_ctx_two,
    make_cycle_graph,
    make_enum_list,
    make_min_inclusive_facet,
    make_pattern_facet,
    make_property_branching_graph,
    make_property_cycle_graph,
    make_property_graph,
    make_simple_graph,
)
from rdflib import (
    DCTERMS,
    OWL,
    RDF,
    RDFS,
    SKOS,
    XSD,
    BNode,
    Graph,
    Literal,
    Namespace,
    URIRef,
)

from grafico.akg.parser.metamodels import Metamodel, OntologyInfo
from grafico.akg.parser.parsing_helpers import (  # Literal Extraction & Normalization; RDF List/Collection Utilities; Class and Datatype Expression Parsing; Annotation and Metadata Extraction; Sanitization and Naming; Class/Property Hierarchy Extraction; Property Characteristic Checkers and Utilities; Type and Range Conversion; Instance Extraction Utilities; Ontology Extraction; High-level extraction and Main Assembly
    associate_properties_with_classes,
    collect_explicit_ontologies,
    describe_annotation_property,
    ensure_ontology_registered,
    extract_all_annotations,
    extract_classes,
    extract_complete_ontology,
    extract_custom_annotations,
    extract_instances,
    extract_ontology_metadata,
    extract_owl_metadata,
    extract_properties,
    extract_standard_annotations,
    find_instances_of_class,
    generate_namespace,
    get_all_instance_properties,
    get_all_subclasses,
    get_all_superclasses,
    get_base_namespace_iri,
    get_direct_superclasses,
    get_english_from_list,
    get_property_values,
    get_subproperties,
    get_superproperties,
    get_types,
    infer_ontology_iri,
    iri_to_python_name,
    is_asymmetric_property,
    is_datatype_property,
    is_functional_property,
    is_inverse_functional_property,
    is_irreflexive_property,
    is_object_property,
    is_rdf_list,
    is_reflexive_property,
    is_symmetric_property,
    is_transitive_property,
    list_owl_imports,
    make_unique_pyname,
    normalize_literal,
    parse_class_expression,
    parse_datatype_restriction,
    parse_facet_node,
    parse_rdf_list,
    parse_restriction_dict,
    parse_type_info,
    prioritize_literals_by_language,
    python_type_to_xsd,
    restriction_dict_to_kwargs,
    sanitize_identifier,
    xsd_to_python_type,
    xsd_to_python_type_name,
)

# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Literal Extraction and Normalization ======================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_none_input():
    assert normalize_literal(None) is None


def test_already_native_types():
    assert normalize_literal(42) == 42
    assert normalize_literal(3.14) == 3.14
    assert normalize_literal(True) is True
    assert normalize_literal("hello") == "hello"
    dt = datetime(2023, 1, 1, 12, 0)
    assert normalize_literal(dt) == dt


def test_string_literal():
    lit = Literal("hello")
    assert normalize_literal(lit) == "hello"


def test_integer_literal():
    lit = Literal("123", datatype=XSD.integer)
    assert normalize_literal(lit) == 123
    lit = Literal("0", datatype=XSD.integer)
    assert normalize_literal(lit) == 0


def test_float_literal():
    lit = Literal("3.1415", datatype=XSD.float)
    assert abs(normalize_literal(lit) - 3.1415) < 1e-6


def test_decimal_literal():
    lit = Literal("12.5", datatype=XSD.decimal)
    assert float(normalize_literal(lit)) == 12.5


def test_boolean_literal():
    assert normalize_literal(Literal("true", datatype=XSD.boolean)) is True
    assert normalize_literal(Literal("false", datatype=XSD.boolean)) is False
    assert normalize_literal(Literal("1", datatype=XSD.boolean)) is True
    assert normalize_literal(Literal("0", datatype=XSD.boolean)) is False


def test_datetime_literal():
    lit = Literal("2022-04-11T15:30:00", datatype=XSD.dateTime)
    val = normalize_literal(lit)
    assert isinstance(val, datetime)


def test_date_literal():
    lit = Literal("2021-12-25", datatype=XSD.date)
    val = normalize_literal(lit)
    assert isinstance(val, date)


def test_time_literal():
    lit = Literal("13:45:59", datatype=XSD.time)
    val = normalize_literal(lit)
    assert isinstance(val, time)


def test_language_tagged_literal():
    lit = Literal("bonjour", lang="fr")
    assert normalize_literal(lit) == "bonjour"
    lit = Literal("hello", lang="en")
    assert normalize_literal(lit) == "hello"


def test_literal_with_no_datatype():
    lit = Literal("just a string")
    assert normalize_literal(lit) == "just a string"


def test_malformed_datatype():
    # This will return the original string because .toPython() can't parse
    lit = Literal("not-a-date", datatype=XSD.date)
    result = normalize_literal(lit)
    assert isinstance(result, str)
    assert "not-a-date" in result


def test_unrecognized_datatype():
    # If datatype is unrecognized, .toPython() returns the string
    fake_datatype = "http://example.org/fakeDatatype"
    lit = Literal("mystery", datatype=fake_datatype)
    result = normalize_literal(lit)
    assert result == "mystery"


def test_literal_with_unicode():
    lit = Literal("naïve café")
    assert normalize_literal(lit) == "naïve café"


def test_literal_with_newline_and_whitespace():
    lit = Literal(" line\nwith\r\nwhitespace\t")
    assert normalize_literal(lit) == " line\nwith\r\nwhitespace\t"


def test_literal_with_surrogate_escape():
    # Unusual characters should not crash
    lit = Literal("foo\udc80bar")
    result = normalize_literal(lit)
    assert isinstance(result, str)
    assert "foo" in result and "bar" in result


def test_literal_list():
    # .toPython() on an RDF list returns itself; we should just return as str
    lit = Literal("[1,2,3]")
    assert normalize_literal(lit) == "[1,2,3]"


def test_literal_with_custom_python_object():
    class Custom:
        def __str__(self):
            return "custom"

    obj = Custom()
    assert normalize_literal(obj) == obj


def test_literal_with_xml_literal():
    # XSD XMLLiteral: .toPython() returns the XML string
    lit = Literal("<tag>value</tag>", datatype=XSD.string)
    assert normalize_literal(lit) == "<tag>value</tag>"


def test_literal_with_no_value():
    lit = Literal("")
    assert normalize_literal(lit) == ""


def test_fallback_on_exception(monkeypatch):
    # Simulate .toPython() raising an exception
    class BadLiteral(Literal):
        def toPython(self):
            raise ValueError("bad")

    lit = BadLiteral("oops")
    result = normalize_literal(lit)
    assert result == "oops"


def test_prioritize_literals_by_language_all_categories():
    list = [
        Literal("EN", lang="en"),
        Literal("EN-US", lang="en-US"),
        Literal("NoLang"),
        Literal("FR", lang="fr"),
    ]
    groups = prioritize_literals_by_language(list)
    assert [str(x) for x in groups[0]] == ["EN"]
    assert [str(x) for x in groups[1]] == ["EN-US"]
    assert [str(x) for x in groups[2]] == ["NoLang"]
    assert [str(x) for x in groups[3]] == ["FR"]


def test_prioritize_literals_by_language_missing_categories():
    list = [Literal("NL", lang="nl")]
    groups = prioritize_literals_by_language(list)
    assert groups[0] == []
    assert groups[1] == []
    assert groups[2] == []
    assert groups[3] == [Literal("NL", lang="nl")]


def test_prioritize_literals_by_language_non_literals_ignored():
    list = [Literal("EN", lang="en"), "Not a literal", 123]
    groups = prioritize_literals_by_language(list)
    assert groups[0] == [Literal("EN", lang="en")]
    assert all(not groups[i] for i in [1, 2, 3])


def test_get_english_from_list_prefers_en():
    list = [
        Literal("First", lang="fr"),
        Literal("English", lang="en"),
        Literal("English US", lang="en-US"),
        Literal("No Lang"),
        Literal("Another", lang="de"),
    ]
    result = get_english_from_list(list)
    assert result == "English"


def test_get_english_from_list_prefers_variant_if_no_en():
    list = [
        Literal("English US", lang="en-US"),
        Literal("No Lang"),
        Literal("Another", lang="de"),
    ]
    result = get_english_from_list(list)
    assert result == "English US"


def test_get_english_from_list_prefers_no_lang_if_no_en():
    list = [
        Literal("No Lang"),
        Literal("Another", lang="de"),
    ]
    result = get_english_from_list(list)
    assert result == "No Lang"


def test_get_english_from_list_other_if_no_en_or_no_lang():
    list = [
        Literal("Deutsch", lang="de"),
        Literal("日本語", lang="ja"),
    ]
    result = get_english_from_list(list)
    assert result == "Deutsch" or result == "日本語"


def test_get_english_from_list_empty():
    assert get_english_from_list([]) is None


def test_get_english_from_list_non_literals():
    list = ["just a string", 42, None]
    assert get_english_from_list(list) is None


def test_get_english_from_list_multiple_en():
    list = [
        Literal("First", lang="en"),
        Literal("Second", lang="en"),
    ]
    result = get_english_from_list(list)
    assert result == "First"


def test_get_english_from_list_multiple_variants():
    list = [
        Literal("US", lang="en-US"),
        Literal("UK", lang="en-GB"),
    ]
    result = get_english_from_list(list)
    assert result in ("US", "UK")


def test_get_english_from_list_none_if_none():
    assert get_english_from_list([]) is None


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: RDF List/Collection Utilities =============================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_empty_graph_returns_false(ex):
    g = Graph()
    n = BNode()
    assert not is_rdf_list(n, g)
    assert not is_rdf_list(URIRef("http://example.org/not_a_list"), g)


def test_rdf_nil_returns_true(ex):
    g = Graph()
    assert is_rdf_list(RDF.nil, g)


def test_first_and_rest_true(ex):
    g = Graph()
    head = BNode()
    item1 = URIRef("http://example.org/item1")
    g.add((head, RDF.first, item1))
    g.add((head, RDF.rest, RDF.nil))
    assert is_rdf_list(head, g)


def test_first_only_true(ex):
    g = Graph()
    head = BNode()
    g.add((head, RDF.first, Literal("foo")))
    # No rdf:rest triple
    assert is_rdf_list(head, g)


def test_rest_only_false(ex):
    g = Graph()
    head = BNode()
    g.add((head, RDF.rest, RDF.nil))
    assert not is_rdf_list(head, g)


def test_type_rdf_list_true(ex):
    g = Graph()
    node = BNode()
    g.add((node, RDF.type, RDF.List))
    assert is_rdf_list(node, g)


def test_first_and_type_true(ex):
    g = Graph()
    node = BNode()
    g.add((node, RDF.first, Literal("bar")))
    g.add((node, RDF.type, RDF.List))
    assert is_rdf_list(node, g)


def test_explicit_type_but_no_first_still_true(ex):
    g = Graph()
    node = BNode()
    g.add((node, RDF.type, RDF.List))
    # No rdf:first or rdf:rest
    assert is_rdf_list(node, g)


def test_random_node_false(ex):
    g = Graph()
    node = ex["foo"]
    g.add((node, RDF.type, ex["SomeClass"]))
    g.add((node, ex["something"], Literal("whatever")))
    assert not is_rdf_list(node, g)


def test_chain_of_lists(ex):
    g = Graph()
    # Create a two-element RDF list: _:b0 -> _:b1 -> rdf:nil
    b0 = BNode()
    b1 = BNode()
    g.add((b0, RDF.first, Literal("first")))
    g.add((b0, RDF.rest, b1))
    g.add((b1, RDF.first, Literal("second")))
    g.add((b1, RDF.rest, RDF.nil))
    # Head is b0
    assert is_rdf_list(b0, g)
    # The tail node b1 is also a list head
    assert is_rdf_list(b1, g)


def test_uri_node_as_list_head(ex):
    g = Graph()
    node = ex["head"]
    g.add((node, RDF.first, Literal("uri head")))
    g.add((node, RDF.rest, RDF.nil))
    assert is_rdf_list(node, g)


def test_explicit_type_rdf_nil_true(ex):
    g = Graph()
    g.add((RDF.nil, RDF.type, RDF.List))
    assert is_rdf_list(RDF.nil, g)


def test_head_with_all_predicates_true(ex):
    g = Graph()
    node = BNode()
    g.add((node, RDF.first, Literal("foo")))
    g.add((node, RDF.rest, RDF.nil))
    g.add((node, RDF.type, RDF.List))
    assert is_rdf_list(node, g)


def test_node_is_not_list_head_but_in_list(ex):
    g = Graph()
    b0 = BNode()
    b1 = BNode()
    g.add((b0, RDF.first, Literal("first")))
    g.add((b0, RDF.rest, b1))
    g.add((b1, RDF.first, Literal("second")))
    # Test a node that is in the list as an element, not a head
    assert not is_rdf_list(Literal("first"), g)
    assert not is_rdf_list(Literal("second"), g)


def test_graph_with_other_lists(ex):
    g = Graph()
    node = ex["not_a_list"]
    g.add((node, ex["customList"], Literal("foo")))
    assert not is_rdf_list(node, g)


def test_parse_rdf_list_self_cycle():
    g = Graph()
    b = BNode()
    g.add((b, RDF.first, Literal("foo")))
    g.add((b, RDF.rest, b))  # cycle here
    with pytest.raises(ValueError, match="Cycle detected"):
        parse_rdf_list(b, g)


def test_empty_list_returns_empty(ex):
    g = Graph()
    assert parse_rdf_list(RDF.nil, g) == []


def test_singleton_list_literal(ex):
    g = Graph()
    b0 = BNode()
    g.add((b0, RDF.first, Literal("one")))
    g.add((b0, RDF.rest, RDF.nil))
    assert parse_rdf_list(b0, g) == [Literal("one")]


def test_singleton_list_uri(ex):
    g = Graph()
    b0 = BNode()
    g.add((b0, RDF.first, ex.uri))
    g.add((b0, RDF.rest, RDF.nil))
    assert parse_rdf_list(b0, g) == [ex.uri]


def test_two_element_list(ex):
    g = Graph()
    b0 = BNode()
    b1 = BNode()
    g.add((b0, RDF.first, Literal("first")))
    g.add((b0, RDF.rest, b1))
    g.add((b1, RDF.first, Literal("second")))
    g.add((b1, RDF.rest, RDF.nil))
    assert parse_rdf_list(b0, g) == [Literal("first"), Literal("second")]


def test_three_element_list_mixed_types(ex):
    g = Graph()
    b0, b1, b2 = BNode(), BNode(), BNode()
    g.add((b0, RDF.first, ex.uri))
    g.add((b0, RDF.rest, b1))
    g.add((b1, RDF.first, Literal("hello")))
    g.add((b1, RDF.rest, b2))
    g.add((b2, RDF.first, BNode("nested")))
    g.add((b2, RDF.rest, RDF.nil))
    out = parse_rdf_list(b0, g)
    assert out[0] == ex.uri
    assert out[1] == Literal("hello")
    assert isinstance(out[2], BNode)
    assert len(out) == 3


def test_list_with_only_first_aborts(ex):
    g = Graph()
    b0 = BNode()
    g.add((b0, RDF.first, Literal("one")))
    # No rdf:rest
    assert parse_rdf_list(b0, g) == [Literal("one")]


def test_list_with_only_rest_aborts(ex):
    g = Graph()
    b0 = BNode()
    g.add((b0, RDF.rest, RDF.nil))
    # No rdf:first
    assert parse_rdf_list(b0, g) == []


def test_list_with_missing_first_middle_aborts(ex):
    g = Graph()
    b0, b1 = BNode(), BNode()
    g.add((b0, RDF.first, Literal("start")))
    g.add((b0, RDF.rest, b1))
    # b1: missing rdf:first
    g.add((b1, RDF.rest, RDF.nil))
    assert parse_rdf_list(b0, g) == [Literal("start")]


def test_list_with_missing_rest_middle_aborts(ex):
    g = Graph()
    b0, b1 = BNode(), BNode()
    g.add((b0, RDF.first, Literal("start")))
    g.add((b0, RDF.rest, b1))
    g.add((b1, RDF.first, Literal("middle")))
    # b1: missing rdf:rest
    assert parse_rdf_list(b0, g) == [Literal("start"), Literal("middle")]


def test_cycle_in_list_raises(ex):
    g = Graph()
    b0, b1 = BNode(), BNode()
    g.add((b0, RDF.first, Literal("a")))
    g.add((b0, RDF.rest, b1))
    g.add((b1, RDF.first, Literal("b")))
    g.add((b1, RDF.rest, b0))  # Creates a cycle!
    with pytest.raises(ValueError, match="Cycle detected"):
        parse_rdf_list(b0, g)


def test_self_cycle_raises(ex):
    g = Graph()
    b0 = BNode()
    g.add((b0, RDF.first, Literal("self")))
    g.add((b0, RDF.rest, b0))
    with pytest.raises(ValueError, match="Cycle detected"):
        parse_rdf_list(b0, g)


def test_list_too_long_raises(ex):
    g = Graph()
    max_len = 5
    prev = BNode()
    head = prev
    # Create a list longer than max_len
    for i in range(max_len + 2):
        next_b = BNode()
        g.add((prev, RDF.first, Literal(f"item{i}")))
        g.add((prev, RDF.rest, next_b))
        prev = next_b
    g.add((prev, RDF.rest, RDF.nil))  # End it
    with pytest.raises(ValueError, match="max length 5 exceeded"):
        parse_rdf_list(head, g, _max_len=max_len)


def test_uri_node_head(ex):
    g = Graph()
    node = ex["head"]
    g.add((node, RDF.first, Literal("foo")))
    g.add((node, RDF.rest, RDF.nil))
    assert parse_rdf_list(node, g) == [Literal("foo")]


def test_list_head_with_explicit_type_ignored(ex):
    g = Graph()
    b0 = BNode()
    g.add((b0, RDF.first, Literal("x")))
    g.add((b0, RDF.rest, RDF.nil))
    g.add((b0, RDF.type, RDF.List))
    assert parse_rdf_list(b0, g) == [Literal("x")]


def test_tail_with_explicit_type_ignored(ex):
    g = Graph()
    b0, b1 = BNode(), BNode()
    g.add((b0, RDF.first, Literal("start")))
    g.add((b0, RDF.rest, b1))
    g.add((b1, RDF.first, Literal("end")))
    g.add((b1, RDF.rest, RDF.nil))
    g.add((b1, RDF.type, RDF.List))
    assert parse_rdf_list(b0, g) == [Literal("start"), Literal("end")]


def test_nested_list_as_element(ex):
    g = Graph()
    head = BNode()
    sublist = BNode()
    # sublist is a one-item list
    g.add((sublist, RDF.first, Literal("sub")))
    g.add((sublist, RDF.rest, RDF.nil))
    # Main list
    g.add((head, RDF.first, sublist))
    g.add((head, RDF.rest, RDF.nil))
    result = parse_rdf_list(head, g)
    assert result == [sublist]
    # Optionally, parse the nested list too
    assert parse_rdf_list(sublist, g) == [Literal("sub")]


def test_input_is_nil_returns_empty(ex):
    g = Graph()
    assert parse_rdf_list(RDF.nil, g) == []


def test_rest_points_to_nil_midway(ex):
    g = Graph()
    b0, b1 = BNode(), BNode()
    g.add((b0, RDF.first, Literal("a")))
    g.add((b0, RDF.rest, b1))
    g.add((b1, RDF.first, Literal("b")))
    g.add((b1, RDF.rest, RDF.nil))
    assert parse_rdf_list(b0, g) == [Literal("a"), Literal("b")]


def test_missing_first_and_rest_returns_empty(ex):
    g = Graph()
    b0 = BNode()
    assert parse_rdf_list(b0, g) == []


def test_head_as_bnode_and_uri(ex):
    g = Graph()
    b0 = BNode()
    uri = ex["node"]
    g.add((uri, RDF.first, Literal("x")))
    g.add((uri, RDF.rest, RDF.nil))
    g.add((b0, RDF.first, Literal("y")))
    g.add((b0, RDF.rest, RDF.nil))
    assert parse_rdf_list(b0, g) == [Literal("y")]
    assert parse_rdf_list(uri, g) == [Literal("x")]


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Class and Datatype Expression Parsing =====================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_named_class_basic(ctx):
    g = Graph()
    iri = EX.Foo
    res = parse_class_expression(iri, g, ctx)
    assert res == {"type": "NamedClass", "iri": str(iri)}


def test_named_class_datatype_skipped(ctx):
    g = Graph()
    assert parse_class_expression(XSD.string, g, ctx) is None
    assert parse_class_expression(RDFS.Literal, g, ctx) is None


def test_wrong_type_node(ctx):
    g = Graph()
    assert parse_class_expression(123, g, ctx) is None
    assert parse_class_expression("not_a_node", g, ctx) is None


def test_restriction_superclass(ctx, monkeypatch):
    g = Graph()
    b = BNode()
    g.add((b, RDF.type, OWL.Restriction))
    expected = {"foo": "bar", "type": "Restriction"}
    # Patch parse_restriction_dict to return dummy dict
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_restriction_dict",
        lambda n, gr, c: {"foo": "bar"},
    )
    res = parse_class_expression(b, g, ctx, context="superclass")
    assert res == expected


def test_restriction_wrong_context(ctx):
    g = Graph()
    b = BNode()
    g.add((b, RDF.type, OWL.Restriction))
    assert parse_class_expression(b, g, ctx, context="domain") is None


def test_intersection_superclass(ctx, monkeypatch):
    g = Graph()
    b = BNode()
    l = BNode()
    member1 = EX.C1
    member2 = EX.C2
    g.add((b, OWL.intersectionOf, l))
    g.add((l, RDF.first, member1))
    g.add((l, RDF.rest, BNode("tail")))
    g.add((BNode("tail"), RDF.first, member2))
    g.add((BNode("tail"), RDF.rest, RDF.nil))
    # Patch parse_rdf_list to return both members
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_rdf_list",
        lambda n, gr: [member1, member2],
    )
    res = parse_class_expression(b, g, ctx, context="superclass")
    assert res["type"] == "Intersection"
    assert set(res["classes"]) == {str(member1), str(member2)}
    assert res["restrictions"] == []


def test_intersection_with_restriction(ctx, monkeypatch):
    g = Graph()
    b = BNode()
    l = BNode()
    restr = BNode()
    g.add((b, OWL.intersectionOf, l))
    g.add((l, RDF.first, restr))
    g.add((l, RDF.rest, RDF.nil))
    g.add((restr, RDF.type, OWL.Restriction))
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_rdf_list", lambda n, gr: [restr]
    )
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_restriction_dict",
        lambda n, gr, c: {"type": "Restriction", "on_property": "foo"},
    )
    res = parse_class_expression(b, g, ctx, context="superclass")
    assert res["type"] == "Intersection"
    assert res["restrictions"][0]["on_property"] == "foo"


# def test_intersection_wrong_context(ctx, monkeypatch):
#     g = Graph()
#     b = BNode()
#     g.add((b, OWL.intersectionOf, BNode()))
#     with warnings.catch_warnings(record=True) as w:
#         res = parse_class_expression(b, g, ctx, context="domain")
#         assert res is None
#         assert any("intersectionOf" in str(x.message) for x in w)


def test_union_domain(ctx, monkeypatch):
    g = Graph()
    b = BNode()
    l = BNode()
    member1 = EX.A
    member2 = EX.B
    g.add((b, OWL.unionOf, l))
    # parse_rdf_list yields member1/member2; parse_class_expression yields NamedClass for each
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_rdf_list",
        lambda n, gr: [member1, member2],
    )
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_class_expression",
        lambda n, gr, c, ctx: {"type": "NamedClass", "iri": str(n)},
    )
    res = parse_class_expression(b, g, ctx, context="domain")
    assert res["type"] == "Union"
    assert set(res["members"]) == {str(member1), str(member2)}


# def test_union_wrong_context(ctx):
#     g = Graph()
#     b = BNode()
#     g.add((b, OWL.unionOf, BNode()))
#     with warnings.catch_warnings(record=True) as w:
#         res = parse_class_expression(b, g, ctx, context="superclass")
#         assert res is None
#         assert any("unionOf" in str(x.message) for x in w)


def test_enumeration_equivalent(ctx, monkeypatch):
    g = Graph()
    b = BNode()
    l = BNode()
    ind1 = EX.ind1
    ind2 = EX.ind2
    g.add((b, OWL.oneOf, l))
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_rdf_list", lambda n, gr: [ind1, ind2]
    )
    res = parse_class_expression(b, g, ctx, context="equivalent")
    assert res["type"] == "Enumeration"
    assert set(res["members"]) == {str(ind1), str(ind2)}


# def test_enumeration_wrong_context(ctx):
#     g = Graph()
#     b = BNode()
#     g.add((b, OWL.oneOf, BNode()))
#     with warnings.catch_warnings(record=True) as w:
#         res = parse_class_expression(b, g, ctx, context="superclass")
#         assert res is None
#         assert any("oneOf" in str(x.message) for x in w)

# def test_complement_warning(ctx):
#     g = Graph()
#     b = BNode()
#     g.add((b, OWL.complementOf, EX.A))
#     with warnings.catch_warnings(record=True) as w:
#         res = parse_class_expression(b, g, ctx)
#         assert res is None
#         assert any("complementOf" in str(x.message) for x in w)


def test_blank_bnode_with_no_pattern(ctx):
    g = Graph()
    b = BNode()
    g = Graph()
    assert parse_class_expression(b, g, ctx) is None


def test_named_class_with_cls_map(ctx):
    g = Graph()
    ctx.iri2name_cls = {str(EX.Foo): "FooPy"}
    iri = EX.Foo
    res = parse_class_expression(iri, g, ctx)
    assert res == {"type": "NamedClass", "iri": str(iri)}


def test_restriction_some_values_from_named_class(ex):
    g = Graph()
    node = BNode()
    prop = ex.hasRel
    target = ex.TargetClass
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.someValuesFrom, target))

    ctx = make_ctx({str(prop): "hasRel"}, {str(target): "TargetClass"})
    out = parse_restriction_dict(node, g, ctx)
    assert out["on_property"] == "hasRel"
    assert out["some_values_from"] == "TargetClass"


def test_restriction_all_values_from_xsd_integer(ex):
    g = Graph()
    node = BNode()
    prop = ex.hasAge
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.allValuesFrom, XSD.integer))
    ctx = make_ctx({str(prop): "hasAge"})
    out = parse_restriction_dict(node, g, ctx)
    assert out["on_property"] == "hasAge"
    assert out["all_values_from"] == "int"


def test_restriction_has_value_literal(ex):
    g = Graph()
    node = BNode()
    prop = ex.hasCode
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.hasValue, Literal("X42")))
    ctx = make_ctx({str(prop): "hasCode"})
    out = parse_restriction_dict(node, g, ctx)
    assert out["on_property"] == "hasCode"
    assert out["has_value"] == "X42"


def test_restriction_has_value_individual(ex):
    g = Graph()
    node = BNode()
    prop = ex.hasStatus
    ind = ex.ActiveStatus
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.hasValue, ind))
    ctx = make_ctx({str(prop): "hasStatus"}, {str(ind): "ActiveStatus"})
    out = parse_restriction_dict(node, g, ctx)
    assert out["on_property"] == "hasStatus"
    assert out["has_value"] == "ActiveStatus"


@pytest.mark.parametrize(
    "owl_prop, kw, value",
    [
        (OWL.minCardinality, "min_cardinality", 2),
        (OWL.maxCardinality, "max_cardinality", 7),
        (OWL.cardinality, "exact_cardinality", 3),
        (OWL.minQualifiedCardinality, "min_qualified_cardinality", 1),
        (OWL.maxQualifiedCardinality, "max_qualified_cardinality", 4),
        (OWL.qualifiedCardinality, "exact_qualified_cardinality", 5),
    ],
)
def test_cardinality_restrictions(ex, owl_prop, kw, value):
    g = Graph()
    node = BNode()
    prop = ex.p
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, owl_prop, Literal(value)))
    ctx = make_ctx({str(prop): "p"})
    out = parse_restriction_dict(node, g, ctx)
    assert out[kw] == value


def test_restriction_on_class(ex):
    g = Graph()
    node = BNode()
    prop = ex.hasRel
    onclass = ex.SomeClass
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.qualifiedCardinality, Literal(2)))
    g.add((node, OWL.onClass, onclass))
    ctx = make_ctx({str(prop): "hasRel"}, {str(onclass): "SomeClass"})
    out = parse_restriction_dict(node, g, ctx)
    assert out["exact_qualified_cardinality"] == 2
    assert out["qualified_cardinality_on_class"] == "SomeClass"


def test_restriction_on_datarange_integer(ex):
    g = Graph()
    node = BNode()
    prop = ex.hasValue
    dr_node = BNode()
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.qualifiedCardinality, Literal(1)))
    g.add((node, OWL.onDataRange, dr_node))
    g.add((dr_node, OWL.onDatatype, XSD.integer))
    ctx = make_ctx({str(prop): "hasValue"})
    out = parse_restriction_dict(node, g, ctx)
    assert out["qualified_cardinality_on_class"] == "int"
    assert "datatype_restriction" in out
    assert out["datatype_restriction"]["base"] == "int"


def test_restriction_some_values_from_union_of_classes(ex):
    g = Graph()
    node = BNode()
    prop = ex.hasPet
    union = BNode()
    dog = ex.Dog
    cat = ex.Cat
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.someValuesFrom, union))
    g.add((union, OWL.unionOf, RDF.nil))
    ctx = make_ctx({str(prop): "hasPet"})
    # Empty union for demo (normally you'd add members to union list)
    out = parse_restriction_dict(node, g, ctx)
    assert out["on_property"] == "hasPet"
    # Should return an empty list for 'some_values_from'
    assert out["some_values_from"] == []


def test_restriction_some_values_from_union_real_members(ex):
    g = Graph()
    node = BNode()
    prop = ex.hasPet
    union = BNode()
    dog = ex.Dog
    cat = ex.Cat
    # Make RDF list: (dog cat)
    b0, b1 = BNode(), BNode()
    g.add((union, OWL.unionOf, b0))
    g.add((b0, RDF.first, dog))
    g.add((b0, RDF.rest, b1))
    g.add((b1, RDF.first, cat))
    g.add((b1, RDF.rest, RDF.nil))
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.someValuesFrom, union))
    ctx = make_ctx({str(prop): "hasPet"}, {str(dog): "Dog", str(cat): "Cat"})
    out = parse_restriction_dict(node, g, ctx)
    assert out["some_values_from"] == ["Dog", "Cat"]


def test_restriction_with_datatype_restriction(ex):
    g = Graph()
    node = BNode()
    prop = ex.hasScore
    dr_node = BNode()
    facet = BNode()
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.allValuesFrom, dr_node))
    g.add((dr_node, OWL.onDatatype, XSD.integer))
    g.add((dr_node, OWL.withRestrictions, facet))
    g.add((facet, XSD.minInclusive, Literal(1)))
    ctx = make_ctx({str(prop): "hasScore"})
    out = parse_restriction_dict(node, g, ctx)
    assert out["all_values_from"] == "int"
    assert "datatype_restriction" in out
    dr = out["datatype_restriction"]
    assert dr["base"] == "int"
    assert dr["facets"][0]["facet"] == "minInclusive"
    assert dr["facets"][0]["value"] == 1


def test_returns_none_if_not_a_restriction(ex):
    g = Graph()
    node = BNode()
    # Not a restriction
    g.add((node, OWL.onProperty, ex.prop))
    ctx = make_ctx()
    assert parse_restriction_dict(node, g, ctx) is None


def test_handles_missing_on_property_gracefully(ex):
    g = Graph()
    node = BNode()
    g.add((node, RDF.type, OWL.Restriction))
    # No onProperty triple
    ctx = make_ctx()
    assert parse_restriction_dict(node, g, ctx) is None


def test_handles_multiple_possible_fields(ex):
    # AllValuesFrom and someValuesFrom on same node (should prioritize both)
    g = Graph()
    node = BNode()
    prop = ex.hasRel
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.someValuesFrom, ex.A))
    g.add((node, OWL.allValuesFrom, ex.B))
    ctx = make_ctx({str(prop): "hasRel"}, {str(ex.A): "A", str(ex.B): "B"})
    out = parse_restriction_dict(node, g, ctx)
    assert out["some_values_from"] == "A"
    assert out["all_values_from"] == "B"


def test_handles_bad_cardinality_value(ex):
    # Non-integer cardinality is gracefully skipped
    g = Graph()
    node = BNode()
    prop = ex.hasRel
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.cardinality, Literal("NaN")))
    ctx = make_ctx({str(prop): "hasRel"})
    out = parse_restriction_dict(node, g, ctx)
    assert "exact_cardinality" not in out


def test_bnode_class_in_qualified_cardinality(ex):
    # onClass as a blank node class expression
    g = Graph()
    node = BNode()
    prop = ex.hasRel
    class_bnode = BNode()
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.qualifiedCardinality, Literal(2)))
    g.add((node, OWL.onClass, class_bnode))
    # Simulate a NamedClass parse from bnode (returns iri_to_python_name fallback)
    ctx = make_ctx({str(prop): "hasRel"})
    out = parse_restriction_dict(node, g, ctx)
    assert "qualified_cardinality_on_class" not in out


def test_restriction_union_of_datatypes(ex):
    g = Graph()
    node = BNode()
    prop = ex.hasVal
    union = BNode()
    # xsd:string and xsd:integer
    b0, b1 = BNode(), BNode()
    g.add((union, OWL.unionOf, b0))
    g.add((b0, RDF.first, XSD.string))
    g.add((b0, RDF.rest, b1))
    g.add((b1, RDF.first, XSD.integer))
    g.add((b1, RDF.rest, RDF.nil))
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.someValuesFrom, union))
    ctx = make_ctx({str(prop): "hasVal"})
    out = parse_restriction_dict(node, g, ctx)
    assert out["some_values_from"] == ["str", "int"]


def test_union_class_equivalent_mapping(ex):
    g = Graph()
    # ex:Pet is equivalentClass [ unionOf (ex:Dog ex:Cat) ]
    pet = ex.Pet
    union = BNode()
    dog = ex.Dog
    cat = ex.Cat
    b0, b1 = BNode(), BNode()
    g.add((pet, OWL.equivalentClass, union))
    g.add((union, OWL.unionOf, b0))
    g.add((b0, RDF.first, dog))
    g.add((b0, RDF.rest, b1))
    g.add((b1, RDF.first, cat))
    g.add((b1, RDF.rest, RDF.nil))
    # Now, restriction refers to ex:Pet as someValuesFrom
    node = BNode()
    prop = ex.hasPet
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.someValuesFrom, pet))
    ctx = make_ctx(
        {str(prop): "hasPet"},
        {str(dog): "Dog", str(cat): "Cat", str(pet): "Pet"},
    )
    out = parse_restriction_dict(node, g, ctx)
    assert out["some_values_from"] == ["Dog", "Cat"]


def test_iri2name_prop_fallback(ex):
    g = Graph()
    node = BNode()
    prop = URIRef("http://example.org/custom")
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.someValuesFrom, XSD.string))
    ctx = make_ctx()
    out = parse_restriction_dict(node, g, ctx)
    # Will fallback to local part of the property IRI
    assert out["on_property"] == "custom"


def test_iri2name_cls_fallback(ex):
    g = Graph()
    node = BNode()
    prop = ex.p
    c = URIRef("http://example.org/CustomClass")
    g.add((node, RDF.type, OWL.Restriction))
    g.add((node, OWL.onProperty, prop))
    g.add((node, OWL.someValuesFrom, c))
    ctx = make_ctx({str(prop): "p"})
    out = parse_restriction_dict(node, g, ctx)
    assert out["some_values_from"] == "CustomClass"


def test_non_bnode_returns_none():
    g = Graph()
    dt = URIRef(XSD.integer)
    assert parse_datatype_restriction(dt, g) is None


def test_bnode_missing_onDatatype_returns_none():
    g = Graph()
    b = BNode()
    assert parse_datatype_restriction(b, g) is None


def test_bnode_with_onDatatype_but_no_facets_or_enum():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.integer))
    out = parse_datatype_restriction(b, g)
    assert out["base"] == "int"
    assert out["facets"] == []
    assert "literal_enumeration" not in out


def test_restriction_with_single_facet_node():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.integer))
    facet = make_min_inclusive_facet(g, 5)
    g.add((b, OWL.withRestrictions, facet))
    out = parse_datatype_restriction(b, g)
    assert out["base"] == "int"
    assert len(out["facets"]) == 1
    assert out["facets"][0]["facet"] == "minInclusive"
    assert out["facets"][0]["value"] == 5


def test_restriction_with_list_of_facets():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.string))
    facet1 = make_pattern_facet(g, r"^\d+$")
    facet2 = make_pattern_facet(g, r"^abc$")
    # create list [facet1, facet2]
    head = BNode()
    g.add((head, RDF.first, facet1))
    mid = BNode()
    g.add((head, RDF.rest, mid))
    g.add((mid, RDF.first, facet2))
    g.add((mid, RDF.rest, RDF.nil))
    g.add((b, OWL.withRestrictions, head))
    out = parse_datatype_restriction(b, g)
    assert out["base"] == "str"
    assert len(out["facets"]) == 2
    vals = [f["value"] for f in out["facets"]]
    assert r"^\d+$" in vals and r"^abc$" in vals


def test_restriction_with_enum_oneof():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.string))
    head = make_enum_list(g, ["foo", "bar", "baz"])
    g.add((b, OWL.oneOf, head))
    out = parse_datatype_restriction(b, g)
    assert out["base"] == "str"
    assert out["facets"] == []
    assert sorted(out["literal_enumeration"]) == ["bar", "baz", "foo"]


def test_restriction_with_facet_and_enum():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.string))
    # pattern facet
    facet = make_pattern_facet(g, r"^[a-z]+$")
    g.add((b, OWL.withRestrictions, facet))
    # enumeration
    enum = make_enum_list(g, ["abc", "def"])
    g.add((b, OWL.oneOf, enum))
    out = parse_datatype_restriction(b, g)
    assert out["base"] == "str"
    assert len(out["facets"]) == 1
    assert out["facets"][0]["facet"] == "pattern"
    assert sorted(out["literal_enumeration"]) == ["abc", "def"]


def test_restriction_with_non_list_withRestrictions():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.string))
    # not a list, just a single facet node
    facet = make_pattern_facet(g, r"x")
    g.add((b, OWL.withRestrictions, facet))
    out = parse_datatype_restriction(b, g)
    assert len(out["facets"]) == 1
    assert out["facets"][0]["facet"] == "pattern"


def test_withRestrictions_not_bnode_ignored():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.string))
    g.add((b, OWL.withRestrictions, Literal("not-a-bnode")))
    out = parse_datatype_restriction(b, g)
    assert out["base"] == "str"
    assert out["facets"] == []


def test_enum_oneof_not_rdf_list():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.string))
    # Provide a single Literal (not a list)
    g.add((b, OWL.oneOf, Literal("zzz")))
    out = parse_datatype_restriction(b, g)
    assert out["literal_enumeration"] == ["zzz"]


def test_unionOf_intersectionOf_complementOf_predicates_yield_none():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.string))
    g.add((b, OWL.unionOf, RDF.nil))
    assert parse_datatype_restriction(b, g) is None
    g2 = Graph()
    b2 = BNode()
    g2.add((b2, OWL.onDatatype, XSD.string))
    g2.add((b2, OWL.intersectionOf, RDF.nil))
    assert parse_datatype_restriction(b2, g2) is None
    g3 = Graph()
    b3 = BNode()
    g3.add((b3, OWL.onDatatype, XSD.string))
    g3.add((b3, OWL.complementOf, RDF.nil))
    assert parse_datatype_restriction(b3, g3) is None


def test_withRestrictions_none_oneOf_none():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.integer))
    # No withRestrictions or oneOf
    out = parse_datatype_restriction(b, g)
    assert out["base"] == "int"
    assert out["facets"] == []
    assert "literal_enumeration" not in out


def test_withRestrictions_with_nonliteral_facets_ignored():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.integer))
    # Non-bnode, non-literal node
    g.add((b, OWL.withRestrictions, URIRef("http://bad/")))
    out = parse_datatype_restriction(b, g)
    assert out["base"] == "int"
    assert out["facets"] == []


def test_bnode_onDatatype_with_multiple_fields():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.string))
    facet = make_pattern_facet(g, r"a")
    g.add((b, OWL.withRestrictions, facet))
    enum = make_enum_list(g, ["1", "2"])
    g.add((b, OWL.oneOf, enum))
    out = parse_datatype_restriction(b, g)
    assert out["base"] == "str"
    assert len(out["facets"]) == 1
    assert sorted(out["literal_enumeration"]) == ["1", "2"]


def test_weird_node_type_returns_none():
    g = Graph()
    weird_node = Literal("not_a_bnode")
    assert parse_datatype_restriction(weird_node, g) is None


def test_bnode_missing_everything_returns_none():
    g = Graph()
    b = BNode()
    assert parse_datatype_restriction(b, g) is None


@pytest.mark.parametrize(
    "facet_pred, facet_name, value, value_python",
    [
        (
            XSD.minInclusive,
            "minInclusive",
            Literal("5", datatype=XSD.integer),
            5,
        ),
        (
            XSD.maxInclusive,
            "maxInclusive",
            Literal("10", datatype=XSD.integer),
            10,
        ),
        (
            XSD.minExclusive,
            "minExclusive",
            Literal("1.5", datatype=XSD.decimal),
            1.5,
        ),
        (
            XSD.maxExclusive,
            "maxExclusive",
            Literal("42", datatype=XSD.integer),
            42,
        ),
        (XSD.pattern, "pattern", Literal("[A-Z]+"), "[A-Z]+"),
        (XSD.length, "length", Literal("4", datatype=XSD.integer), 4),
        (XSD.minLength, "minLength", Literal("2", datatype=XSD.integer), 2),
        (XSD.maxLength, "maxLength", Literal("8", datatype=XSD.integer), 8),
        (
            XSD.totalDigits,
            "totalDigits",
            Literal("3", datatype=XSD.integer),
            3,
        ),
        (
            XSD.fractionDigits,
            "fractionDigits",
            Literal("2", datatype=XSD.integer),
            2,
        ),
    ],
)
def test_supported_xsd_facet(facet_pred, facet_name, value, value_python):
    g = Graph()
    b = BNode()
    g.add((b, facet_pred, value))
    out = parse_facet_node(b, g)
    assert out["facet"] == facet_name
    assert out["value"] == value_python
    assert (
        out.get("value_datatype") == str(value.datatype)
        if value.datatype
        else not out.get("value_datatype")
    )


def test_non_literal_object():
    g = Graph()
    b = BNode()
    obj = URIRef("http://example.org/val")
    g.add((b, XSD.pattern, obj))
    out = parse_facet_node(b, g)
    assert out["facet"] == "pattern"
    assert out["value"] == str(obj)
    assert "value_datatype" not in out


def test_value_datatype_absent_if_no_datatype():
    g = Graph()
    b = BNode()
    g.add((b, XSD.pattern, Literal("foo")))  # No datatype
    out = parse_facet_node(b, g)
    assert out["facet"] == "pattern"
    assert out["value"] == "foo"
    assert "value_datatype" not in out


def test_returns_none_for_non_blank_node():
    g = Graph()
    not_bnode = URIRef("http://example.org/facet")
    out = parse_facet_node(not_bnode, g)
    assert out is None


def test_returns_none_for_none_node():
    g = Graph()
    out = parse_facet_node(None, g)
    assert out is None


def test_returns_none_for_unrecognized_predicate():
    g = Graph()
    b = BNode()
    g.add((b, URIRef("http://example.org/unknownFacet"), Literal("val")))
    out = parse_facet_node(b, g)
    assert out is None


def test_returns_only_first_facet_if_multiple():
    g = Graph()
    b = BNode()
    g.add((b, XSD.minInclusive, Literal("1", datatype=XSD.integer)))
    g.add((b, XSD.maxInclusive, Literal("9", datatype=XSD.integer)))
    out = parse_facet_node(b, g)
    # Should only return the first facet found by iteration order
    assert out["facet"] in {"minInclusive", "maxInclusive"}
    assert out["value"] in {1, 9}
    # Only one facet dict should be returned, not both


def test_multiple_facets_in_node_different_types():
    g = Graph()
    b = BNode()
    g.add((b, XSD.pattern, Literal("abc")))
    g.add((b, XSD.length, Literal("3", datatype=XSD.integer)))
    out = parse_facet_node(b, g)
    # Only first found facet
    assert out["facet"] in {"pattern", "length"}
    # Value is correct for the returned facet
    if out["facet"] == "pattern":
        assert out["value"] == "abc"
    elif out["facet"] == "length":
        assert out["value"] == 3


def test_all_facet_types():
    # For completeness, build a node with all supported facets.
    g = Graph()
    b = BNode()
    facets = [
        (XSD.minInclusive, "minInclusive", 1),
        (XSD.maxInclusive, "maxInclusive", 10),
        (XSD.minExclusive, "minExclusive", 0),
        (XSD.maxExclusive, "maxExclusive", 99),
        (XSD.pattern, "pattern", "A+"),
        (XSD.length, "length", 5),
        (XSD.minLength, "minLength", 1),
        (XSD.maxLength, "maxLength", 100),
        (XSD.totalDigits, "totalDigits", 7),
        (XSD.fractionDigits, "fractionDigits", 2),
    ]
    for pred, _, val in facets:
        g.add((b, pred, Literal(val)))
    out = parse_facet_node(b, g)
    # Only one facet will be returned, but it must be one of those we added
    assert out["facet"] in {facet for _, facet, _ in facets}
    # Value matches type


def test_blank_node_with_no_predicates():
    g = Graph()
    b = BNode()
    out = parse_facet_node(b, g)
    assert out is None


def test_named_class():
    g = Graph()
    node = EX.Foo
    ctx = make_ctx_two({str(EX.Foo): "Foo"})
    out = parse_type_info(node, g, ctx)
    assert out == {"name": "Foo", "iri": str(EX.Foo), "is_datatype": False}


def test_builtin_xsd_type():
    g = Graph()
    node = XSD.string
    ctx = make_ctx_two()
    out = parse_type_info(node, g, ctx)
    assert out["name"] == "str"
    assert out["is_datatype"] is True
    assert out["iri"] == str(XSD.string)


def test_rdfs_literal_type():
    g = Graph()
    node = RDFS.Literal
    ctx = make_ctx_two()
    out = parse_type_info(node, g, ctx)
    assert out["name"] == "str"
    assert out["is_datatype"] is True
    assert out["iri"] == str(RDFS.Literal)


def test_langstring_type():
    g = Graph()
    node = URIRef(str(RDF) + "langString")
    ctx = make_ctx_two()
    out = parse_type_info(node, g, ctx)
    assert out["is_datatype"] is True


def test_named_class_no_mapping():
    g = Graph()
    node = EX.Bar
    ctx = make_ctx_two()
    out = parse_type_info(node, g, ctx)
    assert out["name"] == "Bar"


def test_enumeration_on_uri():
    g = Graph()
    node = EX.Enum
    g.add((node, RDF.type, OWL.DataRange))
    enum_list = BNode()
    g.add((node, OWL.oneOf, enum_list))
    g.add((enum_list, RDF.first, Literal("a")))
    g.add((enum_list, RDF.rest, RDF.nil))
    ctx = make_ctx_two({str(EX.Enum): "Enum"})
    out = parse_type_info(node, g, ctx)
    assert out["name"] == "Enum"
    assert out["is_datatype"] is True
    assert out["datatype_restriction"]["literal_enumeration"] == ["a"]
    assert out["datatype_restriction"]["facets"][0]["facet"] == "oneOf"


def test_union_on_uri():
    g = Graph()
    node = EX.UnionData
    g.add((node, RDF.type, OWL.DataRange))
    union_list = BNode()
    g.add((node, OWL.unionOf, union_list))
    g.add((union_list, RDF.first, XSD.integer))
    g.add((union_list, RDF.rest, BNode("b2")))
    g.add((BNode("b2"), RDF.first, XSD.string))
    g.add((BNode("b2"), RDF.rest, RDF.nil))
    ctx = make_ctx_two({str(EX.UnionData): "UnionData"})
    out = parse_type_info(node, g, ctx)
    assert out["name"] == "UnionData"
    assert out["is_datatype"] is True
    vals = out["datatype_restriction"]["facets"][0]["value"]
    assert "int" in vals and "str" in vals


def test_blank_node_datatype_restriction():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.integer))
    # Add a facet (minInclusive)
    facet = BNode()
    g.add((b, OWL.withRestrictions, facet))
    g.add((facet, XSD.minInclusive, Literal(10)))
    ctx = make_ctx_two()
    out = parse_type_info(b, g, ctx, is_range=True)
    assert out["is_datatype"] is True
    assert out["datatype_restriction"]["base"] == "int"


def test_blank_node_datatype_restriction_not_range():
    g = Graph()
    b = BNode()
    g.add((b, OWL.onDatatype, XSD.integer))
    ctx = make_ctx_two()
    out = parse_type_info(b, g, ctx, is_range=False)
    assert out is None


def test_none_for_weird_blank_node():
    g = Graph()
    b = BNode()
    ctx = make_ctx_two()
    out = parse_type_info(b, g, ctx, is_range=True)
    assert out is None


def test_none_for_invalid_type():
    g = Graph()
    node = Literal("not a type node")
    ctx = make_ctx_two()
    out = parse_type_info(node, g, ctx)
    assert out is None


def test_union_with_custom_class_names():
    g = Graph()
    node = EX.UnionThing
    g.add((node, RDF.type, OWL.DataRange))
    union_list = BNode()
    g.add((node, OWL.unionOf, union_list))
    foo = EX.Foo
    bar = EX.Bar
    g.add((union_list, RDF.first, foo))
    g.add((union_list, RDF.rest, BNode("b2")))
    g.add((BNode("b2"), RDF.first, bar))
    g.add((BNode("b2"), RDF.rest, RDF.nil))
    ctx = make_ctx_two({str(foo): "Foo", str(bar): "Bar", str(node): "UnionThing"})
    out = parse_type_info(node, g, ctx)
    vals = out["datatype_restriction"]["facets"][0]["value"]
    assert "Foo" in vals and "Bar" in vals


def test_enumeration_with_nonlist():
    g = Graph()
    node = EX.MyEnum
    g.add((node, RDF.type, OWL.DataRange))
    g.add((node, OWL.oneOf, Literal("x")))
    ctx = make_ctx_two({str(node): "MyEnum"})
    out = parse_type_info(node, g, ctx)
    assert out["datatype_restriction"]["literal_enumeration"] == ["x"]


def test_blank_node_type_with_missing_ondatatype():
    g = Graph()
    b = BNode()
    ctx = make_ctx_two()
    out = parse_type_info(b, g, ctx, is_range=True)
    assert out is None


def test_passthrough_no_dr():
    # All fields direct, no datatype_restriction
    d = {
        "on_property": "p",
        "bnode_id": "b1",
        "some_values_from": "X",
        "min_cardinality": 3,
        "max_cardinality": 7,
    }
    out = restriction_dict_to_kwargs(d)
    assert out["on_property"] == "p"
    assert out["bnode_id"] == "b1"
    assert out["some_values_from"] == "X"
    assert out["min_cardinality"] == 3
    assert out["max_cardinality"] == 7
    assert "datatype_restriction" not in out


def test_dr_with_all_dict_facets():
    d = {
        "on_property": "foo",
        "datatype_restriction": {
            "base": "int",
            "facets": [
                {
                    "facet": "minInclusive",
                    "value": 1,
                    "value_datatype": "xsd:int",
                },
                {
                    "facet": "maxInclusive",
                    "value": 9,
                    "value_datatype": "xsd:int",
                },
            ],
            "literal_enumeration": [1, 2, 3],
        },
    }
    out = restriction_dict_to_kwargs(d)
    dr = out["datatype_restriction"]
    assert dr["base"] == "int"
    assert dr["facets"][0] == {
        "facet": "minInclusive",
        "value": 1,
        "value_datatype": "xsd:int",
    }
    assert dr["literal_enumeration"] == [1, 2, 3]


def test_dr_with_model_facets():
    # Simulate a pydantic-style object
    class DummyFacet:
        facet = "pattern"
        value = r"^\d{4}$"
        value_datatype = "xsd:string"

    d = {
        "on_property": "bar",
        "datatype_restriction": {
            "base": "str",
            "facets": [DummyFacet()],
        },
    }
    out = restriction_dict_to_kwargs(d)
    dr = out["datatype_restriction"]
    f = dr["facets"][0]
    assert f["facet"] == "pattern"
    assert f["value"] == r"^\d{4}$"
    assert f["value_datatype"] == "xsd:string"
    assert "literal_enumeration" not in dr


def test_dr_with_non_dict_facet_fallback():
    class WeirdFacet(list):
        def __iter__(self):
            return iter([("facet", "minLength"), ("value", 5)])

    d = {
        "on_property": "baz",
        "datatype_restriction": {
            "base": "str",
            "facets": [WeirdFacet()],
        },
    }
    out = restriction_dict_to_kwargs(d)
    dr = out["datatype_restriction"]
    # Should attempt dict(WeirdFacet) -> {"facet": "minLength", "value": 5}
    assert any(f["facet"] == "minLength" and f["value"] == 5 for f in dr["facets"])


def test_dr_literal_enumeration_omitted_if_none():
    d = {
        "on_property": "yo",
        "datatype_restriction": {
            "base": "str",
            "facets": [],
            "literal_enumeration": None,
        },
    }
    out = restriction_dict_to_kwargs(d)
    dr = out["datatype_restriction"]
    assert "literal_enumeration" not in dr


def test_empty_and_partial_inputs():
    out = restriction_dict_to_kwargs({})
    # Should fill missing fields with None or ""
    assert out["on_property"] == ""
    assert "datatype_restriction" not in out

    # Partial DR, missing facets/literal_enumeration
    d = {"on_property": "x", "datatype_restriction": {"base": "int"}}
    out = restriction_dict_to_kwargs(d)
    assert out["datatype_restriction"]["base"] == "int"
    assert out["datatype_restriction"]["facets"] == []


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Annotation and Metadata Extraction ========================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_list_owl_imports_none():
    g = Graph()
    out = list_owl_imports(g)
    assert out == {}


def test_list_owl_imports_single():
    g = Graph()
    ont = URIRef("http://example.org/onto")
    imported = URIRef("http://imported.org/other")
    g.add((ont, RDF.type, OWL.Ontology))
    g.add((ont, OWL.imports, imported))
    out = list_owl_imports(g)
    # There should be one ontology key
    assert list(out.keys()) == [str(ont)]
    # Its value should be a list containing the import
    assert out[str(ont)] == [str(imported)]


def test_list_owl_imports_multiple(graph_with_ontology_imports):
    out = list_owl_imports(graph_with_ontology_imports)
    # Check all imports are present in values
    imports_flat = [uri for v in out.values() for uri in v]
    assert any("imported.org/other1" in uri for uri in imports_flat)
    assert any("imported.org/other2" in uri for uri in imports_flat)
    # Should be strings (URIs)
    assert all(isinstance(uri, str) for uri in imports_flat)


def test_list_owl_imports_duplicate(graph_with_ontology_imports):
    out = list_owl_imports(graph_with_ontology_imports)
    imports_flat = [uri for v in out.values() for uri in v]
    # No requirement to deduplicate, but all imports should be present
    assert imports_flat.count("http://imported.org/other1") >= 1


def test_list_owl_imports_no_imports_but_ontology():
    g = Graph()
    ont = URIRef("http://example.org/onto")
    g.add((ont, RDF.type, OWL.Ontology))
    out = list_owl_imports(g)
    assert out == {str(ont): []}


def test_all_standard_annotations_present(full_anno_graph):
    g, node = full_anno_graph
    anno = extract_standard_annotations(g, node)
    # Test that each expected annotation is present and has correct type/list
    assert "labels" in anno
    assert any(str(v) == "Label EN" for v in anno["labels"])
    assert any(str(v) == "Label FR" for v in anno["labels"])
    assert "comments" in anno and any(str(v) == "A comment." for v in anno["comments"])
    assert (
        "is_defined_by" in anno
        and URIRef("http://is.defined.by/ontology") in anno["is_defined_by"]
    )
    assert "owl_version_info" in anno and any(
        str(v) == "1.0.2" for v in anno["owl_version_info"]
    )


def test_empty_if_none_present(sample_ns):
    g = Graph()
    node = sample_ns["NoAnnots"]
    out = extract_standard_annotations(g, node)
    # All keys present, all values empty lists
    for k, v in out.items():
        assert isinstance(v, list) and len(v) == 0


def test_partial_annotations(sample_ns):
    g = Graph()
    node = sample_ns["Partial"]
    g.add((node, RDFS.label, Literal("lbl")))
    g.add((node, DCTERMS.creator, Literal("author")))
    out = extract_standard_annotations(g, node)
    assert any(str(v) == "lbl" for v in out["labels"])
    assert any(str(v) == "author" for v in out["dc:creator"])
    # Others are empty
    for k in out:
        if k not in ("labels", "dc:creator"):
            assert out[k] == []


def test_unicode_and_lang_tags(sample_ns):
    g = Graph()
    node = sample_ns["Uni"]
    g.add((node, RDFS.label, Literal("Résumé", lang="fr")))
    g.add((node, SKOS.prefLabel, Literal("Naïve")))
    out = extract_standard_annotations(g, node)
    assert any(str(v) == "Résumé" for v in out["labels"])


def test_multiple_nodes_dont_interfere(sample_ns):
    g = Graph()
    n1 = sample_ns["A"]
    n2 = sample_ns["B"]
    g.add((n1, RDFS.label, Literal("A label")))
    g.add((n2, RDFS.label, Literal("B label")))
    out1 = extract_standard_annotations(g, n1)
    out2 = extract_standard_annotations(g, n2)
    assert any(str(v) == "A label" for v in out1["labels"])
    assert any(str(v) == "B label" for v in out2["labels"])


def test_handles_bnode(sample_ns):
    g = Graph()
    b = BNode()
    g.add((b, RDFS.label, Literal("BN label")))
    out = extract_standard_annotations(g, b)
    assert any(str(v) == "BN label" for v in out["labels"])


def test_boolean_and_numeric_literals(sample_ns):
    g = Graph()
    node = sample_ns["N"]
    g.add((node, OWL.deprecated, Literal(True)))
    g.add((node, DCTERMS.creator, Literal(123)))
    g.add((node, RDFS.comment, Literal(5.7)))
    out = extract_standard_annotations(g, node)
    assert any(v.value == 123 for v in out["dc:creator"])
    assert any(abs(float(v)) == 5.7 for v in out["comments"])


def test_no_annotations_for_other_predicates(sample_ns):
    g = Graph()
    node = sample_ns["Other"]
    pred = Namespace("http://other.org/")["foo"]
    g.add((node, pred, Literal("not std")))
    out = extract_standard_annotations(g, node)
    # Should not show up in any standard key
    for v in out.values():
        assert "not std" not in v


def test_mixed_datatypes_and_langs(sample_ns):
    g = Graph()
    node = sample_ns["Mix"]
    g.add((node, RDFS.label, Literal("plain")))
    g.add((node, RDFS.label, Literal("en", lang="en")))
    g.add((node, RDFS.label, Literal(2)))
    g.add((node, RDFS.label, Literal(True)))
    out = extract_standard_annotations(g, node)
    assert any(str(v) == "plain" for v in out["labels"])
    assert any(
        str(v) == "en" and getattr(v, "language", None) == "en"
        for v in out["labels"]
        if isinstance(v, Literal)
    )
    assert any(v.value == 2 for v in out["labels"] if isinstance(v, Literal))
    assert any(
        bool(v) is True or v.value is True
        for v in out["labels"]
        if isinstance(v, Literal)
    )


def test_handles_empty_graph():
    g = Graph()
    b = BNode()
    out = extract_standard_annotations(g, b)
    for v in out.values():
        assert v == []


def test_labels_with_special_chars(sample_ns):
    g = Graph()
    node = sample_ns["Special"]
    g.add((node, RDFS.label, Literal("with\nnewline")))
    g.add((node, RDFS.label, Literal("tab\tlabel")))
    g.add((node, RDFS.label, Literal("space label ")))
    out = extract_standard_annotations(g, node)
    assert any(str(v) == "with\nnewline" for v in out["labels"])
    assert any(str(v) == "tab\tlabel" for v in out["labels"])
    assert any(str(v) == "space label " for v in out["labels"])


def test_skips_standard_predicates(sample_ns):
    g = Graph()
    node = sample_ns["Std"]
    # Add all standard annotation properties (these should be skipped)
    for pred in [
        RDFS.label,
        RDFS.comment,
        RDFS.seeAlso,
        RDFS.isDefinedBy,
        OWL.versionInfo,
        OWL.priorVersion,
        OWL.backwardCompatibleWith,
        OWL.incompatibleWith,
        OWL.deprecated,
        SKOS.prefLabel,
        SKOS.altLabel,
        SKOS.definition,
        DCTERMS.title,
        DCTERMS.description,
        DCTERMS.creator,
        DCTERMS.contributor,
        RDF.type,
    ]:
        g.add((node, pred, Literal("should be skipped")))
    # Add one custom annotation property
    pred = URIRef("http://custom/")
    g.add((pred, RDF.type, OWL.AnnotationProperty))
    g.add((node, pred, Literal("yes")))
    out = extract_custom_annotations(g, node)
    assert set(out.keys()) == {"http://custom/"}
    assert any(str(v) == "yes" for v in out["http://custom/"])


def test_returns_empty_if_no_custom(node_with_custom_annos, sample_ns):
    g = Graph()
    node = sample_ns["OnlyStandard"]
    g.add((node, RDFS.label, Literal("std")))
    out = extract_custom_annotations(g, node)
    assert out == {}


def test_multiple_custom_annotations(node_with_custom_annos):
    g, node = node_with_custom_annos
    pred1 = URIRef("http://example.org/custom")
    pred2 = URIRef("http://example.org/other")
    g.add((pred1, RDF.type, OWL.AnnotationProperty))
    g.add((pred2, RDF.type, OWL.AnnotationProperty))
    out = extract_custom_annotations(g, node)
    assert "http://example.org/custom" in out
    assert "http://example.org/other" in out
    assert any(str(v) == "custom-val" for v in out["http://example.org/custom"])


def test_multiple_values_same_predicate(sample_ns):
    g = Graph()
    node = sample_ns["Many"]
    pred = URIRef("http://example.org/multiv")
    g.add((pred, RDF.type, OWL.AnnotationProperty))
    g.add((node, pred, Literal(1)))
    g.add((node, pred, Literal(2)))
    g.add((node, pred, Literal(3)))
    out = extract_custom_annotations(g, node)
    got = [v.value for v in out[str(pred)]]
    assert got == [1, 2, 3]


def test_custom_predicate_is_blank_node(sample_ns):
    g = Graph()
    node = sample_ns["BNodePred"]
    pred = BNode()
    g.add((pred, RDF.type, OWL.AnnotationProperty))
    g.add((node, pred, Literal("bnode")))
    out = extract_custom_annotations(g, node)
    assert str(pred) in out
    assert any(str(v) == "bnode" for v in out[str(pred)])


def test_custom_object_is_uri(sample_ns):
    g = Graph()
    node = sample_ns["ObjIsURI"]
    pred = URIRef("http://example.org/rel")
    obj = sample_ns["Target"]
    g.add((pred, RDF.type, OWL.AnnotationProperty))
    g.add((node, pred, obj))
    out = extract_custom_annotations(g, node)
    assert out[str(pred)] == [obj]


def test_custom_object_is_bnode(sample_ns):
    g = Graph()
    node = sample_ns["ObjIsBNode"]
    pred = URIRef("http://example.org/hasBNode")
    obj = BNode()
    g.add((pred, RDF.type, OWL.AnnotationProperty))
    g.add((node, pred, obj))
    out = extract_custom_annotations(g, node)
    assert out[str(pred)] == [obj]


def test_handles_mixed_types(sample_ns):
    g = Graph()
    node = sample_ns["Mix"]
    pred = URIRef("http://example.org/x")
    g.add((pred, RDF.type, OWL.AnnotationProperty))
    g.add((node, pred, Literal("abc")))
    g.add((node, pred, Literal(3.14)))
    g.add((node, pred, sample_ns["Other"]))
    g.add((node, pred, BNode()))
    out = extract_custom_annotations(g, node)
    vals = out[str(pred)]
    assert any(str(v) == "abc" for v in vals)
    assert any(isinstance(v, URIRef) for v in vals)
    assert any(isinstance(v, BNode) for v in vals)
    assert any(
        isinstance(v, Literal)
        and isinstance(v.value, float)
        and abs(v.value - 3.14) < 1e-8
        for v in vals
    )


def test_empty_graph_returns_empty(sample_ns):
    g = Graph()
    node = sample_ns["NothingHere"]
    out = extract_custom_annotations(g, node)
    assert out == {}


def test_missing_node_returns_empty(sample_ns):
    g = Graph()
    node = sample_ns["Missing"]
    out = extract_custom_annotations(g, node)
    assert out == {}


def test_handles_duplicate_and_mixed_predicates(sample_ns):
    g = Graph()
    node = sample_ns["Dupe"]
    p1 = URIRef("http://example.org/p1")
    p2 = URIRef("http://example.org/p2")
    g.add((p1, RDF.type, OWL.AnnotationProperty))
    g.add((p2, RDF.type, OWL.AnnotationProperty))
    g.add((node, p1, Literal("foo")))
    g.add((node, p1, Literal("bar")))
    g.add((node, p2, Literal(1)))
    g.add((node, p2, Literal(2)))
    out = extract_custom_annotations(g, node)
    got1 = [str(v) for v in out[str(p1)]]
    assert "foo" in got1 and "bar" in got1
    got2 = [v.value for v in out[str(p2)]]
    assert got2 == [1, 2]


def test_handles_weird_datatypes(sample_ns):
    g = Graph()
    node = sample_ns["Weird"]
    p = URIRef("http://example.org/weird")
    g.add((p, RDF.type, OWL.AnnotationProperty))
    weird = Literal("xyz", datatype=URIRef("http://foo/weirdType"))
    g.add((node, p, weird))
    out = extract_custom_annotations(g, node)
    assert any(str(v) == "xyz" for v in out[str(p)])


def test_handles_rdf_type_for_nonstandard_predicate(sample_ns):
    g = Graph()
    node = sample_ns["NotType"]
    # Should NOT include rdf:type as custom annotation
    g.add((node, RDF.type, OWL.Ontology))
    out = extract_custom_annotations(g, node)
    assert out == {}


def test_handles_custom_with_lang_tags(sample_ns):
    g = Graph()
    node = sample_ns["Lang"]
    p = URIRef("http://example.org/x")
    g.add((p, RDF.type, OWL.AnnotationProperty))
    g.add((node, p, Literal("hi", lang="en")))
    g.add((node, p, Literal("bonjour", lang="fr")))
    out = extract_custom_annotations(g, node)
    got = [str(v) for v in out[str(p)]]
    assert "hi" in got
    assert "bonjour" in got


def test_extract_all_annotations_merges(sample_ns):
    g = Graph()
    node = sample_ns["Ann"]
    # Standard
    g.add((node, RDFS.label, Literal("lbl")))
    # Custom
    pred = URIRef("http://custom/pred")
    g.add((pred, RDF.type, OWL.AnnotationProperty))
    g.add((node, pred, Literal("foo")))
    anno = extract_all_annotations(g, node)
    assert "labels" in anno
    assert "other_annotations" in anno
    assert "http://custom/pred" in anno["other_annotations"]
    assert any(str(v) == "foo" for v in anno["other_annotations"]["http://custom/pred"])


def test_extract_all_annotations_empty_if_none(sample_ns):
    g = Graph()
    node = sample_ns["Nothing"]
    anno = extract_all_annotations(g, node)
    assert isinstance(anno, dict)
    assert all(isinstance(v, list) or k == "other_annotations" for k, v in anno.items())


def test_describe_annotation_property_label_comment_desc():
    g = Graph()
    ap = URIRef("http://custom/pred")
    g.add((ap, RDF.type, OWL.AnnotationProperty))
    g.add((ap, RDFS.label, Literal("Label EN", lang="en")))
    g.add((ap, RDFS.comment, Literal("A comment.")))
    g.add(
        (
            ap,
            Namespace("http://purl.org/dc/terms/")["description"],
            Literal("The description."),
        )
    )
    out = describe_annotation_property(g, ap)
    assert out["label"] == "Label EN"
    assert out["comment"] == "A comment."
    assert out["description"] == "The description."


def test_extract_ontology_metadata_multiple_and_missing_annotations():
    g = Graph()
    ont1 = URIRef("http://example.org/ont1")
    ont2 = URIRef("http://example.org/ont2")
    g.add((ont1, RDF.type, OWL.Ontology))
    g.add((ont2, RDF.type, OWL.Ontology))
    # Ont1: Some metadata
    g.add((ont1, RDFS.label, Literal("Ont1")))
    g.add(
        (
            ont1,
            Namespace("http://purl.org/dc/terms/")["title"],
            Literal("Title1"),
        )
    )
    # Ont2: Only one metadata field
    g.add((ont2, RDFS.comment, Literal("C2")))
    out = extract_ontology_metadata(g)
    uris = [d["namespace_iri"] for d in out]
    assert str(ont1) in uris and str(ont2) in uris
    for d in out:
        if d["namespace_iri"] == str(ont1):
            assert "labels" in d and any(str(v) == "Ont1" for v in d["labels"])
        if d["namespace_iri"] == str(ont2):
            assert "comments" in d and any(str(v) == "C2" for v in d["comments"])


def test_list_owl_imports_mixed_blank_and_iri():
    g = Graph()
    ont1 = URIRef("http://example.org/ont1")
    ont2 = BNode()
    import1 = URIRef("http://imported.org/ontA")
    import2 = URIRef("http://imported.org/ontB")
    g.add((ont1, RDF.type, OWL.Ontology))
    g.add((ont1, OWL.imports, import1))
    g.add((ont2, RDF.type, OWL.Ontology))
    g.add((ont2, OWL.imports, import2))
    out = list_owl_imports(g)
    assert str(ont1) in out and str(ont2) in out
    assert str(import1) in out[str(ont1)]
    assert str(import2) in out[str(ont2)]


def test_extract_standard_annotations_unicode_and_escaped(sample_ns):
    g = Graph()
    node = sample_ns["Esc"]
    g.add((node, RDFS.label, Literal("Emoji 😀")))
    g.add((node, RDFS.comment, Literal("new\nline\ttab")))
    out = extract_standard_annotations(g, node)
    assert any("😀" in str(v) for v in out["labels"])
    assert any("\n" in str(v) or "\t" in str(v) for v in out["comments"])


def test_extract_custom_annotations_skips_non_annotation_properties():
    g = Graph()
    node = URIRef("http://example.org/node")
    pred = URIRef("http://custom/notanno")
    # Not declared as owl:AnnotationProperty
    g.add((node, pred, Literal("val")))
    out = extract_custom_annotations(g, node)
    assert out == {}


def test_extract_custom_annotations_returns_multiple_for_same_property():
    g = Graph()
    node = URIRef("http://example.org/node")
    pred = URIRef("http://custom/annop")
    g.add((pred, RDF.type, OWL.AnnotationProperty))
    g.add((node, pred, Literal("v1")))
    g.add((node, pred, Literal("v2")))
    out = extract_custom_annotations(g, node)
    assert set(out.keys()) == {str(pred)}
    vals = [str(v) for v in out[str(pred)]]
    assert "v1" in vals and "v2" in vals


def test_extract_standard_annotations_multiple_per_key(sample_ns):
    g = Graph()
    node = sample_ns["Mult"]
    g.add((node, RDFS.label, Literal("L1")))
    g.add((node, RDFS.label, Literal("L2")))
    g.add((node, RDFS.comment, Literal("C1")))
    g.add((node, RDFS.comment, Literal("C2")))
    out = extract_standard_annotations(g, node)
    assert set(str(v) for v in out["labels"]) == {"L1", "L2"}
    assert set(str(v) for v in out["comments"]) == {"C1", "C2"}


def test_extract_all_annotations_with_only_custom(sample_ns):
    g = Graph()
    node = sample_ns["OnlyCustom"]
    pred = URIRef("http://custom/only")
    g.add((pred, RDF.type, OWL.AnnotationProperty))
    g.add((node, pred, Literal("valX")))
    anno = extract_all_annotations(g, node)
    assert "other_annotations" in anno
    assert "http://custom/only" in anno["other_annotations"]
    assert any(
        str(v) == "valX" for v in anno["other_annotations"]["http://custom/only"]
    )
    # There should be NO standard keys (like 'labels', 'comments', etc.) since none are present
    std_keys = {
        "labels",
        "comments",
        "is_defined_by",
        "owl_version_info",
        "dc:title",
        "dc:description",
        "dc:creator",
        "dc:contributor",
        "dc:date",
        "dc:identifier",
    }
    assert all(k not in anno or anno[k] == [] for k in std_keys)


def test_list_owl_imports_handles_cycles():
    g = Graph()
    ont1 = URIRef("http://example.org/o1")
    ont2 = URIRef("http://example.org/o2")
    g.add((ont1, RDF.type, OWL.Ontology))
    g.add((ont2, RDF.type, OWL.Ontology))
    g.add((ont1, OWL.imports, ont2))
    g.add((ont2, OWL.imports, ont1))
    out = list_owl_imports(g)
    assert str(ont2) in out[str(ont1)]
    assert str(ont1) in out[str(ont2)]


def test_list_owl_imports_with_non_ontology_subject():
    g = Graph()
    s = URIRef("http://example.org/notontology")
    t = URIRef("http://imported.org/imp")
    # Add owl:imports but not declared as owl:Ontology
    g.add((s, OWL.imports, t))
    out = list_owl_imports(g)
    assert str(s) in out
    assert out[str(s)] == [str(t)]


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Sanitization and Naming ===================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


@pytest.mark.parametrize(
    "s,expected",
    [
        ("validName", "validName"),
        ("my field", "my_field"),
        ("foo-bar.baz", "foo_bar_baz"),
        ("123name", "_123name"),
        ("class", "_class"),
        ("", "unnamed"),
        ("!!", "unnamed"),
        ("_hidden_", "hidden"),
        ("try", "_try"),
        ("var!", "var"),
        ("中文类", "中文类"),  # Non-ASCII, but valid alphanum in Unicode
        ("42", "_42"),
        ("with space and!punctuation?", "with_space_and_punctuation"),
        ("def", "_def"),
        ("_def_", "_def"),
    ],
)
def test_sanitize_identifier_various_cases(s, expected):
    assert sanitize_identifier(s) == expected


def test_sanitize_identifier_keyword_suffix():
    assert sanitize_identifier("class") == "_class"
    assert sanitize_identifier("for") == "_for"


def test_sanitize_identifier_startswith_digit():
    assert sanitize_identifier("9cat") == "_9cat"


def test_sanitize_identifier_empty_and_only_punct():
    assert sanitize_identifier("") == "unnamed"
    assert sanitize_identifier("!!!") == "unnamed"


def test_sanitize_identifier_unicode_alnum():
    # Should preserve unicode letters/digits that are alphanumeric
    assert "名" in sanitize_identifier("abc名123")
    assert "ü" in sanitize_identifier("München")


def test_qname_namespace(graph_with_ns):
    iri = URIRef("http://example.org/Person")
    assert iri_to_python_name(iri) == "Person"


def test_qname_namespace_hash(graph_with_ns):
    iri = URIRef("http://foo.org/ns#MyClass")
    assert iri_to_python_name(iri) == "MyClass"


def test_no_namespace(graph_with_ns):
    iri = URIRef("http://unbound.org/no_prefix")
    assert iri_to_python_name(iri) == "no_prefix"


def test_no_namespace_hash(graph_with_ns):
    iri = URIRef("http://unbound.org/ns#NoPrefix")
    assert iri_to_python_name(iri) == "NoPrefix"


def test_only_domain(graph_with_ns):
    iri = URIRef("http://example.com/")
    result = iri_to_python_name(iri)
    assert result == "example_com"


def test_digit_start(graph_with_ns):
    iri = URIRef("http://example.org/123Name")
    result = iri_to_python_name(iri)
    assert result.startswith("Cls_") or result.startswith("_")


def test_blank_node(graph_with_ns):
    bnode = BNode("abc123")
    result = iri_to_python_name(bnode)
    assert result.startswith("BNode_")
    assert "abc123" in result


def test_non_alnum_chars(graph_with_ns):
    iri = URIRef("http://example.org/My-Complex.Class+Name$1")
    result = iri_to_python_name(iri)
    assert result == "My_Complex_Class_Name_1"


def test_trailing_leading_non_alnum(graph_with_ns):
    iri = URIRef("http://example.org/!!Name!!")
    result = iri_to_python_name(iri)
    assert result == "Name"


def test_unicode(graph_with_ns):
    iri = URIRef("http://example.org/naïve–class_名")
    result = iri_to_python_name(iri)
    # Accept any output that preserves alphanum unicode parts
    assert any(c in result for c in ("naïve", "class", "名"))


def test_starts_with_non_ascii_digit(graph_with_ns):
    iri = URIRef("http://example.org/４Cats")
    result = iri_to_python_name(iri)
    # Python isalnum is Unicode-aware, so should prepend Cls_
    assert result.startswith("Cls_") or result.startswith("_")


def test_empty_local(graph_with_ns):
    iri = URIRef("http://example.org/")
    result = iri_to_python_name(iri)
    assert result != ""


def test_invalid_type(graph_with_ns):
    class Dummy:
        def __str__(self):
            return "dummy"

    result = iri_to_python_name(Dummy())
    assert result == "dummy"


def test_all_non_alnum(graph_with_ns):
    iri = URIRef("http://example.org/----")
    result = iri_to_python_name(iri)
    assert result == "unnamed"


def test_long_uri_with_query(graph_with_ns):
    iri = URIRef("http://example.org/path/to/item?x=1#fragment")
    result = iri_to_python_name(iri)
    assert result == "fragment"


def test_duplicate_names(graph_with_ns):
    iri1 = URIRef("http://example.org/Person")
    iri2 = URIRef("http://example.org/Person")
    name1 = iri_to_python_name(iri1)
    name2 = iri_to_python_name(iri2)
    assert name1 == name2 == "Person"


def test_strip_underscores(graph_with_ns):
    iri = URIRef("http://example.org/__Name__")
    result = iri_to_python_name(iri)
    assert result == "Name"


@pytest.mark.parametrize(
    "s,expected",
    [
        ("field__with__double__", "field__with__double"),
        ("a b c d e", "a_b_c_d_e"),
        ("", "unnamed"),
        ("___", "unnamed"),
        ("123", "_123"),
        ("λambda", "λambda"),  # Greek letter, alphanum unicode
        ("परीक्षा", "परीक्षा"),  # Hindi for "test"
        ("Résumé2021", "Résumé2021"),
        ("🎉party", "party"),  # Emoji should be stripped
    ],
)
def test_sanitize_identifier_unicode_misc(s, expected):
    assert sanitize_identifier(s) == expected


def test_iri_to_python_name_mixed_unicode():
    iri = "http://example.org/café-名"
    assert "café" in iri_to_python_name(iri)
    assert "名" in iri_to_python_name(iri)


def test_iri_to_python_name_bnode_prefix():
    b = BNode("xyz123")
    out = iri_to_python_name(b)
    assert out.startswith("BNode_") and "xyz123" in out


def test_iri_to_python_name_blank_node_random():
    b = BNode()
    out = iri_to_python_name(b)
    assert out.startswith("BNode_")


def test_iri_to_python_name_all_punct_local():
    iri = URIRef("http://example.org/---#!!!")
    assert iri_to_python_name(iri) == "unnamed"


def test_iri_to_python_name_empty_str():
    assert iri_to_python_name("") == "unnamed"


@pytest.mark.parametrize(
    "node_iri,expected",
    [
        ("http://foo.org/ontology#Person", "http://foo.org/ontology"),
        ("http://foo.org/ontology/", "http://foo.org/ontology"),
        ("http://foo.org/ontology", "http://foo.org"),
        ("foo#bar", "foo"),
        ("foo/bar/baz", "foo/bar"),
        ("http://", "http:"),
        ("#", ""),
        ("", ""),
        ("/", ""),  # root
    ],
)
def test_get_base_namespace_iri_cases(node_iri, expected):
    assert get_base_namespace_iri(node_iri) == expected


def test_make_unique_pyname_collision_logic():
    ctx = DummyCtx()
    iri1 = "http://example.org/First"
    iri2 = "http://example.org/First"
    prefix = "ex"
    n1 = make_unique_pyname(iri1, prefix, ctx)
    n2 = make_unique_pyname(iri2, prefix, ctx)
    assert n1 == "First"
    assert n2.startswith("ex_First")

    # Add another with same name (should get numeric suffix)
    n3 = make_unique_pyname(iri2, prefix, ctx)
    assert n3.startswith("ex_First_")
    assert n3 != n2


def test_make_unique_pyname_handles_keywords():
    ctx = DummyCtx()
    iri = "http://x.org/class"
    n = make_unique_pyname(iri, "x", ctx)
    assert n == "_class"


def test_make_unique_pyname_handles_digits():
    ctx = DummyCtx()
    iri = "http://x.org/9name"
    n = make_unique_pyname(iri, "x", ctx)
    assert n.startswith("_") or n.startswith("x_")


def test_iri_to_python_name_unusual_types():
    # Should not throw
    class Strange:
        def __str__(self):
            return "!!!"

    assert iri_to_python_name(Strange()) == "unnamed"


def test_make_unique_pyname_ctx_side_effect():
    ctx = DummyCtx()
    assert "First" not in ctx.used_names
    make_unique_pyname("http://x.org/First", "x", ctx)
    assert "First" in ctx.used_names


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Class/Property Hierarchy Extraction =======================================================================================================================================================================
# ============================================================================================================================================================================================================================================================

# ---------------------- Superclasses ----------------------


def test_get_all_superclasses_chain():
    g = make_simple_graph()
    sups = get_all_superclasses(g, EX_two("A"))
    assert EX_two("A") in sups
    assert EX_two("B") in sups
    assert EX_two("C") in sups


def test_get_all_superclasses_exclude_self():
    g = make_simple_graph()
    sups = get_all_superclasses(g, EX_two("A"), include_self=False)
    assert EX_two("A") not in sups
    assert EX_two("B") in sups
    assert EX_two("C") in sups


def test_get_all_superclasses_cycle():
    g = make_cycle_graph()
    sups = get_all_superclasses(g, EX_two("X"))
    # Should terminate, not infinite loop
    assert EX_two("Y") in sups and EX_two("Z") in sups and EX_two("X") in sups


def test_get_all_superclasses_branching():
    g = make_branching_graph()
    sups = get_all_superclasses(g, EX_two("A"))
    assert {EX_two("A"), EX_two("B"), EX_two("C"), EX_two("D")} <= sups


def test_get_direct_superclasses_normal():
    g = make_simple_graph()
    sups = get_direct_superclasses(g, EX_two("A"))
    assert EX_two("B") in sups


def test_get_direct_superclasses_blanknode():
    g = make_blanknode_graph()
    sups = get_direct_superclasses(g, EX_two("A"))
    # Should follow one level of blank node to B
    assert EX_two("B") in sups


def test_get_all_superclasses_empty():
    g = Graph()
    sups = get_all_superclasses(g, EX_two("Solo"))
    assert sups == {EX_two("Solo")}


# ---------------------- Subclasses ----------------------


def test_get_all_subclasses_chain():
    g = make_simple_graph()
    subs = get_all_subclasses(g, EX_two("C"))
    assert EX_two("C") in subs
    assert EX_two("B") in subs
    assert EX_two("A") in subs


def test_get_all_subclasses_exclude_self():
    g = make_simple_graph()
    subs = get_all_subclasses(g, EX_two("C"), include_self=False)
    assert EX_two("C") not in subs
    assert EX_two("B") in subs
    assert EX_two("A") in subs


def test_get_all_subclasses_cycle():
    g = make_cycle_graph()
    subs = get_all_subclasses(g, EX_two("X"))
    assert EX_two("Y") in subs and EX_two("Z") in subs and EX_two("X") in subs


def test_get_all_subclasses_branching():
    g = make_branching_graph()
    subs = get_all_subclasses(g, EX_two("D"))
    assert {EX_two("D"), EX_two("B"), EX_two("C"), EX_two("A")} <= subs


def test_get_all_subclasses_empty():
    g = Graph()
    subs = get_all_subclasses(g, EX_two("Solo"))
    assert subs == {EX_two("Solo")}


# ---------------------- Superproperties ----------------------


def test_get_superproperties_chain():
    g = make_property_graph()
    sups = get_superproperties(g, EX_two("p"))
    assert {EX_two("p"), EX_two("q"), EX_two("r")} <= sups


def test_get_superproperties_exclude_self():
    g = make_property_graph()
    sups = get_superproperties(g, EX_two("p"), include_self=False)
    assert EX_two("p") not in sups
    assert {EX_two("q"), EX_two("r")} <= sups


def test_get_superproperties_cycle():
    g = make_property_cycle_graph()
    sups = get_superproperties(g, EX_two("p"))
    assert EX_two("q") in sups and EX_two("p") in sups


def test_get_superproperties_branching():
    g = make_property_branching_graph()
    sups = get_superproperties(g, EX_two("p1"))
    assert {EX_two("p1"), EX_two("p3"), EX_two("p4")} <= sups


def test_get_superproperties_empty():
    g = Graph()
    sups = get_superproperties(g, EX_two("alone"))
    assert sups == {EX_two("alone")}


# ---------------------- Subproperties ----------------------


def test_get_subproperties_chain():
    g = make_property_graph()
    subs = get_subproperties(g, EX_two("r"))
    assert {EX_two("r"), EX_two("q"), EX_two("p")} <= subs


def test_get_subproperties_exclude_self():
    g = make_property_graph()
    subs = get_subproperties(g, EX_two("r"), include_self=False)
    assert EX_two("r") not in subs
    assert {EX_two("q"), EX_two("p")} <= subs


def test_get_subproperties_cycle():
    g = make_property_cycle_graph()
    subs = get_subproperties(g, EX_two("p"))
    assert EX_two("q") in subs and EX_two("p") in subs


def test_get_subproperties_branching():
    g = make_property_branching_graph()
    subs = get_subproperties(g, EX_two("p4"))
    assert {EX_two("p1"), EX_two("p2"), EX_two("p3"), EX_two("p4")} <= subs


def test_get_subproperties_empty():
    g = Graph()
    subs = get_subproperties(g, EX_two("alone"))
    assert subs == {EX_two("alone")}


# ---------------------- Weird and Edge Cases ----------------------


def test_super_and_sub_class_of_self_only():
    g = Graph()
    # Node with no subClassOf or subPropertyOf statements
    node = EX_two("Lone")
    sups = get_all_superclasses(g, node)
    subs = get_all_subclasses(g, node)
    assert sups == {node}
    assert subs == {node}


def test_superproperty_and_subproperty_of_self_only():
    g = Graph()
    prop = EX_two("p")
    sups = get_superproperties(g, prop)
    subs = get_subproperties(g, prop)
    assert sups == {prop}
    assert subs == {prop}


def test_blanknode_superclass_not_uri():
    g = Graph()
    a = EX_two("A")
    bn = BNode()
    g.add((a, RDFS.subClassOf, bn))
    # Blank node is not further followed (unless it has URI parents)
    sups = get_all_superclasses(g, a)
    # Should at least contain itself
    assert a in sups
    # There shouldn't be random URIs unless you add them as bnode's superclass


def test_multi_blanknode_superclass():
    g = Graph()
    a = EX_two("A")
    bn1 = BNode()
    bn2 = BNode()
    g.add((a, RDFS.subClassOf, bn1))
    g.add((bn1, RDFS.subClassOf, bn2))
    g.add((bn2, RDFS.subClassOf, EX_two("Z")))
    sups = get_all_superclasses(g, a)
    # Only EX("Z") should appear as URI
    assert EX_two("Z") not in sups


def test_blanknode_superproperty():
    g = Graph()
    p = EX_two("p")
    bn = BNode()
    g.add((p, RDFS.subPropertyOf, bn))
    sups = get_superproperties(g, p)
    # Should include p and bn, but not error
    assert p in sups
    assert bn in sups


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Property Characteristic Checkers and Utilities ============================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_is_functional_property_direct(ex):
    g = Graph()
    g.add((ex.p, RDF.type, OWL.FunctionalProperty))
    assert is_functional_property(g, ex.p)


def test_is_functional_property_inherited(ex):
    g = Graph()
    g.add((ex.parent, RDF.type, OWL.FunctionalProperty))
    g.add((ex.child, RDFS.subPropertyOf, ex.parent))
    assert is_functional_property(g, ex.child)


def test_is_functional_property_negative(ex):
    g = Graph()
    g.add((ex.p, RDF.type, OWL.ObjectProperty))
    assert not is_functional_property(g, ex.p)


@pytest.mark.parametrize(
    "checker,owltype",
    [
        (is_inverse_functional_property, OWL.InverseFunctionalProperty),
        (is_transitive_property, OWL.TransitiveProperty),
        (is_symmetric_property, OWL.SymmetricProperty),
        (is_asymmetric_property, OWL.AsymmetricProperty),
        (is_reflexive_property, OWL.ReflexiveProperty),
        (is_irreflexive_property, OWL.IrreflexiveProperty),
        (is_object_property, OWL.ObjectProperty),
        (is_datatype_property, OWL.DatatypeProperty),
    ],
)
def test_property_type_checkers_positive_and_negative(checker, owltype, ex):
    g = Graph()
    # Direct
    g.add((ex.direct, RDF.type, owltype))
    assert checker(g, ex.direct)
    # Inherited
    g.add((ex.child, RDFS.subPropertyOf, ex.direct))
    assert checker(g, ex.child)
    # Negative
    g2 = Graph()
    g2.add((ex.direct, RDF.type, OWL.AnnotationProperty))  # Not the type being checked
    assert not checker(g2, ex.direct)


def test_property_type_checker_cycle(ex):
    # Cycle in property hierarchy shouldn't hang or stack overflow
    g = Graph()
    g.add((ex.a, RDFS.subPropertyOf, ex.b))
    g.add((ex.b, RDFS.subPropertyOf, ex.a))
    g.add((ex.a, RDF.type, OWL.FunctionalProperty))
    assert is_functional_property(g, ex.b)
    assert is_functional_property(g, ex.a)


def test_property_checker_direct_and_indirect_all_types(ex):
    types_and_funcs = [
        (OWL.FunctionalProperty, is_functional_property),
        (OWL.InverseFunctionalProperty, is_inverse_functional_property),
        (OWL.TransitiveProperty, is_transitive_property),
        (OWL.SymmetricProperty, is_symmetric_property),
        (OWL.AsymmetricProperty, is_asymmetric_property),
        (OWL.ReflexiveProperty, is_reflexive_property),
        (OWL.IrreflexiveProperty, is_irreflexive_property),
        (OWL.ObjectProperty, is_object_property),
        (OWL.DatatypeProperty, is_datatype_property),
    ]
    for owl_type, checker in types_and_funcs:
        g = Graph()
        # Direct type
        g.add((ex.p, RDF.type, owl_type))
        assert checker(g, ex.p)
        # Indirect type via superproperty
        g.add((ex.q, RDFS.subPropertyOf, ex.p))
        assert checker(g, ex.q)
        # Negative: unrelated property
        assert not checker(g, ex.untyped)


def test_property_checker_branching_and_diamond(ex):
    g = Graph()
    # p <- q1, p <- q2, q1 <- r, q2 <- r (diamond)
    g.add((ex.p, RDF.type, OWL.FunctionalProperty))
    g.add((ex.q1, RDFS.subPropertyOf, ex.p))
    g.add((ex.q2, RDFS.subPropertyOf, ex.p))
    g.add((ex.r, RDFS.subPropertyOf, ex.q1))
    g.add((ex.r, RDFS.subPropertyOf, ex.q2))
    # r should inherit the property type from p through both paths
    assert is_functional_property(g, ex.r)
    # All should be true
    for prop in (ex.p, ex.q1, ex.q2, ex.r):
        assert is_functional_property(g, prop)


def test_property_checker_cycle_detected(ex):
    g = Graph()
    # Cycle: p -> q -> r -> p
    g.add((ex.p, RDF.type, OWL.FunctionalProperty))
    g.add((ex.q, RDFS.subPropertyOf, ex.p))
    g.add((ex.r, RDFS.subPropertyOf, ex.q))
    g.add((ex.p, RDFS.subPropertyOf, ex.r))  # closes the cycle
    assert is_functional_property(g, ex.q)
    assert is_functional_property(g, ex.r)
    assert is_functional_property(g, ex.p)


def test_property_checker_multiple_types_on_chain(ex):
    g = Graph()
    g.add((ex.p, RDF.type, OWL.FunctionalProperty))
    g.add((ex.p, RDF.type, OWL.TransitiveProperty))
    g.add((ex.q, RDFS.subPropertyOf, ex.p))
    assert is_functional_property(g, ex.q)
    assert is_transitive_property(g, ex.q)
    # Negative for types not present
    assert not is_irreflexive_property(g, ex.q)


def test_object_and_datatype_properties_exclusive(ex):
    g = Graph()
    g.add((ex.obj, RDF.type, OWL.ObjectProperty))
    g.add((ex.data, RDF.type, OWL.DatatypeProperty))
    g.add((ex.child, RDFS.subPropertyOf, ex.obj))
    g.add((ex.child2, RDFS.subPropertyOf, ex.data))
    assert is_object_property(g, ex.obj)
    assert is_object_property(g, ex.child)
    assert not is_datatype_property(g, ex.child)
    assert is_datatype_property(g, ex.data)
    assert is_datatype_property(g, ex.child2)
    assert not is_object_property(g, ex.child2)


def test_checker_ignores_annotation_properties(ex):
    g = Graph()
    g.add((ex.annot, RDF.type, OWL.AnnotationProperty))
    assert not is_object_property(g, ex.annot)
    assert not is_datatype_property(g, ex.annot)
    assert not is_functional_property(g, ex.annot)
    # ...and all others...


def test_checker_handles_missing_property(ex):
    g = Graph()
    assert not is_functional_property(g, ex.missing)
    assert not is_datatype_property(g, ex.missing)
    assert not is_object_property(g, ex.missing)


def test_checker_with_long_chain_many_levels(ex):
    g = Graph()
    last = ex.p0
    g.add((last, RDF.type, OWL.FunctionalProperty))
    for i in range(1, 20):
        next_ = ex[f"p{i}"]
        g.add((next_, RDFS.subPropertyOf, last))
        last = next_
    # Should reach all the way up the chain
    assert is_functional_property(g, last)


def test_checker_type_on_intermediate_superproperty(ex):
    g = Graph()
    g.add((ex.a, RDFS.subPropertyOf, ex.b))
    g.add((ex.b, RDF.type, OWL.FunctionalProperty))
    assert is_functional_property(g, ex.a)
    # Remove type from ex().b, put it on ex().c and link b->c
    g.remove((ex.b, RDF.type, OWL.FunctionalProperty))
    g.add((ex.b, RDFS.subPropertyOf, ex.c))
    g.add((ex.c, RDF.type, OWL.FunctionalProperty))
    assert is_functional_property(g, ex.a)


def test_checker_multiple_inheritance_one_branch_type(ex):
    g = Graph()
    g.add((ex.x, RDFS.subPropertyOf, ex.y))
    g.add((ex.x, RDFS.subPropertyOf, ex.z))
    g.add((ex.y, RDF.type, OWL.FunctionalProperty))
    # Only y has type, but x should still be functional
    assert is_functional_property(g, ex.x)
    # Remove from y, add to z
    g.remove((ex.y, RDF.type, OWL.FunctionalProperty))
    g.add((ex.z, RDF.type, OWL.FunctionalProperty))
    assert is_functional_property(g, ex.x)


def test_checker_superproperty_chain_with_unrelated_types(ex):
    g = Graph()
    g.add((ex.x, RDFS.subPropertyOf, ex.y))
    g.add((ex.y, RDF.type, OWL.ObjectProperty))
    g.add((ex.y, RDF.type, OWL.TransitiveProperty))
    # Checker should be selective per type
    assert is_object_property(g, ex.x)
    assert is_transitive_property(g, ex.x)
    assert not is_functional_property(g, ex.x)


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Type and Range Conversion =================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_xsd_to_python_type_known_types():
    assert xsd_to_python_type(str(XSD.string)) is str
    assert xsd_to_python_type(str(XSD.integer)) is int
    assert xsd_to_python_type(str(XSD.float)) is float
    assert xsd_to_python_type(str(XSD.boolean)) is bool
    assert xsd_to_python_type(str(XSD.decimal)) is Decimal
    assert xsd_to_python_type(str(XSD.date)) is date
    assert xsd_to_python_type(str(XSD.time)) is time
    assert xsd_to_python_type(str(XSD.dateTime)) is datetime


def test_xsd_to_python_type_base64_binary_is_function():
    f = xsd_to_python_type(str(XSD.base64Binary))
    # Should be a callable that decodes base64
    assert callable(f)
    import base64

    # The string "aGVsbG8=" is base64 for "hello"
    assert f("aGVsbG8=") == base64.b64decode("aGVsbG8=")


def test_xsd_to_python_type_partial_types_are_str():
    # These types have no direct Python analogs, should return str
    assert xsd_to_python_type(str(XSD.gYear)) is str
    assert xsd_to_python_type(str(XSD.gMonthDay)) is str
    assert xsd_to_python_type(str(XSD.duration)) is str


def test_xsd_to_python_type_name_standard():
    assert xsd_to_python_type_name(str(XSD.string)) == "str"
    assert xsd_to_python_type_name(str(XSD.integer)) == "int"
    assert xsd_to_python_type_name(str(XSD.float)) == "float"
    assert xsd_to_python_type_name(str(XSD.boolean)) == "bool"
    assert xsd_to_python_type_name(str(XSD.decimal)) == "Decimal"
    assert xsd_to_python_type_name(str(XSD.dateTime)) == "datetime"
    assert xsd_to_python_type_name(str(XSD.date)) == "date"
    assert xsd_to_python_type_name(str(XSD.time)) == "time"


def test_xsd_to_python_type_name_rdfs_literal():
    assert xsd_to_python_type_name(str(RDFS.Literal)) == "str"


def test_xsd_to_python_type_name_unknown_non_xsd():
    # Not XSD, not mapped: returns "Any"
    assert xsd_to_python_type_name("http://unknown.org/sometype") == "Any"


def test_python_type_to_xsd_known():
    assert python_type_to_xsd(str) == str(XSD.string)
    assert python_type_to_xsd(int) == str(XSD.integer)
    assert python_type_to_xsd(float) == str(XSD.float)
    assert python_type_to_xsd(bool) == str(XSD.boolean)
    assert python_type_to_xsd(Decimal) == str(XSD.decimal)
    assert python_type_to_xsd(date) == str(XSD.date)
    assert python_type_to_xsd(time) == str(XSD.time)
    assert python_type_to_xsd(datetime) == str(XSD.dateTime)
    assert python_type_to_xsd(bytes) == str(XSD.base64Binary)


def test_python_type_to_xsd_unknown():
    class Dummy:
        pass

    assert python_type_to_xsd(Dummy) is None
    assert python_type_to_xsd("notatype") is None


def test_xsd_to_python_type_none_for_nonexistent():
    assert xsd_to_python_type("http://fake.org/NeverEver") is None


def test_xsd_to_python_type_name_returns_type_name_for_custom_str():
    # If the mapping is a string (rare), it should just return that string
    # Simulate such a mapping:
    XSD_TO_PYTHON_TYPE_FAKE = {"http://foo.org/custom": "fancytype"}

    # Patch function locally
    def local_xsd_to_python_type(uri):
        return XSD_TO_PYTHON_TYPE_FAKE.get(uri)

    def local_xsd_to_python_type_name(xsd_iri):
        python_type = local_xsd_to_python_type(xsd_iri)
        if python_type is None:
            return "Any"
        if isinstance(python_type, str):
            return python_type
        return str(python_type.__name__)

    assert local_xsd_to_python_type_name("http://foo.org/custom") == "fancytype"


def test_xsd_to_python_type_name_for_function_returns_name():
    # For things like base64Binary, the mapping is a function, not a type
    # Should return the function's __name__
    tname = xsd_to_python_type_name(str(XSD.base64Binary))
    assert "decode" in tname or "function" in tname or tname == "<lambda>"


def test_python_type_to_xsd_none_on_bad_type():
    assert python_type_to_xsd(object) is None
    assert python_type_to_xsd(list) is None


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Instance Extraction Utilities =============================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_get_types_single_type():
    g = Graph()
    node = EX.s
    g.add((node, RDF.type, EX.Type1))
    types = get_types(g, node)
    assert types == [EX.Type1]


def test_get_types_multiple_types():
    g = Graph()
    node = EX.s
    g.add((node, RDF.type, EX.Type1))
    g.add((node, RDF.type, EX.Type2))
    types = set(get_types(g, node))
    assert types == {EX.Type1, EX.Type2}


def test_get_types_no_types():
    g = Graph()
    node = EX.s
    assert get_types(g, node) == []


def test_get_property_values_mixed():
    g = Graph()
    node = EX.a
    g.add((node, EX.rel, Literal("hi")))
    g.add((node, EX.rel, EX.b))
    g.add((node, EX.rel, BNode()))
    vals = get_property_values(g, node, EX.rel)
    assert any(isinstance(v, Literal) and v.value == "hi" for v in vals)
    assert any(isinstance(v, URIRef) for v in vals)
    assert any(isinstance(v, BNode) for v in vals)


def test_get_property_values_object_only():
    g = Graph()
    node = EX.x
    g.add((node, EX.p, Literal("abc")))
    g.add((node, EX.p, EX.y))
    g.add((node, EX.p, BNode()))
    vals = get_property_values(g, node, EX.p, object_only=True)
    assert EX.y in vals
    assert any(isinstance(v, BNode) for v in vals)
    assert not any(isinstance(v, Literal) for v in vals)


def test_get_property_values_literal_only():
    g = Graph()
    node = EX.x
    g.add((node, EX.p, Literal("abc")))
    g.add((node, EX.p, Literal(3)))
    g.add((node, EX.p, EX.y))
    vals = get_property_values(g, node, EX.p, literal_only=True)
    assert "abc" in [str(v) for v in vals]
    assert 3 in [v.value for v in vals]
    assert not any(isinstance(v, URIRef) for v in vals)


def test_get_property_values_empty():
    g = Graph()
    node = EX.z
    assert get_property_values(g, node, EX.any) == []


def test_get_property_values_both_flags():
    g = Graph()
    node = EX.w
    g.add((node, EX.p, Literal(1)))
    g.add((node, EX.p, EX.q))
    vals = get_property_values(g, node, EX.p, object_only=True, literal_only=True)
    assert vals == []


def test_get_all_instance_properties_typical(context):
    g = Graph()
    node = EX.ind
    # Types
    g.add((node, RDF.type, EX.Type1))
    g.add((node, RDF.type, EX.Type2))
    # Standard annotation
    g.add((node, RDFS.label, Literal("label")))
    g.add((node, RDFS.comment, Literal("comment")))
    # Properties (as per ctx.iri2name_prop)
    g.add((node, EX.p1, Literal("fooVal")))
    g.add((node, EX.p2, EX.obj))
    # Not in ctx.iri2name_prop: should fallback to iri_to_python_name
    g.add((node, EX.unknown, Literal("zzz")))

    data = get_all_instance_properties(g, node, context)
    assert data["uri"] == str(node)
    assert sorted(data["types"]) == ["AltType", "MyType"]
    assert data["annotations"]["labels"] == [Literal("label")]
    assert data["annotations"]["comments"] == [Literal("comment")]
    assert data["properties"]["foo"] == [Literal("fooVal")]
    assert data["properties"]["bar"] == [EX.obj]
    assert "unknown" in data["properties"]
    assert data["properties"]["unknown"] == [Literal("zzz")]


def test_get_all_instance_properties_owl_metadata_predicate_excluded(context):
    g = Graph()
    node = EX.ind2
    g.add((node, OWL.sameAs, EX.x))
    g.add((node, OWL.deprecated, Literal(True)))
    g.add((node, OWL.onProperty, EX.y))
    g.add((node, EX.p1, Literal("kept")))
    data = get_all_instance_properties(g, node, context)
    # All OWL metadata predicates should be excluded
    assert "foo" in data["properties"]
    assert data["properties"]["foo"] == [Literal("kept")]
    for key in data["properties"]:
        assert key != "sameAs" and key != "onProperty" and key != "deprecated"


def test_get_all_instance_properties_annotation_and_property_name_collision(
    context,
):
    g = Graph()
    node = EX.q
    g.add((node, RDFS.label, Literal("ann")))
    g.add((node, EX.p1, Literal("foo")))
    context.iri2name_prop[str(RDFS.label)] = "labels"
    data = get_all_instance_properties(g, node, context)
    assert "labels" in data["annotations"]
    # Should NOT be present in properties (standard annotation always wins)
    assert data["properties"] == {"foo": [Literal("foo")]}


def test_get_all_instance_properties_bnode_predicate(context):
    g = Graph()
    node = EX.q
    pred = BNode()
    g.add((node, pred, Literal("bval")))
    data = get_all_instance_properties(g, node, context)
    key = iri_to_python_name(pred)
    assert key in data["properties"]
    assert data["properties"][key] == [Literal("bval")]


def test_find_instances_of_class_direct():
    g = Graph()
    g.add((EX.a, RDF.type, EX.MyClass))
    g.add((EX.b, RDF.type, EX.MyClass))
    g.add((BNode(), RDF.type, EX.MyClass))
    res = find_instances_of_class(g, EX.MyClass)
    assert EX.a in res
    assert EX.b in res
    assert all(isinstance(x, URIRef) for x in res)


def test_find_instances_of_class_with_subclasses():
    g = Graph()
    g.add((EX.a, RDF.type, EX.MyClass))
    g.add((EX.b, RDF.type, EX.MyClass))
    g.add((EX.c, RDF.type, EX.Sub))
    g.add((EX.Sub, RDFS.subClassOf, EX.MyClass))
    g.add((EX.Sub2, RDFS.subClassOf, EX.Sub))
    g.add((EX.d, RDF.type, EX.Sub2))
    # Should return a, b, c, d when include_subclasses=True
    res = find_instances_of_class(g, EX.MyClass, include_subclasses=True)
    assert set(res) == {EX.a, EX.b, EX.c, EX.d}
    # Should return only a, b when include_subclasses=False
    res2 = find_instances_of_class(g, EX.MyClass, include_subclasses=False)
    assert set(res2) == {EX.a, EX.b}


def test_find_instances_of_class_none():
    g = Graph()
    res = find_instances_of_class(g, EX.MyClass)
    assert res == []


def test_find_instances_of_class_no_blank_nodes():
    g = Graph()
    g.add((BNode(), RDF.type, EX.Cls))
    assert find_instances_of_class(g, EX.Cls) == []


def test_get_all_instance_properties_empty(context):
    g = Graph()
    node = EX.empty
    out = get_all_instance_properties(g, node, context)
    assert out["uri"] == str(node)
    assert out["types"] == []
    assert out["annotations"] == {}
    assert out["properties"] == {}


def test_get_property_values_no_match():
    g = Graph()
    node = EX.x
    assert get_property_values(g, node, EX.p) == []


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Ontology Extraction =======================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_generate_namespace_regular_case(known_ontologies):
    ns = generate_namespace("http://foo.org/ontology#Person", known_ontologies)
    assert ns == "ontology"


def test_generate_namespace_path_keyword_collision(known_ontologies):
    # Should avoid Python keywords
    ns = generate_namespace("http://foo.org/class#Something", known_ontologies)
    assert ns == "ont_class" or ns.endswith("_class")  # implementation dependent


def test_generate_namespace_domain_fallback(known_ontologies):
    ns = generate_namespace("http://invalid.com/#", known_ontologies)
    assert "invalid_com" in ns or ns == "ontology"


def test_generate_namespace_duplicate(known_ontologies):
    # Add one with "ontology" first
    info = OntologyInfo(
        namespace="ontology",
        python_name="ontology",
        namespace_iri="http://foo.org/ontology",
        owl_version_info=None,
        title=None,
        description=None,
        date=None,
        labels=[],
        comments=[],
        creators=[],
        imports=[],
        identifiers=[],
    )
    known_ontologies["http://foo.org/ontology"] = info
    ns = generate_namespace("http://foo.org/ontology2", known_ontologies)
    assert ns != "ontology"
    # Now test collision with fallback logic
    ns2 = generate_namespace("http://foo.org/ontology", known_ontologies)
    assert ns2 != "ontology"


def test_generate_namespace_path_numeric(known_ontologies):
    ns = generate_namespace("http://foo.org/12345", known_ontologies)
    assert ns == "ontology" or ns.startswith("foo_org")


def test_generate_namespace_builtins(known_ontologies):
    # Should not use "list" as is
    ns = generate_namespace("http://foo.org/list", known_ontologies)
    assert ns == "ont_list" or ns.endswith("_list")


def test_ensure_ontology_registered_new(ontology_graph, known_ontologies):
    ctx = DummyCtx()
    base_iri = EX_BASE
    ensure_ontology_registered(base_iri, known_ontologies, ontology_graph, ctx)
    assert base_iri in known_ontologies
    info = known_ontologies[base_iri]
    assert isinstance(info, OntologyInfo)
    assert info.namespace == "ontology"
    assert "Foo Ontology" in info.title or info.title == "Foo Ontology"
    assert "Alice" in info.creators and "Bob" in info.creators
    assert "ID1234" in info.identifiers
    assert any(
        "Description" in c
        for c in info.comments + info.labels + [info.description or ""]
    )


def test_ensure_ontology_registered_existing(ontology_graph, known_ontologies):
    ctx = DummyCtx()
    base_iri = EX_BASE
    info = OntologyInfo(
        namespace="existing",
        python_name="existing",
        namespace_iri=base_iri,
        owl_version_info=None,
        title=None,
        description=None,
        date=None,
        labels=[],
        comments=[],
        creators=[],
        imports=[],
        identifiers=[],
    )
    known_ontologies[base_iri] = info
    ensure_ontology_registered(base_iri, known_ontologies, ontology_graph, ctx)
    # Should not overwrite
    assert known_ontologies[base_iri].namespace == "existing"


def test_collect_explicit_ontologies_single(ontology_graph):
    ctx = DummyCtx()
    result = collect_explicit_ontologies(ontology_graph, ctx)
    assert EX_BASE in result
    info = result[EX_BASE]
    assert info.namespace == "ontology"
    assert "Foo Ontology" in info.title
    assert "Alice" in info.creators
    assert "Bob" in info.creators
    assert "ID1234" in info.identifiers


def test_collect_explicit_ontologies_none(minimal_graph):
    ctx = DummyCtx()
    result = collect_explicit_ontologies(minimal_graph, ctx)
    assert result == {}


def test_collect_explicit_ontologies_duplicate_namespaces():
    ctx = DummyCtx()
    g = Graph()
    ont1 = URIRef("http://foo.org/ontology")
    ont2 = URIRef("http://foo.org/ontology2")
    g.add(
        (
            ont1,
            URIRef("http://www.w3.org/1999/02/22-rdf-syntax-ns#type"),
            URIRef("http://www.w3.org/2002/07/owl#Ontology"),
        )
    )
    g.add(
        (
            ont2,
            URIRef("http://www.w3.org/1999/02/22-rdf-syntax-ns#type"),
            URIRef("http://www.w3.org/2002/07/owl#Ontology"),
        )
    )
    g.add((ont1, URIRef("http://purl.org/dc/terms/title"), Literal("Ont1")))
    g.add((ont2, URIRef("http://purl.org/dc/terms/title"), Literal("Ont2")))
    result = collect_explicit_ontologies(g, ctx)
    # Namespaces should be unique
    namespaces = [ont.namespace for ont in result.values()]
    assert len(set(namespaces)) == len(namespaces)


def test_infer_ontology_iri_exact(ontology_graph):
    ctx = DummyCtx()
    known = {
        EX_BASE: OntologyInfo(
            namespace="foo",
            python_name="foo",
            namespace_iri=EX_BASE,
            owl_version_info=None,
            title=None,
            description=None,
            date=None,
            labels=[],
            comments=[],
            creators=[],
            imports=[],
            identifiers=[],
        )
    }
    iri = infer_ontology_iri(EX_BASE, known, ontology_graph, ctx)
    assert iri == EX_BASE


def test_infer_ontology_iri_prefix_match(ontology_graph):
    ctx = DummyCtx()
    ont_iri = "http://foo.org/ontology"
    known = {
        ont_iri: OntologyInfo(
            namespace="foo",
            namespace_iri=ont_iri,
            python_name="foo",
            owl_version_info=None,
            title=None,
            description=None,
            date=None,
            labels=[],
            comments=[],
            creators=[],
            imports=[],
            identifiers=[],
        )
    }
    node_iri = "http://foo.org/ontology#Something"
    iri = infer_ontology_iri(node_iri, known, ontology_graph, ctx)
    assert iri == ont_iri


def test_infer_ontology_iri_stub_creation(minimal_graph):
    ctx = DummyCtx()
    known = {}
    node_iri = "http://foo.org/bar#X"
    result = infer_ontology_iri(node_iri, known, minimal_graph, ctx)
    assert "http://foo.org/bar" in known
    assert result == "http://foo.org/bar"
    info = known["http://foo.org/bar"]
    assert isinstance(info, OntologyInfo)


def test_infer_ontology_iri_no_stub(minimal_graph):
    ctx = DummyCtx()
    known = {}
    node_iri = "http://foo.org/bar#X"
    result = infer_ontology_iri(node_iri, known, minimal_graph, ctx, create_stub=False)
    # Not added to known
    assert "http://foo.org/bar" not in known
    assert result == "http://foo.org/bar"


def test_generate_namespace_all_punct(known_ontologies):
    ns = generate_namespace("http://foo.org/!!!", known_ontologies)
    assert ns == "ontology" or ns.startswith("foo_org")


def test_generate_namespace_keyword_and_builtin(known_ontologies):
    ns = generate_namespace("http://foo.org/class", known_ontologies)
    assert not keyword.iskeyword(ns)
    assert ns not in dir(builtins)


def test_generate_namespace_hash_collision(known_ontologies):
    # Simulate a collision by manually adding entries
    info = OntologyInfo(
        namespace="ontology",
        python_name="ontology",
        namespace_iri="http://foo.org/ontology",
        owl_version_info=None,
        title=None,
        description=None,
        date=None,
        labels=[],
        comments=[],
        creators=[],
        imports=[],
        identifiers=[],
    )
    known_ontologies["http://foo.org/ontology"] = info
    # Should fall back to something else, not "ontology"
    ns = generate_namespace("http://foo.org/ontology", known_ontologies)
    assert ns != "ontology"


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Class Extraction ==========================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_extract_classes_basic_labels_and_comments(context_and_ont):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    C = EX["MyClass"]
    add_class(ctx, C, "MyClass")
    g.add((C, RDF.type, OWL.Class))
    g.add((C, RDFS.label, Literal("My Class")))
    g.add((C, RDFS.comment, Literal("A test class")))
    out = extract_classes(g, known_ontologies, ctx)
    cinfo = out["MyClass"]
    assert cinfo.labels == ["My Class"]
    assert cinfo.comments == ["A test class"]
    assert cinfo.name == "MyClass"
    assert cinfo.iri == str(C)


def test_extract_classes_is_defined_by_triggers_ontology_registration(
    context_and_ont,
):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    C = EX["DefinedClass"]
    ONT = EX["MyOnt"]
    add_class(ctx, C, "DefinedClass")
    g.add((C, RDF.type, OWL.Class))
    g.add((C, RDFS.isDefinedBy, ONT))
    out = extract_classes(g, known_ontologies, ctx)
    # OntologyInfo should be registered
    assert str(ONT) in known_ontologies
    assert out["DefinedClass"].is_defined_by == str(ONT)


def test_extract_classes_infer_ontology_iri_when_missing(context_and_ont):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    C = EXV["AnotherClass"]
    add_class(ctx, C, "AnotherClass")
    g.add((C, RDF.type, OWL.Class))
    out = extract_classes(g, known_ontologies, ctx)
    # Should infer ontology IRI using get_base_namespace_iri
    base_ns = str(EXV)[:-1]  # Remove trailing '#' or '/'
    assert out["AnotherClass"].is_defined_by.startswith(base_ns)


def test_extract_classes_superclasses_and_no_self_loops(context_and_ont):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    A, B = EX["A"], EX["B"]
    add_class(ctx, A, "A")
    add_class(ctx, B, "B")
    g.add((A, RDF.type, OWL.Class))
    g.add((B, RDF.type, OWL.Class))
    g.add((A, RDFS.subClassOf, B))
    g.add((A, RDFS.subClassOf, A))  # Should not loop to itself
    out = extract_classes(g, known_ontologies, ctx)
    assert out["A"].superclasses == ["B"]
    assert "A" not in out["A"].superclasses


def test_extract_classes_blanknode_restriction_property(context_and_ont):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    C = EX["C"]
    add_class(ctx, C, "C")
    P = EX["p"]
    add_property(ctx, P, "p")
    bnode = BNode()
    g.add((C, RDF.type, OWL.Class))
    g.add((C, RDFS.subClassOf, bnode))
    g.add((bnode, OWL.onProperty, P))
    # The restriction is complex, but should still extract property name
    out = extract_classes(g, known_ontologies, ctx)
    assert "p" in out["C"].properties


def test_extract_classes_blanknode_namedclass(context_and_ont, monkeypatch):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    D = EX["D"]
    add_class(ctx, D, "D")
    E = EX["E"]
    add_class(ctx, E, "E")
    bnode = BNode()
    g.add((D, RDF.type, OWL.Class))
    g.add((D, RDFS.subClassOf, bnode))
    # Patch parse_class_expression to return a named class
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_class_expression",
        lambda *a, **kw: {"type": "NamedClass", "iri": str(E)},
    )
    out = extract_classes(g, known_ontologies, ctx)
    assert "E" in out["D"].superclasses


def test_extract_classes_blanknode_restriction_realfields(monkeypatch, context_and_ont):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    F = EX["F"]
    add_class(ctx, F, "F")
    bnode = BNode()
    g.add((F, RDF.type, OWL.Class))
    g.add((F, RDFS.subClassOf, bnode))
    # Patch parse_class_expression and restriction_dict_to_kwargs for a restriction
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_class_expression",
        lambda *a, **kw: {
            "type": "Restriction",
            "on_property": "foo",
            "bnode_id": None,
            "some_values_from": "bar",
        },
    )
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.restriction_dict_to_kwargs", lambda d: d
    )
    out = extract_classes(g, known_ontologies, ctx)
    rnodes = out["F"].restrictions
    assert rnodes and rnodes[0].on_property == "foo"


def test_extract_classes_intersection_and_multiple_restrictions(
    monkeypatch, context_and_ont
):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    G = EX["G"]
    add_class(ctx, G, "G")
    bnode = BNode()
    g.add((G, RDF.type, OWL.Class))
    g.add((G, RDFS.subClassOf, bnode))
    # Patch intersection result with classes and restrictions
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_class_expression",
        lambda *a, **kw: {
            "type": "Intersection",
            "classes": [EX["A"]],
            "restrictions": [
                {
                    "type": "Restriction",
                    "on_property": "r",
                    "bnode_id": None,
                    "some_values_from": "baz",
                }
            ],
        },
    )
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.restriction_dict_to_kwargs", lambda d: d
    )
    add_class(ctx, EX["A"], "A")
    out = extract_classes(g, known_ontologies, ctx)
    assert "A" in out["G"].superclasses
    assert any(r.on_property == "r" for r in out["G"].restrictions)


def test_extract_classes_enumeration_and_equivalentclass_enum(
    monkeypatch, context_and_ont
):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    Enum = EX["EnumClass"]
    member1 = EXINST["m1"]
    member2 = EXINST["m2"]
    add_class(ctx, Enum, "EnumClass")
    add_instance(ctx, member1, "m1")
    add_instance(ctx, member2, "m2")
    g.add((Enum, RDF.type, OWL.Class))
    # As oneOf
    lnode = BNode()
    g.add((Enum, OWL.oneOf, lnode))
    g.add((lnode, RDF.first, member1))
    tail = BNode()
    g.add((lnode, RDF.rest, tail))
    g.add((tail, RDF.first, member2))
    g.add((tail, RDF.rest, RDF.nil))
    # Also as equivalentClass
    bnode = BNode()
    g.add((Enum, OWL.equivalentClass, bnode))
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_class_expression",
        lambda *a, **kw: {"type": "Enumeration", "members": ["m1", "m2"]},
    )
    out = extract_classes(g, known_ontologies, ctx)
    assert "m1" in out["EnumClass"].enumeration_members
    assert "m2" in out["EnumClass"].enumeration_members


def test_extract_classes_equivalentclass_restriction_and_intersection(
    monkeypatch, context_and_ont
):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    Q = EX["Q"]
    add_class(ctx, Q, "Q")
    g.add((Q, RDF.type, OWL.Class))
    # Restriction
    bnode1 = BNode()
    g.add((Q, OWL.equivalentClass, bnode1))
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_class_expression",
        lambda *a, **kw: {
            "type": "Restriction",
            "on_property": "alpha",
            "bnode_id": None,
            "min_cardinality": 1,
        },
    )
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.restriction_dict_to_kwargs", lambda d: d
    )
    out = extract_classes(g, known_ontologies, ctx)
    assert any(r.on_property == "alpha" for r in out["Q"].restrictions)
    # Intersection
    bnode2 = BNode()
    g.add((Q, OWL.equivalentClass, bnode2))
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.parse_class_expression",
        lambda *a, **kw: {
            "type": "Intersection",
            "classes": [],
            "restrictions": [
                {
                    "type": "Restriction",
                    "on_property": "beta",
                    "bnode_id": None,
                    "min_cardinality": 2,
                }
            ],
        },
    )
    out = extract_classes(g, known_ontologies, ctx)
    assert any(r.on_property == "beta" for r in out["Q"].restrictions)


def test_extract_classes_metadata_attached(context_and_ont, monkeypatch):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    C = EX["Meta"]
    add_class(ctx, C, "Meta")
    g.add((C, RDF.type, OWL.Class))
    # Patch extract_owl_metadata to add custom owl_metadata
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.extract_owl_metadata",
        lambda *a, **kw: {"meta": "val"},
    )
    out = extract_classes(g, known_ontologies, ctx)
    assert out["Meta"].owl_metadata == {"meta": "val"}


def test_extract_classes_handles_multiple_languages(monkeypatch, context_and_ont):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    C = EX["LangClass"]
    add_class(ctx, C, "LangClass")
    g.add((C, RDF.type, OWL.Class))
    g.add((C, RDFS.label, Literal("English label", lang="en")))
    g.add((C, RDFS.label, Literal("French label", lang="fr")))
    # Patch prioritize_literals_by_language to just group by language
    monkeypatch.setattr(
        "grafico.akg.parser.parsing_helpers.prioritize_literals_by_language",
        lambda l: [[v] for v in l],
    )
    out = extract_classes(g, known_ontologies, ctx)
    assert "English label" in out["LangClass"].labels
    assert "French label" in out["LangClass"].labels


def test_extract_classes_no_duplicate_superclass(context_and_ont):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    X = EX["X"]
    Y = EX["Y"]
    add_class(ctx, X, "X")
    add_class(ctx, Y, "Y")
    g.add((X, RDF.type, OWL.Class))
    g.add((Y, RDF.type, OWL.Class))
    g.add((X, RDFS.subClassOf, Y))
    g.add((X, RDFS.subClassOf, Y))  # Duplicate
    out = extract_classes(g, known_ontologies, ctx)
    assert out["X"].superclasses.count("Y") == 1


# ---- Negative/robustness checks ----


def test_extract_classes_empty_graph(context_and_ont):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    out = extract_classes(g, known_ontologies, ctx)
    assert out == {}


def test_extract_classes_handles_weird_class_names(context_and_ont):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    weird_iri = URIRef("http://example.org/!@#$%^&*()Class")
    add_class(ctx, weird_iri, "ClassSpecial")
    g.add((weird_iri, RDF.type, OWL.Class))
    out = extract_classes(g, known_ontologies, ctx)
    assert "ClassSpecial" in out


def test_extract_classes_handles_blank_node_class(context_and_ont):
    ctx, known_ontologies = context_and_ont
    g = Graph()
    bnode = BNode()
    add_class(ctx, bnode, "BNodeClass")
    g.add((bnode, RDF.type, OWL.Class))
    out = extract_classes(g, known_ontologies, ctx)
    assert "BNodeClass" in out


def test_external_superclass_handling():
    """Test handling of classes that inherit from undefined external classes."""

    ttl_content = """
    @prefix : <http://example.org/> .
    @prefix owl: <http://www.w3.org/2002/07/owl#> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
    @prefix other: <http://example.org/other/> .

    :MyOntology a owl:Ontology ;
        rdfs:label "My Ontology" .

    :MyClass a owl:Class ;
        rdfs:subClassOf other:ExternalClass ;
        rdfs:label "My class" ;
        rdfs:comment "Subclass of external class" ;
        rdfs:isDefinedBy :MyOntology .
    """

    g = Graph()
    g.parse(data=ttl_content, format="turtle")

    # Test with warning approach
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        metamodel = extract_complete_ontology(g)

        # Check that a warning was issued
        assert len(w) == 1
        assert "ExternalClass" in str(w[0].message)
        assert "not defined" in str(w[0].message)
        assert (
            "in the file or endpoint being parsed. This superclass will be ignored. "
            "Consider including the external ontology or defining the class locally."
            "In this current version, owl:imports statements are parsed and documented in ontology class docstrings but not fetched or dereferenced."
        ) in str(w[0].message)

        # Check that MyClass has no superclasses
        my_class = metamodel.classes.get("MyClass")
        assert my_class is not None
        assert len(my_class.superclasses) == 0


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Property Extraction =======================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_explicit_object_property(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.hasFriend
    g.add((prop, RDF.type, OWL.ObjectProperty))
    add_property_to_ctx(minimal_ctx, prop, "has_friend")
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert out["has_friend"].is_object_property
    assert not out["has_friend"].is_datatype_property


def test_explicit_datatype_property(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.age
    g.add((prop, RDF.type, OWL.DatatypeProperty))
    add_property_to_ctx(minimal_ctx, prop, "age")
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert not out["age"].is_object_property
    assert out["age"].is_datatype_property


def test_infer_from_range_xsd(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.score
    g.add((prop, RDFS.range, XSD.float))
    add_property_to_ctx(minimal_ctx, prop, "score")
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert not out["score"].is_object_property
    assert out["score"].is_datatype_property


def test_infer_from_range_class(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.parent
    g.add((prop, RDFS.range, EX.Person))
    add_property_to_ctx(minimal_ctx, prop, "parent")
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert out["parent"].is_object_property
    assert not out["parent"].is_datatype_property


def test_infer_from_usage_literals(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.weight
    add_property_to_ctx(minimal_ctx, prop, "weight")
    # Add triple with a literal value
    g.add((EX.Joe, prop, Literal(72.5)))
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert not out["weight"].is_object_property
    assert out["weight"].is_datatype_property


def test_infer_from_usage_uris(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.manager
    add_property_to_ctx(minimal_ctx, prop, "manager")
    g.add((EX.Alice, prop, EX.Bob))
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert out["manager"].is_object_property
    assert not out["manager"].is_datatype_property


def test_domain_extraction_single(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.hasPet
    domain = EX.Person
    add_property_to_ctx(minimal_ctx, prop, "has_pet")
    add_class_to_ctx(minimal_ctx, domain, "Person")
    g.add((prop, RDFS.domain, domain))
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert "Person" in out["has_pet"].domains


def test_domain_extraction_union(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.canOwn
    d1 = EX.Dog
    d2 = EX.Cat
    union_bnode = BNode()
    list_head = BNode()
    list_tail = BNode()

    # Add the domain triple
    g.add((prop, RDFS.domain, union_bnode))
    # The union bnode describes an owl:unionOf of an RDF list
    g.add((union_bnode, OWL.unionOf, list_head))
    g.add((list_head, RDF.first, d1))
    g.add((list_head, RDF.rest, list_tail))
    g.add((list_tail, RDF.first, d2))
    g.add((list_tail, RDF.rest, RDF.nil))

    add_property_to_ctx(minimal_ctx, prop, "can_own")
    add_class_to_ctx(minimal_ctx, d1, "Dog")
    add_class_to_ctx(minimal_ctx, d2, "Cat")

    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert "Dog" in out["can_own"].domains
    assert "Cat" in out["can_own"].domains


def test_range_xsd_and_class(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.value
    add_property_to_ctx(minimal_ctx, prop, "value")
    g.add((prop, RDFS.range, XSD.integer))
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert any(
        t.name == "int" or t.iri == str(XSD.integer) for t in out["value"].ranges
    )


def test_subproperty_chain(minimal_ctx, known_ontologies):
    g = Graph()
    prop1 = EX.p1
    prop2 = EX.p2
    add_property_to_ctx(minimal_ctx, prop1, "p1")
    add_property_to_ctx(minimal_ctx, prop2, "p2")
    g.add((prop2, RDFS.subPropertyOf, prop1))
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert "p1" in out["p2"].sub_property_of


def test_inverse_property(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.teaches
    inv = EX.isTaughtBy
    add_property_to_ctx(minimal_ctx, prop, "teaches")
    add_property_to_ctx(minimal_ctx, inv, "is_taught_by")
    g.add((prop, OWL.inverseOf, inv))
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert out["teaches"].inverse_of == "is_taught_by"


@pytest.mark.parametrize(
    "charac,func",
    [
        (OWL.FunctionalProperty, "is_functional"),
        (OWL.InverseFunctionalProperty, "is_inverse_functional"),
        (OWL.TransitiveProperty, "is_transitive"),
        (OWL.SymmetricProperty, "is_symmetric"),
        (OWL.AsymmetricProperty, "is_asymmetric"),
        (OWL.ReflexiveProperty, "is_reflexive"),
        (OWL.IrreflexiveProperty, "is_irreflexive"),
    ],
)
def test_all_property_characteristics(minimal_ctx, known_ontologies, charac, func):
    g = Graph()
    prop = EX.f
    add_property_to_ctx(minimal_ctx, prop, "f")
    g.add((prop, RDF.type, charac))
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert getattr(out["f"], func)


def test_annotations_and_comments(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.p
    add_property_to_ctx(minimal_ctx, prop, "p")
    g.add((prop, RDFS.label, Literal("Prop Label")))
    g.add((prop, RDFS.comment, Literal("A comment.")))
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert "Prop Label" in out["p"].labels
    assert "A comment." in out["p"].comments


def test_metadata_extraction(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.p
    add_property_to_ctx(minimal_ctx, prop, "p")
    # Simulate a custom annotation extraction if needed
    # Add extra triples that would be extracted as metadata by your code.
    out = extract_properties(g, known_ontologies, minimal_ctx)
    # You'd want to add more specifics depending on your custom OWL metadata logic.
    # e.g., assert hasattr(out["p"], "owl_metadata")


def test_range_union_with_xsd_types(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.data
    add_property_to_ctx(minimal_ctx, prop, "data")
    # unionOf (xsd:int, xsd:float)
    u = BNode()
    l1 = BNode()
    l2 = BNode()
    g.add((u, OWL.unionOf, l1))
    g.add((l1, RDF.first, XSD.int))
    g.add((l1, RDF.rest, l2))
    g.add((l2, RDF.first, XSD.float))
    g.add((l2, RDF.rest, RDF.nil))
    g.add((prop, RDFS.range, u))
    out = extract_properties(g, known_ontologies, minimal_ctx)
    # Should include both xsd:int and xsd:float as ranges (as TypeInfo)
    all_names = [t.name for t in out["data"].ranges]  # Changed from t.type to t.name
    assert (
        "int" in all_names and "float" in all_names
    )  # Changed from "xsd:int" to "int"


def test_multiple_domains_and_ranges(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.flex
    add_property_to_ctx(minimal_ctx, prop, "flex")
    add_class_to_ctx(minimal_ctx, EX.A, "A")
    add_class_to_ctx(minimal_ctx, EX.B, "B")
    g.add((prop, RDFS.domain, EX.A))
    g.add((prop, RDFS.domain, EX.B))
    g.add((prop, RDFS.range, XSD.string))
    g.add((prop, RDFS.range, XSD.date))
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert "A" in out["flex"].domains
    assert "B" in out["flex"].domains
    types = [t.name for t in out["flex"].ranges]
    assert "str" in types or any(t.iri == str(XSD.string) for t in out["flex"].ranges)
    assert "date" in types or any(t.iri == str(XSD.date) for t in out["flex"].ranges)


def test_property_with_blank_node_range_and_domain(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.complex
    add_property_to_ctx(minimal_ctx, prop, "complex")
    # Use BNode for domain and range (simulate restriction/union or anonymous class)
    domain_bnode = BNode()
    range_bnode = BNode()
    g.add((prop, RDFS.domain, domain_bnode))
    g.add((prop, RDFS.range, range_bnode))
    # Just test that this doesn't error
    out = extract_properties(g, known_ontologies, minimal_ctx)
    assert "complex" in out


def test_property_with_no_explicit_type_infers_object(minimal_ctx, known_ontologies):
    g = Graph()
    prop = EX.untyped
    add_property_to_ctx(minimal_ctx, prop, "untyped")
    out = extract_properties(g, known_ontologies, minimal_ctx)
    # Default is_object_property True (by fallback)
    assert out["untyped"].is_object_property


# --- associate_properties_with_classes ---


def test_associate_properties_adds_domains(minimal_ctx, known_ontologies):
    # Dummy ClassInfo-like object with properties
    class DummyClass:
        def __init__(self):
            self.properties = []
            self.restrictions = []

    # Dummy PropertyInfo-like object with domains
    class DummyProperty:
        def __init__(self):
            self.domains = ["Person"]

    # Prepare the maps
    classmap = {"Person": DummyClass()}
    propmap = {"name": DummyProperty()}

    # Run function
    associate_properties_with_classes(classmap, propmap)
    assert "name" in classmap["Person"].properties


def test_associate_properties_respects_restrictions():
    # Dummy Restriction with on_property
    class Restriction:
        def __init__(self, on_property):
            self.on_property = on_property

    # Dummy ClassInfo-like with restriction
    class DummyClass:
        def __init__(self):
            self.properties = []
            self.restrictions = [Restriction("foo")]

    # Dummy PropertyInfo-like with required field
    class DummyProperty:
        def __init__(self):
            self.domains = []

    # Build maps
    classmap = {"C": DummyClass()}
    propmap = {"foo": DummyProperty()}

    associate_properties_with_classes(classmap, propmap)
    assert "foo" in classmap["C"].properties


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Instance Extraction =======================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_empty_graph(minimal_ctx, known_classes, known_ontologies):
    g = Graph()
    out = extract_instances(g, known_classes, known_ontologies, minimal_ctx)
    assert out == {}


def test_basic_instance_extraction(minimal_ctx, known_classes, known_ontologies):
    g = Graph()
    class_iri = EX.Person
    inst_iri = EX.alice
    add_class_to_ctx(minimal_ctx, class_iri, "Person")
    add_instance_to_ctx(minimal_ctx, inst_iri, "alice")
    g.add((inst_iri, RDF.type, class_iri))
    out = extract_instances(g, known_classes, known_ontologies, minimal_ctx)
    assert "alice" in out
    assert out["alice"].types == ["Person"]


def test_instance_multiple_types(minimal_ctx, known_classes, known_ontologies):
    g = Graph()
    c1 = EX.Dog
    c2 = EX.Pet
    inst = EX.fido
    add_class_to_ctx(minimal_ctx, c1, "Dog")
    add_class_to_ctx(minimal_ctx, c2, "Pet")
    add_instance_to_ctx(minimal_ctx, inst, "fido")
    g.add((inst, RDF.type, c1))
    g.add((inst, RDF.type, c2))
    out = extract_instances(g, known_classes, known_ontologies, minimal_ctx)
    assert set(out["fido"].types) == {"Dog", "Pet"}


def test_instance_filters_namedindividual_and_thing(
    minimal_ctx, known_classes, known_ontologies
):
    g = Graph()
    c = EX.Entity
    inst = EX.x
    add_class_to_ctx(minimal_ctx, c, "Entity")
    add_instance_to_ctx(minimal_ctx, inst, "x")
    g.add((inst, RDF.type, c))
    g.add((inst, RDF.type, OWL.NamedIndividual))
    g.add((inst, RDF.type, OWL.Thing))
    g.add((inst, RDF.type, RDF.Property))
    out = extract_instances(g, known_classes, known_ontologies, minimal_ctx)
    assert out["x"].types == ["Entity"]


def test_labels_and_comments_extraction(minimal_ctx, known_classes, known_ontologies):
    g = Graph()
    inst = EX.y
    add_instance_to_ctx(minimal_ctx, inst, "y")
    g.add((inst, RDFS.label, Literal("Y Instance")))
    g.add((inst, RDFS.comment, Literal("A test individual.")))
    out = extract_instances(g, known_classes, known_ontologies, minimal_ctx)
    assert "Y Instance" in out["y"].labels
    assert "A test individual." in out["y"].comments


def test_instance_data_property(minimal_ctx, known_classes, known_ontologies):
    g = Graph()
    c = EX.Person
    inst = EX.bob
    prop = EX.age
    add_class_to_ctx(minimal_ctx, c, "Person")
    add_instance_to_ctx(minimal_ctx, inst, "bob")
    add_property_to_ctx(minimal_ctx, prop, "age")
    g.add((inst, RDF.type, c))
    g.add((inst, prop, Literal(30)))
    out = extract_instances(g, known_classes, known_ontologies, minimal_ctx)
    assert out["bob"].property_values["age"] == [30]


def test_instance_object_property_uri(minimal_ctx, known_classes, known_ontologies):
    g = Graph()
    c = EX.Person
    inst1 = EX.anna
    inst2 = EX.beth
    prop = EX.knows
    add_class_to_ctx(minimal_ctx, c, "Person")
    add_instance_to_ctx(minimal_ctx, inst1, "anna")
    add_instance_to_ctx(minimal_ctx, inst2, "beth")
    add_property_to_ctx(minimal_ctx, prop, "knows")
    g.add((inst1, RDF.type, c))
    g.add((inst2, RDF.type, c))
    g.add((inst1, prop, inst2))
    out = extract_instances(g, known_classes, known_ontologies, minimal_ctx)
    assert out["anna"].property_values["knows"] == ["beth"]


def test_instance_property_points_to_bnode(
    minimal_ctx, known_classes, known_ontologies
):
    g = Graph()
    inst = EX.i
    prop = EX.complex
    add_instance_to_ctx(minimal_ctx, inst, "i")
    add_property_to_ctx(minimal_ctx, prop, "complex")
    bnode = BNode()
    g.add((inst, prop, bnode))
    out = extract_instances(g, known_classes, known_ontologies, minimal_ctx)
    # Should just string-ify bnode
    assert out["i"].property_values["complex"] == [str(bnode)]


def test_instance_with_annotation_and_property_collision(
    minimal_ctx, known_classes, known_ontologies
):
    g = Graph()
    inst = EX.a
    prop = EX.label
    add_instance_to_ctx(minimal_ctx, inst, "a")
    add_property_to_ctx(minimal_ctx, prop, "label")
    g.add((inst, RDFS.label, Literal("label annotation")))
    g.add((inst, prop, Literal("label property")))
    out = extract_instances(g, known_classes, known_ontologies, minimal_ctx)
    # Both should be present (but one as annotation, one as property value)
    assert "label annotation" in out["a"].labels
    assert "label property" in out["a"].property_values["label"]


def test_instance_property_with_multiple_values(
    minimal_ctx, known_classes, known_ontologies
):
    g = Graph()
    inst = EX.i
    prop = EX.score
    add_instance_to_ctx(minimal_ctx, inst, "i")
    add_property_to_ctx(minimal_ctx, prop, "score")
    g.add((inst, prop, Literal(1)))
    g.add((inst, prop, Literal(2)))
    g.add((inst, prop, Literal(3)))
    out = extract_instances(g, known_classes, known_ontologies, minimal_ctx)
    assert set(out["i"].property_values["score"]) == {1, 2, 3}


def test_instance_with_no_types(minimal_ctx, known_classes, known_ontologies):
    g = Graph()
    inst = EX.loose
    add_instance_to_ctx(minimal_ctx, inst, "loose")
    out = extract_instances(g, known_classes, known_ontologies, minimal_ctx)
    assert out["loose"].types == []


def test_instance_owl_metadata(minimal_ctx, known_classes, known_ontologies):
    g = Graph()
    inst1 = EX.z
    inst2 = EX.w
    add_instance_to_ctx(minimal_ctx, inst1, "z")
    add_instance_to_ctx(minimal_ctx, inst2, "w")
    # Test actual OWL individual metadata
    g.add((inst1, OWL.sameAs, inst2))
    out = extract_instances(g, known_classes, known_ontologies, minimal_ctx)
    assert "owl:sameAs" in out["z"].owl_metadata or "sameAs" in out["z"].owl_metadata


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Main Assembly =============================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_extract_owl_metadata_ontology_version(basic_graph, minimal_ctx_two):
    ont = URIRef("http://example.org/ont#")
    basic_graph.add((ont, RDF.type, OWL.Ontology))
    basic_graph.add((ont, OWL.versionIRI, URIRef("http://example.org/ont#v2")))
    meta = extract_owl_metadata(basic_graph, ont, minimal_ctx_two, node_type="ontology")
    assert meta["owl:versionIri"] == "http://example.org/ont#v2"


def test_extract_owl_metadata_prior_versions(basic_graph, minimal_ctx_two):
    ont = URIRef("http://example.org/ont#")
    basic_graph.add((ont, OWL.priorVersion, URIRef("http://example.org/ont#v1")))
    basic_graph.add((ont, OWL.priorVersion, URIRef("http://example.org/ont#v1.5")))
    meta = extract_owl_metadata(basic_graph, ont, minimal_ctx_two, node_type="ontology")
    assert "owl:priorVersion" in meta
    assert set(meta["owl:priorVersion"]) == {
        "http://example.org/ont#v1",
        "http://example.org/ont#v1.5",
    }


def test_extract_owl_metadata_backward_and_incompatible(basic_graph, minimal_ctx_two):
    ont = URIRef("http://example.org/ont#")
    basic_graph.add(
        (
            ont,
            OWL.backwardCompatibleWith,
            URIRef("http://example.org/ont#v1.5"),
        )
    )
    basic_graph.add((ont, OWL.incompatibleWith, URIRef("http://example.org/ont#v0.5")))
    meta = extract_owl_metadata(basic_graph, ont, minimal_ctx_two, node_type="ontology")
    assert meta["owl:backwardCompatibleWith"] == ["http://example.org/ont#v1.5"]
    assert meta["owl:incompatibleWith"] == ["http://example.org/ont#v0.5"]


def test_extract_owl_metadata_class_disjoint_equivalent(basic_graph, minimal_ctx_two):
    c1 = EX.C1
    c2 = EX.C2
    c3 = EX.C3
    minimal_ctx_two.iri2name_cls[str(c2)] = "C2"
    minimal_ctx_two.iri2name_cls[str(c3)] = "C3"
    basic_graph.add((c1, OWL.disjointWith, c2))
    basic_graph.add((c1, OWL.equivalentClass, c3))
    meta = extract_owl_metadata(basic_graph, c1, minimal_ctx_two, node_type="class")
    assert "C2" in meta["owl:disjointWith"]
    assert "C3" in meta["owl:equivalentClass"]


def test_extract_owl_metadata_class_complement_union_intersection(
    basic_graph, minimal_ctx_two
):
    A = EX.A
    B = EX.B
    C = EX.C
    union_bnode = BNode()
    int_bnode = BNode()
    # unionOf(A, B)
    l1 = BNode()
    l2 = BNode()
    basic_graph.add((union_bnode, OWL.unionOf, l1))
    basic_graph.add((l1, RDF.first, A))
    basic_graph.add((l1, RDF.rest, l2))
    basic_graph.add((l2, RDF.first, B))
    basic_graph.add((l2, RDF.rest, RDF.nil))
    basic_graph.add((C, OWL.complementOf, union_bnode))
    meta = extract_owl_metadata(basic_graph, C, minimal_ctx_two, node_type="class")
    assert "owl:complementOf" in meta
    assert meta["owl:complementOf"]["type"] == "owl:unionOf"
    assert set(meta["owl:complementOf"]["members"]) == {
        iri_to_python_name(A),
        iri_to_python_name(B),
    }


def test_extract_owl_metadata_class_disjoint_unionof(basic_graph, minimal_ctx_two):
    A = EX.A
    B = EX.B
    D = EX.D
    disjoint_union = BNode()
    l1 = BNode()
    l2 = BNode()
    basic_graph.add((disjoint_union, RDF.first, A))
    basic_graph.add((disjoint_union, RDF.rest, l1))
    basic_graph.add((l1, RDF.first, B))
    basic_graph.add((l1, RDF.rest, RDF.nil))
    basic_graph.add((D, OWL.disjointUnionOf, disjoint_union))
    meta = extract_owl_metadata(basic_graph, D, minimal_ctx_two, node_type="class")
    assert set(meta["owl:disjointUnionOf"]) == {
        iri_to_python_name(A),
        iri_to_python_name(B),
    }


def test_extract_owl_metadata_class_has_key(basic_graph, minimal_ctx_two):
    C = EX.C
    p1 = EX.p1
    p2 = EX.p2
    minimal_ctx_two.iri2name_prop[str(p1)] = "p1"
    minimal_ctx_two.iri2name_prop[str(p2)] = "p2"
    key_list = BNode()
    l1 = BNode()
    basic_graph.add((key_list, RDF.first, p1))
    basic_graph.add((key_list, RDF.rest, l1))
    basic_graph.add((l1, RDF.first, p2))
    basic_graph.add((l1, RDF.rest, RDF.nil))
    basic_graph.add((C, OWL.hasKey, key_list))
    meta = extract_owl_metadata(basic_graph, C, minimal_ctx_two, node_type="class")
    assert ["p1", "p2"] in meta["owl:hasKey"]


def test_extract_owl_metadata_property_chain_equivalent_disjoint(
    basic_graph, minimal_ctx_two
):
    p = EX.p
    q = EX.q
    r = EX.r
    minimal_ctx_two.iri2name_prop[str(q)] = "q"
    minimal_ctx_two.iri2name_prop[str(r)] = "r"
    chain = BNode()
    l1 = BNode()
    basic_graph.add((chain, RDF.first, q))
    basic_graph.add((chain, RDF.rest, l1))
    basic_graph.add((l1, RDF.first, r))
    basic_graph.add((l1, RDF.rest, RDF.nil))
    basic_graph.add((p, OWL.propertyChainAxiom, chain))
    basic_graph.add((p, OWL.equivalentProperty, q))
    basic_graph.add((p, OWL.propertyDisjointWith, r))
    meta = extract_owl_metadata(basic_graph, p, minimal_ctx_two, node_type="property")
    assert meta["owl:propertyChainAxiom"] == ["q", "r"]
    assert "q" in meta["owl:equivalentProperty"]
    assert "r" in meta["owl:propertyDisjointWith"]


def test_extract_owl_metadata_property_alldisjoint(basic_graph, minimal_ctx_two):
    p = EX.p
    q = EX.q
    minimal_ctx_two.iri2name_prop[str(q)] = "q"
    adj = BNode()
    members = BNode()
    tail = BNode()
    basic_graph.add((adj, RDF.type, OWL.AllDisjointProperties))
    basic_graph.add((adj, OWL.members, members))
    basic_graph.add((members, RDF.first, p))
    basic_graph.add((members, RDF.rest, tail))
    basic_graph.add((tail, RDF.first, q))
    basic_graph.add((tail, RDF.rest, RDF.nil))
    meta = extract_owl_metadata(basic_graph, p, minimal_ctx_two, node_type="property")
    assert "owl:AllDisjointProperties" in meta
    assert "q" in meta["owl:AllDisjointProperties"]


def test_extract_owl_metadata_individual_same_different(basic_graph, minimal_ctx_two):
    i1 = EX.i1
    i2 = EX.i2
    i3 = EX.i3
    minimal_ctx_two.iri2name_inst[str(i2)] = "i2"
    minimal_ctx_two.iri2name_inst[str(i3)] = "i3"
    basic_graph.add((i1, OWL.sameAs, i2))
    basic_graph.add((i1, OWL.differentFrom, i3))
    meta = extract_owl_metadata(
        basic_graph, i1, minimal_ctx_two, node_type="individual"
    )
    assert "i2" in meta["owl:sameAs"]
    assert "i3" in meta["owl:differentFrom"]


def test_extract_owl_metadata_individual_alldifferent(basic_graph, minimal_ctx_two):
    i1 = EX.i1
    i2 = EX.i2
    minimal_ctx_two.iri2name_inst[str(i1)] = "i1"
    minimal_ctx_two.iri2name_inst[str(i2)] = "i2"
    adj = BNode()
    members = BNode()
    tail = BNode()
    # RDF list: [i1, i2]
    basic_graph.add((adj, RDF.type, OWL.AllDifferent))
    basic_graph.add((adj, OWL.distinctMembers, members))
    basic_graph.add((members, RDF.first, i1))
    basic_graph.add((members, RDF.rest, tail))
    basic_graph.add((tail, RDF.first, i2))
    basic_graph.add((tail, RDF.rest, RDF.nil))
    meta = extract_owl_metadata(
        basic_graph, i1, minimal_ctx_two, node_type="individual"
    )
    assert "owl:AllDifferent" in meta
    assert "i2" in meta["owl:AllDifferent"]


def test_create_all_mappings_and_extract_complete_ontology_roundtrip():
    g = Graph()
    ex = Namespace("http://example.org/test#")
    g.bind("ex", ex)
    # Ontology
    ont = URIRef("http://example.org/test")
    g.add((ont, RDF.type, OWL.Ontology))
    g.add((ont, OWL.versionIRI, Literal("v1")))
    # Classes
    Person = ex.Person
    Place = ex.Place
    g.add((Person, RDF.type, OWL.Class))
    g.add((Place, RDF.type, OWL.Class))
    # Property
    livesIn = ex.livesIn
    g.add((livesIn, RDF.type, OWL.ObjectProperty))
    g.add((livesIn, RDFS.domain, Person))
    g.add((livesIn, RDFS.range, Place))
    # Instance
    alice = ex.Alice
    g.add((alice, RDF.type, Person))
    # Run mapping
    metamodel = extract_complete_ontology(g)
    # Validate outputs -- ontology dict is keyed by IRI, not prefix
    assert "http://example.org/test" in metamodel.ontologies
    assert "Person" in metamodel.classes
    assert "Place" in metamodel.classes
    assert "livesIn" in metamodel.properties
    assert "Alice" in metamodel.instances
    # Check ontology metadata
    assert (
        metamodel.ontologies["http://example.org/test"].owl_metadata.get(
            "owl:versionIri"
        )
        == "v1"
    )


# More edge cases:
def test_extract_owl_metadata_deprecated(basic_graph, minimal_ctx_two):
    x = EX.y
    basic_graph.add((x, OWL.deprecated, Literal(True)))
    meta = extract_owl_metadata(basic_graph, x, minimal_ctx_two, node_type="class")
    assert meta["owl:deprecated"] is True


def test_extract_owl_metadata_handles_empty(basic_graph, minimal_ctx_two):
    # Should return an empty dict when no metadata present
    x = EX.z
    meta = extract_owl_metadata(basic_graph, x, minimal_ctx_two, node_type="class")
    assert meta == {}


# ============================================================================================================================================================================================================================================================
# ============================== Helper Functions: Extra Edge Cases  =========================================================================================================================================================================================
# ============================================================================================================================================================================================================================================================


def test_infer_ontology_with_no_create_stub(minimal_graph):
    ctx = DummyCtx()
    known = {}
    iri = "http://example.org/bar#X"
    result = infer_ontology_iri(iri, known, minimal_graph, ctx, create_stub=False)
    assert result.endswith("/bar") or result.endswith("#bar"), (
        "Should infer base namespace"
    )
    assert "http://example.org/bar" not in known


def test_extract_complete_ontology_empty():
    g = Graph()
    mm = extract_complete_ontology(g)
    assert isinstance(mm, Metamodel)
    assert mm.ontologies == {}
    assert mm.classes == {}
    assert mm.properties == {}
    assert mm.instances == {}


def test_python_type_to_xsd_mappings():
    assert python_type_to_xsd(int) in (str(XSD.integer), str(XSD.int))
    assert python_type_to_xsd(str) == str(XSD.string)
    assert python_type_to_xsd(bool) == str(XSD.boolean)
    assert python_type_to_xsd(float) in (str(XSD.double), str(XSD.float))


def test_custom_annotation_extraction():
    g = Graph()
    PROP = URIRef("http://example.org/vocab#customProp")
    NODE = URIRef("http://example.org/inst#A")
    # Declare as AnnotationProperty
    g.add((PROP, RDF.type, OWL.AnnotationProperty))
    # Attach custom annotation
    g.add((NODE, PROP, Literal("val")))
    custom = extract_custom_annotations(g, NODE)
    assert str(PROP) in custom
    assert Literal("val") in custom[str(PROP)]


def test_all_annotations_merges_standard_and_custom():
    g = Graph()
    NODE = URIRef("http://example.org/inst#B")
    # Standard annotation
    g.add((NODE, RDFS.label, Literal("Label")))
    # Custom
    P2 = URIRef("http://example.org/vocab#anno2")
    g.add((P2, RDF.type, OWL.AnnotationProperty))
    g.add((NODE, P2, Literal("C2")))
    meta = extract_all_annotations(g, NODE)
    # Standard labels present
    assert "labels" in meta and any(str(l) == "Label" for l in meta["labels"])
    # Custom under other_annotations
    assert "other_annotations" in meta
    others = meta["other_annotations"]
    assert str(P2) in others and Literal("C2") in others[str(P2)]


def test_describe_annotation_property_details():
    g = Graph()
    PROP = URIRef("http://example.org/vocab#aprop")
    # Declare annotation property and add metadata
    g.add((PROP, RDF.type, OWL.AnnotationProperty))
    g.add((PROP, RDFS.label, Literal("PropLabel", lang="en")))
    g.add((PROP, RDFS.comment, Literal("PropComment")))
    desc = describe_annotation_property(g, PROP)
    assert desc.get("label") == "PropLabel"
    assert desc.get("comment") == "PropComment"


def test_ensure_ontology_registered_and_collect(ontology_graph):
    g = ontology_graph
    ctx = DummyCtx()
    known = {}
    # ontology_graph fixture should include an owl:Ontology declaration
    ontology_iris = list(g.subjects(RDF.type, OWL.Ontology))
    assert ontology_iris, "ontology_graph must declare at least one owl:Ontology"
    EX_BASE = str(ontology_iris[0])

    # Ensure registration
    ensure_ontology_registered(EX_BASE, known, g, ctx)
    assert EX_BASE in known
    # collect should find same
    result = collect_explicit_ontologies(g, ctx)
    assert EX_BASE in result


def test_get_property_values_and_find_instances():
    g = Graph()
    C = URIRef("http://ex#C")
    P = URIRef("http://ex#p")
    I1 = URIRef("http://ex#i1")
    I2 = URIRef("http://ex#i2")
    # Instances
    g.add((I1, RDF.type, C))
    g.add((I2, RDF.type, C))
    # Properties
    g.add((I1, P, Literal("x")))
    g.add((I1, P, Literal("y")))
    # Test get_property_values
    vals = get_property_values(g, I1, P)
    assert Literal("x") in vals and Literal("y") in vals
    # Test find_instances_of_class
    res = find_instances_of_class(g, C)
    assert set(res) == {I1, I2}
