import ast
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import libcst as cst
import pytest
import textwrap
from libcst import CSTValidationError

from akg.automated_ontology_generation import modify_ogm_script
from akg.automated_ontology_generation.modify_ogm_script import (
    PropertySymbol,
    ClassInformation,
    _is_factory_call_to,
    _is_any_factory_call,
    _literal_str_value,
    _is_irirefs_for_ontology,
    extract_from_generated,
    index_module,
    _last_segment_from_iri,
    _last_ident,
    _gather_direct_bases_map,
    infer_property_kinds,
    resolve_ontology_identity,
    detect_decorator_target_from_old_module,
    _retarget_irirefs_decorator,
    _retarget_rdfs_is_defined_by,
)

from akg.automated_ontology_generation.modify_ogm_script import (
    DEV_RE,
    parse_version,
    bump_for_preview,
    finalize_version_info,
    _make_string_like,
    set_owl_version_info,
    get_owl_version_info,
    _build_bump_content,
    _to_safe_triple_quoted,
    _normalize_doc_lines,
    upsert_class_docstring_bump,
)


from akg.automated_ontology_generation.modify_ogm_script import (
    index_module,
    ExtractionResult,
    CSTPatchApplier,
)

from akg.automated_ontology_generation.modify_ogm_script import (
    OGMPatchApplier,
    apply_patch_hybrid,
    index_module,
    ExtractionResult,
)

from conftest import (
    _build_patch,
    pm,
    strip,
    _FakeMM,
    _FakeOnt,
    _mm_with,
    _render,
    _norm_docstring,
    GEN_SRC,
    _strip_future_annotations,
    _mk_patch,
)

# ==========================================================
# =============== Data Structures & Helpers ================
# ==========================================================


def test_is_factory_call_to_strict_match_object():
    call = cst.parse_expression("Chem.create_object_property('hasPart')")
    assert _is_factory_call_to(call, "Chem", "create_object_property") is True
    # wrong ontology name
    assert _is_factory_call_to(call, "Bio", "create_object_property") is False
    # wrong method
    assert _is_factory_call_to(call, "Chem", "create_datatype_property") is False


def test_is_factory_call_to_strict_match_datatype():
    call = cst.parse_expression("Ont.create_datatype_property('label')")
    assert _is_factory_call_to(call, "Ont", "create_datatype_property") is True


def test_is_any_factory_call_loose_detection():
    assert (
        _is_any_factory_call(cst.parse_expression("X.create_object_property('p')"))
        == "object"
    )
    assert (
        _is_any_factory_call(cst.parse_expression("X.create_datatype_property('p')"))
        == "datatype"
    )
    # Non-attribute calls / unexpected attribute names
    assert (
        _is_any_factory_call(cst.parse_expression("create_object_property('p')"))
        is None
    )
    assert _is_any_factory_call(cst.parse_expression("X.make_property('p')")) is None


@pytest.mark.parametrize(
    "literal,expected",
    [
        ("'a'", "a"),
        ('"b"', "b"),
        ("'a\\nb'", "a\nb"),
        ("'\\u0041'", "A"),
    ],
)
def test_literal_str_value_valid(literal, expected):
    ss = cst.SimpleString(literal)
    assert _literal_str_value(ss) == expected


def test_literal_str_value_invalid_returns_none():
    # Lexically valid token, but invalid escape at evaluation time
    ss = cst.SimpleString('"\\xZZ"')
    assert _literal_str_value(ss) is None


def test_simple_string_unmatched_quote_raises():
    with pytest.raises(CSTValidationError):
        cst.SimpleString("'oops")


def test_is_irirefs_for_ontology_true():
    dec = cst.Decorator(decorator=cst.parse_expression("Ont.irirefs(p='PropClass')"))
    assert _is_irirefs_for_ontology(dec, "Ont") is True


def test_is_irirefs_for_ontology_false_various():
    # Not a call
    dec = cst.Decorator(decorator=cst.parse_expression("Ont.irirefs"))
    assert _is_irirefs_for_ontology(dec, "Ont") is False
    # Different attribute
    dec = cst.Decorator(decorator=cst.parse_expression("Ont.other(p='X')"))
    assert _is_irirefs_for_ontology(dec, "Ont") is False
    # Different base name
    dec = cst.Decorator(decorator=cst.parse_expression("Chem.irirefs(p='X')"))
    assert _is_irirefs_for_ontology(dec, "Ont") is False


def test_index_module_collects_imports_and_property_symbols_strict_and_loose():
    src = textwrap.dedent(
        """
        from x import y
        import z as zz

        # strict matches for Ont
        hasPart = Ont.create_object_property("hasPart")
        label   = Ont.create_datatype_property("label")

        # loose matches (unknown ontology symbol but factory name matches)
        related = Something.create_object_property("related")
        value   = Something.create_datatype_property("value")
    """
    )
    mod = pm(src)
    idx = index_module(mod, ontology_name="Ont")
    # imports
    assert len(idx.imports) == 2

    # factory symbols
    assert "hasPart" in idx.object_property_symbols
    assert isinstance(idx.object_property_symbols["hasPart"], PropertySymbol)
    assert "label" in idx.datatype_property_symbols

    # loose path: also recognized
    assert "related" in idx.object_property_symbols
    assert "value" in idx.datatype_property_symbols


def test_index_module_class_bodies_props_docstrings_decorators_irirefs_kwargs():
    src = textwrap.dedent(
        '''
        class Ontology:
            """doc for ontology root"""

        @Ont.irirefs(givenName=GivenName, hasPart=HasPart)
        class Person(BaseOntology):
            """A docstring first line."""
            givenName: Annotated[str, Field(description="The given name")] = None
            age: Annotated[int, Field(gt=0)] = None
            # non-AnnAssign should be ignored
            x = 1

        class GivenName(DatatypeProperty): pass
        class HasPart(ObjectProperty): pass
    '''
    )
    mod = pm(src)
    idx = index_module(mod, ontology_name="Ont")

    # class order preserved
    assert idx.class_order == ["Ontology", "Person", "GivenName", "HasPart"]

    # Person snapshot
    person = idx.classes["Person"]
    assert isinstance(person, ClassInformation)
    # Bases are stringified exactly
    assert person.bases == ["BaseOntology"]
    # Docstring extracted and literal-escaped -> plain python string
    assert "A docstring first line." in (person.docstring or "")
    # AnnAssigns captured by name
    assert set(person.props.keys()) == {"givenName", "age"}
    # Decorators kept
    assert len(person.decorators) == 1
    # irirefs kwargs only capture bare Name values
    assert person.irirefs_kwargs == {"givenName": "GivenName", "hasPart": "HasPart"}


def test_index_module_irirefs_kwargs_ignore_non_name_values():
    src = textwrap.dedent(
        """
        @Ont.irirefs(a=foo.bar, b='NotName', c=Name, d=Name.attr)
        class X(ObjectProperty): pass
    """
    )
    idx = index_module(pm(src), ontology_name="Ont")
    X = idx.classes["X"]
    assert X.irirefs_kwargs == {"c": "Name"}


def test_index_module_property_class_buckets_from_inheritance():
    src = textwrap.dedent(
        """
        class ObjectProperty: pass
        class TransitiveProperty(ObjectProperty): pass
        class DatatypeProperty: pass

        class R(ObjectProperty): pass
        class T(TransitiveProperty): pass
        class D(DatatypeProperty): pass
        class C: pass
    """
    )
    idx = index_module(pm(src), ontology_name="Ont")
    # EXPECT TransitiveProperty to be treated as an object-property class
    assert set(idx.object_properties.keys()) == {"R", "T", "TransitiveProperty"}
    assert set(idx.datatype_properties.keys()) == {"D"}
    assert "C" in idx.classes and not idx.classes["C"].is_property


@pytest.mark.parametrize(
    "iri,expected",
    [
        ("http://ex.org/foo#Bar", "Bar"),
        ("http://ex.org/foo/Bar", "Bar"),
        ("ex:Bar", "Bar"),
        ("http://ex.org/foo/", "foo"),
        ("http://ex.org/foo#", "foo"),
    ],
)
def test_last_segment_from_iri(iri, expected):
    assert _last_segment_from_iri(iri) == expected


def test_last_ident_basic_and_attribute():
    assert _last_ident(cst.parse_expression("Name")) == "Name"
    assert _last_ident(cst.parse_expression("pkg.Name")) == "Name"
    # Unknown node kinds -> empty string
    assert _last_ident(cst.parse_expression("(1+2)")) == ""


def test_gather_direct_bases_map_and_infer_property_kinds_chain():
    src = textwrap.dedent(
        """
        class ObjectProperty: pass
        class TransitiveProperty(ObjectProperty): pass
        class DatatypeProperty: pass

        class A(ObjectProperty): pass
        class B(A): pass               # inherits object via A
        class C(TransitiveProperty): pass
        class D(DatatypeProperty): pass
        class E(B): pass               # object via B
        class F: pass
    """
    )
    mod = pm(src)
    bases_map = _gather_direct_bases_map(mod)
    assert bases_map["B"] == ["A"]
    assert bases_map["C"] == ["TransitiveProperty"]

    kinds = infer_property_kinds(mod)
    assert kinds["A"] == "object"
    assert kinds["B"] == "object"
    assert kinds["C"] == "object"  # TransitiveProperty -> object
    assert kinds["D"] == "datatype"
    assert kinds["E"] == "object"
    assert kinds["F"] is None


def test_resolve_ontology_identity_by_python_name():
    mm = _mm_with(
        **{
            "http://ex.org/chem#": _FakeOnt(
                python_name="Chem", namespace_iri="http://ex.org/chem#"
            ),
            "http://ex.org/bio#": _FakeOnt(
                python_name="Bio", namespace_iri="http://ex.org/bio#"
            ),
        }
    )
    deco, iri = resolve_ontology_identity(mm, "Bio")
    assert (deco, iri) == ("Bio", "http://ex.org/bio#")


def test_resolve_ontology_identity_by_exact_iri():
    mm = _mm_with(
        **{
            "http://ex.org/chem#": _FakeOnt(
                python_name=None, namespace_iri="http://ex.org/chem#"
            )
        }
    )
    deco, iri = resolve_ontology_identity(mm, "http://ex.org/chem#")
    assert (
        deco == "chem" or deco == "Chem"
    )  # derived from last segment if python_name is None
    assert iri == "http://ex.org/chem#"


def test_resolve_ontology_identity_by_namespace_iri():
    mm = _mm_with(
        **{
            "http://ex.org/chem#": _FakeOnt(
                python_name=None, namespace_iri="http://ex.org/chem#"
            )
        }
    )
    deco, iri = resolve_ontology_identity(mm, "http://ex.org/chem#")
    assert iri == "http://ex.org/chem#"


def test_resolve_ontology_identity_by_last_segment_of_iri_or_namespace():
    mm = _mm_with(
        **{
            "http://ex.org/onto/chem#": _FakeOnt(
                python_name=None, namespace_iri="http://ex.org/onto/chem#"
            ),
            "http://ex.org/onto/bio#": _FakeOnt(
                python_name="Bio", namespace_iri="http://ex.org/onto/bio#"
            ),
        }
    )
    deco, iri = resolve_ontology_identity(mm, "chem")
    assert iri == "http://ex.org/onto/chem#"
    assert deco in ("chem", "Chem")
    deco2, iri2 = resolve_ontology_identity(mm, "bio")
    assert iri2 == "http://ex.org/onto/bio#"
    assert deco2 == "Bio"  # because python_name exists


def test_resolve_ontology_identity_by_prefix_then_fallback_smallest_iri():
    mm = _mm_with(
        **{
            "http://z.example/#": _FakeOnt(
                python_name=None, namespace_iri="http://z.example/#", prefix=None
            ),
            "http://a.example/#": _FakeOnt(
                python_name="A", namespace_iri="http://a.example/#", prefix="a"
            ),
        }
    )
    # prefix match
    deco, iri = resolve_ontology_identity(mm, "a")
    assert (deco, iri) == ("A", "http://a.example/#")

    # no request -> fallback to lexicographically smallest IRI
    deco2, iri2 = resolve_ontology_identity(mm, None)
    assert iri2 == "http://a.example/#"
    assert deco2 == "A" or deco2 == "a"


def test_detect_decorator_target_from_old_module_finds_first_irirefs_base():
    src = textwrap.dedent(
        """
        @Chem.irirefs()
        class A: pass

        @Bio.irirefs(x=Y)
        class B: pass
    """
    )
    assert detect_decorator_target_from_old_module(pm(src)) == "Chem"


def test_detect_decorator_target_from_old_module_none_when_absent():
    src = "class A: pass"
    assert detect_decorator_target_from_old_module(pm(src)) is None


def test_retarget_irirefs_decorator_rewrites_base_only():
    mod = cst.parse_module(textwrap.dedent("@Chem.irirefs(a=A)\nclass X: pass\n"))
    cls = mod.body[0]  # ClassDef
    new = _retarget_irirefs_decorator(cls, "Ont")

    # Use a temporary Module to render the decorator node
    render_mod = cst.Module([new])
    dec_code = render_mod.code_for_node(new.decorators[0])
    assert dec_code.strip() == "@Ont.irirefs(a=A)"


def test_retarget_irirefs_decorator_noop_when_no_decorators():
    mod = cst.parse_module("class X: pass\n")
    cls = mod.body[0]
    new = _retarget_irirefs_decorator(cls, "Ont")
    assert new is cls


def test_retarget_rdfs_is_defined_by_replaces_rhs_with_name_target():
    src = textwrap.dedent(
        """
        class X:
            rdfs_isDefinedBy = something.other
            z = 1
    """
    )
    cls = pm(src).body[0]
    new = _retarget_rdfs_is_defined_by(cls, "Ont")
    # Render the modified class to code
    render_mod = cst.Module([new])
    code = render_mod.code_for_node(new)

    assert "rdfs_isDefinedBy = Ont" in code
    assert "z = 1" in code  # rest preserved


def test_retarget_rdfs_is_defined_by_ignores_other_assignments():
    src = textwrap.dedent(
        """
        class X:
            not_this = 123
    """
    )
    cls = pm(src).body[0]
    new = _retarget_rdfs_is_defined_by(cls, "Ont")
    render_mod = cst.Module([new])
    orig_mod = cst.Module([cls])
    assert render_mod.code_for_node(new) == orig_mod.code_for_node(cls)


# ==========================================================
# =============== Version Info Helpers =====================
# ==========================================================


@pytest.mark.parametrize(
    "s,expected",
    [
        ("0.0.0", (0, 0, 0, None)),
        ("1.2.3", (1, 2, 3, None)),
        ("10.20.30-dev7", (10, 20, 30, 7)),
        ("  3.4.5-dev1  ", (3, 4, 5, 1)),
    ],
)
def test_parse_version_valid(s, expected):
    assert DEV_RE.match(s.strip())
    assert parse_version(s) == expected


@pytest.mark.parametrize(
    "s",
    [
        "",
        "1",
        "1.2",
        "1.2.3.4",
        "a.b.c",
        "1.2.x",
        "1.2.3-dev",
        "1.2.3-devX",
        "v1.2.3",
    ],
)
def test_parse_version_invalid(s):
    with pytest.raises(ValueError):
        parse_version(s)


def test_bump_for_preview_no_dev_adds_dev1():
    assert bump_for_preview("1.2.3") == "1.2.4-dev1"


def test_bump_for_preview_with_dev_increments_dev():
    assert bump_for_preview("1.2.3-dev2") == "1.2.3-dev3"


def test_finalize_version_info_strips_dev():
    assert finalize_version_info("1.2.3") == "1.2.3"
    assert finalize_version_info("1.2.3-dev9") == "1.2.3"


def test_make_string_like_defaults_to_double_quotes_when_prefer_none():
    ss = _make_string_like("1.0.0", None)
    assert isinstance(ss, cst.SimpleString)
    assert ss.value == '"1.0.0"'


def test_make_string_like_preserves_single_quote_style():
    prefer = cst.SimpleString("'abc'")
    ss = _make_string_like("2.0.0-dev1", prefer)
    assert ss.value == "'2.0.0-dev1'"


def test_make_string_like_preserves_double_quote_style():
    prefer = cst.SimpleString('"abc"')
    ss = _make_string_like("2.0.0-dev2", prefer)
    assert ss.value == '"2.0.0-dev2"'


def test_set_get_version_plain_assign_updates_and_preserves_quote():
    src = """
        class Ont:
            owl_versionInfo = '1.0.0'
    """
    mod = pm(src)
    mod2 = set_owl_version_info(mod, "Ont", "1.0.1-dev1")
    code = _render(mod2)
    assert "owl_versionInfo = '1.0.1-dev1'" in code
    # read back
    assert get_owl_version_info(mod2, "Ont") == "1.0.1-dev1"


def test_set_get_version_annassign_with_value_updates_and_preserves_quote():
    src = """
        from typing import ClassVar
        class Ont:
            owl_versionInfo: ClassVar[str] = "1.0.0"
    """
    mod = pm(src)
    mod2 = set_owl_version_info(mod, "Ont", "1.0.1-dev2")
    code = _render(mod2)
    assert 'owl_versionInfo: ClassVar[str] = "1.0.1-dev2"' in code
    assert get_owl_version_info(mod2, "Ont") == "1.0.1-dev2"


def test_set_version_annassign_without_value_adds_default_equal_and_value():
    src = """
        from typing import ClassVar
        class Ont:
            owl_versionInfo: ClassVar[str]
    """
    mod = pm(src)
    mod2 = set_owl_version_info(mod, "Ont", "9.9.9")
    code = _render(mod2)
    assert 'owl_versionInfo: ClassVar[str] = "9.9.9"' in code
    assert get_owl_version_info(mod2, "Ont") == "9.9.9"


def test_set_version_inserts_when_missing_no_docstring_inserts_at_top():
    src = """
        class Ont:
            pass
    """
    mod = pm(src)
    mod2 = set_owl_version_info(mod, "Ont", "2.0.0")
    code = _render(mod2)
    # Should be the first statement in the class body
    assert (
        'class Ont:\n    owl_versionInfo = "2.0.0"\n    pass' in code
        or 'class Ont:\n    owl_versionInfo = "2.0.0"\n' in code
    )
    assert get_owl_version_info(mod2, "Ont") == "2.0.0"


def test_set_version_inserts_after_docstring_when_present():
    src = '''
        class Ont:
            """Ontology doc."""
            pass
    '''
    mod = pm(src)
    mod2 = set_owl_version_info(mod, "Ont", "3.1.4")
    code = _render(mod2)
    # After the docstring, before 'pass'
    assert (
        'class Ont:\n    """Ontology doc."""\n    owl_versionInfo = "3.1.4"\n    pass'
        in code
        or 'class Ont:\n    """Ontology doc."""\n    owl_versionInfo = "3.1.4"' in code
    )
    assert get_owl_version_info(mod2, "Ont") == "3.1.4"


def test_set_version_dedupes_multiple_version_lines_keeps_updated():
    src = """
        class Ont:
            owl_versionInfo = "0.1.0"
            owl_versionInfo = "0.2.0"
    """
    mod = pm(src)
    mod2 = set_owl_version_info(mod, "Ont", "0.3.0")
    code = _render(mod2)
    # Only one remaining and equals 0.3.0
    assert code.count("owl_versionInfo") == 1
    assert 'owl_versionInfo = "0.3.0"' in code


def test_get_version_returns_none_when_absent_or_non_literal_value():
    src = """
        class Ont:
            x = 1
            owl_versionInfo = SOME_NAME
    """
    mod = pm(src)
    assert get_owl_version_info(mod, "Ont") is None

    src2 = """
        class Ont:
            pass
    """
    mod2 = pm(src2)
    assert get_owl_version_info(mod2, "Ont") is None


def test_build_bump_content_uses_utc_and_expected_format(monkeypatch):
    # Freeze datetime.now(timezone.utc)
    class DummyDatetime:
        @classmethod
        def now(cls, tz):
            assert tz is timezone.utc
            return datetime(2025, 1, 2, 3, 4, 5, tzinfo=timezone.utc)

        # allow code to call .isoformat on returned datetime (done above)

    # Monkeypatch the module's datetime reference
    monkeypatch.setattr(modify_ogm_script, "datetime", DummyDatetime)
    # timezone.utc is imported directly in the module; keep as is.

    line = _build_bump_content("9.8.7")
    assert (
        line
        == "Updated by Ontology Agent at 2025-01-02T03:04:05+00:00 to version: 9.8.7"
    )


def test_to_safe_triple_quoted_chooses_double_triple_when_free():
    s = _to_safe_triple_quoted("Hello")
    assert isinstance(s, cst.SimpleString)
    text = ast.literal_eval(s.value)
    # Should wrap exactly the content, no leading blank line before text
    assert text.strip() == "Hello"


def test_to_safe_triple_quoted_switches_to_single_triple_if_double_present():
    s = _to_safe_triple_quoted('This has """ inside')
    text = ast.literal_eval(s.value)
    assert 'This has """' in text  # preserved content
    # Using ''' wrapper; value should start with ''' representation
    assert s.value.startswith("'''")


def test_to_safe_triple_quoted_escapes_if_both_triple_styles_present():
    both = "has \"\"\" and ''' inside"
    s = _to_safe_triple_quoted(both)
    v = ast.literal_eval(s.value)
    assert "has \"\"\" and ''' inside" in v
    # both triple-quote styles existed; module escapes both minimally
    assert '\\"""' in s.value or "\\'''" in s.value


def test_normalize_doc_lines_trims_and_collapses():
    lines = [
        "   ",
        " First line   ",
        "",
        "",
        "Second",
        "  ",
        "",
        "Third  ",
        "   ",
    ]
    out = _normalize_doc_lines(lines)
    assert out == [" First line", "", "Second", "", "Third"]


def _freeze_datetime(
    monkeypatch, year=2025, month=1, day=2, hour=3, minute=4, second=5
):
    class DummyDatetime:
        @classmethod
        def now(cls, tz):
            assert tz is timezone.utc
            return datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)

    monkeypatch.setattr(modify_ogm_script, "datetime", DummyDatetime)


def _extract_class_docstring_text(mod: cst.Module, class_name: str) -> str | None:
    # Evaluate the first statement inside the class if it's a string literal docstring
    for node in mod.body:
        if isinstance(node, cst.ClassDef) and node.name.value == class_name:
            body_items = list(node.body.body)
            if (
                body_items
                and isinstance(body_items[0], cst.SimpleStatementLine)
                and len(body_items[0].body) == 1
                and isinstance(body_items[0].body[0], cst.Expr)
                and isinstance(body_items[0].body[0].value, cst.SimpleString)
            ):
                try:
                    return ast.literal_eval(body_items[0].body[0].value.value)
                except Exception:
                    return None
    return None


def test_upsert_docstring_bump_inserts_when_missing(monkeypatch):
    _freeze_datetime(monkeypatch)
    src = """
        class Ont:
            pass
    """
    mod = pm(src)
    new = upsert_class_docstring_bump(mod, "Ont", "1.2.3")
    text = _extract_class_docstring_text(new, "Ont")
    assert text is not None
    lines = _norm_docstring(text)
    assert lines == [
        "Updated by Ontology Agent at 2025-01-02T03:04:05+00:00 to version: 1.2.3"
    ]


def test_upsert_docstring_bump_appends_with_single_blank_after_content(monkeypatch):
    _freeze_datetime(monkeypatch)
    src = '''
        class Ont:
            """Title Line

            Old content line.

            Updated by Ontology Agent at 2020-01-01T00:00:00+00:00 to version: 0.1.0
            """
            pass
    '''
    mod = pm(src)
    new = upsert_class_docstring_bump(mod, "Ont", "2.0.0")
    text = _extract_class_docstring_text(new, "Ont")
    assert text is not None
    lines = _norm_docstring(text)
    assert lines == [
        "Title Line",
        "",
        "Old content line.",
        "",
        "Updated by Ontology Agent at 2025-01-02T03:04:05+00:00 to version: 2.0.0",
    ]


def test_upsert_docstring_bump_idempotent_replaces_prior_bumps_only(monkeypatch):
    _freeze_datetime(monkeypatch)
    src = '''
        class Ont:
            """
            Intro.

            Updated by Ontology Agent at 2022-03-04T05:06:07+00:00 to version: 0.9.0
            Updated by Ontology Agent at 2023-03-04T05:06:07+00:00 to version: 0.9.1
            """
    '''
    mod = pm(src)
    once = upsert_class_docstring_bump(mod, "Ont", "3.0.0")
    # Run again with a different version; should replace the bump line, not duplicate
    _freeze_datetime(monkeypatch, 2026, 2, 3, 4, 5, 6)
    twice = upsert_class_docstring_bump(once, "Ont", "3.1.0")
    text = _extract_class_docstring_text(twice, "Ont")
    assert text is not None
    lines = _norm_docstring(text)
    assert lines == [
        "Intro.",
        "",
        "Updated by Ontology Agent at 2026-02-03T04:05:06+00:00 to version: 3.1.0",
    ]


def test_upsert_docstring_bump_does_not_touch_other_classes(monkeypatch):
    _freeze_datetime(monkeypatch)
    src = """
        class A:
            \"\"\"A doc.\"\"\"
            pass

        class B:
            pass
    """
    mod = pm(src)
    new = upsert_class_docstring_bump(mod, "B", "0.0.1")
    # A remains unchanged
    a_text = _extract_class_docstring_text(new, "A")
    assert a_text == "A doc."
    # B gets a fresh bump docstring
    b_text = _extract_class_docstring_text(new, "B")
    assert b_text is not None
    b_lines = _norm_docstring(b_text)
    assert b_lines == [
        "Updated by Ontology Agent at 2025-01-02T03:04:05+00:00 to version: 0.0.1"
    ]


# ==========================================================
# ============= Extraction from NEW script (CST) ===========
# ==========================================================


def test_extract_from_generated_happy_path_all_buckets():
    mod = pm(GEN_SRC)
    new_ix = index_module(mod, ontology_name="Ont")

    # patch requests:
    # - add classes Person & Address (Order deliberately omitted)
    # - add property classes: HasPart (object), GivenName (datatype)
    # - extend Person with givenName (datatype) and hasPart (object)
    # - extend Address with street (datatype)
    patch = _build_patch(
        add_classes=[SimpleNamespace(name="Person"), SimpleNamespace(name="Address")],
        add_object_properties=["HasPart"],
        add_datatype_properties=["GivenName"],
        extend_classes=[
            SimpleNamespace(
                class_name="Person",
                add_object_properties=["hasPart"],
                add_datatype_properties=["givenName"],
            ),
            SimpleNamespace(
                class_name="Address",
                add_object_properties=[],  # none
                add_datatype_properties=["street"],
            ),
        ],
    )

    res = extract_from_generated(new_ix, patch)

    # New classes: exact cst.ClassDef nodes for Person and Address only
    assert set(res.new_classes.keys()) == {"Person", "Address"}
    assert isinstance(res.new_classes["Person"], cst.ClassDef)
    assert isinstance(res.new_classes["Address"], cst.ClassDef)

    # New property classes: both object & datatype selected
    assert set(res.new_property_classes.keys()) == {"HasPart", "GivenName"}
    assert isinstance(res.new_property_classes["HasPart"], cst.ClassDef)
    assert isinstance(res.new_property_classes["GivenName"], cst.ClassDef)

    # Class extensions: exact AnnAssign nodes copied from the NEW index
    assert set(res.class_extensions.keys()) == {"Person", "Address"}

    # Sanity: the nodes match the ones in the index (object identity not guaranteed, but structure is)
    person_ann = new_ix.classes["Person"].props
    addr_ann = new_ix.classes["Address"].props

    # Ensure the same property names were captured
    person_props = res.class_extensions["Person"]
    names_person = {
        a.target.value
        for a in person_props
        if isinstance(a, cst.AnnAssign) and isinstance(a.target, cst.Name)
    }
    assert names_person == {"givenName", "hasPart"}

    addr_props = res.class_extensions["Address"]
    names_addr = {
        a.target.value
        for a in addr_props
        if isinstance(a, cst.AnnAssign) and isinstance(a.target, cst.Name)
    }
    assert names_addr == {"street"}

    # Node text round-trip check (ensures we picked the exact annotated fields)
    mod_tmp = cst.Module(person_props)
    for nm in names_person:
        assert any(nm in mod_tmp.code_for_node(a) for a in person_props)

    mod_tmp2 = cst.Module(addr_props)
    for nm in names_addr:
        assert any(nm in mod_tmp2.code_for_node(a) for a in addr_props)


def test_extract_from_generated_ignores_missing_new_class_and_props():
    mod = pm(GEN_SRC)
    new_ix = index_module(mod, ontology_name="Ont")

    # ask for a non-existing class & non-existing props; should be ignored
    patch = _build_patch(
        add_classes=[SimpleNamespace(name="DoesNotExist")],
        add_object_properties=["NoSuchProp"],
        add_datatype_properties=["AlsoMissing"],
        extend_classes=[
            SimpleNamespace(
                class_name="DoesNotExist",
                add_object_properties=["nope"],
                add_datatype_properties=["nope2"],
            ),
            SimpleNamespace(
                class_name="Person",
                add_object_properties=["notAFieldHere"],  # not present as AnnAssign
                add_datatype_properties=[],
            ),
        ],
    )

    res = extract_from_generated(new_ix, patch)
    assert res.new_classes == {}  # none found by name
    assert res.new_property_classes == {}  # none match
    # Person extension requested but property not found in Person.props -> nothing added
    assert "Person" not in res.class_extensions


def test_extract_from_generated_accepts_objects_with_name_attr_and_strings():
    mod = pm(GEN_SRC)
    new_ix = index_module(mod, ontology_name="Ont")

    # mix of strings and objects with .name for both classes & properties
    patch = _build_patch(
        add_classes=[SimpleNamespace(name="Order"), SimpleNamespace(name="Person")],
        add_object_properties=[
            SimpleNamespace(name="Related")
        ],  # TransitiveProperty -> object
        add_datatype_properties=[SimpleNamespace(name="GivenName")],
        extend_classes=[
            SimpleNamespace(
                class_name="Order",
                add_object_properties=[
                    SimpleNamespace(name="orderId")
                ],  # (not an object prop; it's a field in class)
                add_datatype_properties=[],
            ),
            SimpleNamespace(
                class_name="Person",
                add_object_properties=[SimpleNamespace(name="hasPart")],
                add_datatype_properties=[SimpleNamespace(name="givenName")],
            ),
        ],
    )

    res = extract_from_generated(new_ix, patch)

    # classes present
    assert set(res.new_classes.keys()) == {"Order", "Person"}
    # property classes from both buckets
    assert set(res.new_property_classes.keys()) == {"Related", "GivenName"}

    # extensions captured where fields exist
    assert "Order" in res.class_extensions
    order_fields = {
        a.target.value
        for a in res.class_extensions["Order"]
        if isinstance(a.target, cst.Name)
    }
    assert order_fields == {"orderId"}

    assert "Person" in res.class_extensions
    person_fields = {
        a.target.value
        for a in res.class_extensions["Person"]
        if isinstance(a.target, cst.Name)
    }
    assert person_fields == {"hasPart", "givenName"}


def test_extract_from_generated_no_extend_classes_or_empty_lists():
    mod = pm(GEN_SRC)
    new_ix = index_module(mod, ontology_name="Ont")

    # Only new classes & properties, no extends
    patch = _build_patch(
        add_classes=[SimpleNamespace(name="Address")],
        add_object_properties=["HasPart"],
        add_datatype_properties=["GivenName"],
        extend_classes=[],  # nothing to extend
    )

    res = extract_from_generated(new_ix, patch)
    assert set(res.new_classes.keys()) == {"Address"}
    assert set(res.new_property_classes.keys()) == {"HasPart", "GivenName"}
    assert res.class_extensions == {}

    # Now, extend_classes present but with empty property lists -> still empty
    patch2 = _build_patch(
        add_classes=[],
        add_object_properties=[],
        add_datatype_properties=[],
        extend_classes=[
            SimpleNamespace(
                class_name="Person",
                add_object_properties=[],
                add_datatype_properties=[],
            ),
            SimpleNamespace(
                class_name="Address",
                add_object_properties=[],
                add_datatype_properties=[],
            ),
        ],
    )
    res2 = extract_from_generated(new_ix, patch2)
    assert res2.class_extensions == {}


# ==========================================================
# ===================== CST patcher ========================
# ==========================================================


def test_union_imports_adds_future_and_merges_imports_and_froms():
    old_src = """
        \"\"\"Module doc.\"\"\"

        from x import a
        import y; import z as zz

        class A: pass
    """
    new_src = """
        from x import b
        import z as zz
        import w
    """

    old_ix = index_module(pm(old_src), "Ont")
    new_ix = index_module(pm(new_src), "Ont")
    extracted = ExtractionResult({}, {}, {})

    applier = CSTPatchApplier(old_ix, new_ix, extracted, ontology_name="Ont")
    patched = pm(old_src).visit(applier)

    code = _render(patched)

    # 1) future annotations should be added after docstring
    assert "from __future__ import annotations" in code
    assert code.index('"""Module doc."""') < code.index(
        "from __future__ import annotations"
    )

    # 2) from x import a,b merged (no duplicates)
    assert "from x import a, b" in code or "from x import b, a" in code

    # 3) import y already present; import z as zz deduped; import w added (merge into an existing "import ..." if present)
    # Accept either merged "import y, w" or separate lines; but w must exist once.
    assert (
        code.count("import w") + code.count("import y, w") + code.count("import w, y")
        >= 1
    )
    # z as zz appears once (original), not duplicated
    assert code.count("import z as zz") == 1


def test_union_imports_respects_existing_future_and_insertion_point():
    old_src = """
        \"\"\"Top doc.\"\"\"
        from __future__ import annotations

        import a

        class A: pass
    """
    new_src = """
        import b
        from t import u
    """
    old_ix = index_module(pm(old_src), "Ont")
    new_ix = index_module(pm(new_src), "Ont")
    applier = CSTPatchApplier(old_ix, new_ix, ExtractionResult({}, {}, {}), "Ont")
    patched = pm(old_src).visit(applier)
    code = _render(patched)

    # No duplicate future import
    assert code.count("from __future__ import annotations") == 1

    pos_future = code.index("from __future__ import annotations")

    # Find where "b" ended up: either as a standalone import or merged with "a"
    candidates = [
        "import b\n",
        "import b, a",
        "import a, b",
    ]
    pos_b = None
    for pat in candidates:
        try:
            pos_b = code.index(pat)
            break
        except ValueError:
            continue
    assert pos_b is not None, f"could not find any of {candidates!r} in:\n{code}"
    assert pos_future < pos_b

    # "from t import u" must also be after the future line
    assert pos_future < code.index("from t import u")


def test_insert_property_classes_positions_and_retargeting():
    old_src = """
        class ObjectProperty: pass
        class TransitiveProperty(ObjectProperty): pass
        class DatatypeProperty: pass

        # property classes that already exist
        class P1(ObjectProperty): pass
        class P2(DatatypeProperty): pass

        # factory-based symbols defining more property "tail" positions
        P3 = Ont.create_object_property("P3")
        P4 = Ont.create_datatype_property("P4")

        class SomeOther: pass
    """
    # NEW module defines two new property classes; one object, one datatype
    # Also make one with .irirefs and rdfs_isDefinedBy that need retargeting.
    new_src = """
        class ObjectProperty: pass
        class DatatypeProperty: pass
        class TransitiveProperty(ObjectProperty): pass

        @Old.irirefs(x=X)
        class NewObj(TransitiveProperty):
            rdfs_isDefinedBy = Something.old

        @Old.irirefs(y=Y)
        class NewDt(DatatypeProperty):
            rdfs_isDefinedBy = Something.old
    """
    old_ix = index_module(pm(old_src), "Ont")
    new_ix = index_module(pm(new_src), "Ont")
    # Tell the patcher we want these two property classes inserted
    extracted = ExtractionResult(
        new_classes={},
        new_property_classes={
            "NewObj": new_ix.classes["NewObj"].node,
            "NewDt": new_ix.classes["NewDt"].node,
        },
        class_extensions={},
    )
    applier = CSTPatchApplier(old_ix, new_ix, extracted, ontology_name="Ont")
    patched = pm(old_src).visit(applier)
    code = _render(patched)

    # Ensure retargeting occurred
    assert "@Ont.irirefs(" in code  # both rebuilt to pretty multiline on insert
    assert "rdfs_isDefinedBy = Ont" in code

    # Placement checks:
    # - NewObj (object) should come after the last object-property tail:
    #   the last tail is factory P3 (after P1), then NewObj should appear after that.
    newobj_pos = code.index("class NewObj(")
    p3_pos = code.index('P3 = Ont.create_object_property("P3")')
    assert newobj_pos > p3_pos

    # - NewDt (datatype) should come after the last datatype tail:
    newdt_pos = code.index("class NewDt(")
    p4_pos = code.index('P4 = Ont.create_datatype_property("P4")')
    assert newdt_pos > p4_pos


def test_insert_property_classes_kind_fallback_on_bases_text_when_not_indexed():
    # Old has no properties; NEW has a class whose bases text implies object-kind
    old_src = "class A: pass\n"
    new_src = """
        class ObjectProperty: pass
        class TransitiveProperty(ObjectProperty): pass

        class Fallback(TransitiveProperty): pass
    """
    old_ix = index_module(pm(old_src), "Ont")
    new_ix = index_module(pm(new_src), "Ont")

    # Simulate Fallback not present in new_ix.object_properties/datatype_properties maps
    extracted = ExtractionResult(
        new_classes={},
        new_property_classes={"Fallback": new_ix.classes["Fallback"].node},
        class_extensions={},
    )
    applier = CSTPatchApplier(old_ix, new_ix, extracted, "Ont")
    patched = pm(old_src).visit(applier)
    code = _render(patched)
    # Fallback was inserted (fallback path selected "object" due to TransitiveProperty in bases text)
    assert "class Fallback(TransitiveProperty)" in code


def test_insert_concept_classes_default_and_insert_after():
    old_src = """
        class A: pass
        class B: pass
    """
    new_src = """
        class C:
            pass
        class D:
            pass
    """
    old_ix = index_module(pm(old_src), "Ont")
    new_ix = index_module(pm(new_src), "Ont")
    extracted = ExtractionResult(
        new_classes={
            "C": new_ix.classes["C"].node,
            "D": new_ix.classes["D"].node,
        },
        new_property_classes={},
        class_extensions={},
    )
    # Force "C" to be inserted after "A"; D should go after the last existing class
    applier = CSTPatchApplier(old_ix, new_ix, extracted, "Ont", insert_after={"C": "A"})
    patched = pm(old_src).visit(applier)
    code = _render(patched)
    # Ordering: class A, class C, class B, class D (C right after A; D after last)
    assert (
        code.index("class A")
        < code.index("class C")
        < code.index("class B")
        < code.index("class D")
    )


def test_leave_classdef_replace_and_insert_and_irirefs_upsert_merge():
    old_src = """
        class ObjectProperty: pass
        class DatatypeProperty: pass

        # Old factory symbols (candidates for decorator upsert)
        givenName = Ont.create_datatype_property("givenName")
        hasPart   = Ont.create_object_property("hasPart")

        class Person:
            @Ont.irirefs(old=Old)
            def m(self): pass

            # existing age field
            age: Annotated[int, Field()] = None
    """
    new_src = """
        class DatatypeProperty: pass
        class ObjectProperty: pass

        class Person:
            givenName: Annotated[str, Field()] = None
            hasPart: Annotated["hasPart", Field()] = None
            age: Annotated[int, Field(description="new")] = None
    """
    old_ix = index_module(pm(old_src), "Ont")
    new_ix = index_module(pm(new_src), "Ont")

    # Extract exact AnnAssign nodes for givenName (insert), hasPart (insert), age (replace)
    ext_nodes = [
        new_ix.classes["Person"].props["givenName"],
        new_ix.classes["Person"].props["hasPart"],
        new_ix.classes["Person"].props["age"],
    ]
    extracted = ExtractionResult(
        new_classes={},
        new_property_classes={},  # none to insert as classes
        class_extensions={"Person": ext_nodes},
    )

    applier = CSTPatchApplier(old_ix, new_ix, extracted, ontology_name="Ont")
    patched = pm(old_src).visit(applier)
    code = _render(patched)

    # Replacement: age field should reflect new annotation details
    assert 'age: Annotated[int, Field(description="new")]' in code

    # Insertions: givenName & hasPart appear BEFORE the method (insert point)
    pos_def = code.index("def m(self)")
    pos_given = code.index("givenName: Annotated[str, Field()]")
    pos_haspart = code.index('hasPart: Annotated["hasPart", Field()]')
    assert pos_given < pos_def
    assert pos_haspart < pos_def

    # Decorator upsert: since we added fields whose names are in candidates (factory symbols & property maps),
    # the @Ont.irirefs should include givenName=givenName and hasPart=hasPart, merged with existing 'old=Old'.
    # Rebuilt as pretty multiline.
    assert "@Ont.irirefs(" in code
    assert "old=Old" in code
    assert "givenName=givenName" in code
    assert "hasPart=hasPart" in code


def test_leave_classdef_no_changes_when_no_extensions_for_class():
    old_src = """
        class A:
            x: int = 1
        class B:
            pass
    """
    new_src = """
        class A:
            y: str = ""
    """
    old_ix = index_module(pm(old_src), "Ont")
    new_ix = index_module(pm(new_src), "Ont")
    extracted = ExtractionResult(
        new_classes={}, new_property_classes={}, class_extensions={"A": []}
    )
    applier = CSTPatchApplier(old_ix, new_ix, extracted, "Ont")
    patched = pm(old_src).visit(applier)
    # Code unchanged for B, and A has no new fields (empty list)
    patched_code = _render(patched)
    orig_code = _render(pm(old_src))

    # Allow the patcher’s benign addition of the future import
    assert _strip_future_annotations(patched_code) == _strip_future_annotations(
        orig_code
    )


# ==========================================================
# ============= Apply Patch to Metamodel ===================
# ==========================================================


def test_dedupe_filters_existing_properties_and_prints_info(capsys, monkeypatch):
    # Force deterministic decorator/root
    monkeypatch.setattr(
        modify_ogm_script,
        "resolve_ontology_identity",
        lambda mm, req: ("Ont", "http://iri#"),
    )

    # metamodel with two existing properties
    metamodel = SimpleNamespace(
        properties={"p1": object(), "p2": object()},
        ontologies={"http://iri#": SimpleNamespace(python_name="Ont")},
    )

    patch = _mk_patch(add_obj=["p1", "p3"], add_dt=["p2", "p4"])
    applier = OGMPatchApplier(patch, "Ont", metamodel)

    # call private dedupe via public dumping (which invokes dedupe internally),
    # but stub out downstream so we don't require real processors.
    called = {}

    def fake_apply(mm, p, iri):
        called["apply"] = (mm, p, iri)
        return "MERGED"

    def fake_post(mm):
        called["post"] = True
        return ("ORDERED", "SORTED")

    def fake_dump(merged, ordered, sorted_items, ttl, outpath, property_style):
        # create minimal valid py; no trailing newline on purpose to test newline normalization
        Path(outpath).write_text("class T:\n    pass", encoding="utf-8")

    monkeypatch.setattr(modify_ogm_script, "apply_ontology_patch", fake_apply)
    monkeypatch.setattr(modify_ogm_script, "post_process_metamodel", fake_post)
    monkeypatch.setattr(modify_ogm_script, "dump_to_py", fake_dump)

    # invoke dump to trigger dedupe printing
    code = applier._dump_from_metamodel()

    # verify: dedupe removed existing names
    kept_obj = [p.name for p in applier.patch.add_object_properties]
    kept_dt = [p.name for p in applier.patch.add_datatype_properties]
    assert kept_obj == ["p3"]
    assert kept_dt == ["p4"]

    # printed info mentions skipped
    out = capsys.readouterr().out
    assert "Skipping already-existing properties" in out
    assert "p1" in out and "p2" in out

    # downstream invoked
    assert called["apply"][2] == "http://iri#"
    assert code.endswith("\n")  # newline normalized


def test_dump_from_metamodel_calls_subsystems_and_returns_code(monkeypatch):
    monkeypatch.setattr(
        modify_ogm_script,
        "resolve_ontology_identity",
        lambda mm, req: ("Ont", "http://iri#"),
    )
    metamodel = SimpleNamespace(
        properties={}, ontologies={"http://iri#": SimpleNamespace(python_name="Ont")}
    )
    patch = _mk_patch(add_obj=["hasPart"], add_dt=["givenName"])
    applier = OGMPatchApplier(patch, "Ont", metamodel)

    seq = {"called": []}

    def fake_apply(mm, p, iri):
        seq["called"].append("apply")
        return "MERGED"

    def fake_post(mm):
        seq["called"].append("post")
        return ("ORDERED", "SORTED")

    def fake_dump(merged, ordered, sorted_items, ttl, outpath, property_style):
        seq["called"].append(("dump", property_style))
        Path(outpath).write_text("x=1", encoding="utf-8")  # no trailing nl

    monkeypatch.setattr(modify_ogm_script, "apply_ontology_patch", fake_apply)
    monkeypatch.setattr(modify_ogm_script, "post_process_metamodel", fake_post)
    monkeypatch.setattr(modify_ogm_script, "dump_to_py", fake_dump)

    code = applier._dump_from_metamodel()
    assert seq["called"] == ["apply", "post", ("dump", "explicit")]
    assert code == "x=1\n"


def test_apply_to_source_uses_old_decorator_name_and_splices_everything(monkeypatch):
    # 1) Resolve identity returns default ("Ont", iri), but old module uses @Old.irirefs → should override.
    monkeypatch.setattr(
        modify_ogm_script,
        "resolve_ontology_identity",
        lambda mm, req: ("Ont", "http://iri#"),
    )

    metamodel = SimpleNamespace(
        properties={}, ontologies={"http://iri#": SimpleNamespace(python_name="Ont")}
    )

    # OLD source: has decorator base 'Old', two classes, and factory symbols (so irirefs upsert can find candidates)
    old_src = """
        class ObjectProperty: pass
        class DatatypeProperty: pass

        givenName = Old.create_datatype_property("givenName")
        hasPart   = Old.create_object_property("hasPart")

        @Old.irirefs(pre=PreExisting)
        class Person:
            def m(self): pass

        class Anchor: pass
        class Other: pass
    """

    # NEW code (returned by _dump_from_metamodel): declares property classes + fields on Person
    new_code = """
        class ObjectProperty: pass
        class DatatypeProperty: pass
        class TransitiveProperty(ObjectProperty): pass

        @X.irirefs()
        class HasPart(ObjectProperty):
            rdfs_isDefinedBy = X

        @X.irirefs()
        class GivenName(DatatypeProperty):
            rdfs_isDefinedBy = X

        class Person:
            givenName: Annotated[str, Field()] = None
            hasPart: Annotated["hasPart", Field()] = None
    """

    # Stub _dump_from_metamodel to return our NEW code
    monkeypatch.setattr(
        OGMPatchApplier, "_dump_from_metamodel", lambda self: textwrap.dedent(new_code)
    )

    # We want to control extraction precisely: build nodes from the NEW index that match the patch intent
    new_ix_tmp = index_module(
        pm(new_code), "Ont"
    )  # ontology name here doesn't matter for props map
    ext = ExtractionResult(
        new_classes={},  # not inserting concept classes in this test
        new_property_classes={
            "HasPart": new_ix_tmp.classes["HasPart"].node,
            "GivenName": new_ix_tmp.classes["GivenName"].node,
        },
        class_extensions={
            "Person": [
                new_ix_tmp.classes["Person"].props["givenName"],
                new_ix_tmp.classes["Person"].props["hasPart"],
            ]
        },
    )
    # Monkeypatch extract_from_generated to return our controlled extraction
    monkeypatch.setattr(
        modify_ogm_script, "extract_from_generated", lambda new_ix, patch: ext
    )

    # Apply
    applier = OGMPatchApplier(
        _mk_patch(add_obj=["HasPart"], add_dt=["GivenName"]), "Ont", metamodel
    )
    result = applier.apply_to_source(
        textwrap.dedent(old_src), insert_after={"GivenName": "Anchor"}
    )

    # Assertions:
    # - Decorator base retargeted to Old, not Ont
    assert "@Old.irirefs(" in result
    assert "rdfs_isDefinedBy = Old" in result
    # - Fields inserted before method
    assert result.index("givenName: Annotated[str, Field()]") < result.index(
        "def m(self)"
    )
    assert result.index('hasPart: Annotated["hasPart", Field()]') < result.index(
        "def m(self)"
    )
    # - irirefs merged with pre-existing kw and added new pairs (found via factory symbols)
    assert (
        "pre=PreExisting" in result or "pre=PreExisting" in result
    )  # tolerate formatting
    assert "givenName=givenName" in result
    assert "hasPart=hasPart" in result
    # - future import added
    assert "from __future__ import annotations" in result


def test_apply_to_source_respects_insert_after_for_new_concepts(monkeypatch):
    monkeypatch.setattr(
        modify_ogm_script,
        "resolve_ontology_identity",
        lambda mm, req: ("Ont", "http://iri#"),
    )
    metamodel = SimpleNamespace(
        properties={}, ontologies={"http://iri#": SimpleNamespace(python_name="Ont")}
    )

    old_src = """
        class A: pass
        class B: pass
    """
    new_code = """
        class C:
            pass
    """
    monkeypatch.setattr(
        OGMPatchApplier, "_dump_from_metamodel", lambda self: textwrap.dedent(new_code)
    )

    new_ix_tmp = index_module(pm(new_code), "Ont")
    ext = ExtractionResult(
        new_classes={"C": new_ix_tmp.classes["C"].node},
        new_property_classes={},
        class_extensions={},
    )
    monkeypatch.setattr(
        modify_ogm_script, "extract_from_generated", lambda new_ix, patch: ext
    )

    applier = OGMPatchApplier(_mk_patch(add_classes=["C"]), "Ont", metamodel)
    res = applier.apply_to_source(textwrap.dedent(old_src), insert_after={"C": "A"})
    # Expect A, then C, then B
    assert res.index("class A") < res.index("class C") < res.index("class B")


def test_apply_to_source_raises_runtimeerror_on_bad_syntax(monkeypatch):
    monkeypatch.setattr(
        modify_ogm_script,
        "resolve_ontology_identity",
        lambda mm, req: ("Ont", "http://iri#"),
    )
    metamodel = SimpleNamespace(
        properties={}, ontologies={"http://iri#": SimpleNamespace(python_name="Ont")}
    )

    old_src = "class X: pass\n"
    new_code = "class Y: pass\n"
    monkeypatch.setattr(OGMPatchApplier, "_dump_from_metamodel", lambda self: new_code)
    # No changes extracted; patched == old
    monkeypatch.setattr(
        modify_ogm_script,
        "extract_from_generated",
        lambda new_ix, patch: ExtractionResult({}, {}, {}),
    )

    # Force ast.parse to fail for the final patched_src
    def bad_parse(s: str):
        raise SyntaxError("boom")

    monkeypatch.setattr(modify_ogm_script.ast, "parse", lambda s: bad_parse(s))

    applier = OGMPatchApplier(_mk_patch(), "Ont", metamodel)
    with pytest.raises(RuntimeError) as ei:
        applier.apply_to_source(old_src)
    assert "Patched file does not parse:" in str(ei.value)


# ==========================================================
# ============= Convenience Entry Point ====================
# ==========================================================


def test_apply_patch_hybrid_writes_to_output_path_and_returns_it(tmp_path, monkeypatch):
    # Prepare a real file as "OLD"
    old_content = "class Z:\n    pass\n"
    script = tmp_path / "old.py"
    script.write_text(old_content, encoding="utf-8")

    # Monkeypatch OGMPatchApplier.apply_to_source to return new text
    monkeypatch.setattr(
        OGMPatchApplier,
        "apply_to_source",
        lambda self, src, insert_after=None: "NEW_CODE\n",
    )
    monkeypatch.setattr(
        modify_ogm_script,
        "resolve_ontology_identity",
        lambda mm, req: ("Ont", "http://iri#"),
    )

    metamodel = SimpleNamespace(
        properties={}, ontologies={"http://iri#": SimpleNamespace(python_name="Ont")}
    )
    patch = _mk_patch()

    out_path = tmp_path / "out.py"
    ret = apply_patch_hybrid(script, patch, "Ont", metamodel, output_path=out_path)

    assert ret == out_path
    assert out_path.read_text(encoding="utf-8") == "NEW_CODE\n"
    # original untouched
    assert script.read_text(encoding="utf-8") == old_content


def test_apply_patch_hybrid_writes_inplace_when_output_missing(tmp_path, monkeypatch):
    script = tmp_path / "inplace.py"
    script.write_text("class K:\n    pass\n", encoding="utf-8")

    monkeypatch.setattr(
        OGMPatchApplier,
        "apply_to_source",
        lambda self, src, insert_after=None: "REPLACED\n",
    )
    monkeypatch.setattr(
        modify_ogm_script,
        "resolve_ontology_identity",
        lambda mm, req: ("Ont", "http://iri#"),
    )

    metamodel = SimpleNamespace(
        properties={}, ontologies={"http://iri#": SimpleNamespace(python_name="Ont")}
    )
    patch = _mk_patch()

    ret = apply_patch_hybrid(script, patch, "Ont", metamodel)
    assert ret == script
    assert script.read_text(encoding="utf-8") == "REPLACED\n"
