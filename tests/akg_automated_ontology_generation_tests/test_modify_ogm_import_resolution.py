from akg.automated_ontology_generation.modify_ogm_import_resolution import (
    AliasSig,
    ImportSig,
    _alias_sig,
    _build_name_expr,
    _dotted_name,
    import_signature,
    import_signature_from_small,
    merge_import_nodes,
    merge_importfrom_nodes,
)
from tests.akg_automated_ontology_generation_tests.conftest import (
    _first_small_stmt,
    _first_stmt_line,
    _render_stmt,
)

import libcst as cst
from types import SimpleNamespace
import pytest

# ==========================================================
# ======= Canonical signatures for import statements =======
# ==========================================================


def test_aliassig_equality_and_hashing_and_repr():
    a = AliasSig("a", None)
    b = AliasSig("a", None)
    c = AliasSig("a", "x")
    d = AliasSig("*", None)

    assert a == b
    assert a != c
    assert a in {a, c, d}  # hashable due to frozen dataclass
    assert "a" in repr(a)
    assert "*" in repr(d)


def test_importsig_equality_hashability_and_fields():
    s1 = ImportSig(kind="import", level=0, module=None, aliases=(AliasSig("a", None),))
    s2 = ImportSig(kind="import", level=0, module=None, aliases=(AliasSig("a", None),))
    s3 = ImportSig(kind="from", level=0, module="pkg", aliases=(AliasSig("a", None),))

    assert s1 == s2
    assert s1 != s3
    assert s1 in {s1, s3}  # hashable
    assert s3.module == "pkg"
    assert s3.kind == "from"
    assert s3.level == 0
    assert s3.aliases == (AliasSig("a", None),)


# ==========================================================
# ============== Node Normalization Helpers ================
# ==========================================================


def test_dotted_name_with_name_and_attribute():
    # from pkg import a  -> module is Name("pkg")
    stmt = _first_small_stmt("from pkg import a")
    assert isinstance(stmt, cst.ImportFrom)
    assert isinstance(stmt.module, cst.Name)
    assert _dotted_name(stmt.module) == "pkg"

    # from pkg.sub.mod import a  -> module is nested Attribute chain
    stmt2 = _first_small_stmt("from pkg.sub.mod import a")
    assert isinstance(stmt2.module, cst.Attribute)
    assert _dotted_name(stmt2.module) == "pkg.sub.mod"


def test_dotted_name_with_non_name_attribute_returns_empty_string_current_behavior():
    # Current helper returns "" if head is not a Name/Attribute chain end.
    weird = cst.Integer("1")  # BaseExpression but not Name/Attribute
    assert _dotted_name(weird) == ""


def test_alias_sig_from_import_dotted_and_asname():
    # import pkg.sub as ps
    line = _first_stmt_line("import pkg.sub as ps")
    imp = line.body[0]
    assert isinstance(imp, cst.Import)
    ali: cst.ImportAlias = imp.names[0]
    out = _alias_sig(ali)
    assert out == AliasSig("pkg.sub", "ps")


def test_alias_sig_from_fromimport_with_and_without_alias():
    # from x import a as b, c
    stmt = _first_small_stmt("from x import a as b, c")
    assert isinstance(stmt, cst.ImportFrom)
    assert not isinstance(stmt.names, cst.ImportStar)
    aliases = list(stmt.names)
    a1 = _alias_sig(aliases[0])  # a as b
    a2 = _alias_sig(aliases[1])  # c

    assert a1 == AliasSig("a", "b")
    assert a2 == AliasSig("c", None)


def test_import_signature_from_small_for_import_with_sorting():
    # import b as c, a  -> aliases should be sorted by (name, asname or "")
    stmt = _first_small_stmt("import b as c, a")
    sig = import_signature_from_small(stmt)
    assert sig == ImportSig(
        kind="import",
        level=0,
        module=None,
        aliases=(AliasSig("a", None), AliasSig("b", "c")),
    )


def test_import_signature_from_small_for_from_absolute_and_relative_and_star():
    # from pkg.sub import b as c, a  -> absolute
    stmt = _first_small_stmt("from pkg.sub import b as c, a")
    sig = import_signature_from_small(stmt)
    assert sig == ImportSig(
        kind="from",
        level=0,
        module="pkg.sub",
        aliases=(AliasSig("a", None), AliasSig("b", "c")),
    )

    # from pkg import *  -> star
    stmt2 = _first_small_stmt("from pkg import *")
    sig2 = import_signature_from_small(stmt2)
    assert sig2 == ImportSig(
        kind="from", level=0, module="pkg", aliases=(AliasSig("*", None),)
    )

    # from .. import a  -> purely relative, level=2, module=None
    stmt3 = _first_small_stmt("from .. import a")
    sig3 = import_signature_from_small(stmt3)
    assert sig3 == ImportSig(
        kind="from", level=2, module=None, aliases=(AliasSig("a", None),)
    )

    # from .pkg import a as b  -> relative+module
    stmt4 = _first_small_stmt("from .pkg import a as b")
    sig4 = import_signature_from_small(stmt4)
    assert sig4 == ImportSig(
        kind="from", level=1, module="pkg", aliases=(AliasSig("a", "b"),)
    )


def test_import_signature_from_small_returns_none_for_non_imports():
    stmt = _first_small_stmt("x = 1")
    assert import_signature_from_small(stmt) is None


def test_import_signature_for_line_and_multi_small_stmt_is_none():
    # Single small statement -> signature matches
    line = _first_stmt_line("import a")
    sig = import_signature(line)
    assert sig == ImportSig(
        kind="import", level=0, module=None, aliases=(AliasSig("a", None),)
    )

    # Multiple small statements in one line (semicolon) -> None per spec
    mod = cst.parse_module("import a; import b")
    assert isinstance(mod.body[0], cst.SimpleStatementLine)
    multi_line: cst.SimpleStatementLine = mod.body[0]
    assert len(multi_line.body) == 2
    assert import_signature(multi_line) is None

    # Non-import line
    line2 = _first_stmt_line("y = 2")
    assert import_signature(line2) is None


# ==========================================================
# =========== Merge logic for `from ... import ...` ========
# ==========================================================


def test_build_name_expr_single_and_dotted_roundtrip():
    # Single part
    expr = _build_name_expr("a")
    # Build an 'import a' using expr for the name and ensure code matches.
    node = cst.Import(names=[cst.ImportAlias(name=expr)])
    assert _render_stmt(node) == "import a\n"

    # Multi-part dotted
    expr = _build_name_expr("pkg.sub.mod")
    node = cst.Import(names=[cst.ImportAlias(name=expr)])
    assert _render_stmt(node) == "import pkg.sub.mod\n"


def test_build_name_expr_works_for_from_module_and_alias_name():
    # As module in ImportFrom
    module_expr = _build_name_expr("alpha.beta")
    node = cst.ImportFrom(
        module=module_expr, names=[cst.ImportAlias(name=cst.Name("x"))]
    )
    assert _render_stmt(node) == "from alpha.beta import x\n"

    # As alias NAME in ImportFrom list (dotted alias is legal in 'import x.y')
    alias_expr = _build_name_expr("x.y")
    node2 = cst.ImportFrom(
        module=cst.Name("pkg"), names=[cst.ImportAlias(name=alias_expr)]
    )
    assert _render_stmt(node2) == "from pkg import x.y\n"


def test_merge_import_nodes_union_and_sorting_and_dedup():
    # a: import b as c, a
    a = _first_small_stmt("import b as c, a")
    # b: import a, d
    b = _first_small_stmt("import a, d")
    assert isinstance(a, cst.Import) and isinstance(b, cst.Import)

    merged = merge_import_nodes(a, b)
    # Expect union: a, b as c, d (sorted by name then alias)
    assert merged is not None
    code = _render_stmt(merged)
    assert code == "import a, b as c, d\n"

    # Dedup: merging identical names keeps one
    a2 = _first_small_stmt("import a")
    b2 = _first_small_stmt("import a")
    merged2 = merge_import_nodes(a2, b2)
    assert _render_stmt(merged2) == "import a\n"


def test_merge_import_nodes_allows_same_alias_but_blocks_conflicts():
    # same alias OK
    a = _first_small_stmt("import a as x")
    b = _first_small_stmt("import a as x")
    merged = merge_import_nodes(a, b)
    assert merged is not None
    assert _render_stmt(merged) == "import a as x\n"

    # alias mismatch -> None
    b_conflict = _first_small_stmt("import a as y")
    assert merge_import_nodes(a, b_conflict) is None

    # explicit alias vs none -> None
    b_none = _first_small_stmt("import a")
    assert merge_import_nodes(a, b_none) is None


def test_merge_import_nodes_rejects_non_import_inputs():
    a = _first_small_stmt("import a")
    not_import = _first_small_stmt("from x import y")
    assert merge_import_nodes(a, not_import) is None
    assert merge_import_nodes(not_import, a) is None


def test_merge_import_nodes_handles_dotted_names_and_sort_order():
    a = _first_small_stmt("import zeta.alpha as aa, gamma")
    b = _first_small_stmt("import gamma as g, zeta.alpha")
    merged = merge_import_nodes(a, b)
    # conflict because same dotted ('zeta.alpha') has alias vs no alias -> None
    assert merged is None

    # make both sides agree on alias -> merge and sort
    a2 = _first_small_stmt("import zeta.alpha as aa, gamma")
    b2 = _first_small_stmt("import gamma as g, zeta.alpha as aa")
    merged2 = merge_import_nodes(a2, b2)
    assert merged2 is not None
    # Sorted: gamma, gamma as g, zeta.alpha as aa  (note: same base 'gamma' with and without alias conflict? No:
    # here 'gamma' appears once without alias on side a2, once with alias on side b2 -> conflict -> None.
    # So we ensure they do not both appear; fix input to avoid conflict.)
    # Let's instead use: a3: import zeta.alpha as aa; b3: import gamma as g
    a3 = _first_small_stmt("import zeta.alpha as aa")
    b3 = _first_small_stmt("import gamma as g")
    merged3 = merge_import_nodes(a3, b3)
    assert merged3 is not None
    assert _render_stmt(merged3) == "import gamma as g, zeta.alpha as aa\n"


def test_merge_importfrom_nodes_same_base_union_and_sort_and_dedup():
    # Both from the same absolute base
    a = _first_small_stmt("from pkg.sub import b as c, a")
    b = _first_small_stmt("from pkg.sub import a, d")
    assert isinstance(a, cst.ImportFrom) and isinstance(b, cst.ImportFrom)

    merged = merge_importfrom_nodes(a, b)
    assert merged is not None
    code = _render_stmt(merged)
    # Union, sorted: a, b as c, d
    assert code == "from pkg.sub import a, b as c, d\n"

    # Dedup: identical entries collapse to one
    a2 = _first_small_stmt("from pkg import a, b")
    b2 = _first_small_stmt("from pkg import b, a")
    merged2 = merge_importfrom_nodes(a2, b2)
    assert _render_stmt(merged2) == "from pkg import a, b\n"


def test_merge_importfrom_nodes_star_rules():
    # Either side star → star
    a = _first_small_stmt("from pkg import *")
    b = _first_small_stmt("from pkg import a, b")
    merged = merge_importfrom_nodes(a, b)
    assert merged is not None
    assert _render_stmt(merged) == "from pkg import *\n"

    # Both star → star
    a2 = _first_small_stmt("from pkg import *")
    b2 = _first_small_stmt("from pkg import *")
    merged2 = merge_importfrom_nodes(a2, b2)
    assert _render_stmt(merged2) == "from pkg import *\n"


def test_merge_importfrom_nodes_different_module_or_level_returns_none():
    a = _first_small_stmt("from pkg import a")
    b = _first_small_stmt("from other import a")
    assert merge_importfrom_nodes(a, b) is None

    # Different relative level
    a2 = _first_small_stmt("from .pkg import a")
    b2 = _first_small_stmt("from pkg import a")
    assert merge_importfrom_nodes(a2, b2) is None

    # Purely relative bases must match too
    a3 = _first_small_stmt("from . import a")
    b3 = _first_small_stmt("from .. import a")
    assert merge_importfrom_nodes(a3, b3) is None


def test_merge_importfrom_nodes_same_relative_base_merges():
    a = _first_small_stmt("from . import a")
    b = _first_small_stmt("from . import b as x")
    merged = merge_importfrom_nodes(a, b)
    assert merged is not None
    # Sorted by (name, asname or "")
    assert _render_stmt(merged) == "from . import a, b as x\n"


def test_merge_importfrom_nodes_non_importfrom_inputs_return_none():
    a = _first_small_stmt("from pkg import a")
    not_from = _first_small_stmt("import a")
    assert merge_importfrom_nodes(a, not_from) is None
    assert merge_importfrom_nodes(not_from, a) is None


def test_merge_importfrom_nodes_allows_same_name_with_and_without_alias():
    # NOTE: The current implementation unions AliasSig; it does not treat alias
    # differences as conflicts for `from` imports.
    a = _first_small_stmt("from pkg import a")
    b = _first_small_stmt("from pkg import a as x")
    merged = merge_importfrom_nodes(a, b)
    assert merged is not None
    # Sorted order: ('a', None) comes before ('a', 'x')
    assert _render_stmt(merged) == "from pkg import a, a as x\n"
