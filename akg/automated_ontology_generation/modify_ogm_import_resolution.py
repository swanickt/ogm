"""
Import Statement Signatures & Merge Utilities (LibCST)
======================================================

Utilities to:
- Build canonical, hashable *signatures* for Python import statements, so
equivalent imports compare equal regardless of formatting or ordering.
- Merge compatible `from ... import ...` statements by **unioning** their
imported names (and aliases) without producing duplicates.

This is used by the OGM patch applier to combine imports from a newly generated
module with those in an existing module.

LibCST References:
-----------------
- https://libcst.readthedocs.io/en/latest/index.html
- https://libcst.readthedocs.io/_/downloads/en/latest/pdf/
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, List

import libcst as cst

# ==========================================================
# ======= Canonical signatures for import statements =======
# ==========================================================


@dataclass(frozen=True)
class AliasSig:
    """
    Captures one name and its optional alias.

    Examples
    --------
    - from x import a as b -> AliasSig(name="a", asname="b")
    - from x import a -> AliasSig(name="a", asname=None)
    - from pkg.sub import thing as alias -> AliasSig(name="thing", asname="alias")
    - from pkg.sub import * -> AliasSig(name="*", asname=None)
    """

    name: str  # For star imports, this is the literal "*"
    asname: Optional[str]  # alias name on RHS of 'as' (or None)


@dataclass(frozen=True)
class ImportSig:
    """
    Normalizes any import statement.

    Examples
    --------
    - import a:
        ImportSig(kind="import", level=0, module=None, aliases=(AliasSig("a", None),))

    - from pkg import a:
        ImportSig(kind="from", level=0, module="pkg", aliases=(AliasSig("a", None),))

    - import a as x, pkg.sub as ps:
        ImportSig(kind="import", level=0, module=None, aliases=(AliasSig("a", None), AliasSig("pkg.sub", "ps"),))

    - from pkg.sub import b as c, a:
        ImportSig(kind="from", level=0, module="pkg.sub", aliases=(AliasSig("a", None), AliasSig("b", "c"),))

    - from pkg import *
        ImportSig(kind="from", level=0, module="pkg", aliases=(AliasSig("*", None),))

    - from .. import a:
        ImportSig(kind="from", level=2, module=None, aliases=(AliasSig("a", None),))

    - from .pkg import a as b:
        ImportSig(kind="from", level=1, module="pkg", aliases=(AliasSig("a", "b"),))

    - from pkg.sub.mod import a:
        ImportSig(kind="from", level=0, module="pkg.sub.mod", aliases=(AliasSig("a", None),))

    - from ..pkg.sub import x, y as z:
        ImportSig(kind="from", level=2, module="pkg.sub", aliases=(AliasSig("x", None), AliasSig("y", "z")))
    """

    kind: str  # "import" | "from"
    level: int  # 0 for absolute imports; otherwise the number of leading dots for a relative import
    module: Optional[
        str
    ]  # for "from", dotted module path or None for a purely relative import (such as: for 'from .. import X')
    aliases: Tuple[AliasSig, ...]  # sorted list of aliases (or ('*', None) for star)


# ==========================================================
# ============== Node Normalization Helpers ================
# ==========================================================


def _dotted_name(node: cst.BaseExpression) -> str:
    """
    Return a dotted string for a name/attribute chain: `libcst.Name`/`libcst.Attribute`.

    Example: `Attribute(value=Name("pkg"), attr=Name("mod"))` -> "pkg.mod".
    """
    parts: List[str] = []
    cur: cst.BaseExpression = node
    while isinstance(cur, cst.Attribute):
        # In LibCST, Attribute.attr is a Name for dotted paths
        if isinstance(cur.attr, cst.Name):
            parts.append(cur.attr.value)
        cur = cur.value
    if isinstance(cur, cst.Name):
        parts.append(cur.value)
    return ".".join(reversed(parts))


def _alias_sig(alias: cst.ImportAlias) -> AliasSig:
    """
    Build an `AliasSig` from a `libcst.ImportAlias` node.
    """
    # Normalize the imported name (Name or dotted Attribute)
    nm_node = alias.name
    name = (
        _dotted_name(nm_node) if isinstance(nm_node, (cst.Name, cst.Attribute)) else ""
    )

    # Normalize the local alias (AsName -> Name)
    asname = None
    if alias.asname and isinstance(alias.asname.name, cst.Name):
        asname = alias.asname.name.value
    return AliasSig(name=name, asname=asname)


def import_signature_from_small(stmt: cst.BaseSmallStatement) -> Optional[ImportSig]:
    """
    Return an `ImportSig` for a small import statement.

    Accepts `libcst.Import` or `libcst.ImportFrom` nodes. Other nodes yield `None`.
    """
    if isinstance(stmt, cst.Import):
        aliases = tuple(
            sorted(
                (_alias_sig(a) for a in stmt.names),
                key=lambda x: (x.name, x.asname or ""),
            )
        )
        return ImportSig(kind="import", level=0, module=None, aliases=aliases)

    if isinstance(stmt, cst.ImportFrom):
        # relative level (number of dots)
        level = len(stmt.relative) if stmt.relative is not None else 0

        module = None
        if stmt.module is not None and isinstance(
            stmt.module, (cst.Name, cst.Attribute)
        ):
            module = _dotted_name(stmt.module)
        if isinstance(stmt.names, cst.ImportStar):
            aliases = (AliasSig("*", None),)
        else:
            aliases = tuple(
                sorted(
                    (_alias_sig(a) for a in stmt.names),
                    key=lambda x: (x.name, x.asname or ""),
                )
            )
        return ImportSig(kind="from", level=level, module=module, aliases=aliases)

    return None


def import_signature(stmt: cst.SimpleStatementLine) -> Optional[ImportSig]:
    """
    Return an `ImportSig` for a one-statement line containing an import.

    Multi-statement lines are ignored to avoid accidental cross-effects.
    """
    if len(stmt.body) != 1:
        return None
    return import_signature_from_small(stmt.body[0])


# ==========================================================
# =========== Merge logic for `from ... import ...` ========
# ==========================================================


def _build_name_expr(dotted: str) -> cst.BaseExpression:
    """Construct a Name/Attribute chain from a dotted string.

    Example: "pkg.mod" -> ``Attribute(value=Name("pkg"), attr=Name("mod"))``.
    """
    parts = dotted.split(".")
    expr: cst.BaseExpression = cst.Name(parts[0])
    for p in parts[1:]:
        expr = cst.Attribute(value=expr, attr=cst.Name(p))
    return expr


def merge_import_nodes(a: cst.Import, b: cst.Import) -> Optional[cst.Import]:
    """
    Merge two `import ...` nodes if (and only if) there are no alias conflicts.

    Rules:
      - The same dotted name imported with different aliases cannot be merged safely:
          import a as x vs. import a as y -> not mergeable
      - Otherwise union the alias set and return a.with_changes(names=...).
      - Output aliases are sorted by (name, asname or "") for determinism.
    """
    sig_a = import_signature_from_small(a)
    sig_b = import_signature_from_small(b)
    if not (sig_a and sig_b) or sig_a.kind != "import" or sig_b.kind != "import":
        return None

    # Build alias map name -> asname (None allowed)
    asmap: dict[str, Optional[str]] = {}
    for ali in (*sig_a.aliases, *sig_b.aliases):
        prev = asmap.get(ali.name)
        if prev is not None and prev != ali.asname:
            return None  # conflict: same name imported under two different aliases
        asmap[ali.name] = ali.asname

    # Deterministic union
    union = sorted(asmap.items(), key=lambda kv: (kv[0], kv[1] or ""))

    merged_aliases: list[cst.ImportAlias] = []
    for dotted, asname in union:
        name_expr = _build_name_expr(dotted)
        as_node = cst.AsName(name=cst.Name(asname)) if asname else None
        merged_aliases.append(cst.ImportAlias(name=name_expr, asname=as_node))

    return a.with_changes(names=tuple(merged_aliases))


def merge_importfrom_nodes(
    a: cst.ImportFrom, b: cst.ImportFrom
) -> Optional[cst.ImportFrom]:
    """
    Return a merged ImportFrom when both nodes share the same (level, module).
    - Star import dominates (kept as star).
    - Aliases are unioned and sorted, preserving asnames.
    """
    sig_a = import_signature_from_small(a)
    sig_b = import_signature_from_small(b)
    if not sig_a or not sig_b or sig_a.kind != "from" or sig_b.kind != "from":
        return None
    if (sig_a.level, sig_a.module) != (sig_b.level, sig_b.module):
        return None

    # If either is a star import, keep star
    if any(x.name == "*" for x in sig_a.aliases) or any(
        x.name == "*" for x in sig_b.aliases
    ):
        new_names = cst.ImportStar()

    # Otherwise, union aliases with stable ordering
    else:
        union = sorted(
            set(sig_a.aliases) | set(sig_b.aliases),
            key=lambda x: (x.name, x.asname or ""),
        )
        alias_nodes: list[cst.ImportAlias] = []
        for ali in union:
            name_expr = _build_name_expr(ali.name)
            asname_node = cst.AsName(name=cst.Name(ali.asname)) if ali.asname else None
            alias_nodes.append(cst.ImportAlias(name=name_expr, asname=asname_node))
        new_names = tuple(alias_nodes)

    return a.with_changes(names=new_names)
