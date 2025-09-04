"""
Import Statement Signatures & Merge Utilities (LibCST)
======================================================

This module provides small utilities to:

1) Build canonical, hashable *signatures* for Python import statements so that
   semantically equivalent imports compare equal regardless of whitespace,
   comma spacing, or alias ordering.

2) Merge compatible `from ... import ...` and `import ...` statements by
   **unioning** their imported names (and aliases) without producing duplicates.

Why this exists:
----------------
LibCST gives you a full concrete syntax tree for Python code (i.e., it preserves
formatting), which is perfect for source-to-source transformations. When we want
to reconcile imports coming from two different sources (e.g., an existing OGM
module and a generated patch), we need a stable "signature" for each import so
we can compare/merge them safely.

Key LibCST references:
----------------------
- Docs: https://libcst.readthedocs.io/en/latest/index.html
- PDF:  https://libcst.readthedocs.io/_/downloads/en/latest/pdf/


Primer for LibCST newcomers:
---------------------------
- `import x, y as z` is represented by a `cst.Import` node. Its `names` field
  is a tuple of `cst.ImportAlias` nodes (one per imported name).
- `from pkg.sub import a as b, c` is a `cst.ImportFrom` node:
  - `module` is a dotted object (`cst.Name` or `cst.Attribute`) or None.
  - `relative` is a sequence of dots for relative imports (e.g., `from ..foo import bar`).
    The count of dots is the level (e.g., 2 for `..`).
  - `names` is either a tuple of `cst.ImportAlias` or `cst.ImportStar` for `*`.
- A dotted path like `pkg.sub.mod` is an `Attribute(value=Attribute(value=Name("pkg"),
  attr=Name("sub")), attr=Name("mod"))`. We provide helpers to convert between
  dotted strings and these nodes.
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
    Canonical representation of one imported name and its optional alias.

    Attributes
    ----------
    name: str
        The imported name as a dotted string. For star imports, this is literally "*".
        Examples:
          - `from x import a`  -> name="a"
          - `import pkg.sub`   -> name="pkg.sub"
          - `from x import *`  -> name="*"
    asname: Optional[str]
        The alias to bind locally (right-hand side of `as`) or None.
        Examples:
          - `from x import a as b` -> asname="b"
          - `import y as z`        -> asname="z"
          - no alias               -> None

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
    Normalized (hashable) signature for any import statement.

    Attributes
    ----------
    kind: str
        Either "import" or "from".
    level: int
        The number of leading dots for relative import:
          - 0  -> absolute import (no dots)
          - 1  -> "from . import ..."
          - 2  -> "from .. import ..."
    module: Optional[str]
        For "from" imports, the dotted module path (e.g., "pkg.sub"), or None if
        the import is purely relative (e.g., `from .. import X`).
        For "import" statements, this is always None.
    aliases: Tuple[AliasSig, ...]
        A sorted tuple of imported alias signatures (e.g., ("a", None), ("b", "c")).
        For star imports, this is a single-element tuple: (AliasSig("*", None),)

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
    Convert a `Name` / nested `Attribute` LibCST expression into a dotted string.

    Parameters
    ----------
    node : cst.BaseExpression
        Expected to be a `cst.Name` ("pkg") or a dotted chain of `cst.Attribute`
        such as `Attribute(value=Name("pkg"), attr=Name("mod"))`.

    Returns
    -------
    str
        A dotted string like "pkg.mod.sub".

    Example: `Attribute(value=Name("pkg"), attr=Name("mod"))` -> "pkg.mod".
    """
    parts: List[str] = []
    cur: cst.BaseExpression = node

    # Walk backward: Attribute(...attr=Name("mod")) -> collect "mod", then step to value
    while isinstance(cur, cst.Attribute):
        if isinstance(cur.attr, cst.Name):
            parts.append(cur.attr.value)
        cur = cur.value

    # Final head is a Name
    if isinstance(cur, cst.Name):
        parts.append(cur.value)

    return ".".join(reversed(parts))


def _alias_sig(alias: cst.ImportAlias) -> AliasSig:
    """
    Normalize one `ImportAlias` node to our canonical AliasSig.

    Notes
    -----
    - alias.name can be a dotted path represented by a nested `Attribute`.
    - alias.asname, if present, contains an `AsName` wrapping a `Name`
    """
    nm_node = alias.name
    name = (
        _dotted_name(nm_node) if isinstance(nm_node, (cst.Name, cst.Attribute)) else ""
    )

    asname = None
    if alias.asname and isinstance(alias.asname.name, cst.Name):
        asname = alias.asname.name.value

    return AliasSig(name=name, asname=asname)


def import_signature_from_small(stmt: cst.BaseSmallStatement) -> Optional[ImportSig]:
    """
    Compute a signature for a small statement that is either `Import` or `ImportFrom`.

    Parameters
    ----------
    stmt: cst.BaseSmallStatement
        A LibCST small statement (e.g., `cst.Import` or `cst.ImportFrom`).

    Returns
    -------
    Optional[ImportSig]
        A canonical signature, or None if `stmt` is not an import statement.

    Implementation details
    ----------------------
    - For `ImportFrom`, `relative` is a sequence of `Dot` nodes; its length is the
      relative import level. `module` may be `None` for purely relative forms
      like `from .. import X`.
    - Aliases are collected and sorted deterministically by (name, asname or "").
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
        # Relative level is the number of dots in `relative`, or 0 for absolute.
        level = len(stmt.relative) if stmt.relative is not None else 0

        # Module can be Name/Attribute (dotted path) or None for purely relative imports.
        module = None
        if stmt.module is not None and isinstance(
            stmt.module, (cst.Name, cst.Attribute)
        ):
            module = _dotted_name(stmt.module)

        # names can be ImportStar (*) or a sequence of ImportAlias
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
    Compute a signature for an entire simple statement line (one logical line).

    Parameters
    ----------
    stmt: cst.SimpleStatementLine
        A statement line that may contain exactly one `BaseSmallStatement`.

    Returns
    -------
    Optional[ImportSig]
        A canonical signature if the line contains exactly one import statement,
        else None.
    """
    if len(stmt.body) != 1:
        return None
    return import_signature_from_small(stmt.body[0])


# ==========================================================
# =========== Merge logic for `from ... import ...` ========
# ==========================================================


def _build_name_expr(dotted: str) -> cst.BaseExpression:
    """
    Create a `Name`/`Attribute` chain from a dotted string.

    Example
    -------
    "pkg.mod.sub" -> Attribute(value=Attribute(value=Name("pkg"), attr=Name("mod")), attr=Name("sub"))
    """
    parts = dotted.split(".")
    expr: cst.BaseExpression = cst.Name(parts[0])
    for p in parts[1:]:
        expr = cst.Attribute(value=expr, attr=cst.Name(p))
    return expr


def merge_import_nodes(a: cst.Import, b: cst.Import) -> Optional[cst.Import]:
    """
    Merge two `import ...` nodes when there are **no alias conflicts**.

    Rules (conservative to be safe):
    --------------------------------
    - If the same dotted name is imported with different aliases in `a` and `b`,
      we do not merge (return None), because we cannot disambiguate intent:
        - `import a as x` vs `import a as y` -> conflict
        - `import a` vs `import a as x` -> conflict (explicit alias vs none)
    - Otherwise, we union aliases, sort deterministically by (name, asname or ""),
      and return `a.with_changes(names=...)`.

    Parameters
    ----------
    a, b: cst.Import
        Two import statements to merge.

    Returns
    -------
    Optional[cst.Import]
        A new `cst.Import` node with merged aliases, or None if not mergeable.
    """
    sig_a = import_signature_from_small(a)
    sig_b = import_signature_from_small(b)
    if not (sig_a and sig_b) or sig_a.kind != "import" or sig_b.kind != "import":
        return None

    # Build map: dotted-name -> asname (None allowed)
    asmap: dict[str, Optional[str]] = {}
    for ali in (*sig_a.aliases, *sig_b.aliases):
        prev = asmap.get(ali.name)
        if prev is not None and prev != ali.asname:
            # Conflict: same imported name under two different local aliases
            return None
        asmap[ali.name] = ali.asname

    # Deterministic order to keep diffs stable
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
    Merge two `from ... import ...` nodes only if they refer to the same base.

    Merge preconditions
    -------------------
    - Both must be `ImportFrom`.
    - Their `(level, module)` pair must exactly match:
        e.g., both `from pkg.sub import ...` or both `from ..pkg import ...`.

    Merge behavior
    --------------
    - If either side is a star import (`from X import *`), the merged result
      is a star import (we cannot safely enumerate concrete names).
    - Otherwise, we union aliases (with their `as` names), sort deterministically,
      and return `a.with_changes(names=new_aliases)`.

    Parameters
    ----------
    a, b : cst.ImportFrom
        Two compatible `from` import nodes.

    Returns
    -------
    Optional[cst.ImportFrom]
        The merged node, or None if they are not compatible (different targets
        or not `ImportFrom`).
    """
    sig_a = import_signature_from_small(a)
    sig_b = import_signature_from_small(b)
    if not sig_a or not sig_b or sig_a.kind != "from" or sig_b.kind != "from":
        return None
    if (sig_a.level, sig_a.module) != (sig_b.level, sig_b.module):
        return None

    # If either side is `*`, keep star (most conservative & faithful merge).
    if any(x.name == "*" for x in sig_a.aliases) or any(
        x.name == "*" for x in sig_b.aliases
    ):
        new_names = cst.ImportStar()

    else:
        # Use the dataclass hashing to deduplicate, then sort for stability.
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
