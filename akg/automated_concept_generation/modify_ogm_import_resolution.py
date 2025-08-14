"""
Import Statement Signature & Merge Utilities (LibCST)
====================================================
Provides canonical, hashable signatures for Python import statements and
merging logic for compatible `from ... import ...` lines.

Key Capabilities:
-----------------
- Normalize both `import x as y` and `from a.b import c as d` into frozen dataclass signatures suitable for set/dict use.
- Merge two `ImportFrom` nodes when they reference the same module/level, de-duplicating aliases while preserving aliasing (`asname`).
- Respect star imports (`from m import *`) as dominating (no alias merge).

Intended Use:
-------------
Used by the OGM patch applier to union imports from a freshly generated file
into an existing module without producing duplicates or losing aliases.
"""

from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict, Iterable, Set, Union
import libcst as cst

# ---------- canonical signatures ----------

@dataclass(frozen=True)
class AliasSig:
    name: str                  # "a" or "pkg.mod"
    asname: Optional[str]      # alias or None

@dataclass(frozen=True)
class ImportSig:
    kind: str # "import" | "from"
    level: int  # 0 = absolute; N = number of dots for relative
    module: Optional[str] # for "from", dotted module or None (for 'from .. import X')
    aliases: Tuple[AliasSig, ...]  # sorted list of aliases (or ('*', None) for star)

def _dotted_name(n: Union[cst.Name, cst.Attribute]) -> str:
    parts: List[str] = []
    cur: Union[cst.Name, cst.Attribute] = n
    while isinstance(cur, cst.Attribute):
        if isinstance(cur.attr, cst.Name):
            parts.append(cur.attr.value)
        cur = cur.value  # type: ignore[assignment]
    if isinstance(cur, cst.Name):
        parts.append(cur.value)
    return ".".join(reversed(parts))

def _alias_sig(alias: cst.ImportAlias) -> AliasSig:
    # name
    nm_node = alias.name
    name = _dotted_name(nm_node) if isinstance(nm_node, (cst.Name, cst.Attribute)) else ""
    # asname
    asname = None
    if alias.asname and isinstance(alias.asname.name, cst.Name):
        asname = alias.asname.name.value
    return AliasSig(name, asname)

def import_signature_from_small(s: cst.BaseSmallStatement) -> Optional[ImportSig]:
    if isinstance(s, cst.Import):
        aliases = tuple(sorted((_alias_sig(a) for a in s.names), key=lambda x: (x.name, x.asname or "")))
        return ImportSig(kind="import", level=0, module=None, aliases=aliases)

    if isinstance(s, cst.ImportFrom):
        # relative level (number of dots)
        level = len(s.relative) if s.relative is not None else 0
        module = None
        if s.module is not None and isinstance(s.module, (cst.Name, cst.Attribute)):
            module = _dotted_name(s.module)
        if isinstance(s.names, cst.ImportStar):
            aliases = (AliasSig("*", None),)
        else:
            aliases = tuple(sorted((_alias_sig(a) for a in s.names), key=lambda x: (x.name, x.asname or "")))
        return ImportSig(kind="from", level=level, module=module, aliases=aliases)

    return None

def import_signature(stmt: cst.SimpleStatementLine) -> Optional[ImportSig]:
    if len(stmt.body) != 1:
        return None
    return import_signature_from_small(stmt.body[0])

# ---------- merging for "from" imports ----------

def _build_name_expr(dotted: str) -> cst.BaseExpression:
    parts = dotted.split(".")
    expr: cst.BaseExpression = cst.Name(parts[0])
    for p in parts[1:]:
        expr = cst.Attribute(value=expr, attr=cst.Name(p))
    return expr

def merge_importfrom_nodes(a: cst.ImportFrom, b: cst.ImportFrom) -> Optional[cst.ImportFrom]:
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

    # star import dominates
    if any(x.name == "*" for x in sig_a.aliases) or any(x.name == "*" for x in sig_b.aliases):
        new_names = cst.ImportStar()
    else:
        union = sorted(set(sig_a.aliases) | set(sig_b.aliases), key=lambda x: (x.name, x.asname or ""))
        alias_nodes: list[cst.ImportAlias] = []
        for ali in union:
            name_expr = _build_name_expr(ali.name)
            asname_node = cst.AsName(name=cst.Name(ali.asname)) if ali.asname else None
            alias_nodes.append(cst.ImportAlias(name=name_expr, asname=asname_node))
        new_names = tuple(alias_nodes)

    return a.with_changes(names=new_names)