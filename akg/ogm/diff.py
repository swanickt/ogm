from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Set, Tuple

from rdflib import Graph, URIRef
from rdflib.compare import graph_diff

from .graph_views import scope_graph_for_depth


def collect_diff_to_graph(
    self: Any,
    g_to_remove: Graph,
    g_to_add: Graph,
    recursive_depth: int = 0,
    traversed_iris: Optional[Set[str]] = None,
    *,
    property_lookup: Dict[str, Any],
    get_object_from_lookup: Callable[[str], Any],
    is_object_property: Callable[[Any], bool],
    trim_iri: Callable[[str], str],
) -> Tuple[Graph, Graph]:
    """
    Graph-based diff with single-layer caching for a GraphBaseModel-like object.

    This mirrors the original _collect_diff_to_graph implementation but avoids
    importing classes from ogm.py by accepting the required helpers as parameters.
    """
    if traversed_iris is None:
        traversed_iris = set()

    # Avoid cycles across recursive traversal
    if self.instance_iri in traversed_iris:
        return g_to_remove, g_to_add
    traversed_iris.add(self.instance_iri)

    # 1) Depth-0 diff at this subject (include BNode closures)
    try:
        cache_level = scope_graph_for_depth(
            self._latest_cache_graph, self.instance_iri, 0
        )
        now_level = self._materialize_graph(0)
        _both, only_in_cache, only_in_now = graph_diff(cache_level, now_level)
    except Exception:
        # Fallback: simple set subtraction
        cache_set = set(
            scope_graph_for_depth(self._latest_cache_graph, self.instance_iri, 0)
        )
        now_set = set(self._materialize_graph(0))
        only_in_cache = Graph()
        only_in_now = Graph()
        for t in cache_set - now_set:
            only_in_cache.add(t)
        for t in now_set - cache_set:
            only_in_now.add(t)

    for t in only_in_cache:
        g_to_remove.add(t)
    for t in only_in_now:
        g_to_add.add(t)

    # 2) Recurse into connected objects if requested
    if recursive_depth != 0:
        next_depth = max(recursive_depth - 1, 0) if recursive_depth > -1 else -1
        for f, prop_iri in getattr(self.__class__, "__irirefs__", {}).items():
            prop = property_lookup.get(prop_iri)
            if not prop or not is_object_property(prop):
                continue
            # union of current and cached child IRIs
            current_vals = (
                _to_set(getattr(self, f)) if getattr(self, f) is not None else set()
            )
            current_iris: Set[str] = set()
            for v in current_vals:
                # Handle either object instances with instance_iri or raw IRI strings
                if hasattr(v, "instance_iri") and isinstance(
                    getattr(v, "instance_iri"), str
                ):
                    current_iris.add(v.instance_iri)
                elif isinstance(v, str):
                    current_iris.add(trim_iri(v))
            # cached edges from subject graph
            cached_iris: Set[str] = set()
            try:
                subj = URIRef(self.instance_iri)
                pred = URIRef(prop_iri)
                for _, _, o in self._latest_cache_graph.triples((subj, pred, None)):
                    if hasattr(o, "toPython"):
                        # rdflib term: ensure URIRef
                        pass
                    if getattr(o, "__class__", None).__name__ == "URIRef":
                        cached_iris.add(str(o))
            except Exception:
                pass
            all_iris = current_iris | cached_iris
            # get declared target class for this field
            try:
                target_cls, _, _, _ = self.__class__.get_field_info_for_ogm(f)
            except Exception:
                target_cls = None
            for iri in all_iris:
                child = get_object_from_lookup(iri)
                if child is None and isinstance(target_cls, type):
                    # Create shallow child if possible
                    shallow_ctor = getattr(target_cls, "shallow_construct", None)
                    if callable(shallow_ctor):
                        try:
                            child = shallow_ctor(iri)
                        except Exception:
                            child = None
                # Recurse if child looks like a graph model (has method and iri)
                if (
                    child is not None
                    and hasattr(child, "instance_iri")
                    and hasattr(child, "_materialize_graph")
                ):
                    g_to_remove, g_to_add = collect_diff_to_graph(
                        child,
                        g_to_remove,
                        g_to_add,
                        next_depth,
                        traversed_iris,
                        property_lookup=property_lookup,
                        get_object_from_lookup=get_object_from_lookup,
                        is_object_property=is_object_property,
                        trim_iri=trim_iri,
                    )

    return g_to_remove, g_to_add


def _to_set(p: Any) -> Set[Any]:
    if bool(p):
        if isinstance(p, (set, frozenset)):
            p_set = set(p)
        elif isinstance(p, (list, tuple)):
            p_set = set(p)
        else:
            p_set = {p}
    else:
        p_set = set()
    return p_set
