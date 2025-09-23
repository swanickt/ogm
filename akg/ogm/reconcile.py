from __future__ import annotations

from typing import Any, Callable, Dict, Set

from rdflib import Graph


def update_according_to_fetch(
    self: Any,
    fetched: Dict[str, Any],
    flag_connect_object: bool,
    *,
    force_overwrite_local: bool = False,
    build_subject_graph_from_fetched: Callable[[Dict[str, Any]], Graph],
    extract_field_values: Callable[[Graph], Dict[str, Set[Any]]],
) -> None:
    """
    Graph-based reconciliation of fetched vs cached vs local at subject level.

    Mirrors GraphBaseModel._update_according_to_fetch but is defined in a separate
    module to avoid bloating ogm.py. Helper callables are injected to avoid
    importing classes and creating cycles.
    """
    # Build graphs
    fetched_graph = build_subject_graph_from_fetched(fetched)
    cached_graph = self._latest_cache_graph  # already depth-0
    local_graph = self._materialize_graph(0)

    # Extract per-field sets
    fv_fetched = extract_field_values(fetched_graph)
    fv_cached = extract_field_values(cached_graph)
    fv_local = extract_field_values(local_graph)

    resolved: Dict[str, Set[Any]] = {}

    def _to_set(p):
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

    def resolve_field(field: str):
        fetched_set = (
            _to_set(fv_fetched.get(field))
            if fv_fetched.get(field) is not None
            else set()
        )
        cached_set = (
            _to_set(fv_cached.get(field)) if fv_cached.get(field) is not None else set()
        )
        local_set = (
            _to_set(fv_local.get(field)) if fv_local.get(field) is not None else set()
        )

        if fetched_set == cached_set:
            # no remote changes; keep local as-is
            resolved[field] = local_set
            return
        # remote changed
        if local_set == cached_set:
            # no local changes; accept remote
            resolved[field] = fetched_set
            return
        # both changed; check conflict
        if local_set != fetched_set:
            local_removed = cached_set - local_set
            local_kept = local_set.intersection(cached_set)
            fetched_removed = cached_set - fetched_set
            fetched_kept = fetched_set.intersection(cached_set)
            conflict = bool(
                (local_kept & fetched_removed) or (local_removed & fetched_kept)
            )
            if conflict and not force_overwrite_local:
                # include predicate IRI in message if available
                prop_iri = None
                if (
                    hasattr(self.__class__, "__irirefs__")
                    and self.__class__.__irirefs__
                ):
                    prop_iri = self.__class__.__irirefs__.get(field)
                iri_part = prop_iri if prop_iri else field
                # compute diagnostics matching legacy tests
                objs_appear_remote = fetched_set
                objs_appear_local = local_set
                objs_removed_remote = cached_set - fetched_set
                objs_removed_local = cached_set - local_set
                objs_kept_remote = fetched_set.intersection(cached_set)
                objs_kept_local = local_set.intersection(cached_set)
                msg = (
                    f"The remote changes in knowledge graph conflicts with local changes for {self.instance_iri} {iri_part}.\n"
                    f"Remote: {fetched_set}\nLocal : {local_set}\nCached: {cached_set}\n"
                    f"Objects appear in the remote: {objs_appear_remote}\n"
                    f"Objects appear in the local: {objs_appear_local}\n"
                    f"Objects removed in the remote: {objs_removed_remote}\n"
                    f"Objects removed in the local: {objs_removed_local}\n"
                    f"Objects intended to be kept in the remote: {objs_kept_remote}\n"
                    f"Objects intended to be kept in the local: {objs_kept_local}\n"
                    f"Objects cached in the local: {cached_set}"
                )
                raise Exception(msg)
            if conflict and force_overwrite_local:
                import warnings

                prop_iri = None
                if (
                    hasattr(self.__class__, "__irirefs__")
                    and self.__class__.__irirefs__
                ):
                    prop_iri = self.__class__.__irirefs__.get(field)
                iri_part = prop_iri if prop_iri else field
                # detailed warning matching tests
                objs_appear_remote = fetched_set
                objs_appear_local = local_set
                cached_set_local = cached_set
                warnings.warn(
                    "The remote changes in knowledge graph conflicts with local changes "
                    f"for {self.instance_iri} {iri_part} but is now overwritten by the remote changes:\n"
                    f"Objects appear in the remote: {objs_appear_remote}\n"
                    f"Objects appeared in the local BUT ARE NOW OVERWRITTEN BY THE REMOTE VALUES: {objs_appear_local}\n"
                    f"Objects cached in the local BUT ARE NOW OVERWRITTEN BY THE REMOTE VALUES: {cached_set_local}"
                )
                resolved[field] = fetched_set
            else:
                # no conflict; merge
                resolved[field] = local_set.union(fetched_set)
        else:
            # local equals remote, keep either
            resolved[field] = local_set

    # Resolve for all declared fields
    for f_name in getattr(self.__class__, "__irirefs__", {}).keys():
        resolve_field(f_name)
    # comments/labels
    for r in ["rdfs_comment", "rdfs_label"]:
        resolve_field(r)

    # Apply resolved values to local
    self._apply_subject_graph_to_local(
        build_subject_graph_from_fetched(resolved), flag_connect_object
    )

    # Update cache graph to fetched state
    self._latest_cache_graph = fetched_graph
