# OGM Refactor — Final Design

> Unified design document consolidating the original Codex proposal
> (`refactor_design.md`), the Opus review (`refactor_design_opus.md`),
> and the Codex revision (`refactor_design_codex_revise.md`).
>
> Where the three rounds reached consensus, this document states the agreed
> position. Where disagreement remains, this document states both positions
> and marks the item as **[OPEN]** for the implementer to resolve during
> implementation.
>
> Last updated: 2026-03-19.

---

## 1. Problem Statement

The OGM codebase (~5900 lines across `utils.py`, `core.py`, `graph_views.py`)
mixes two responsibilities:

1. **Domain-specific RDF/OWL behavior** — ontology/property registration,
   shallow object lifecycle, `rdf:List` for tuples, custom NDArray literals,
   OWL export. This is justified and should be preserved.

2. **Generic Python type analysis and value shaping** — manual handling of
   `Optional`, `Union`, `Literal`, `Annotated`, container detection, element
   extraction, cardinality derivation, scalar coercion, forward-reference
   recovery. This has grown into a ~500-line local type system that
   reimplements behavior already available from `pydantic`, `typing`,
   `typing_inspection`, and `rdflib`.

The refactor target is category 2, not category 1.

### Specific reinvented wheels

| Current Custom Code | Lines | Standard Replacement |
|---|---|---|
| `analyze_annotation()` + `AnnotationAnalysis` | ~100 | `typing_inspection` plus a private field-spec shape helper, not a downstream public contract (see §3.4) |
| `unwrap_container_element_type()` | ~40 | `get_origin()` + `get_args()` |
| `shape_from_annotation()` | ~80 | `pydantic.TypeAdapter.validate_python()` |
| `coerce_scalar()` | ~15 | `pydantic.TypeAdapter.validate_python()` |
| `extract_annotated_metadata()` in `unpack_field_info()` | ~150 | `typing_inspection` + local cardinality extraction |
| `process_annotation()` in `unpack_field_info()` | ~100 | `FieldInfo.annotation` after `model_rebuild()` |
| `is_tuple_annotation()` + `tuple_element_type_from_args()` | ~30 | `get_origin(ann) is tuple` + `get_args(ann)` |
| `_SpecialGenericAlias` / `_StdTupleType` private imports | 2 | `get_origin()` (stable public API) |
| `_PY_TO_XSD_RULES` (copied rdflib private data) | ~15 | Explicit 5-type dict or direct `rdflib.Literal()` inference |
| Hand-written rdf:List traversal (5 locations) | ~175 | `rdflib.collection.Collection` (already imported, unused) |
| Manual transitive closure for `TransitiveProperty` | ~35 | `rdflib.Graph.transitive_objects()` / `transitiveClosure()` |
| Raw `triples()` loops for singleton/batched graph reads | ~60 | `Graph.value()`, `objects()`, `predicate_objects()`, `subject_objects()`, `triples_choices()` |
| `graph_diff()` fallback to raw Python triple subtraction | ~20 | Keep canonical `rdflib.compare.graph_diff()` semantics, isolate any degraded fallback explicitly |
| Manual object/data term conversion in `_add_to_graph()` | ~20 | Prefer `URIRef(...)` / `Literal(...)` as the primary term adapters, avoid duplicating Python→XSD rules |

### Structural problems

- `pull_from_kg()` is ~500 lines mixing 6+ concerns inline.
- `model_rebuild(force=True)` is called in 7 separate locations.
- ~50 bare `except Exception` catches silently swallow errors.
- `to_set()` mixes numpy special-casing with generic container logic.
- `RelationshipMetaclass` initializes `_domain_range_map` which has no readers.
- `core.py` still contains a few hand-rolled RDFLib behaviors even after the
  codec cleanup: transitive closure, some singleton/batched graph traversal,
  a degraded `graph_diff()` fallback, and property-level term conversion.

---

## 2. Design Principles

**Agreed by all rounds:**

1. **Pydantic owns generic type semantics.** The OGM layer should not
   independently decide how `Optional`, `Union`, `Literal`, and container
   coercion work unless RDF semantics require special handling.

2. **OGM owns RDF semantics.** Ontology registration, `rdf:List` for tuples,
   custom NDArray literals, OWL export — these stay in OGM.

3. **One field specification per mapped property.** Every mapped field resolves
   once into a stable `ResolvedFieldSpec`. Downstream code consumes the spec
   without repeating annotation analysis.

4. **One codec decision per field.** Encoding and decoding are chosen from the
   resolved field spec, not by re-checking annotation shape at every call site.

---

## 3. Architecture

### 3.1 `ResolvedFieldSpec` — Agreed

Introduce a frozen dataclass as the single internal contract for all mapped
OGM fields:

```python
@dataclass(frozen=True)
class ResolvedFieldSpec:
    field_name: str
    property_iri: str
    property_kind: Literal["object", "data"]
    property_cls: type[Any] | None
    object_target_classes: tuple[type[Any], ...]
    ndarray_validation_targets: tuple[Any, ...]  # cached NDArrayMeta branches for runtime validation
    is_computed: bool
    is_optional: bool
    container_origin: type | None       # list, set, frozenset, tuple, or None
    tuple_element_type: Any | None      # only populated for tuple_rdf_list codec fields
    resolved_value_type: Any            # canonical semantic type after unwrapping
    cardinality_min: int
    cardinality_max: int | float
    constraint_metadata: tuple[Any, ...]
    data_range_datatype_iris: tuple[str, ...]   # normalized datatype IRIs for export/restrictions
    codec_kind: Literal["object", "literal", "tuple_rdf_list", "ndarray"]
    type_adapter: TypeAdapter[Any]      # cached, for validation/coercion
```

The exact field set may be adjusted during implementation, but the intent is
fixed: downstream code never calls multiple helpers to rediscover field
semantics.

### 3.1a `ResolvedFieldSpec` Slimming — Implemented 2026-03-19

`ResolvedFieldSpec` is now the canonical field contract, and the latest
slimming pass removes the last general-purpose raw annotation slots from the
stored spec. Mapped OGM fields are hydrated exactly once per readiness rebuild
inside `_hydrate_field_spec_cache()`, and downstream code now consumes only the
cached semantic outputs of that one build step.

Two concrete examples show the current redundancy:

- For a simple required object property such as `ConceptualAtoms.xyz`,
  `tuple_element_type=None` and `resolved_value_type=TargetClass` make any
  second annotation-level element extraction unnecessary.
- For a union-valued data property such as `value: str | int | bool`,
  `data_range_datatype_iris` now carries the stable export-facing view directly,
  so OWL/range consumers no longer need to reopen `Union` / `Literal[...]`
  structure later.
- For an optional NDArray data property such as `ConceptualAtoms.pbc`,
  `ndarray_validation_targets` now carries the concrete NDArrayMeta branches
  needed for runtime shape/dtype validation without keeping a raw annotation
  on the stored spec.

Current field categories:

- **Must remain stored semantic fields:** `field_name`, `property_iri`,
  `property_kind`, `property_cls`, `object_target_classes`,
  `ndarray_validation_targets`, `is_optional`, `container_origin`,
  `tuple_element_type`, `cardinality_min`, `cardinality_max`,
  `constraint_metadata`, `data_range_datatype_iris`, `type_adapter`.
- **Already converted to derived surface:** `is_container :=
  container_origin is not None`, and `codec_kind` now carries the single codec
  discriminator that used to be split across `uses_rdf_list` and
  `uses_ndarray_codec`. `object_target_cls` is now derived from
  `resolved_value_type` for object properties instead of being stored
  separately.
- **Candidates to rename or narrow:** none in the canonical stored contract.

Concrete slimming plan:

1. `declared_annotation` has now been removed from the stored spec contract.
   The remaining pruning work should continue from there rather than
   reintroducing annotation provenance fields by default.
2. `is_container` is now derived from `container_origin` instead of being
   stored separately.
3. Codec selection now lives on one explicit discriminator:
   `codec_kind in {"object", "literal", "tuple_rdf_list", "ndarray"}`.
4. The old broad `runtime_annotation` slot has been replaced with
   `ndarray_validation_targets`, which stores only the concrete NDArrayMeta
   branches needed by runtime validation. No raw annotation slot remains on
   `ResolvedFieldSpec`.
5. The stored field is now named `resolved_value_type` to reflect its real
   role. The transitional `python_type` compatibility alias has also been
   removed.
6. `object_target_cls` is now a derived property instead of a stored field.
7. `element_annotation` and `union_member_annotations` are now deleted from the
   stored contract. Tuple and data-export consumers read the normalized
   `tuple_element_type` and `data_range_datatype_iris` fields instead.
   The slimming plan is therefore complete for the current spec surface.

Rollout rule:

1. Add the slimmer names/properties first and migrate callers/tests.
2. Switch codec selection, object-target lookup, and export code to the slimmer
   contract.
3. Delete the deprecated stored fields only after characterization and field-spec
   regressions are updated.

Success condition: `ResolvedFieldSpec` should read as a compact semantic summary
of a mapped field, not as a cache of every intermediate parse result.

### 3.2 Field-Spec Ownership — Agreed

**Agreed position (Opus + Codex revision):** Keep field-spec caching and lookup
as `@classmethod`s on `GraphBaseModel`. No separate `FieldSpecResolver` class.

Concrete API:

```python
class GraphBaseModel(BaseModel):
    @classmethod
    def get_field_spec(cls, field_name: str) -> ResolvedFieldSpec: ...

    @classmethod
    def get_field_specs(cls) -> dict[str, ResolvedFieldSpec]: ...
```

An earlier migration sketch kept a temporary `get_field_info_for_ogm()`
compatibility facade. That facade has since been removed; the canonical API is
now only `get_field_spec()` / `get_field_specs()`.

### 3.3 Model Readiness — Agreed

**Agreed position:** Add a concrete `_ensure_model_ready()` mechanism.

```python
class GraphBaseModel(BaseModel):
    _model_ready: ClassVar[bool] = False

    @classmethod
    def _ensure_model_ready(cls) -> None:
        if cls._model_ready:
            return
        cls.model_rebuild(force=True)
        cls._process_field_info_cache()
        cls._model_ready = True
```

Invalidation rules (from Codex revision):

- Subclass initialization resets readiness (`__pydantic_init_subclass__` sets
  `_model_ready = False`).
- `@irirefs(...)` decorator must invalidate readiness/spec cache after mapping.
- Dynamic `create_model(...)` cases must not reuse stale field specs.
- Parent/child override checks must still work after cache hydration.

All 7 current `model_rebuild(force=True)` call sites become
`cls._ensure_model_ready()`.

### 3.4 Role of `typing_inspection` — **[Decided]**

**Agreed tightening rule:** keep only a thin structural-analysis helper around
annotation shape, and keep it inside the field-spec build boundary. Do not let
downstream code depend on a free-floating `AnnotationAnalysis` object once
`ResolvedFieldSpec` exists.

Concretely:

- `typing_inspection` remains the preferred source for structural questions
  such as `Annotated` unwrapping, `Union`/`Optional` detection, container
  origin detection, and element extraction.
- A local helper is still allowed because OGM also needs project-specific
  signals such as NDArray codec selection, object-target discovery, tuple item
  normalization, and data-range datatype projection.
- The local helper should feed `_build_field_spec()` only. It should not become
  a second public contract hanging off `ResolvedFieldSpec`.
- `_hydrate_field_spec_cache()` is the batch boundary: all mapped OGM fields are
  resolved once per readiness rebuild, then every downstream path consumes the
  cached `ResolvedFieldSpec` instead of reopening annotation shape.
- `TypeAdapter.core_schema` translation should happen in one recursive walk
  that returns normalized type, cardinality, container shape, and constraint
  metadata together. Do not maintain separate type-walk and cardinality-walk
  interpreters over the same schema tree.

The immediate tightening step is therefore:

- keep `analyze_annotation()` available as a compatibility/characterization
  helper for now;
- stop exposing `spec.annotation_analysis` to downstream callers;
- copy the stable outputs needed later onto `ResolvedFieldSpec` directly
  (`is_optional`, `container_origin`, `object_target_classes`,
  `tuple_element_type`, `data_range_datatype_iris`, `codec_kind`);
- leave cardinality / constraint / normalized Python type ownership with the
  `TypeAdapter.core_schema` translator.

This keeps one canonical public field contract (`ResolvedFieldSpec`) while
still avoiding overfitting the core-schema translator to every structural
annotation concern.
- OWL export constraint metadata assembly

### 3.4a Annotation-Build De-duplication Follow-up — **[Implemented]**

The production path is already centralized at `_ensure_model_ready() ->
_hydrate_field_spec_cache() -> _build_field_spec()`, but two narrower forms of
duplicate work still remain inside that boundary:

1. `BaseOntology.irirefs()` currently calls `_ensure_model_ready()` before it
   mutates `__irirefs__`, then immediately invalidates readiness after the
   mapping update. For subclasses with inherited mapped fields, that means the
   inherited field specs can be built once during decorator-time validation and
   then rebuilt again on the first real readiness hydration.
2. `_build_field_spec()` still passes the same rebuilt annotation through both
   `analyze_annotation()` and `TypeAdapter(...)`, and `analyze_annotation()`
   itself still performs a full recursive branch-collection walk before doing a
   second structural selection step over the same annotation tree.

The agreed cleanup order is:

- **Phase A: remove decorator-time eager hydration.**
  `BaseOntology.irirefs()` should validate mapped field names against
  `model_fields` / `model_computed_fields` directly and must not call
  `_ensure_model_ready()` up front. The decorator should stay responsible only
  for mapping updates plus readiness invalidation; actual field-spec hydration
  remains lazy and only happens through `_ensure_model_ready()`.
- **Phase B: collapse OGM-owned annotation inspection to one tree walk.**
  Introduce one private helper in `utils.py` that walks the annotation tree once
  and returns the normalized root annotation plus the aggregated OGM-specific
  signals needed later (`object_target_types`, `is_ndarray`,
  `ndarray_validation_targets`). `analyze_annotation()` should build its public
  `AnnotationAnalysis` result from that single inspection result instead of
  recursing once for branch collection and then re-walking for structural
  selection.
- **Phase C: keep Pydantic as the validation owner.**
  Do not try to replace `TypeAdapter.core_schema` translation with raw
  annotation logic again. `_build_field_spec()` may prepare the rebuilt
  annotation once and fan its result out to both the private OGM analysis object
  and `TypeAdapter(...)`, but cardinality, normalized type, and constraint
  semantics must continue to come from the core-schema translator.

Targeted TDD coverage for this follow-up should lock:

- `@irirefs(...)` does not eagerly trigger field-spec hydration or inherited
  field-spec rebuilds during decorator execution.
- repeated steady-state `get_field_spec()` / `get_field_specs()` access still
  hits the existing readiness cache without additional hydration.
- `analyze_annotation()` routes through one private annotation-tree inspector
  and preserves the existing optional/container/object-target/NDArray behavior.

**Implementation status (2026-03-20):**

- Phase A is now landed: `BaseOntology.irirefs()` no longer calls
  `_ensure_model_ready()` during decorator execution. It validates only field
  names against `model_fields` / `model_computed_fields`, updates `__irirefs__`,
  and leaves the actual field-spec hydration to the normal lazy readiness
  boundary.
- Phase B is now landed: `utils.analyze_annotation()` routes through one private
  `_inspect_annotation_tree()` helper that unwraps the root `Annotated` shape
  once while collecting object-target and NDArray branches in the same walk.
  The public `AnnotationAnalysis` contract stays unchanged, but the old
  recursive branch walk plus second full-tree structural walk is gone.
- Phase B follow-up is now also landed: the structural projection fallback has
  been narrowed so `analyze_annotation()` no longer wraps the inspection phase
  in the same broad `except` and no longer re-enters a second
  `_inspect_ndarray_annotation()` helper on fallback. The only remaining
  fallback now reuses the already inspected tree and applies just to structural
  projection, keeping NDArray/object-target discovery single-sourced.
- Phase C remains unchanged by design: `_build_field_spec()` still feeds the
  rebuilt annotation into `TypeAdapter(...)`, and the core-schema translator
  remains the only owner of normalized type, cardinality, and constraint
  semantics.

**Resolution for implementer:** During Stage 1, implement the field-spec
builder. Use `typing_inspection` for structural annotation analysis (unwrap
Annotated, detect Union, detect container origin, extract element type). Keep
cardinality extraction, codec selection, and OWL metadata assembly as local
logic. If `typing_inspection` proves insufficient for a specific case, add a
local fallback for that case only — do not preemptively reimplement the full
analysis.

### 3.5 Field Codecs — Agreed

Four codec types, selected from `ResolvedFieldSpec`:

| Codec | Responsibility |
|---|---|
| `ObjectReferenceCodec` | Decode URIRefs → shallow/loaded `GraphBaseModel`; encode instances → object triples |
| `LiteralValueCodec` | Convert RDF literals ↔ Python values with XSD datatype |
| `TupleRdfListCodec` | Encode/decode tuple fields as `rdf:List` using `rdflib.collection.Collection` |
| `NDArrayCodec` | Encode/decode ndarray fields as custom JSON literal |

Protocol:

```python
class FieldCodec(Protocol):
    def decode(self, spec: ResolvedFieldSpec, raw_values: list[Any]) -> Any: ...
    def encode(self, spec: ResolvedFieldSpec, value: Any) -> list[tuple[Any, Any, Any]]: ...
```

After RDF decode, the codec returns Python candidates. Final validation goes
through `spec.type_adapter.validate_python(...)`.

### 3.6 `pull_from_kg()` Decomposition — Agreed

**Agreed position:** Decompose into:

```
pull_from_kg()
  ├── _resolve_target_class(iri, props) -> type[GraphBaseModel]
  ├── _pull_object_properties(target_cls, props, ...) -> dict
  ├── _pull_data_properties(target_cls, props, ...) -> dict
  │     ├── TupleRdfListCodec.decode(...)
  │     ├── NDArrayCodec.decode(...)
  │     └── LiteralValueCodec.decode(...)
  ├── _pull_rdfs_properties(props) -> dict
  └── _instantiate_or_update(target_cls, iri, fetched, ...) -> GraphBaseModel
```

This decomposition happens in Stage 2, after `ResolvedFieldSpec` exists.

### 3.6.1 Same-IRI Pull Reservation — Agreed

**Problem:** `iri_loading_in_progress` currently mixes two different jobs:

- publish a typed shallow placeholder once `target_clz` is known so recursive
  object-property pulls can terminate cycles; and
- tell another top-level `pull_from_kg()` call that the same IRI is already in
  flight.

Those two jobs need different timing. The typed placeholder cannot be created
until after `get_outgoing_and_attributes(...)` and `_resolve_target_class(...)`
have run, but same-IRI concurrent pulls must be coordinated before any remote
fetch starts. If coordination only happens through the late placeholder, a
second top-level pull can pass the entry check, race with the first load, and
then observe the first call's shallow placeholder as `existing_inst`. That can
send a shallow object through reconciliation and field access, raising
`ShallowObjectError` and potentially leaving the registry with a stranded
shallow instance.

**Resolution:** Split "early reservation" from "typed loading placeholder".

- Add an early per-IRI reservation owned by the top-level pull coordinator.
  The reservation key is just the raw IRI string, and it must be acquired
  before `get_outgoing_and_attributes(...)` or target-class resolution.
- Keep `iri_loading_in_progress` as the typed shallow-placeholder map used only
  after `target_clz` is resolved and only for recursive cycle termination /
  object-reference shaping.
- A concurrent top-level pull for the same IRI must not receive the shallow
  placeholder as its result. It should wait for the owner load to finish, then
  reuse the fully loaded object from lookup or surface the owner failure.
- Reservation cleanup and placeholder cleanup must both run on success and on
  failure, so an exception cannot strand either the early reservation or the
  typed loading marker.

**Target coordinator flow:**

```python
reserve_iri(iri)
try:
    props = query_client.get_outgoing_and_attributes({iri})
    target_clz = _resolve_target_class(iri, props[iri])
    _publish_loading_placeholder(target_clz.shallow_construct(instance_iri=iri))
    try:
        ... pull nested fields ...
        ... instantiate_or_update ...
    finally:
        _remove_loading_placeholder(iri)
finally:
    _release_iri_reservation(iri)
```

**Required regression coverage:**

- two concurrent top-level `pull_from_kg()` calls for the same IRI must return
  the same loaded object identity instead of a shallow placeholder or duplicate
  remote load path;
- if the owner pull fails, both the early reservation and the typed loading map
  must be empty afterward; and
- recursive cycle termination must still use the typed shallow placeholder path
  without waiting on the top-level reservation mechanism.

### 3.7 Unified Execution Paths — Agreed

All of the following paths use the same `ResolvedFieldSpec` and codec selection:

- `pull_from_kg()` → `_pull_data_properties()`
- `_apply_subject_graph_to_local()`
- `_update_according_to_fetch()` (reconciliation)
- `graph()` (RDF export)
- `_export_to_owl()` (OWL export)
- `graph_views.extract_field_values_from_subject_graph()`
- `graph_views.build_subject_graph_from_mapping()`

Target flow:

```
field name → ResolvedFieldSpec → codec selection → RDF decode/encode
  → TypeAdapter validation → assign/apply/export
```

Historical audit note (captured before the same-day follow-up slice landed):
at that point the codebase had not yet fully converged to this target flow. The
gaps below are kept for provenance; their resolution is recorded later in this
document.

- `build_fetched_mapping()` and `is_tuple_field()` still rediscover
  tuple/computed/NDArray semantics from class fields instead of consuming the
  canonical `ResolvedFieldSpec`.
- `LiteralValueCodec.decode_pulled_values()` still hand-casts based on
  `spec.python_type` before `TypeAdapter` validation, so `Union` / `Literal`
  semantics are not yet fully owned by Pydantic.
- `TupleRdfListCodec` still derives tuple element details from annotation-level
  shape metadata, so the codec contract is not yet fully closed over the
  resolved spec.

### 3.8 GraphBaseModel-Preserving Helper Extraction Plan — Proposed

As of the current codebase snapshot (`2026-03-20`), `core.py` is still ~4280
lines and `GraphBaseModel` alone spans ~2300 lines with 58 methods. The latest
stage suites also reach into several private `GraphBaseModel` methods directly
(`_build_field_spec()`, `_apply_subject_graph_to_local()`,
`_collect_diff_to_graph()`, etc.). That makes a file-level breakup of
`GraphBaseModel` itself a poor next step.

The next structural cleanup should therefore **preserve `GraphBaseModel` as one
class with the same outward API**, and move only helper implementations out of
`core.py`.

Target internal layout:

```text
grafico/akg/ogm/
  __init__.py
  core.py
  exceptions.py
  field_spec.py
  codecs.py
  graph_views.py

  _internal/
    annotation.py
    core_schema.py
    model_field_spec.py
    model_sync.py
    model_apply.py
    model_graph.py
    rdf_ndarray.py
    rdf_owl.py
    rdf_terms.py
```

Implementation rules:

- Keep `GraphBaseModel`, `BaseOntology`, `KnowledgeGraph`, and the property base
  classes reachable from their existing public import paths.
- Do **not** move public `GraphBaseModel` methods into separate public modules
  such as `runtime/pull.py` or `runtime/reconcile.py`. That changes the
  ownership model in a way that does not match the current code or tests.
- Preserve existing `GraphBaseModel` method names, including the private ones
  that current refactor-stage tests call directly. If implementation moves,
  keep thin wrapper methods on the class.
- Treat new `_internal/*` modules as implementation detail only. They should
  host extracted helper functions, not become a second public API surface.
- Keep `core.py` as the orchestration/home of the public base classes. The
  success criterion is not "delete `core.py`"; it is "remove long helper
  implementations from `core.py` so the remaining code reads as public model
  behavior rather than local plumbing."

Migration map for implementers:

| Current source | Current symbols / responsibility | Target file | Migration note |
|---|---|---|---|
| `utils.py` | `AnnotationAnalysis`, `EnumConstraint`, `process_literal_annotation()`, `analyze_annotation()`, `_inspect_annotation_tree()` | `_internal/annotation.py` | `field_spec.py` remains the public semantic data type; annotation walking becomes internal implementation. |
| `core.py` | `_merge_constraint_metadata()`, `_unwrap_core_schema()`, `_schema_constraints()`, `_translate_literal_expected()`, `_select_structural_inner_schema()`, `_schema_is_any()`, `_CoreSchemaTranslation`, `_default_cardinality()`, `_translate_core_schema_node()`, `_translate_core_schema_to_field_spec_components()`, `_normalize_tuple_element_type()`, `_normalize_data_range_datatype_iris()`, `_build_field_spec_type_adapter()` | `_internal/core_schema.py` | This is already a pure helper seam and should leave `core.py` first. |
| `core.py` | `GraphBaseModel._hydrate_field_spec_cache()`, `GraphBaseModel._build_field_spec()` implementation bodies | `_internal/model_field_spec.py` | Keep the classmethods on `GraphBaseModel`; move the build/hydration logic they call. |
| `core.py` | `GraphBaseModel._resolve_target_class()`, `_resolve_object_property_target_class()`, `_pull_object_properties()`, `_pull_data_properties()`, `_pull_rdfs_properties()`, `_instantiate_or_update()` | `_internal/model_sync.py` | These are helper phases of sync, not standalone public APIs. `pull_from_kg()` and `pull_all_instances_from_kg()` stay on `GraphBaseModel`. |
| `core.py` | `GraphBaseModel._create_cache()`, `_update_according_to_fetch()`, `_decode_subject_graph_data_property()`, `_decode_subject_graph_object_property()`, `_shape_object_property_value()`, `_is_read_only_computed_property()`, `_apply_subject_graph_to_local()` | `_internal/model_apply.py` | Keep the wrapper methods on the class because tests and call sites already use them. |
| `core.py` | `GraphBaseModel._collect_diff_to_graph()`, `_materialize_graph()`, `_build_subject_mapping_for_graph_export()` | `_internal/model_graph.py` | These are graph-state helpers used by `graph()`, `push_to_kg()`, and reconciliation. |
| `utils.py` | `encode_ndarray()`, `decode_ndarray()`, `validate_ndarray_shape_dtype()` | `_internal/rdf_ndarray.py` | `codecs.py` stays public and imports the internal helper. |
| `utils.py` | `as_uri_ref()`, `iri_n3()` | `_internal/rdf_terms.py` | Keep RDF term normalization out of the annotation/helper bucket. |
| `utils.py` | `create_owl_datatype_restriction()`, `create_owl_data_one_of()`, `build_owl_union_node()` | `_internal/rdf_owl.py` | OWL term construction is a separate concern from annotation analysis and model sync. |

What stays where for now:

- `GraphBaseModel` stays in `core.py`.
- `pull_from_kg()`, `push_to_kg()`, `graph()`, and `_export_to_owl()` stay as
  `GraphBaseModel` methods.
- `KnowledgeGraph`, `BaseOntology`, `GraphBaseProperty`, `ObjectProperty`,
  `DatatypeProperty`, and `TransitiveProperty` also stay in `core.py` for this
  slice unless a later follow-up finds a compelling reason to move the public
  class definitions themselves.
- `codecs.py`, `graph_views.py`, and `field_spec.py` are already coherent
  enough as public modules and do not need another public package shuffle in
  the same refactor slice.

Ordering guidance:

1. Extract annotation and core-schema helper functions first. They are the
   cleanest module-level seams and reduce the top-level bulk in `core.py`
   without touching public class ownership.
2. Extract field-spec build/hydration helpers next, but keep
   `GraphBaseModel.get_field_spec()` / `get_field_specs()` and the private
   classmethod wrappers exactly where they are.
3. Extract sync/apply/graph private helper implementations behind stable
   wrapper methods on `GraphBaseModel`.
4. Move the remaining RDF/OWL/NDArray helper functions out of `utils.py`.
5. Only after the helper extraction stabilizes should the codebase reassess
   whether any public class definitions deserve their own public modules.

---

## 4. Cleanup Targets

### 4.1 Replace `_PY_TO_XSD_RULES` — Agreed

Replace the copied rdflib private data with an explicit dict:

```python
_PYTHON_TO_XSD: dict[type, URIRef] = {
    int: XSD.integer,
    float: XSD.double,
    bool: XSD.boolean,
    str: XSD.string,
}
```

Or rely on `rdflib.Literal(value)` which already infers XSD datatypes.

### 4.2 Replace Private Typing Imports — Agreed

Remove:

```python
from typing import (
    _SpecialGenericAlias as _StdSpecialGenericAlias,
    _TupleType as _StdTupleType,
)
```

Replace with `get_origin()` checks, which are the stable public API.

### 4.3 Replace Hand-Written rdf:List — Agreed

Replace all 5 locations with `rdflib.collection.Collection`:

```python
# Decode:
values = list(Collection(g, head))

# Encode:
head = BNode()
g.add((subject, predicate, head))
Collection(g, head, [Literal(item) for item in items])
```

### 4.4 Collapse NDArray Detection Into Cached Spec Data — Implemented 2026-03-19

NDArray detection and validation now happen at two explicit boundaries:

```python
analysis = analyze_annotation(annotation)
spec.ndarray_validation_targets = analysis.ndarray_validation_targets
validate_ndarray_shape_dtype(decoded_array, spec.ndarray_validation_targets)
```

Rules:

- `analyze_annotation()` derives `is_ndarray` and the concrete
  `ndarray_validation_targets` in the same walk that already discovers object
  targets and container shape.
- `ResolvedFieldSpec` stores those cached targets instead of a raw
  `ndarray_annotation`.
- `validate_ndarray_shape_dtype()` consumes only cached validation targets at
  runtime; it no longer accepts or reopens raw annotations.
- Bare `NDArray` / `np.ndarray` annotations still set `is_ndarray=True`, but
  they contribute no concrete validation targets, so runtime shape/dtype
  validation becomes a no-op while codec selection and datatype export remain
  correct.

### 4.5 Narrow `except Exception` — Agreed

~50 bare `except Exception` catches need narrowing. Explicit targets:

- Remove or narrow broad catches in type shaping, annotation analysis, and
  graph application paths.
- Stop using silent fallbacks where a bug should surface during tests.
- Preserve permissive behavior only where KG interoperability actually
  requires it (e.g., decoding unknown RDF literal datatypes).

#### Fail-fast audit follow-up (2026-03-20)

The later `try/except` audit shows that the main fail-fast gaps are no longer in
annotation inspection. The highest-risk silent-swallow paths are now:

1. `_hydrate_field_spec_cache()` still treats
   `_FIELD_SPEC_RECOVERY_ERRORS` as recoverable for ordinary
   `TypeError` / `ValueError` / `FieldProcessingError` /
   `UnsupportedFieldTypeError`, which can leave `__field_spec_cache__`
   incomplete while `_ensure_model_ready()` still marks the class as ready.
   The original field-spec build error is then obscured by a later `KeyError`
   from `get_field_spec()`.
2. `_export_field_type_overrides_to_owl()` still continues after
   readiness/spec failures and can therefore emit an apparently successful but
   semantically incomplete OWL export.
3. `_shape_object_property_value()` still catches `ValidationError` and returns
   the pre-validation candidate, which keeps invalid object-property shapes
   alive instead of surfacing the mismatch at the validation boundary.
4. `_collect_diff_to_graph()` still suppresses `get_field_spec()` failures by
   dropping to `spec = None`, which weakens recursive target resolution without
   making the root cause visible.
5. `_apply_subject_graph_to_local()` still contains computed-field assignment
   fallbacks that silently ignore unexpected `AttributeError` / `TypeError`
   after the explicit read-only property check has already run.

The same audit also established what should *not* be treated as fail-fast
targets for this slice:

- Cleanup/retry boundaries that re-raise after resource cleanup or after the
  retry budget is exhausted.

Resolution update (2026-03-20): once the model-build/cache/export boundaries
were tightened, RDF term conversion fallback was promoted into the same
fail-fast wave. The remaining `term.toPython()` catch-and-downgrade paths
proved to be ordinary local data-shaping code, not a justified recovery
boundary.

Required execution order for the next fail-fast cleanup slice:

- **Phase D1: tighten field-spec hydration recovery.**
  Reduce `_FIELD_SPEC_RECOVERY_ERRORS` to true readiness/import-order cases
  only. Ordinary field-spec build bugs must fail `_ensure_model_ready()`
  directly instead of producing an incomplete cache.
- **Phase D2: make OWL override export fail-fast.**
  `_export_field_type_overrides_to_owl()` should stop continuing after
  readiness/spec failures. If the current or parent field spec cannot be built,
  OWL export must raise rather than silently omitting restrictions.
- **Phase D3: remove object-property validation fallback.**
  `_shape_object_property_value()` should stop returning the raw candidate on
  `ValidationError`. Object-property apply/pull paths should surface the
  adapter validation error directly.
- **Phase D4: remove residual silent assignment/diff fallbacks.**
  Recursive diff should not silently degrade to `spec = None` on field-spec
  errors, and computed-field assignment should only skip the explicitly-known
  read-only cases, not unexpected descriptor/setter failures.

Targeted TDD coverage for the fail-fast slice should lock:

- unsupported or malformed mapped fields fail during `_ensure_model_ready()`
  with the original build error instead of later cache-miss behavior;
- OWL export raises when current-class or parent-class override spec resolution
  fails;
- object-property reconciliation raises on invalid shaped values rather than
  returning the unchecked candidate;
- recursive diff and computed-field graph apply no longer hide unexpected
  field-spec/assignment errors behind silent fallback branches.

**Implementation status (2026-03-20):**

- **Phase D1 landed:** `_hydrate_field_spec_cache()` no longer tolerates
  partially-built field-spec caches. Once `_ensure_model_ready()` crosses the
  rebuild boundary, `_build_field_spec()` failures now stop readiness
  hydration immediately instead of leaving a later `KeyError` trap behind.
- **Phase D2 landed:** `_export_field_type_overrides_to_owl()` now fails fast
  on readiness/spec failures for both the current class and parent classes.
  The redundant-range minimization path also no longer swallows property
  domain/range lookup failures before emitting restrictions.
- **Phase D3 landed:** `_shape_object_property_value()` no longer converts
  `ValidationError` into a compatibility fallback candidate. Object-property
  shaping now treats `TypeAdapter.validate_python(...)` as the real validation
  boundary.
- **Phase D4 landed:** `_collect_diff_to_graph()` no longer degrades to
  `spec = None` when field-spec lookup fails, and `_apply_subject_graph_to_local()`
  now distinguishes explicit read-only computed properties from unexpected
  setter/descriptor failures so only the known read-only case is skipped.
- **Phase D5 landed:** graph cache refresh is no longer best-effort.
  `_create_cache()` now surfaces `_materialize_graph(0)` failures directly, and
  `push_to_kg()` no longer logs-and-continues when post-write local cache
  refresh fails.
- **Phase D6 landed:** `analyze_annotation()` no longer keeps a structural
  fallback path. `_fallback_annotation_analysis()` is deleted, so projection
  failures now surface immediately after the single annotation-tree inspection.
- **Phase D7 landed:** ambiguous truthiness normalization is now centralized in
  `utils._is_explicitly_empty_value()`. The repeated inline `try/except ...
  pass` pattern is gone, and the truthiness boundary is now explicit in one
  helper comment rather than being duplicated across object/data/object-reference/
  RDFS shaping helpers.
- **Phase D8 landed:** `NDArrayCodec.encode_subject_value()` no longer treats
  `ImportError` as ignorable. `numpy` is a declared dependency, so a missing
  import now surfaces as an environment/setup failure instead of silently
  downgrading ndarray export to plain literals.
- **Phase D9 landed:** RDF term conversion is now fail-fast across
  `graph_views.py`, `codecs.py`, and the local graph-apply/decode paths in
  `core.py`. A new shared helper, `utils._rdf_term_to_python()`, keeps the
  mixed-input policy explicit: plain Python values pass through unchanged, but
  once a value exposes `toPython()` that conversion boundary is trusted and any
  `toPython()` failure surfaces directly instead of degrading to the raw term
  or `str(term)`.
- **Phase D10 landed:** the remaining late-validation fallbacks are gone from
  tuple/ndarray/data diff hot paths. `NDArrayCodec.decode_pulled_values()`
  no longer returns the raw JSON payload on decode/validation failure,
  `TupleRdfListCodec._coerce_tuple_item()` no longer returns the original
  invalid value on cast errors, and `_field_values_equal()` no longer converts
  `np.array_equal(...)` failures into a fake "not equal" result. Invalid local
  NDArray payloads now fail at the codec boundary with `ValueError` instead of
  being deferred to later model validation.
- **Phase D11 landed:** the last remaining exception-type downgrades on the
  fail-fast path are gone. `_construct_property_domain_range_lookup()` no
  longer wraps `_ensure_model_ready()` failures in a generic `Exception`,
  `_export_to_owl()` now preserves both readiness errors and parent-class
  `AttributeError`s, `DatatypeProperty._add_to_graph()` lets RDFLib's original
  `TypeError` / `ValueError` surface unchanged, and `_export_field_type_overrides_to_owl()`
  no longer suppresses `TypeError` when range minimization sees an invalid
  class lookup entry. In the same slice, ambiguous truthiness is no longer
  treated as a legal singleton fallback; values that reject `__bool__` now
  fail the shaping boundary directly.

Validation snapshot for the fail-fast slice:

- `uv run pytest -q tests/grafico/akg/ogm/test_stage1_field_spec.py`
- `uv run pytest -q tests/grafico/akg/ogm/test_stage4_core_cleanup.py`
- `uv run pytest -q tests/grafico/akg/ogm/test_stage3_apply_object_properties.py tests/grafico/akg/ogm/test_stage3_apply_type_adapter.py tests/grafico/akg/ogm/test_stage3_pull_object_properties.py`
- `uv run pytest -q tests/grafico/akg/ogm/test_ogm.py::test_field_type_override_owl_export`
- `uv run pytest -q tests/grafico/akg/ogm/test_stage4_helper_retirement.py tests/grafico/akg/ogm/test_stage4_core_cleanup.py tests/grafico/akg/ogm/test_stage4_codec_cleanup.py tests/grafico/akg/ogm/test_stage4_rdflib_refactor_cleanup.py`
- `uv run pytest -q tests/grafico/akg/ogm/test_py_ndarray.py -k "analyze_annotation"`
- `uv run pytest -q tests/grafico/akg/ogm/test_ogm.py::test_push_to_kg_fresh tests/grafico/akg/ogm/test_ogm.py::test_push_to_kg_update`
- `uv run pytest -q tests/grafico/akg/ogm/test_stage4_codec_cleanup.py tests/grafico/akg/ogm/test_stage4_graph_views_cleanup.py tests/grafico/akg/ogm/test_stage4_core_cleanup.py`
- `uv run pytest -q tests/grafico/akg/ogm/test_stage2_codecs.py tests/grafico/akg/ogm/test_stage2_pull_codecs.py tests/grafico/akg/ogm/test_py_ndarray.py`
- `uv run pytest -q tests/grafico/akg/ogm/test_stage4_codec_cleanup.py tests/grafico/akg/ogm/test_stage4_core_cleanup.py tests/grafico/akg/ogm/test_stage4_rdflib_refactor_cleanup.py`
- `uv run pytest -q tests/grafico/akg/ogm/test_stage2_codecs.py tests/grafico/akg/ogm/test_stage2_pull_codecs.py tests/grafico/akg/ogm/test_stage4_graph_views_cleanup.py`
- `uv run pytest -q tests/grafico/akg/ogm/test_py_ndarray.py tests/grafico/akg/ogm/test_stage4_codec_cleanup.py -k 'ndarray or codec or truthiness'`

### 4.6 `to_set()` Simplification — Completed

**Codex revision position:** Do not simplify `to_set()` via generic iterable
logic because that would break string semantics. Move NDArray handling to the
NDArray codec first, then simplify only after codec ownership is clear.

**Opus position:** The Codex revision misread the original suggestion. The
proposal was never `set(x) if isinstance(x, Iterable)` (which would break
strings). The proposal is:

```python
def to_set(p: Any) -> set[Any]:
    """Coerce a value into a set. NDArray handling is in NDArrayCodec."""
    if not p:  # None, 0, False, "", empty containers
        return set()
    if isinstance(p, (set, frozenset)):
        return set(p)
    if isinstance(p, (list, tuple)):
        return set(p)
    return {p}  # scalar (including str) → singleton set
```

This preserves string semantics (`"hello"` → `{"hello"}`), removes numpy
special-casing (moved to NDArray codec), and reduces 30 lines to 8.

**Agreed common ground:** NDArray handling moves out of `to_set()` into the
NDArray codec. The remaining simplification should happen only after codec
ownership is established.

**Resolution for implementer:** In Stage 2, move NDArray handling to
`NDArrayCodec`. In Stage 4, simplify `to_set()` to the explicit-container
version above. Verify that no call site passes a string expecting character
iteration (none currently do — all string values are treated as scalars).

**Resolution update (2026-03-19):** this simplification has landed.
`to_set()` is now treated as an explicit container shaper rather than a generic
numpy-aware catch-all, NDArray ownership lives in `NDArrayCodec`, and the
remaining active object-property cleanup paths no longer route through
`to_set()` at all.

### 4.7 `RelationshipMetaclass` Removal — Agreed

**Agreed position:** Not a phase-1 blocker. Remove after specs/codecs
stabilize (Stage 4). The metaclass duplicates logic already in
`__init_subclass__` hooks and initializes `_domain_range_map` which appears
to have no readers.

### 4.8 Remaining RDFLib Alignment Follow-Up — In Progress

The `rdf:List` and datatype-rule cleanup landed, but `core.py` still has a few
places where OGM is re-implementing RDFLib behavior instead of leaning on the
library boundary directly. These are no longer broad architectural blockers,
but they are still worth paying down before calling the RDF layer elegant.

Completed in the current post-Stage-4 wave:

1. **Transitive closure**
   - `TransitiveProperty.obtain_transitive_objects()` now delegates to
     `Graph.transitive_objects()` instead of hand-written recursion.
   - The public return shape stays the same (`set` of mapped objects / raw
     IRIs), but cycle detection now lives on the RDFLib side.

2. **Traversal helpers on hot local read paths**
   - `KnowledgeGraph.all_triples_of_nodes()` now uses batched
     `Graph.triples_choices(...)` instead of looping `triples()` once per IRI.
   - Local data-property decode now uses `Graph.value(any=False)` for
     singleton/structured shapes and `Graph.objects(...)` for real multi-value
     literal containers.
   - Recursive diff now reads cached child IRIs through `Graph.objects(...)`
     instead of raw subject/predicate `triples()` scans.
   - Codec-level `extract_subject_value()` helpers for object references,
     ordinary literals, NDArray literals, and local `rdfs:label` /
     `rdfs:comment` reads now all use `Graph.objects(...)`.

3. **Diff semantics**
   - `rdflib.compare.graph_diff()` is now the whole diff contract. OGM no
     longer carries a degraded raw triple-set fallback beside it.
   - If canonical diff fails, the failure now surfaces directly instead of
     silently changing blank-node or non-blank-node semantics.

Remaining targets:

1. **Traversal helpers**
   - Code-level helper-style `graph.triples((...))` reads are now retired in
     `grafico.akg.ogm`; the remaining call sites are documentation/test
     references rather than production traversal logic.
   - `graph_views.scope_graph_for_depth()` still owns the URI-depth frontier,
     but blank-node closure now delegates to `Graph.cbd()` instead of a local
     stack walker.

2. **Term conversion**
   - Narrow `ObjectProperty._add_to_graph()` and `DatatypeProperty._add_to_graph()`
     so they delegate as much as possible to `URIRef(...)` / `Literal(...)`
     rather than re-implementing RDFLib's own term conversion rules.
   - Avoid carrying a second Python→XSD inference policy unless OGM has an
     ontology-specific reason that RDFLib cannot express directly.

3. **Namespace / readable serialization**
   - Namespace-term construction is now on RDFLib `Namespace` rather than the
     old string-assembly helpers, but readable serialization / prefix binding
     policy is still intentionally deferred; user-facing readable serialization
     will be revisited separately once the core read/write surface is stable.
   - Treat namespace binding policy as exporter ownership rather than an
     afterthought. Bare `Graph().serialize(...)` should not be the only
     user-facing serialization surface for a public library.

Success condition:

- No active RDF traversal helper reimplements cycle detection that RDFLib
  already provides.
- High-frequency singleton/batched lookups prefer RDFLib traversal helpers
  over raw `triples()` loops.
- Blank-node-sensitive diffing keeps RDFLib canonicalization semantics on the
  main path.
- Property term conversion is a thin RDFLib-facing wrapper rather than a second
  datatype system.

---

## 5. Execution Plan

### Current Status (2026-03-19)

| Stage | Status | Notes |
|---|---|---|
| Stage 0 | Completed | Characterization coverage added and passing |
| Stage 1 | Completed | `ResolvedFieldSpec` + `_ensure_model_ready()` implemented and regression-tested |
| Stage 2 | Completed | Stage 2.1 codec layer + spec-driven `graph_views`, and Stage 2.2 `pull_from_kg()` decomposition both landed |
| Stage 3 | Completed | Stage 3.1 graph export, Stage 3.2a data-property apply validation, Stage 3.2b object-property apply unification, and Stage 3.3 pull-time helper retirement all landed |
| Stage 4 | Completed | The 2026-03-19 follow-up slices landed: computed tuple / NDArray reconciliation, literal-union decode semantics, tuple spec ownership, and later same-day object-union target dispatch all now route through the canonical spec + codec + TypeAdapter contract |
| Post-Stage-4 RDFLib alignment | In progress | Transitive closure, batched lookup, local decode, diff fallback, recursive diff reads, codec reads, and RDFS reads now delegate to RDFLib helpers; remaining work is term-conversion cleanup plus any justified low-level closure walkers / serialization policy |
| Stage 5 | Proposed | Slim `core.py` by extracting helper implementations to internal modules while preserving `GraphBaseModel` and the existing public import/method surface |

Implementation snapshot for collaborators:

- A dedicated Stage 0 regression suite now exists at
  `tests/grafico/akg/ogm/test_stage0_characterization.py`.
- That suite locks current behavior for `unpack_field_info()`,
  `analyze_annotation()`, `shape_from_annotation()`, and `coerce_scalar()`
  across scalar, optional, container, tuple, union, literal, `Annotated`,
  NDArray, forward-reference, and multi-inheritance cases.
- Stage 0 also adds self-contained round-trip characterization for scalar,
  container, tuple, and NDArray fields using in-memory `RdflibClient`.
- Stage 1 production refactor is now implemented in the working tree:
  `grafico/akg/ogm/field_spec.py` defines `ResolvedFieldSpec`, and
  `GraphBaseModel` now owns `_ensure_model_ready()`, `_invalidate_model_ready()`,
  `__field_spec_cache__`, `get_field_spec()`, and `get_field_specs()`.
- Direct internal `model_rebuild(force=True)` call sites in OGM have been
  collapsed to `_ensure_model_ready()`. Stage 4.2 later removed the temporary
  `get_field_info_for_ogm()` compatibility facade and the dead
  `__field_info_cache__`, so internal callers now use the canonical field-spec
  API directly.
- A dedicated Stage 1 regression suite now exists at
  `tests/grafico/akg/ogm/test_stage1_field_spec.py`, covering declared fields,
  computed fields, canonical spec values, one-shot readiness rebuilds,
  inherited forward-reference behavior, and dynamic `create_model(...)` models.
- Stage 2 is now being executed as two smaller milestones for red/green TDD:
  Stage 2.1 (codecs + spec-driven `graph_views`) and Stage 2.2
  (`pull_from_kg()` decomposition + pull-time codec routing).
- Stage 2.1 production refactor is now implemented in the working tree:
  `grafico/akg/ogm/codecs.py` introduces `ObjectReferenceCodec`,
  `LiteralValueCodec`, `TupleRdfListCodec`, and `NDArrayCodec`, with
  `select_field_codec(spec)` routing from `ResolvedFieldSpec`.
- `grafico/akg/ogm/graph_views.py` now consumes `field_specs` directly instead
  of callback-based property classification, and tuple `rdf:List` handling in
  that module now goes through `rdflib.collection.Collection`.
- Stage 2.1 also fixes the empty tuple edge case in `graph_views`: explicit
  empty tuples are encoded as `(subject, predicate, RDF.nil)` and round-trip
  back to `()`.
- A dedicated Stage 2.1 regression suite now exists at
  `tests/grafico/akg/ogm/test_stage2_codecs.py`, covering codec selection,
  spec-driven graph-view round-trips, and the empty-tuple `RDF.nil` behavior.
- Stage 2.2 production refactor is now also implemented in the working tree:
  `GraphBaseModel.pull_from_kg()` has been decomposed around
  `_resolve_target_class()`, `_pull_object_properties()`,
  `_pull_data_properties()`, `_pull_rdfs_properties()`, and
  `_instantiate_or_update()`.
- Pull-time mapped data-property decoding now routes through
  `select_field_codec(spec)` plus `codec.decode_pulled_values(...)`, so tuple,
  NDArray, and ordinary literal fields use the same spec-driven codec
  selection boundary as `graph_views`.
- `TupleRdfListCodec` now also owns the remote-store `rdf:List` fallback used
  when a query client exposes SPARQL query access but no local rdflib `store`.
- A dedicated Stage 2.2 regression suite now exists at
  `tests/grafico/akg/ogm/test_stage2_pull_codecs.py`, covering helper-method
  extraction, pull-time codec routing, and the remote tuple fallback path.
- Stage 3.1 production refactor is now implemented in the working tree:
  `GraphBaseModel.graph()` no longer hand-rolls object/literal/tuple/NDArray
  export. It now collects a subject mapping from live field values and
  delegates to `graph_views.build_subject_graph_from_mapping(...)`.
- Stage 3.1 preserves the computed-NDArray backing-store fallback for
  read-only computed fields, while making instance export share the same
  codec-owned encoding boundary as reconciliation.
- A dedicated Stage 3.1 regression suite now exists at
  `tests/grafico/akg/ogm/test_stage3_graph_export.py`, covering graph-builder
  parity, the instance-level empty-tuple `RDF.nil` case, and appending into an
  existing graph object.
- Stage 3.2a production refactor is now also implemented in the working tree:
  the data-property branch of `_apply_subject_graph_to_local()` now decodes via
  `_decode_subject_graph_data_property()` plus `select_field_codec(spec)`, then
  validates/coerces via `spec.type_adapter` before assignment.
- `_build_field_spec()` still uses `FieldInfo.rebuild_annotation()` locally
  when available, so `TypeAdapter`-based apply-time validation keeps
  `Annotated[..., Field(...)]` constraints such as `gt` and `min_length`
  without forcing every non-NDArray field spec to cache the full rebuilt
  annotation.
- A dedicated Stage 3.2a regression suite now exists at
  `tests/grafico/akg/ogm/test_stage3_apply_type_adapter.py`, covering
  apply-time validation for `Literal[...]` and `Annotated[..., Field(...)]`
  data properties.
- Stage 3.2b production refactor is now also implemented in the working tree:
  the object-property branch of `_apply_subject_graph_to_local()` now decodes
  through `_decode_subject_graph_object_property()` plus
  `select_field_codec(spec)` / `ObjectReferenceCodec.extract_subject_value(...)`
  before container shaping and `spec.type_adapter` validation.
- Stage 3.2b materializes cached or shallow target objects through
  `spec.object_target_cls`, and preserves the pre-validation candidate when
  `TypeAdapter` rejects legacy-compatible object-property shapes such as empty
  or partial fixed-length tuples and multi-value scalar fallbacks.
- A dedicated Stage 3.2b regression suite now exists at
  `tests/grafico/akg/ogm/test_stage3_apply_object_properties.py`, covering
  codec routing for object properties and computed-object container-shape
  preservation.
- Stage 3.3 production refactor is now also implemented in the working tree:
  `_pull_object_properties()` no longer calls `utils.shape_object_property()`.
  Pull-time object-property shaping now routes through
  `select_field_codec(spec)` and the shared `_shape_object_property_value()`
  helper that also backs apply-time object-property assignment.
- This leaves `shape_object_property()`, `shape_from_annotation()`, and
  `coerce_scalar()` as compatibility-only leftovers rather than active
  main-path behavior.
- A dedicated Stage 3.3 regression suite now exists at
  `tests/grafico/akg/ogm/test_stage3_pull_object_properties.py`, covering
  codec routing for pulled object properties and computed-object
  container-shape preservation without the legacy shape helper.
- Stage 4.1 production cleanup is now fully implemented in the working tree:
  `shape_object_property()`, `shape_from_annotation()`, and `coerce_scalar()`
  are removed from the public `grafico/akg/ogm/utils.py` surface, the
  temporary private `_shape_from_annotation_legacy()` /
  `_coerce_scalar_legacy()` bridge is now deleted, and the old
  `unwrap_container_element_type()` helper has now been fully retired instead
  of lingering as a private utility.
- Stage 0 characterization coverage no longer imports the deleted helper
  surface directly. The dedicated helper-retirement regression suite now locks
  the absence of the old public names, the absence of the temporary private
  compatibility bridge, and the absence of the now-deleted private
  `_unwrap_container_element_type()` / `_annotation_element_type()` helpers.
- A dedicated Stage 4.1 regression suite now exists at
  `tests/grafico/akg/ogm/test_stage4_helper_retirement.py`, locking the
  absence of the old public helper names and the final helper-retirement
  boundary.
- Helper retirement now also covers the dead container-error wrappers
  `raise_unparameterised_container_error()`,
  `raise_container_generic_alias_error()`, and
  `raise_dict_mapping_unsupported_error()`. They had no production callers,
  and the live annotation/core-schema error policy already resides in
  `core.py`.
- The `utils` surface also no longer exports the test-only
  `parse_ndarray_annotation()` shim, the public `is_ndarray_annotation()`
  helper, or an otherwise-unused module-level `logger`. NDArray production
  paths now rely on `analyze_annotation()` deriving `is_ndarray` and
  `ndarray_validation_targets` once during field-spec construction, and
  `validate_ndarray_shape_dtype()` now consumes only cached validation targets
  from `ResolvedFieldSpec` at runtime.
- Stage 4.2 production cleanup is now also implemented in the working tree:
  `unpack_field_info()` and `unpack_computed_field_info()` no longer exist as
  public `utils` helpers, and the old private `_legacy` names have now been
  deleted as well. `GraphBaseModel.get_field_info_for_ogm()`,
  `__field_info_cache__`, and the stale `_process_field_info_cache()` name have
  all been removed in favor of `get_field_spec()` and
  `_hydrate_field_spec_cache()`.
- Canonical `ResolvedFieldSpec` construction now owns all remaining
  unpack/cardinality logic inside the field-spec build boundary in `core.py`.
  Tests that previously asserted helper-level unpack tuples now route through
  `GraphBaseModel._build_field_spec()` via test-only adapters instead of
  preserving a helper API surface in `utils.py`.
- The one remaining follow-up on that theme is now also landed: mapped OGM
  fields are batch-hydrated once through `_hydrate_field_spec_cache()`, and the
  cached spec now stores downstream-ready `tuple_element_type` and
  `data_range_datatype_iris` outputs so tuple codecs and OWL/data-range export
  do not reopen annotation structure later.
- Stage 4.3a production cleanup is now also implemented in the working tree:
  `_build_field_spec()` no longer carries copied unpack logic. Declared fields
  now flow through `FieldInfo.rebuild_annotation() -> TypeAdapter.core_schema`,
  computed fields flow through `return_type -> TypeAdapter.core_schema`, and a
  thin `_translate_core_schema_to_field_spec_components(...)` adapter projects
  the Pydantic schema into OGM field-spec semantics.
- That translator now runs as one recursive core-schema walk rather than two
  sibling passes for normalized type/constraints and cardinality. The combined
  walk keeps the old error and cardinality semantics, but removes duplicated
  schema traversal logic and the need for split helper functions.
- The Stage 4.3a translator is also where remaining compatibility rules now
  live: invalid `min_length/max_length` combinations still fail as
  `FieldProcessingError("Invalid cardinality")`, unparameterised containers
  still fail as `FieldProcessingError("Unparameterised container type")`,
  unsupported bare runtime types still fail as `FieldProcessingError`, and
  equivalent union branches such as the `XYZ.positions` float32/float64 NDArray
  union are deduplicated back down to the single NDArray datatype contract.
- The post-analysis normalization step has also been tightened: tuple element
  typing and datatype-range projection now come from the canonical translator
  outputs stored on `ResolvedFieldSpec`, not from a second local container
  unwrapping helper after `analyze_annotation()`.
- A dedicated Stage 4.2 regression suite now exists at
  `tests/grafico/akg/ogm/test_stage4_field_info_retirement.py`, locking the
  absence of the old unpack helpers and legacy field-info facade while checking
  that canonical `ResolvedFieldSpec` access still exposes the expected mapped
  field semantics.
- Stage 4.3b1 production cleanup is now also implemented in the working tree:
  `utils.cast_python_to_xsd()` no longer copies `rdflib.term._GenericPythonToXSDRules`.
  It now uses an explicit public mapping for the project-supported Python
  scalar types, while NDArray detection has been folded into
  `analyze_annotation()` and cached onto `ResolvedFieldSpec` as
  `ndarray_validation_targets` instead of hanging off a public helper.
- A dedicated Stage 4.3b1 regression suite now exists at
  `tests/grafico/akg/ogm/test_stage4_utils_cleanup.py`, and
  `tests/grafico/akg/ogm/test_py_ndarray.py` now also locks that NDArray
  detection happens through `analyze_annotation()` and runtime validation uses
  cached validation targets instead of a public helper.
- Stage 4.3b2a production cleanup is now also implemented in the working tree:
  `RelationshipMetaclass` is deleted, `GraphBaseProperty` now uses the normal
  Pydantic metaclass, and `ObjectProperty` / `DatatypeProperty` preserve
  predicate-IRI derivation and ontology registration through an explicit
  `super().__init_subclass__()` chain instead of metaclass side effects. The
  dead `_domain_range_map` scaffolding no longer exists on property classes.
- Stage 4.3b2b cleanup has now started with a small `graph_views` slice:
  `build_subject_graph_from_mapping()` normalizes `rdfs_label` and
  `rdfs_comment` locally instead of routing them through `utils.to_set()`,
  which removes two low-risk `to_set()` call sites without touching the
  ndarray-sensitive reconciliation/diff paths that still remain in `core.py`.
  `extract_field_values_from_subject_graph()` in the same module also narrows
  its literal fallback from broad `except Exception` to
  `AttributeError` / `TypeError` / `ValueError`.
- A second Stage 4.3b2b slice is now also implemented in the working tree:
  `ObjectReferenceCodec.encode_subject_value()` no longer routes
  object-property values through `utils.to_set()`. It now normalizes object
  references locally in the codec, removing another low-risk `to_set()` call
  site from the shared encode boundary while leaving the remaining
  ndarray-sensitive `core.py` reconciliation/diff paths untouched.
- A third Stage 4.3b2b slice is now also implemented in the working tree:
  object-property-only loops in `core.py` such as `_materialize_graph()`,
  `_create_cache()`, `_collect_diff_to_graph()`, and the existing-instance
  pull reconciliation path now iterate through a local object-property helper
  instead of `utils.to_set()`. This trims another batch of low-risk
  `to_set()` call sites from object recursion while leaving the generic
  set-based reconciliation logic unchanged.
- A fourth Stage 4.3b2b slice is now also implemented in the working tree:
  `_update_according_to_fetch()` now branches on `ResolvedFieldSpec.property_kind`
  so object-property reconciliation no longer routes extracted object edge sets
  through `utils.to_set()`. Object fields now reuse the local object-property
  iterator, while the generic data-property reconciliation path remains
  untouched for now because that is where ndarray-sensitive behavior still
  needs a more careful migration.
- Stage 4.3b2c cleanup is now also implemented in the working tree:
  `_shape_object_property_value()` no longer swallows every exception from
  `spec.type_adapter.validate_python(...)`. The compatibility fallback is now
  limited to `pydantic_core.ValidationError`, which preserves the intended
  legacy object-shaping edge cases while letting unrelated runtime errors
  surface instead of being silently treated as validation mismatches.
- Stage 4.3b2d cleanup is now also implemented in the working tree:
  the shared `append_rdf_list()` helper now delegates non-empty RDF list cell
  construction to `Graph.collection()`, covering
  `utils.create_owl_datatype_restriction()`, `utils.create_owl_data_one_of()`,
  and `utils.build_owl_union_node()` / datatype-union export instead of
  manually wiring `rdf:first` / `rdf:rest` chains. The explicit empty-list
  compatibility branch is still retained where the current graph shape expects
  an `RDF.nil` tail.
- Stage 4.3b2e cleanup is now also implemented in the working tree:
  `TupleRdfListCodec.decode_pulled_values()` and
  `TupleRdfListCodec.extract_subject_value()` now use `Graph.value()` to fetch
  the local list head and `Graph.items()` to read local RDF list contents.
  The local manual `graph.triples(...)` head scan and explicit
  `rdf:first` / `rdf:rest` fallback walker are now gone; only the remote
  SPARQL fallback remains for stores without a local rdflib graph.
- Stage 4.3b2f cleanup is now also implemented in the working tree:
  generic data-property reconciliation in `core.py` no longer routes fetched,
  cached, and local values through `utils.to_set()`. `build_fetched_mapping()`
  now relies on annotation analysis instead of nested best-effort catches,
  `utils.to_set()` is reduced to an explicit container shaper, and the broad
  `except Exception` footprint across `core.py`, `utils.py`, and `codecs.py`
  is down to one documented transport-retry boundary locked by
  `tests/grafico/akg/ogm/test_stage4_exception_cleanup.py`.
- The post-Stage-4 RDFLib alignment pass is now partially landed:
  `TransitiveProperty.obtain_transitive_objects()` delegates to
  `Graph.transitive_objects()`, `KnowledgeGraph.all_triples_of_nodes()` uses
  `triples_choices()`, local data-property decode / recursive diff / codec
  extracts / `rdfs:label` + `rdfs:comment` reads now use `value()` /
  `objects()`, `_resolve_object_property_target_class()` now reads `rdf:type`
  through `Graph.objects(subject, RDF.type)`, and `DatatypeProperty._add_to_graph()`
  now delegates runtime literal coercion directly to `rdflib.Literal(...)`.
- The 2026-03-20 RDFLib cleanup slice is now also landed:
  namespace / IRI assembly no longer goes through
  `check_valid_url()` / `construct_namespace_iri()` / `construct_rdf_type()` /
  `init_instance_iri()`, tuple and literal codecs no longer go through
  `make_literal()`, `graph_views.scope_graph_for_depth()` uses `Graph.cbd()`
  for blank-node closure, and `_collect_diff_to_graph()` now relies on
  canonical `graph_diff()` without an OGM-local degraded fallback.
- Mixed raw-IRI and bracketed-N3 IRI normalization is now also retired from
  helper-level string stripping: `trim_iri()` and query-local `_trim_iri()`
  are gone, `utils.as_uri_ref()` / `utils.iri_n3()` now own IRI
  normalization/serialization, query SPARQL assembly uses `URIRef.n3()` plus
  `from_n3()`-backed coercion, and recursive diff now normalizes bracketed
  child IRIs through `as_uri_ref()` instead of trimming strings by hand.
- The remaining OWL helpers are now intentionally thin semantic wrappers:
  `create_owl_data_one_of()`, `build_owl_union_node()`, and
  `create_owl_datatype_restriction()` stay because RDFLib core still does not
  expose a simple drop-in builder for OGM's current `owl:oneOf`,
  `owl:unionOf`, and `owl:onDatatype` + `owl:withRestrictions` graph shapes.
  Only the RDF list plumbing was delegated down to RDFLib.
- The remaining RDFLib cleanup scope is now narrower still: object-property
  write-path normalization should stay thin around `URIRef(...)`, and readable
  serialization / prefix binding policy is still intentionally deferred out of
  this refactor wave.

Validation snapshot as of 2026-03-20:

- `uv run pytest -q tests/grafico/akg/ogm/test_stage4_core_cleanup.py::test_stage43b2_recursive_diff_accepts_bracketed_child_iri_strings tests/grafico/akg/ogm/test_stage4_core_cleanup.py tests/grafico/akg/ogm/test_stage4_utils_cleanup.py tests/grafico/akg/ogm/test_query.py tests/grafico/akg/ogm/test_stage4_codec_cleanup.py tests/grafico/akg/ogm/test_stage4_rdflib_refactor_cleanup.py`
  → `61 passed, 4 warnings`
- `uv run pytest tests/grafico/akg/ogm/test_stage0_characterization.py -q`
  → `42 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage1_field_spec.py -q`
  → `7 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage2_codecs.py -q`
  → `3 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage2_pull_codecs.py -q`
  → `3 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage3_graph_export.py -q`
  → `3 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage3_apply_type_adapter.py -q`
  → `3 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage3_apply_object_properties.py -q`
  → `2 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage3_pull_object_properties.py -q`
  → `2 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage4_helper_retirement.py -q`
  → `2 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage4_field_info_retirement.py -q`
  → `5 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage4_helper_retirement.py tests/grafico/akg/ogm/test_stage4_field_info_retirement.py tests/grafico/akg/ogm/test_stage4_utils_cleanup.py -q`
  → `11 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage4_graph_views_cleanup.py -q`
  → `1 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage4_codec_cleanup.py -q`
  → `3 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage4_core_cleanup.py -q`
  → `7 passed`
- `uv run pytest tests/grafico/akg/ogm/test_stage4_exception_cleanup.py -q`
  → `1 passed`
- `uv run pytest tests/grafico/akg/ogm/test_ogm.py -k 'subclassing_object_property or subclassing_data_property or subclassing_transitive_property or cls_rdfs_comment_label' -q`
  → `4 passed, 59 deselected`
- `uv run pytest tests/grafico/akg/ogm/test_diff_recursion.py tests/grafico/akg/ogm/test_ogm.py -k '_materialize_graph or collect_diff_to_graph' -q`
  → `1 passed, 64 deselected`
- `uv run pytest tests/grafico/akg/ogm/test_stage3_apply_object_properties.py tests/grafico/akg/ogm/test_diff_recursion.py tests/grafico/akg/ogm/test_ogm.py -k 'collect_diff_to_graph or force_overwrite_local' -q`
  → `2 passed, 65 deselected`
- `uv run pytest tests/grafico/akg/ogm/test_stage4_utils_cleanup.py -q`
  → `4 passed`
- `uv run pytest tests/grafico/akg/ogm/test_py_ndarray.py -k "analyze_annotation or validate_ndarray_shape_dtype" -q`
  → `11 passed`
- `uv run pytest tests/grafico/akg/ogm/test_utils.py::test_literal_bool_owl_export_and_instance_normalization tests/grafico/akg/ogm/test_utils.py::test_literal_owl_export_and_instance_normalization tests/grafico/akg/ogm/test_utils.py::test_constraint_metadata_extraction_and_owl_export tests/grafico/akg/ogm/test_union_export.py::test_union_export_content_exact_union_structure -q`
  → `4 passed`
- `uv run pytest tests/grafico/akg/ogm -q`
  → `365 passed, 10 xfailed, 10 xpassed, 33 warnings`
- `uv run pytest tests/grafico/matter/test_conceptual_atoms.py -k "pbc_pull_from_kg_rdflib or pull_from_kg_pbc_ndarray_roundtrip" -q`
  → `2 passed`
- `uv run pytest tests/grafico/akg --cov=grafico/akg --cov-report=term`
  → `891 passed, 10 xfailed, 10 xpassed`, total `grafico/akg` coverage
  currently `80%`

These results showed that the refactor had landed without broad regression
across the existing OGM suite. At that point, however, the suite was not yet
sufficient to call the architectural cleanup finished: the historical
post-implementation audit below reproduced remaining spec/codec abstraction
leaks that were not yet covered by the current tests.

### Historical Post-Implementation Audit (captured before the same-day follow-up landed)

Audit findings:

1. `ResolvedFieldSpec` is not yet the only source of field semantics in the
   reconcile/apply path.
   - `utils.build_fetched_mapping()` still inspects `owner_cls.model_fields`,
     so it misses computed data properties.
   - `utils.is_tuple_field()` also only checks `model_fields`, so computed
     tuple fields are not recognized during reconciliation.
   - Local reproductions confirmed two real behavior bugs:
     setter-backed computed tuple pull can drop remote tuple values during
     reconciliation, and setter-backed computed NDArray pull can still fall
     back to local defaults or hit ndarray truthiness errors before the fetched
     value is applied.

2. `LiteralValueCodec.decode_pulled_values()` still hand-coerces values using
   `spec.python_type` instead of returning a raw candidate for
   `spec.type_adapter.validate_python(...)`.
   - Example reproduced during audit: an RDF integer pulled into a field
     annotated as `str | int | bool` currently becomes Python `str` because the
     codec falls back to `str` whenever `spec.python_type` is not a concrete
     runtime `type`.
   - This violates the design principle that Pydantic, not OGM helper code,
     owns generic `Union` / `Literal` semantics.

3. The codec/spec contract is still partially open.
   - `TupleRdfListCodec` still recovers tuple args and element types from raw
     annotation metadata rather than consuming a fully resolved spec contract.
   - `_decode_subject_graph_data_property()` still needs a local
     `_LocalGraphQueryClient` adapter to call the pull-time codec API, which is
     a sign that transport concerns are still mixed into the codec boundary.

4. The regression suite has a coverage gap around computed data properties.
   - Existing computed object-property tests already lock container-shape
     behavior, but the current computed-NDArray round-trip test uses a
     read-only constant getter and therefore does not prove that pulled remote
     values are actually applied to local state.

Required follow-up tasks:

1. Reopen Stage 4 for a small spec-ownership follow-up slice.
   - Replace `build_fetched_mapping(owner_cls, ...)` with a spec-driven variant
     or inline the shaping where `field_specs` already exist.
   - Replace `_update_according_to_fetch()` tuple branching via
     `ogm_utils.is_tuple_field()` with
     `ResolvedFieldSpec.codec_kind == "tuple_rdf_list"`.
   - Move any remaining tuple metadata needed by codecs/export onto
     `ResolvedFieldSpec` so tuple codecs no longer inspect
     raw tuple annotation metadata.

2. Tighten the literal decode contract.
   - `LiteralValueCodec.decode_pulled_values()` should decode RDF terms to raw
     Python candidates and let `spec.type_adapter.validate_python(...)` own the
     final union/literal/container coercion.
   - Add regression tests for `str | int | bool`, representative
     `Literal[...]` fields, and any container-union cases that rely on this
     path.

3. Add missing computed data-property regressions.
   - Setter-backed computed tuple round-trip through `pull_from_kg()` and
     `_update_according_to_fetch()`.
   - Setter-backed computed NDArray round-trip through the same path, with the
     getter returning stored state rather than a constant literal.
   - A failure-visibility regression around `_instantiate_or_update()` so new
     instance reconciliation errors are not silently masked unless that
     best-effort behavior is explicitly intended.

4. After those regressions are green, refresh the status table and validation
   snapshot before calling Stage 4 complete again.

Resolution update later on 2026-03-19:

- `_instantiate_or_update()` now merges pulled field mappings directly. New
  instances apply the fetched subject graph directly instead of reconciling
  against constructor defaults, so setter-backed computed fields no longer lose
  remote values and new-instance setter failures are visible again.
- `_update_according_to_fetch()` now treats tuple and NDArray fields as
  scalar-like spec-driven values
  (`ResolvedFieldSpec.codec_kind in {"tuple_rdf_list", "ndarray"}`) instead of rediscovering tuple shape from
  `model_fields`.
- `LiteralValueCodec.decode_pulled_values()` now returns raw Python candidates,
  leaving final union / `Literal[...]` / container coercion to
  `spec.type_adapter.validate_python(...)`.
- `TupleRdfListCodec` no longer inspects raw runtime annotations; it consumes
  `ResolvedFieldSpec.tuple_element_type` and `cardinality_max`, while
  OWL/domain-range export now reads `ResolvedFieldSpec.object_target_classes`
  and `data_range_datatype_iris` instead of unpacking stored annotation
  fragments. The dead helper surface (`build_fetched_mapping()`,
  `is_tuple_field()`, `is_tuple_annotation()`, `tuple_element_type_from_args()`)
  is deleted.
- Dedicated regressions now exist for setter-backed computed tuple pull,
  setter-backed computed NDArray pull, required `Literal[...]` pull,
  union-valued literal pull, and new-instance failure visibility at
  `tests/grafico/akg/ogm/test_stage4_followup_cleanup.py`.
- Validation snapshot after the follow-up slice:
  `uv run pytest tests/grafico/akg/ogm -q` →
  `373 passed, 10 xfailed, 10 xpassed, 33 warnings`.
- `_LocalGraphQueryClient` remains as a local codec adapter in
  `_decode_subject_graph_data_property()`, but it no longer changes field
  semantics and is therefore treated as a non-blocking future cleanup rather
  than a Stage 4 blocker.
- A later same-day field-spec tightening pass removed
  `spec.annotation_analysis`, and the dedicated field-spec regression lifted the
  recorded OGM validation snapshot to:
  `374 passed, 10 xfailed, 10 xpassed, 33 warnings`.
- A later same-day object-apply fix established that an absent object-property
  triple set must be treated as `MISSING`, not as explicit `None`. That
  preserves constructor/default-factory object fields on first pull, and a
  generic regression now locks the rule in
  `tests/grafico/akg/ogm/test_stage3_apply_object_properties.py`.
- A later same-day object-union tightening pass moved object-target branch
  discovery into `analyze_annotation()`, so `_build_field_spec()` now derives
  `ResolvedFieldSpec.object_target_classes` from one shared structural-analysis
  source instead of keeping a second core-only annotation walker.
- The same follow-up generalized `_resolve_target_class()` with optional
  `allowed_roots`, which means top-level pulls and heterogeneous object-field
  dispatch now share one subclass-selection algorithm instead of maintaining a
  second deepest-match helper.
- `pull_from_kg()` now batches union-target `get_outgoing_and_attributes()`
  prefetch once per top-level call and hands those prefetched props down to
  `_pull_object_properties()`, removing the previous per-holder repeated target
  lookup in the object-union path.
- Dedicated regressions now cover `analyze_annotation()` object-target
  extraction, `_resolve_target_class(..., allowed_roots=...)`, and batched
  object-union prefetch at
  `tests/grafico/akg/ogm/test_stage0_characterization.py` and
  `tests/grafico/akg/ogm/test_stage3_pull_object_properties.py`.
- Updated validation snapshot after the object-union follow-up:
  `uv run pytest tests/grafico/akg/ogm -q` →
  `381 passed, 10 xfailed, 10 xpassed, 33 warnings`.

### Stage 0 — Characterization Tests [Completed 2026-03-19]

**Goal:** Lock down current behavior before any code changes.

Add tests for every annotation combination:

- Scalars: `int`, `str`, `float`, `bool`
- Optional: `Optional[int]`, `Optional[str]`
- Containers: `list[int]`, `set[str]`, `frozenset[int]`
- Tuples: `tuple[int, ...]`, `tuple[int, int, int]`
- Optional containers: `Optional[list[int]]`, `Optional[set[str]]`
- Unions: `Union[int, str]`, `Union[int, str, None]`
- Literals: `Literal["a", "b"]`, `Literal[1, 2, 3]`
- Annotated scalars: `Annotated[int, Field(gt=0)]`
- Annotated containers: `Annotated[list[int], Field(min_length=1, max_length=5)]`
- Nested Annotated: `Annotated[list[Annotated[int, Field(gt=0)]], Field(min_length=1)]`
- NDArray: `NDArray[Shape["2,3"], np.float64]`, `Optional[NDArray[Shape["*"], np.float32]]`
- Computed fields with and without setters
- Forward references and multi-inheritance

For each, test:

- `unpack_field_info()` returns correct (type, min_card, max_card, constraints)
- `analyze_annotation()` returns correct flags
- Round-trip: Python value → RDF graph → Python value (for tuple, NDArray,
  scalar, container)

**Success condition:** All tests pass against the current code. These become
the regression suite for all subsequent stages.

**Implementation status (2026-03-19):** Completed. The dedicated
characterization module is
`tests/grafico/akg/ogm/test_stage0_characterization.py`, and it is passing.

### Stage 1 — ResolvedFieldSpec + Model Readiness [Completed 2026-03-19]

**Goal:** Centralize field analysis into one named object. Centralize model
readiness into one method.

Tasks:

1. Add `ResolvedFieldSpec` dataclass.
2. Add `GraphBaseModel._ensure_model_ready()` with readiness flag.
3. Build field-spec resolution logic (using `typing_inspection` for structural
   analysis, local logic for cardinality/codec/OWL metadata).
4. Cache `ResolvedFieldSpec` per field in `__field_spec_cache__`.
5. Add `get_field_spec()` / `get_field_specs()` class methods.
6. Keep any temporary field-info compatibility facade thin and entirely derived
   from `ResolvedFieldSpec` during the migration only.
7. Replace all 7 `model_rebuild(force=True)` call sites with
   `_ensure_model_ready()`.

**Success condition:** All Stage 0 tests still pass. One canonical spec object
exists for each mapped field, and any temporary field-info facade is purely a
compatibility layer rather than a second source of truth.

**Implementation status (2026-03-19):** Completed.

- `ResolvedFieldSpec` is implemented as a frozen dataclass in
  `grafico/akg/ogm/field_spec.py`.
- `GraphBaseModel` now owns `_ensure_model_ready()`, `_invalidate_model_ready()`,
  `__field_spec_cache__`, `get_field_spec()`, and `get_field_specs()`.
- During Stage 1, the temporary field-info facade was kept thin and derived from
  the same builder path, so canonical spec hydration remained the only real
  owner of field semantics.
- Stage 4.2 later removed that temporary facade entirely, leaving only the
  canonical `get_field_spec()` / `get_field_specs()` API.
- The `@irirefs(...)` decorator invalidates readiness after mapping updates, so
  dynamic `create_model(...)` cases rebuild lazily against the final mappings.
- Internal OGM `model_rebuild(force=True)` call sites now converge through
  `_ensure_model_ready()`.
- The new regression module
  `tests/grafico/akg/ogm/test_stage1_field_spec.py` passes and exercises the
  Stage 1 contract directly.
- A later same-day follow-up extended `ResolvedFieldSpec` with `property_cls`
  and `object_target_classes`, both sourced from the shared annotation-analysis
  path rather than a second core-local annotation walker.

### Stage 2 — Codecs + `pull_from_kg()` Decomposition

**Goal:** Isolate RDF encode/decode into codecs. Break up the 500-line
`pull_from_kg()`.

Execution note as of 2026-03-19:

- **Stage 2.1 [Completed]**: introduce `codecs.py`, route
  `graph_views.extract_field_values_from_subject_graph()` and
  `build_subject_graph_from_mapping()` through `ResolvedFieldSpec` +
  codec selection, replace graph-view tuple handling with
  `rdflib.collection.Collection`, and lock the behavior with
  `tests/grafico/akg/ogm/test_stage2_codecs.py`.
- **Stage 2.2 [Completed]**: extract tuple/NDArray/literal pull-time decode
  into the codecs, preserve the remote-store rdf:List fallback, decompose
  `pull_from_kg()` into helper methods, and lock the behavior with
  `tests/grafico/akg/ogm/test_stage2_pull_codecs.py`.
- **Later same day follow-up [Completed]**: generalize
  `_resolve_target_class()` with optional `allowed_roots`, reuse that same
  deepest-subclass algorithm for heterogeneous object-property unions, and
  batch union-target `get_outgoing_and_attributes()` prefetch once per
  top-level `pull_from_kg()` call instead of once per holder/field.
- **Outstanding follow-up [Needed]**: split same-IRI top-level pull
  coordination from the typed shallow-placeholder path. The current loading
  marker is late enough for recursive cycle termination but too late to fully
  coordinate concurrent top-level pulls for the same IRI. Introduce an early
  per-IRI reservation (or equivalent per-IRI lock/condition) before the remote
  fetch, keep typed shallow placeholders only for the post-class-resolution
  recursive path, and lock the behavior with a two-thread same-IRI pull
  regression.

Tasks:

1. Introduce `TupleRdfListCodec` using `rdflib.collection.Collection`.
2. Introduce `NDArrayCodec` (extract from scattered inline code).
3. Introduce `LiteralValueCodec` and `ObjectReferenceCodec`.
4. Extract inline rdf:List SPARQL traversal from `pull_from_kg()` into
   `TupleRdfListCodec` (or a helper it delegates to for SPARQL fallback).
5. Decompose `pull_from_kg()` into `_resolve_target_class()`,
   `_pull_object_properties()`, `_pull_data_properties()`,
   `_pull_rdfs_properties()`, `_instantiate_or_update()`.
6. Move NDArray handling out of `to_set()` into `NDArrayCodec`.
7. Replace hand-written rdf:List in `graph_views.py` with
   `rdflib.collection.Collection`.
8. Split early same-IRI pull reservation from typed loading placeholders and
   add a concurrent same-IRI pull regression.

**Success condition:** All Stage 0 tests still pass. Tuple and NDArray behavior
is codec-driven. `pull_from_kg()` is decomposed into methods of ≤100 lines
each.

### Stage 3 — Unify Paths + TypeAdapter

**Goal:** Make all execution paths use the same spec → codec → validate flow.

Execution note as of 2026-03-19:

- **Stage 3.1 [Completed]**: refactor `graph()` so it exports through a
  spec-driven subject mapping plus
  `graph_views.build_subject_graph_from_mapping(...)`, preserving the
  computed-NDArray backing-store fallback and locking the instance-level empty
  tuple `RDF.nil` behavior with
  `tests/grafico/akg/ogm/test_stage3_graph_export.py`.
- **Stage 3.2a [Completed]**: refactor the data-property branch of
  `_apply_subject_graph_to_local()` to decode through codecs and validate via
  `spec.type_adapter`, using `FieldInfo.rebuild_annotation()` to preserve
  `Annotated[..., Field(...)]` constraints, and lock the behavior with
  `tests/grafico/akg/ogm/test_stage3_apply_type_adapter.py`.
- **Stage 3.2b [Completed]**: refactor the object-property branch of
  `_apply_subject_graph_to_local()` so it crosses the same spec/codec boundary
  as pull/export, materializes shallow/cached target objects through the
  resolved spec-owned target metadata (`spec.object_target_cls` for the
  single-target case, `spec.object_target_classes` plus target-class
  resolution for heterogeneous object unions), validates via
  `spec.type_adapter`, and locks the behavior with
  `tests/grafico/akg/ogm/test_stage3_apply_object_properties.py`.
- **Stage 3.3 [Completed]**: refactor `_pull_object_properties()` so pulled
  object properties also cross `select_field_codec(spec)` and the shared
  object-property `TypeAdapter` shaping helper, removing the last main-path
  dependency on `shape_object_property()` / `shape_from_annotation()`.
- **Stage 4 [Completed]**: the cleanup slices and the same-day post-audit
  follow-up are now both landed. Computed data-property pull/reconcile,
  tuple codec metadata, and literal decode semantics all route through the
  canonical spec-driven contract again.

Tasks:

1. Refactor `_apply_subject_graph_to_local()` to use specs and codecs.
2. Refactor `graph()` export to use specs and codecs.
3. Refactor `graph_views.extract_field_values_from_subject_graph()` and
   `build_subject_graph_from_mapping()` to use specs and codecs.
4. Route generic validation and coercion through `TypeAdapter` (replacing
   `coerce_scalar()` and `shape_from_annotation()`).
5. Replace hand-written rdf:List in `graph()` method with codec.

**Success condition:** All Stage 0 tests still pass. Scalar/container/coercion
logic is no longer repeated across paths. `coerce_scalar()` and
`shape_from_annotation()` are deleted from the active helper surface.

### Stage 4 — Cleanup

**Goal:** Remove dead code and fragile patterns.

Execution note as of 2026-03-19:

- **Stage 4.1 [Completed]**: retire the old helper surface for
  `shape_object_property()`, `shape_from_annotation()`, and `coerce_scalar()`.
  The public names are gone, the temporary private bridge
  (`_shape_from_annotation_legacy()` / `_coerce_scalar_legacy()`) is also
  gone, and `unwrap_container_element_type()` is now deleted outright instead
  of surviving as a private shim, all locked by
  `tests/grafico/akg/ogm/test_stage4_helper_retirement.py`.
- **Stage 4.2 [Completed]**: retire the remaining public field-info helper
  surface. `unpack_field_info()` / `unpack_computed_field_info()` and their
  private legacy variants are now deleted entirely, while
  `get_field_info_for_ogm()`, the dead `__field_info_cache__`, and the stale
  `_process_field_info_cache()` naming have been removed in favor of
  `get_field_spec()` and `_hydrate_field_spec_cache()`. Helper-oriented tests
  now go through `_build_field_spec()` directly.
- **Stage 4.3a [Completed]**: replace the copied unpack implementation in
  `_build_field_spec()` with a `TypeAdapter.core_schema` translator. The
  canonical field-spec source is now Pydantic's own schema compilation rather
  than duplicated local typing-walk logic, the translator now walks each schema
  tree once instead of keeping split type/cardinality passes, and the
  translator owns the remaining compatibility projections needed by OGM.
- **Stage 4.3b1 [Completed]**: replace the rdflib-private `_PY_TO_XSD_RULES`
  copy with an explicit public datatype mapping, retire the public
  `is_ndarray_annotation()` helper, and move NDArray runtime validation onto
  cached `ResolvedFieldSpec.ndarray_validation_targets`.
- **Stage 4.3b2a [Completed]**: remove `RelationshipMetaclass`. Property
  classes now use the ordinary Pydantic metaclass, while
  `ObjectProperty` / `DatatypeProperty` keep auto-registration and
  predicate-IRI derivation in their normal `__init_subclass__` hooks.
- **Stage 4.3b2b [Completed]**: finish the remaining cleanup items. Generic
  data-property reconciliation no longer routes through `utils.to_set()`,
  `utils.to_set()` is now an explicit container shaper, and broad
  `except Exception` usage across `core.py`, `utils.py`, and `codecs.py` is
  down to one documented retry boundary locked by
  `tests/grafico/akg/ogm/test_stage4_exception_cleanup.py`.
- **Post-audit follow-up [Completed]**: the 2026-03-19 review items are now
  closed. The pull/reconcile path no longer re-analyzes computed tuple/NDArray
  shape through helpers, literal decode now hands raw candidates to
  `TypeAdapter`, tuple codecs consume resolved spec metadata instead of raw
  annotations, and the dedicated regression suite is extended accordingly.

Tasks:

1. Delete or internalize legacy helpers: `shape_from_annotation()`,
   `coerce_scalar()`, `unwrap_container_element_type()` (as public API),
   `unpack_field_info()`, `unpack_computed_field_info()`. Completed.
2. Replace `_PY_TO_XSD_RULES` with explicit dict. Completed.
3. Retire public NDArray annotation helpers and cache validation targets on
   `ResolvedFieldSpec`. Completed.
4. Simplify `to_set()` after NDArray handling is in codec. Completed.
5. Narrow ~50 `except Exception` catches to specific types. Completed, with one
   intentional retry boundary retained at the transport layer.
6. Remove `RelationshipMetaclass` (move remaining logic to `__init_subclass__`). Completed.
7. Remove `get_field_info_for_ogm()` compatibility facade if all callers have
   migrated to `get_field_spec()`. Completed in Stage 4.2.
8. Make `ResolvedFieldSpec` the only field-shape authority in reconciliation,
   computed data-property handling, and tuple codecs. Completed in the Stage 4
   follow-up slice.
9. Remove manual `spec.python_type` casting from `LiteralValueCodec` and let
   `TypeAdapter` own the final decode semantics for unions and literals.
   Completed in the Stage 4 follow-up slice.
10. Add setter-backed computed tuple / computed NDArray / union-literal pull
    regressions, then reassess whether `_instantiate_or_update()` should still
    swallow reconciliation failures for new instances. Completed; the
    regressions landed, and `_instantiate_or_update()` now applies fetched graph
    values directly for newly constructed instances.

**Success condition:** All Stage 0 tests still pass. No private typing imports
remain. No copied rdflib internals remain. Broad `except Exception` usage
across `core.py`, `utils.py`, and `codecs.py` is reduced to one documented
transport-retry boundary, and no active execution path re-derives
tuple/computed/NDArray semantics from class fields when the canonical
`ResolvedFieldSpec` is already available.

**Observed cleanup delta:** `utils.py` is reduced from ~1562 lines to ~827. The
earlier `~600`-line budget turned out to be aspirational rather than a Stage 4
blocker because the remaining bulk is active NDArray/annotation support code
rather than duplicated pull/apply/export/reconcile flow logic.

### Stage 5 — GraphBaseModel-Preserving Helper Extraction [Proposed]

**Goal:** Reduce `core.py` complexity by extracting helper implementations,
while keeping `GraphBaseModel` intact and preserving the existing public API
and method surface.

Tasks:

1. Create the `_internal/*` helper modules described in §3.8. These are
   implementation modules only; they must not become a second public surface.
2. Move annotation and core-schema translation helpers out of `core.py` /
   `utils.py` first.
3. Extract the implementation bodies of
   `GraphBaseModel._hydrate_field_spec_cache()` and
   `GraphBaseModel._build_field_spec()` into `_internal/model_field_spec.py`,
   but keep the classmethod wrappers on `GraphBaseModel`.
4. Extract sync/apply/graph private helper implementations into
   `_internal/model_sync.py`, `_internal/model_apply.py`, and
   `_internal/model_graph.py`, while preserving the existing method names on
   `GraphBaseModel`.
5. Move the remaining RDF/OWL/NDArray/term helpers out of `utils.py` into
   `_internal/rdf_*` helpers. `codecs.py` and `graph_views.py` stay public and
   import those internal helpers.
6. Reassess public class file layout only after the helper extraction is
   stable. Moving `GraphBaseModel` itself, or scattering its methods across
   public modules, is explicitly out of scope for this stage.

**Success condition:** `GraphBaseModel` is still the same outward class with the
same public and test-observed method surface, but `core.py` no longer contains
the long helper implementations that currently obscure that surface. `utils.py`
is no longer the package catch-all for unrelated RDF, OWL, ndarray, and
annotation helpers.

---

## 6. Estimated Impact

This section is historical context from the earlier monolith-split plan. After
the 2026-03-20 Stage 5 rewrite, these line-count estimates are no longer the
acceptance criteria for the next slice. Stage 5 should now be judged primarily
by whether helper implementations leave `core.py` / `utils.py` while the public
`GraphBaseModel` surface stays stable.

| File | Current | After (est.) | Reduction |
|---|---|---|---|
| `utils.py` | 1562 | ~600 | -62% |
| `core.py` | 4103 | ~3000 | -27% |
| `graph_views.py` | 238 | ~150 | -37% |
| **Total** | **5903** | **~3750** | **~36%** |

New files added:

- `field_spec.py` — `ResolvedFieldSpec` dataclass + builder logic (~200 lines)
- `codecs.py` — Four codec implementations (~300 lines)

Net reduction: ~5903 → ~4250 lines (including new files), or **~28%**.

---

## 7. Risks

1. **Behavior drift from `TypeAdapter` validation.** Moving to `TypeAdapter`
   may surface behavior that differs from current permissive fallback logic.
   Stage 0 characterization tests are the mitigation.

2. **Computed fields remain tricky.** Computed fields without setters need
   special handling during ingestion and export. The new design centralizes
   this in `ResolvedFieldSpec.is_computed` but cannot fully eliminate it.

3. **Forward-reference readiness must stay deterministic.** If
   `_ensure_model_ready()` is not the only rebuild boundary, the refactor
   will not simplify the code. The invalidation rules in §3.3 are critical.

4. **OWL export needs metadata fidelity.** The refactor must preserve enough
   field metadata for cardinality, datatype restrictions, literal enumeration
   export, and object-property range resolution.

5. **SPARQL rdf:List fallback for remote stores.** The current inline SPARQL
   traversal in `pull_from_kg()` handles remote triple stores that don't
   expose a local graph. This fallback must be preserved in
   `TupleRdfListCodec` even though local-graph traversal uses
   `rdflib.collection.Collection`.

6. **Computed data-property regressions are currently under-tested.** Because
   helper-level re-analysis still reads `model_fields`, setter-backed computed
   tuple and NDArray fields can diverge from the canonical spec path and drop
   remote values without tripping the existing suite.

7. **Literal union semantics still have split ownership.** As long as
   `LiteralValueCodec` hand-casts by `spec.python_type`, `TypeAdapter` is not
   the sole authority for `Union` / `Literal` decode behavior, which can create
   silent semantic drift even while the broader OGM suite remains green.

8. **A few RDFLib semantics are still duplicated locally.**
   - Property term conversion still carries more local logic than ideal,
     especially around `_add_to_graph()` and datatype inference.
   - Some remaining low-level `triples()` walkers still exist where the code is
     traversing blank-node closures or similar graph-structure details and
     should either be justified explicitly or collapsed further.
   - Namespace / readable serialization policy is still under-owned for a
     public-library surface.

---

## 8. Success Criteria and Metrics

The refactor should be evaluated in five buckets. The ordering matters:
correctness first, then architectural convergence, then maintainability, then
performance, then line-count reduction.

### 8.1 Correctness (hard gate)

- **Characterization tests:** Stage 0 regression suite pass rate = **100%**.
- **Existing OGM tests:** existing OGM test suite pass rate = **100%**.
- **High-risk behaviors:** no unapproved regressions in:
  - tuple / `rdf:List` round-trips
  - NDArray encode/decode and validation
  - forward references
  - computed fields
  - multi-inheritance field overrides
- **Coverage floor for remaining follow-up:** dedicated regressions exist for
  setter-backed computed tuple pull/reconcile, setter-backed computed NDArray
  pull/reconcile, union-valued literal pull behavior, required `Literal[...]`
  pull behavior, and new-instance failure visibility.

### 8.2 Architectural convergence

- **Mapped-field coverage:** 100% of mapped fields resolve through
  `ResolvedFieldSpec`.
- **Model readiness convergence:** direct `model_rebuild(force=True)` call sites
  inside OGM reduce from **7 → 1** entry point (`_ensure_model_ready()`).
- **Canonical field API:** no active internal path depends on a field-info
  compatibility facade; the canonical API is `get_field_spec()` /
  `get_field_specs()`.
- **Codec ownership:** tuple and NDArray handling are 100% owned by
  `TupleRdfListCodec` and `NDArrayCodec`, not by scattered inline branches.
- **No helper re-analysis:** active reconcile/apply/export paths do not infer
  tuple/computed/NDArray shape from `owner_cls.model_fields` or raw
  annotations when `ResolvedFieldSpec` is already available.

### 8.3 Complexity reduction

- **Hand-written rdf:List logic:** removed from all **5** current locations and
  replaced by `rdflib.collection.Collection` or tuple codec logic.
- **Remaining RDFLib duplicate wheels:** the post-Stage-4 follow-on has already
  retired transitive closure recursion, most singleton/batched local read
  helpers, and the unsafe blank-node diff fallback. The remaining target is to
  reduce property term conversion and any unavoidable low-level closure
  traversal to thin, explicitly justified wrappers.
- **Private implementation dependencies:** usage count of
  `_SpecialGenericAlias`, `_StdTupleType`, and copied rdflib private datatype
  rules reduces to **0**.
- **Broad exception handling:** broad `except Exception` count drops
  substantially; target is **<= 25** remaining catches, each with an explicit
  interoperability or fallback justification.
- **Method size:** `pull_from_kg()` becomes a coordinator rather than a
  monolith; target is a top-level method under **150 lines** with extracted
  helpers ideally under **100 lines** each.

### 8.4 Duplication reduction

- **Generic coercion path:** scalar/container coercion is no longer reimplemented
  separately in pull/apply/export/reconcile flows.
- **Helper retirement:** `shape_from_annotation()` and `coerce_scalar()` are
  deleted from the active `utils` surface by Stage 4, and the remaining
  execution paths no longer depend on those legacy helper shapes.
- **Literal decode ownership:** `LiteralValueCodec` no longer casts by
  `spec.python_type`; union/literal coercion is performed by
  `spec.type_adapter`.
- **Single decode/encode flow:** mapped field processing follows:

```text
field name -> ResolvedFieldSpec -> codec -> TypeAdapter validation -> assign/export
```

### 8.5 Cost and performance non-regression

- **Executable harness:** use
  `./.venv/bin/python -m evals.ogm.timing_baseline --warmup 5 --iterations 25 --fresh-process-runs 3`
  to generate the formal timing baseline, or `python -m evals.ogm.timing_baseline`
  for ad hoc single-process checks.
- **Fixed workload set:** the benchmark suite should always include the same
  six in-memory `RdflibClient` workloads:
  `scalar_round_trip`, `tuple_round_trip`, `ndarray_round_trip`,
  `recursive_pull_round_trip`, `recursive_diff`, and `ontology_export`.
- **Measurement procedure:** for each workload, record two cold metrics:
  `backend-cold` (backend cold, OGM pre-warmed) and `ogm-cold` (backend warm,
  OGM cold). Then run `5` warmup iterations and `25` measured iterations, and
  report warm `p50`, warm `p95`, warm `min`, and warm `max`. Runs are only
  comparable when they use the same machine, Python version, dependency set,
  and benchmark inputs.
- **Primary regression gate:** warm-path numbers are the release gate.
  For every workload, warm `p50` must stay within
  `max(baseline * 1.10, baseline + 0.5 ms)` and warm `p95` must stay within
  `max(baseline * 1.15, baseline + 1.0 ms)`, unless the regression is
  explicitly accepted in exchange for a major maintainability gain.
- **Cold-path interpretation:** cold timings are split because backend/parser
  initialization and OGM/model-spec initialization have different causes and
  different remediation paths. `backend-cold` is mainly diagnostic for rdflib
  parser/startup churn; `ogm-cold` is the OGM-first-call number worth tracking
  during refactors. Cold-path regressions above roughly `25%` should be called
  out explicitly, but warm-path regressions are the main pass/fail criterion.
- **Scope note:** this baseline intentionally measures the local Python/OGM
  layer with `RdflibClient`; remote triple-store network latency is out of
  scope for this refactor.
- **Memory growth:** per-field `TypeAdapter` and `ResolvedFieldSpec` caching
  should not produce pathological class-load memory growth for large ontologies.

#### Historical baseline snapshot (2026-03-18, pre-split harness)

The following formal baseline was generated on a local development machine
with:

```bash
./.venv/bin/python -m evals.ogm.timing_baseline --warmup 5 --iterations 25 --fresh-process-runs 3
```

These numbers are the median aggregate from three fresh-process benchmark runs
captured before the harness split cold timings into `backend-cold` and
`ogm-cold`. They remain useful as historical provenance, but same-machine
comparisons against newer runs should prefer the new split-cold report format.

| case | cold ms | warm p50 ms | warm p95 ms | warm min ms | warm max ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| `scalar_round_trip` | 41.406 | 3.682 | 4.178 | 3.484 | 15.898 |
| `tuple_round_trip` | 7.671 | 6.867 | 7.294 | 6.576 | 7.322 |
| `ndarray_round_trip` | 3.354 | 2.912 | 3.246 | 2.796 | 3.269 |
| `recursive_pull_round_trip` | 22.016 | 21.537 | 25.341 | 20.946 | 36.397 |
| `recursive_diff` | 37.113 | 23.219 | 41.801 | 21.931 | 42.388 |
| `ontology_export` | 4.438 | 4.011 | 4.331 | 3.865 | 4.377 |

#### Current baseline snapshot (2026-03-19, split-cold harness)

The current formal baseline was generated on the same development machine
with:

```bash
./.venv/bin/python -m evals.ogm.timing_baseline --warmup 5 --iterations 25 --fresh-process-runs 3
```

These numbers are the median aggregate from three fresh-process benchmark runs
after splitting cold-path reporting into backend/parser startup cost
(`backend-cold`) and OGM/model-spec first-call cost (`ogm-cold`). This is the
active baseline for same-machine regression checks.

| case | backend-cold ms | ogm-cold ms | warm p50 ms | warm p95 ms | warm min ms | warm max ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `scalar_round_trip` | 43.871 | 5.138 | 3.513 | 4.102 | 3.183 | 17.140 |
| `tuple_round_trip` | 47.196 | 8.299 | 6.752 | 7.699 | 6.416 | 7.909 |
| `ndarray_round_trip` | 41.362 | 4.365 | 2.768 | 3.229 | 2.621 | 3.348 |
| `recursive_pull_round_trip` | 57.329 | 21.423 | 18.163 | 20.727 | 17.469 | 33.695 |
| `recursive_diff` | 60.903 | 35.624 | 19.698 | 29.364 | 19.011 | 35.712 |
| `ontology_export` | `n/a` | 4.430 | 0.305 | 0.464 | 0.275 | 0.865 |

Interpretation for this snapshot:

- `backend-cold` is now clearly separated from OGM costs. The `41-61 ms`
  range across rdflib-backed cases is backend/parser startup churn, not a
  signal that the OGM refactor made steady-state mapped-field work slower.
- `ogm-cold` is the refactor-sensitive cold number. The current snapshot keeps
  simple round trips low (`5.138 ms` scalar, `4.365 ms` ndarray) and reserves
  higher cold costs for the recursive cases that rebuild more object graph
  state.
- Warm-path numbers remain healthy. Compared with the historical pre-split
  snapshot above, `recursive_pull_round_trip`, `recursive_diff`, and
  `ontology_export` are materially faster on the warm path, while
  `scalar_round_trip` and `ndarray_round_trip` stay in the same range.

### 8.6 Suggested implementation checkpoints

The following shell checks are useful as progress metrics:

```bash
rg "model_rebuild\\(force=True\\)" grafico/akg/ogm
rg "except Exception" grafico/akg/ogm
rg "_SpecialGenericAlias|_TupleType|_GenericPythonToXSDRules" grafico/akg/ogm
rg "shape_from_annotation|coerce_scalar|get_field_info_for_ogm" grafico/akg/ogm
rg "build_fetched_mapping|is_tuple_field|LiteralValueCodec" grafico/akg/ogm
```

And the practical definition of done is:

1. All tests pass.
2. All mapped fields resolve through `ResolvedFieldSpec`.
3. `model_rebuild()` is only reached through `_ensure_model_ready()`.
4. Tuple and NDArray handling are codec-owned.
5. `pull_from_kg()` is decomposed.
6. Private typing/rdflib internals and hand-written rdf:List handling are removed.
7. No active reconcile/apply/export path re-derives tuple/computed/NDArray
   shape from `model_fields` when `ResolvedFieldSpec` is already available.
8. Literal decode defers final union/literal coercion to `TypeAdapter`, and
   the setter-backed computed tuple / computed NDArray / union-literal
   regressions are green.
9. Remaining RDF helpers use RDFLib's higher-level APIs where available:
   transitive-property traversal goes through RDFLib closure helpers,
   singleton/batched graph reads prefer `value()` / `objects()` /
   `predicate_objects()` / `triples_choices()`, blank-node closure goes through
   `Graph.cbd()`, and diff semantics now come straight from canonical
   `graph_diff()`.

---

## 9. Open Questions

1. Should `Optional[Container[T]]` cardinality edge cases be corrected
   immediately in Stage 1, or preserved and corrected later?

2. Should `dict[...]` remain explicitly unsupported, or should it be modeled
   as a future codec-backed RDF structure?

3. Should `TypeAdapter` instances be cached per-class or per-field? Per-field
   is correct but may have memory implications for large ontologies.

4. Should the SPARQL rdf:List fallback (for remote triple stores) be preserved
   as-is or simplified to require a local graph copy?

### Follow-Up Plan: Simplify `_export_field_type_overrides_to_owl()`

The next cleanup for `_export_field_type_overrides_to_owl()` should reduce its
responsibility to three things only: identify override candidates, compute one
OWL target node per override, and emit the final restriction triples.

Existing code that should be reused instead of rediscovered inside the method:

- `GraphBaseModel.get_field_specs()` / `get_field_spec()` as the only source of
  child and parent field semantics. The method should stop re-checking
  `model_fields`, `__irirefs__`, and `resolved_value_type` piecemeal when a
  `ResolvedFieldSpec` already exists.
- `ResolvedFieldSpec.property_kind`, `property_iri`,
  `object_target_classes`, and `data_range_datatype_iris` as the canonical
  inputs for override export. Data-property overrides should stop deriving OWL
  datatypes from `current_type` via `cast_python_to_xsd(...)`; the field spec
  already stores normalized datatype IRIs.
- `ogm_utils.build_owl_union_node(..., is_datatype=...)` as the shared way to
  collapse one-or-many override targets into one OWL node. Override export
  should not keep separate ad hoc branching for "single object type",
  "single XSD type", and "multiple types" if the shared builder already owns
  that shape decision.
- `KnowledgeGraph._construct_property_domain_range_lookup()` as the source of
  property-level range facts when checking whether an override restriction would
  be redundant with the global property range.

Proposed execution order:

1. Add a private helper that resolves `(child_spec, parent_spec)` pairs for
   mapped fields that are truly overridden in the current class. This helper
   should own the multiple-inheritance selection policy explicitly instead of
   leaving "first parent wins" buried in the export loop.
2. Add a private helper that converts one `ResolvedFieldSpec` into the
   corresponding OWL target terms:
   object-property specs return target class IRIs;
   data-property specs return `data_range_datatype_iris`.
3. Feed those terms through `ogm_utils.build_owl_union_node(...)` so the export
   loop always receives one target node regardless of scalar vs union shape.
4. Extract one small restriction-emission helper that only adds
   `owl:Restriction`, `owl:onProperty`, `owl:allValuesFrom`, and the enclosing
   `rdfs:subClassOf` triple.
5. Move the current range-minimization logic out of the export loop into a
   dedicated helper next to the property-domain/range lookup logic; keep it
   only if tests still prove it buys non-redundant output.

Expected end state:

- `_export_field_type_overrides_to_owl()` becomes a short coordinator over
  field specs and OWL node helpers rather than an inline mini-reasoner.
- Object and data overrides share the same export skeleton.
- The method no longer depends on `hasattr(current_type, "rdf_type")` or local
  Python-type-to-XSD rediscovery to decide whether a restriction can be
  exported.

Implementation status (2026-03-20):

- The export loop now starts from `get_field_specs()` and looks up parent
  declarations through `_select_parent_override_spec()` rather than directly
  re-reading `__irirefs__`, `model_fields`, and `resolved_value_type`.
- Override targets now come from `ResolvedFieldSpec.object_target_classes` or
  `ResolvedFieldSpec.data_range_datatype_iris`, and multi-target overrides go
  through `ogm_utils.build_owl_union_node(...)` for both object and datatype
  paths.
- `hasattr(current_type, "rdf_type")` and `cast_python_to_xsd(...)` are gone
  from this export path, so datatype overrides now emit
  `owl:allValuesFrom` restrictions instead of being silently skipped.
- Restriction emission and property-range minimization now live in small helper
  methods; the remaining optional cleanup is to extract the child/parent
  pairing loop itself if later edits show that it still carries too much policy.

---

## 10. Provenance

This document consolidates three rounds of design review:

| Document | Author | Role |
|---|---|---|
| `refactor_design.md` | Codex | Original proposal |
| `refactor_design_opus.md` | Opus | Code review + counter-proposals |
| `refactor_design_codex_revise.md` | Codex | Revision after Opus review |

### Consensus items

- `ResolvedFieldSpec` as core internal representation
- Field-spec ownership on `GraphBaseModel` (not a separate resolver class)
- `_ensure_model_ready()` with explicit invalidation rules
- Four field codecs (Object, Literal, Tuple, NDArray)
- `pull_from_kg()` decomposition as a first-class goal
- `rdflib.collection.Collection` for rdf:List
- `TypeAdapter` for generic validation/coercion
- `RelationshipMetaclass` removal deferred to Stage 4
- Broad `except Exception` narrowing as explicit cleanup target
- 4-stage execution plan (after Stage 0 characterization tests)

### Open items requiring implementer judgment

- **§3.4:** Degree of `typing_inspection` usage in field-spec builder.
  Opus says use it for structural analysis; Codex says keep a thin local
  adapter and don't assume it's a drop-in. Resolution: use it, but add
  local fallbacks only where it proves insufficient for a specific case.

- **§4.6:** `to_set()` simplification timing and approach. Codex says wait
  until codec ownership is clear; Opus says the simplified version is safe
  now. Resolution: move NDArray handling to codec in Stage 2, simplify
  `to_set()` in Stage 4 after verifying no call site depends on the
  current numpy special-casing.
