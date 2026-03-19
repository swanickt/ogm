from __future__ import annotations

from typing import Any, Iterable, Protocol

from rdflib import BNode, Graph, Literal, URIRef
from rdflib.collection import Collection
from rdflib.namespace import RDF

import grafico.akg.ogm.utils as ogm_utils
from grafico.akg.ogm.field_spec import ResolvedFieldSpec


MISSING = object()


class FieldCodec(Protocol):
    def decode_pulled_values(
        self,
        spec: ResolvedFieldSpec,
        raw_values: Iterable[Any],
        **kwargs: Any,
    ) -> Any: ...

    def extract_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
    ) -> Any: ...

    def encode_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
        value: Any,
    ) -> None: ...


def _iter_python_values(items: Iterable[Any]) -> list[Any]:
    values: list[Any] = []
    for item in items:
        try:
            values.append(item.toPython())
        except Exception:
            values.append(item)
    return values


def _tuple_sequence(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, list):
        return list(value)
    if isinstance(value, set):
        return list(value)
    return [value]


def _iter_object_reference_values(value: Any) -> tuple[Any, ...]:
    if value is None:
        return ()
    if isinstance(value, (set, frozenset)):
        return tuple(value)
    if isinstance(value, (list, tuple)):
        return tuple(value)
    try:
        if not value:
            return ()
    except (TypeError, ValueError):
        # Ambiguous truthiness should still serialize as a singleton here.
        pass
    return (value,)


class ObjectReferenceCodec:
    def decode_pulled_values(
        self,
        spec: ResolvedFieldSpec,
        raw_values: Iterable[Any],
        **kwargs: Any,
    ) -> list[Any]:
        return list(raw_values)

    def extract_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
    ) -> set[str]:
        iris: set[str] = set()
        for _, _, obj in g.triples((subject, predicate, None)):
            if isinstance(obj, URIRef):
                iris.add(str(obj))
        return iris

    def encode_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
        value: Any,
    ) -> None:
        if value is None:
            return
        for obj in _iter_object_reference_values(value):
            iri = getattr(obj, "instance_iri", None) or str(obj)
            g.add((subject, predicate, URIRef(ogm_utils.trim_iri(iri))))


class LiteralValueCodec:
    def decode_pulled_values(
        self,
        spec: ResolvedFieldSpec,
        raw_values: Iterable[Any],
        **kwargs: Any,
    ) -> Any:
        owner_cls = kwargs.get("owner_cls")

        cast_type = spec.python_type
        try:
            if not isinstance(cast_type, type):
                cast_type = str
        except Exception:
            cast_type = str

        if spec.is_computed:
            # Preserve the old pull semantics for computed-field mappings:
            # cast remote literals to strings and let the computed accessor
            # derive its runtime value instead of pretending the field is a
            # regular declared model field.
            cast_type = str

        casted = [cast_type(value) for value in raw_values]

        if spec.is_computed:
            return casted[0] if len(casted) == 1 else casted

        analysis = spec.annotation_analysis
        if analysis.is_container and analysis.container_origin is not None:
            try:
                return analysis.container_origin(casted)
            except Exception:
                return list(casted)

        if len(casted) == 1:
            return casted[0]

        if owner_cls is not None and spec.field_name in getattr(
            owner_cls, "model_fields", {}
        ):
            raise ValueError(
                f"Error: the data property {spec.field_name} of class {owner_cls.__name__} "
                f"has multiple values, but it is expected to have only one value as FieldInfo: "
                f"{owner_cls.model_fields[spec.field_name]}."
            )
        return casted

    def extract_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
    ) -> set[Any]:
        values: set[Any] = set()
        for _, _, obj in g.triples((subject, predicate, None)):
            try:
                values.add(obj.toPython())
            except Exception:
                values.add(obj)
        return values

    def encode_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
        value: Any,
    ) -> None:
        if value is None:
            return
        for item in ogm_utils.to_set(value):
            g.add((subject, predicate, ogm_utils.make_literal(item)))


class TupleRdfListCodec:
    def _tuple_args(self, spec: ResolvedFieldSpec) -> tuple[Any, ...]:
        _is_tuple, args = ogm_utils.is_tuple_annotation(spec.runtime_annotation)
        return tuple(args or ())

    def _tuple_element_type(self, spec: ResolvedFieldSpec) -> Any:
        return ogm_utils.tuple_element_type_from_args(self._tuple_args(spec))

    def _tuple_placeholder(self, spec: ResolvedFieldSpec) -> tuple[Any, ...]:
        tuple_args = self._tuple_args(spec)

        def _default_for(tp: Any) -> Any:
            try:
                if tp is bool:
                    return False
                if tp is int:
                    return 0
                if tp is float:
                    return 0.0
                if tp is str:
                    return ""
            except Exception:
                pass
            return None

        if len(tuple_args) == 2 and tuple_args[1] is Ellipsis:
            return tuple()
        if tuple_args:
            base_t = self._tuple_element_type(spec)
            dv = _default_for(base_t if isinstance(base_t, type) else Any)
            if dv is None:
                dv = False
            return tuple(dv for _ in range(len(tuple_args)))
        return tuple()

    def _coerce_tuple_item(self, value: Any, elem_type: Any) -> Any:
        try:
            if elem_type is bool:
                if isinstance(value, bool):
                    return value
                if value is None:
                    return False
                lowered = str(value).strip().lower()
                if lowered in ("true", "1", "yes", "y", "t"):
                    return True
                if lowered in ("false", "0", "no", "n", "f"):
                    return False
                return bool(value)
            if elem_type is int:
                return int(value)
            if elem_type is float:
                return float(value)
            if elem_type is str or elem_type is None:
                return str(value)
        except Exception:
            return value
        return value

    def _coerce_tuple_items(
        self, values: Iterable[Any], spec: ResolvedFieldSpec
    ) -> tuple[Any, ...]:
        elem_type = self._tuple_element_type(spec)
        return tuple(self._coerce_tuple_item(value, elem_type) for value in values)

    def decode_pulled_values(
        self,
        spec: ResolvedFieldSpec,
        raw_values: Iterable[Any],
        **kwargs: Any,
    ) -> tuple[Any, ...]:
        subject_iri = kwargs.get("subject_iri")
        predicate_iri = kwargs.get("predicate_iri")
        query_client = kwargs.get("query_client")

        graph = getattr(query_client, "store", None)
        # Fast path for local rdflib-backed stores: traverse the rdf:List
        # directly instead of issuing SPARQL just to reconstruct the tuple.
        if graph is not None and subject_iri is not None and predicate_iri is not None:
            subject = URIRef(ogm_utils.trim_iri(subject_iri))
            predicate = URIRef(ogm_utils.trim_iri(predicate_iri))
            heads = [obj for _, _, obj in graph.triples((subject, predicate, None))]
            if heads:
                head = heads[0]
                if isinstance(head, BNode) or head == RDF.nil:
                    return self._coerce_tuple_items(
                        self.decode_list_head(graph, head), spec
                    )
                try:
                    return self._coerce_tuple_items((head.toPython(),), spec)
                except Exception:
                    return self._coerce_tuple_items((head,), spec)

        placeholder = self._tuple_placeholder(spec)
        if subject_iri is None or predicate_iri is None or query_client is None:
            return placeholder

        # Remote SPARQL stores do not expose an rdflib Graph interface. Rebuild
        # the rdf:List with one property-path query anchored at subject/predicate
        # and fall back to placeholders if the list is absent.
        rdf_first = RDF.first.toPython()
        rdf_rest = RDF.rest.toPython()
        rdf_nil = RDF.nil.toPython()
        q_list = (
            "SELECT ?cell ?first ?rest WHERE { "
            f"VALUES (?s ?p) {{ (<{ogm_utils.trim_iri(subject_iri)}> <{ogm_utils.trim_iri(predicate_iri)}>) }} "
            f"?s ?p ?x . FILTER(?x != <{rdf_nil}>) "
            f"?x (<{rdf_rest}>)* ?cell . "
            f"OPTIONAL {{ ?cell <{rdf_first}> ?first }} "
            f"OPTIONAL {{ ?cell <{rdf_rest}> ?rest }} "
            "}"
        )
        rows = query_client.query(q_list)
        if not rows:
            return placeholder

        cell_first: dict[Any, Any] = {}
        cell_rest: dict[Any, Any] = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            cell = row.get("cell")
            if cell is None:
                continue
            if row.get("first") is not None:
                cell_first[cell] = row["first"]
            if row.get("rest") is not None:
                cell_rest[cell] = row["rest"]

        cells = set(cell_first.keys()) | set(cell_rest.keys())
        rest_targets = set(cell_rest.values())
        head_cell = None
        for cell in cells:
            if cell not in rest_targets:
                head_cell = cell
                break

        items: list[Any] = []
        current = head_cell
        for _ in range(len(cell_first) + 2):
            if current is None:
                break
            if current in cell_first:
                items.append(
                    self._coerce_tuple_item(
                        cell_first[current], self._tuple_element_type(spec)
                    )
                )
            nxt = cell_rest.get(current)
            if nxt is None or str(nxt) == rdf_nil:
                break
            current = nxt

        tuple_args = self._tuple_args(spec)
        expected_len = None
        if tuple_args and not (len(tuple_args) == 2 and tuple_args[1] is Ellipsis):
            expected_len = len(tuple_args)
        if (expected_len is None and len(items) == 0) or (
            expected_len is not None and len(items) < expected_len
        ):
            # Some stores return incomplete property-path rows for blank-node
            # lists. Follow rdf:rest step-by-step to preserve the old best-effort
            # remote decoding behaviour before giving up.
            items = []
            node = head_cell
            seen = set()
            while node and node not in seen:
                seen.add(node)
                q_step = (
                    "SELECT ?first ?rest WHERE { "
                    f"VALUES ?n {{ <{ogm_utils.trim_iri(node)}> }} "
                    f"OPTIONAL {{ ?n <{rdf_first}> ?first }} "
                    f"OPTIONAL {{ ?n <{rdf_rest}> ?rest }} "
                    "} LIMIT 1"
                )
                step = query_client.query(q_step)
                if not step:
                    break
                row = step[0] if isinstance(step[0], dict) else {}
                first_value = row.get("first")
                rest_value = row.get("rest")
                if first_value is None and rest_value is None:
                    break
                if first_value is not None:
                    items.append(
                        self._coerce_tuple_item(
                            first_value, self._tuple_element_type(spec)
                        )
                    )
                if rest_value is None or str(rest_value) == rdf_nil:
                    break
                node = rest_value

        return tuple(items)

    def decode_list_head(self, g: Graph, head: Any) -> tuple[Any, ...]:
        if head is None or head == RDF.nil:
            return tuple()
        try:
            return tuple(_iter_python_values(Collection(g, head)))
        except Exception:
            values: list[Any] = []
            node = head
            seen: set[Any] = set()
            while node and node != RDF.nil and node not in seen:
                seen.add(node)
                first = g.value(node, RDF.first)
                if first is not None:
                    try:
                        values.append(first.toPython())
                    except Exception:
                        values.append(first)
                node = g.value(node, RDF.rest)
                if node is None:
                    break
            return tuple(values)

    def encode_list(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        items: Iterable[Any],
    ) -> None:
        seq = list(items)
        if not seq:
            g.add((subject, predicate, RDF.nil))
            return
        head = BNode()
        g.add((subject, predicate, head))
        Collection(g, head, [ogm_utils.make_literal(item) for item in seq])

    def extract_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
    ) -> Any:
        heads = [obj for _, _, obj in g.triples((subject, predicate, None))]
        if not heads:
            return MISSING
        head = heads[0]
        if isinstance(head, BNode) or head == RDF.nil:
            return self.decode_list_head(g, head)
        try:
            return (head.toPython(),)
        except Exception:
            return (head,)

    def encode_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
        value: Any,
    ) -> None:
        self.encode_list(g, subject, predicate, _tuple_sequence(value))


class NDArrayCodec:
    def decode_pulled_values(
        self,
        spec: ResolvedFieldSpec,
        raw_values: Iterable[Any],
        **kwargs: Any,
    ) -> Any:
        values = list(raw_values)
        if len(values) == 1 and isinstance(values[0], str):
            try:
                decoded = ogm_utils.decode_ndarray(values[0])
                try:
                    ogm_utils.validate_ndarray_shape_dtype(
                        decoded, spec.runtime_annotation
                    )
                except Exception as validation_error:
                    raise validation_error
                return decoded
            except Exception:
                # Keep the raw JSON string when decode/validation fails so the
                # downstream model validation still surfaces the real mismatch.
                return values[0]
        return values[0] if len(values) == 1 else values

    def extract_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
    ) -> set[Any]:
        values: set[Any] = set()
        for _, _, obj in g.triples((subject, predicate, None)):
            try:
                if getattr(obj, "datatype", None) == ogm_utils.AKG_NDARRAY_DATATYPE_IRI:
                    values.add(obj)
                else:
                    values.add(obj.toPython())
            except Exception:
                values.add(obj)
        return values

    def encode_subject_value(
        self,
        g: Graph,
        subject: URIRef,
        predicate: URIRef,
        spec: ResolvedFieldSpec,
        value: Any,
    ) -> None:
        if value is None:
            return
        try:
            import numpy as np  # local import, keep codec optional

            if isinstance(value, np.ndarray):
                payload = ogm_utils.encode_ndarray(value)
                g.add(
                    (
                        subject,
                        predicate,
                        Literal(payload, datatype=ogm_utils.AKG_NDARRAY_DATATYPE_IRI),
                    )
                )
                return
        except Exception:
            pass

        for item in ogm_utils.to_set(value):
            g.add((subject, predicate, ogm_utils.make_literal(item)))


def select_field_codec(spec: ResolvedFieldSpec) -> FieldCodec:
    if spec.property_kind == "object":
        return ObjectReferenceCodec()
    if spec.uses_rdf_list:
        return TupleRdfListCodec()
    if spec.uses_ndarray_codec:
        return NDArrayCodec()
    return LiteralValueCodec()
