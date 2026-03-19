from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Callable, Optional, Sequence

import numpy as np
from numpydantic import NDArray, Shape
from pydantic import Field
from rdflib import Graph

from grafico.akg.ogm import (
    BaseOntology,
    DatatypeProperty,
    GraphBaseModel,
    KnowledgeGraph,
    ObjectProperty,
)
from grafico.akg.query import RdflibClient


def percentile_nearest_rank(samples: Sequence[int], percentile: float) -> int:
    if not samples:
        raise ValueError("percentile requires at least one sample")
    if not 0 < percentile <= 1:
        raise ValueError("percentile must be in the range (0, 1]")

    ordered = sorted(samples)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    description: str
    operation: Callable[[], int]
    model_classes: tuple[type[GraphBaseModel], ...] = ()
    uses_backend: bool = True


@dataclass(frozen=True)
class BenchmarkResult:
    name: str
    description: str
    backend_cold_ns: int | None
    ogm_cold_ns: int
    warm_p50_ns: int
    warm_p95_ns: int
    warm_min_ns: int
    warm_max_ns: int
    sample_count: int

    def to_dict(self) -> dict[str, int | str]:
        return asdict(self)


def _time_once(operation: Callable[[], int]) -> int:
    started = perf_counter_ns()
    operation()
    return perf_counter_ns() - started


def _median_int(values: Sequence[int]) -> int:
    if not values:
        raise ValueError("median requires at least one value")
    return int(median(values))


def _median_optional_int(values: Sequence[int | None]) -> int | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    if len(present) != len(values):
        raise ValueError("optional median does not support mixed null/non-null values")
    return _median_int(present)


SCALAR_BASE_URL = "https://example.org/"


class ScalarTimingOntology(BaseOntology):
    base_url = SCALAR_BASE_URL
    namespace = "timing-scalar"


ScalarTextProp = DatatypeProperty.create_from_base(
    "ScalarTextProp", ScalarTimingOntology
)
ScalarCountProp = DatatypeProperty.create_from_base(
    "ScalarCountProp", ScalarTimingOntology
)
ScalarFlagProp = DatatypeProperty.create_from_base(
    "ScalarFlagProp", ScalarTimingOntology
)


@ScalarTimingOntology.irirefs(
    text=ScalarTextProp,
    count=ScalarCountProp,
    flag=ScalarFlagProp,
)
class ScalarCarrier(GraphBaseModel):
    text: str | None = None
    count: int | None = None
    flag: bool | None = None


TUPLE_BASE_URL = "https://example.org/"


class TupleTimingOntology(BaseOntology):
    base_url = TUPLE_BASE_URL
    namespace = "timing-tuple"


TupleVarBoolProp = DatatypeProperty.create_from_base(
    "TupleVarBoolProp", TupleTimingOntology
)
TupleFixedBoolProp = DatatypeProperty.create_from_base(
    "TupleFixedBoolProp", TupleTimingOntology
)


@TupleTimingOntology.irirefs(
    tuple_var_bools=TupleVarBoolProp,
    tuple_fixed_bools=TupleFixedBoolProp,
)
class TupleCarrier(GraphBaseModel):
    tuple_var_bools: tuple[bool, ...]
    tuple_fixed_bools: tuple[bool, bool]


NDARRAY_BASE_URL = "https://example.org/"


class NdArrayTimingOntology(BaseOntology):
    base_url = NDARRAY_BASE_URL
    namespace = "timing-ndarray"


NdArrayProp = DatatypeProperty.create_from_base("NdArrayProp", NdArrayTimingOntology)


@NdArrayTimingOntology.irirefs(array_field=NdArrayProp)
class NdArrayCarrier(GraphBaseModel):
    array_field: Optional[NDArray[Shape["*"], np.float64]] = None  # type: ignore


RECURSIVE_BASE_URL = "https://example.org/"


class RecursiveTimingOntology(BaseOntology):
    base_url = RECURSIVE_BASE_URL
    namespace = "timing-recursive"


RecursiveAName = DatatypeProperty.create_from_base(
    "RecursiveAName", RecursiveTimingOntology
)
RecursiveBChildren = ObjectProperty.create_from_base(
    "RecursiveBChildren", RecursiveTimingOntology
)
RecursiveBScores = DatatypeProperty.create_from_base(
    "RecursiveBScores", RecursiveTimingOntology
)
RecursiveCNodes = ObjectProperty.create_from_base(
    "RecursiveCNodes", RecursiveTimingOntology
)
RecursiveCNodeB = ObjectProperty.create_from_base(
    "RecursiveCNodeB", RecursiveTimingOntology
)
RecursiveCLabels = DatatypeProperty.create_from_base(
    "RecursiveCLabels", RecursiveTimingOntology
)
RecursiveDNodesC = ObjectProperty.create_from_base(
    "RecursiveDNodesC", RecursiveTimingOntology
)
RecursiveDNodesB = ObjectProperty.create_from_base(
    "RecursiveDNodesB", RecursiveTimingOntology
)
RecursiveDNodesA = ObjectProperty.create_from_base(
    "RecursiveDNodesA", RecursiveTimingOntology
)
RecursiveDTags = DatatypeProperty.create_from_base(
    "RecursiveDTags", RecursiveTimingOntology
)


@RecursiveTimingOntology.irirefs(name=RecursiveAName)
class RecursiveA(GraphBaseModel):
    name: str | None = None


@RecursiveTimingOntology.irirefs(
    children_a=RecursiveBChildren,
    scores=RecursiveBScores,
)
class RecursiveB(GraphBaseModel):
    children_a: list[RecursiveA] = Field(default_factory=list)
    scores: list[int] = Field(default_factory=list)


@RecursiveTimingOntology.irirefs(
    nodes_a=RecursiveCNodes,
    node_b=RecursiveCNodeB,
    labels=RecursiveCLabels,
)
class RecursiveC(GraphBaseModel):
    nodes_a: list[RecursiveA] = Field(default_factory=list)
    node_b: RecursiveB | None = None
    labels: list[str] = Field(default_factory=list)


@RecursiveTimingOntology.irirefs(
    nodes_c=RecursiveDNodesC,
    nodes_b=RecursiveDNodesB,
    nodes_a=RecursiveDNodesA,
    tags=RecursiveDTags,
)
class RecursiveD(GraphBaseModel):
    nodes_c: list[RecursiveC] = Field(default_factory=list)
    nodes_b: list[RecursiveB] = Field(default_factory=list)
    nodes_a: list[RecursiveA] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


EXPORT_BASE_URL = "https://example.org/"


class ExportTimingOntology(BaseOntology):
    base_url = EXPORT_BASE_URL
    namespace = "timing-export"


ExportLeafLabel = DatatypeProperty.create_from_base(
    "ExportLeafLabel", ExportTimingOntology
)
ExportNodeChildren = ObjectProperty.create_from_base(
    "ExportNodeChildren", ExportTimingOntology
)
ExportNodeWeight = DatatypeProperty.create_from_base(
    "ExportNodeWeight", ExportTimingOntology
)
ExportRootNodes = ObjectProperty.create_from_base(
    "ExportRootNodes", ExportTimingOntology
)
ExportRootTags = DatatypeProperty.create_from_base(
    "ExportRootTags", ExportTimingOntology
)


@ExportTimingOntology.irirefs(label=ExportLeafLabel)
class ExportLeaf(GraphBaseModel):
    label: str | None = None


@ExportTimingOntology.irirefs(children=ExportNodeChildren, weight=ExportNodeWeight)
class ExportNode(GraphBaseModel):
    children: list[ExportLeaf] = Field(default_factory=list)
    weight: list[int] = Field(default_factory=list)


@ExportTimingOntology.irirefs(nodes=ExportRootNodes, tags=ExportRootTags)
class ExportRoot(GraphBaseModel):
    nodes: list[ExportNode] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


def _run_scalar_round_trip() -> int:
    KnowledgeGraph.clear_object_lookup()
    client = RdflibClient()
    inst = ScalarCarrier(text="alpha", count=3, flag=True)
    inst.push_to_kg(client, recursive_depth=0)
    KnowledgeGraph.clear_object_lookup()
    pulled = ScalarCarrier.pull_from_kg(inst.instance_iri, client, recursive_depth=0)[0]
    if (pulled.text, pulled.count, pulled.flag) != ("alpha", 3, True):
        raise AssertionError("scalar round trip returned unexpected values")
    return len(client.store)


def _run_tuple_round_trip() -> int:
    KnowledgeGraph.clear_object_lookup()
    client = RdflibClient()
    inst = TupleCarrier(
        tuple_var_bools=(True, False),
        tuple_fixed_bools=(True, False),
    )
    inst.push_to_kg(client, recursive_depth=0)
    KnowledgeGraph.clear_object_lookup()
    pulled = TupleCarrier.pull_from_kg(inst.instance_iri, client, recursive_depth=0)[0]
    if pulled.tuple_var_bools != (True, False):
        raise AssertionError("tuple var round trip returned unexpected values")
    if pulled.tuple_fixed_bools != (True, False):
        raise AssertionError("tuple fixed round trip returned unexpected values")
    return len(client.store)


def _run_ndarray_round_trip() -> int:
    KnowledgeGraph.clear_object_lookup()
    client = RdflibClient()
    arr = np.arange(16, dtype=np.float64)
    inst = NdArrayCarrier(array_field=arr)
    inst.push_to_kg(client, recursive_depth=0)
    KnowledgeGraph.clear_object_lookup()
    pulled = NdArrayCarrier.pull_from_kg(inst.instance_iri, client, recursive_depth=0)[
        0
    ]
    if pulled.array_field is None or not np.array_equal(pulled.array_field, arr):
        raise AssertionError("ndarray round trip returned unexpected values")
    return len(client.store)


def _build_recursive_graph() -> RecursiveD:
    a1 = RecursiveA(name="a1")
    a2 = RecursiveA(name="a2")
    b1 = RecursiveB(children_a=[a1], scores=[1, 2, 3])
    c1 = RecursiveC(nodes_a=[a1, a2], node_b=b1, labels=["left", "right"])
    return RecursiveD(
        nodes_c=[c1],
        nodes_b=[b1],
        nodes_a=[a1, a2],
        tags=["root", "branch"],
    )


def _run_recursive_pull_round_trip() -> int:
    KnowledgeGraph.clear_object_lookup()
    client = RdflibClient()
    root = _build_recursive_graph()
    root.push_to_kg(client, recursive_depth=-1)
    KnowledgeGraph.clear_object_lookup()
    pulled = RecursiveD.pull_from_kg(root.instance_iri, client, recursive_depth=-1)[0]
    if set(pulled.tags) != {"root", "branch"}:
        raise AssertionError("recursive pull returned unexpected root tags")
    if len(pulled.nodes_c) != 1 or len(pulled.nodes_a) != 2 or len(pulled.nodes_b) != 1:
        raise AssertionError("recursive pull returned unexpected graph shape")
    return len(client.store)


def _run_recursive_diff() -> int:
    KnowledgeGraph.clear_object_lookup()
    client = RdflibClient()
    root = _build_recursive_graph()
    root.push_to_kg(client, recursive_depth=-1)
    KnowledgeGraph.clear_object_lookup()
    pulled = RecursiveD.pull_from_kg(root.instance_iri, client, recursive_depth=-1)[0]
    pulled.tags = ["root", "updated"]
    pulled.nodes_a[0].name = "a1-updated"
    g_to_remove, g_to_add = pulled._collect_diff_to_graph(
        Graph(),
        Graph(),
        recursive_depth=-1,
    )
    if len(g_to_remove) == 0 and len(g_to_add) == 0:
        raise AssertionError("recursive diff produced no graph changes")
    return len(g_to_remove) + len(g_to_add)


def _run_ontology_export() -> int:
    graph = ExportTimingOntology.export_to_graph()
    if len(graph) == 0:
        raise AssertionError("ontology export produced an empty graph")
    return len(graph)


def _warm_rdflib_backend() -> None:
    client = RdflibClient()
    update = (
        "DELETE { } INSERT { <https://example.org/warm/s> "
        '<https://example.org/warm/p> "x" . } WHERE {}'
    )
    client.update(update)
    client.query(
        "SELECT ?o WHERE { <https://example.org/warm/s> "
        "<https://example.org/warm/p> ?o . }"
    )


def _warm_case_ogm(case: BenchmarkCase) -> None:
    for model_cls in case.model_classes:
        model_cls._ensure_model_ready()


def _invalidate_case_ogm(case: BenchmarkCase) -> None:
    for model_cls in case.model_classes:
        model_cls._invalidate_model_ready()


def build_default_cases() -> list[BenchmarkCase]:
    return [
        BenchmarkCase(
            name="scalar_round_trip",
            description="Push and pull a scalar-heavy instance via RdflibClient.",
            operation=_run_scalar_round_trip,
            model_classes=(ScalarCarrier,),
        ),
        BenchmarkCase(
            name="tuple_round_trip",
            description="Push and pull tuple fields encoded as rdf:List.",
            operation=_run_tuple_round_trip,
            model_classes=(TupleCarrier,),
        ),
        BenchmarkCase(
            name="ndarray_round_trip",
            description="Push and pull a numpydantic NDArray literal payload.",
            operation=_run_ndarray_round_trip,
            model_classes=(NdArrayCarrier,),
        ),
        BenchmarkCase(
            name="recursive_pull_round_trip",
            description="Push and recursively pull a nested object graph.",
            operation=_run_recursive_pull_round_trip,
            model_classes=(RecursiveA, RecursiveB, RecursiveC, RecursiveD),
        ),
        BenchmarkCase(
            name="recursive_diff",
            description="Compute recursive diff graphs from a loaded object graph.",
            operation=_run_recursive_diff,
            model_classes=(RecursiveA, RecursiveB, RecursiveC, RecursiveD),
        ),
        BenchmarkCase(
            name="ontology_export",
            description="Export a dedicated benchmark ontology TBox graph.",
            operation=_run_ontology_export,
            model_classes=(ExportLeaf, ExportNode, ExportRoot),
            uses_backend=False,
        ),
    ]


def _case_map() -> dict[str, BenchmarkCase]:
    cases = build_default_cases()
    return {case.name: case for case in cases}


def _select_cases(case_names: Sequence[str] | None = None) -> list[BenchmarkCase]:
    cases = build_default_cases()
    case_map = {case.name: case for case in cases}

    if case_names is None:
        return cases

    missing = sorted(set(case_names) - set(case_map))
    if missing:
        raise ValueError(f"unknown benchmark case(s): {', '.join(missing)}")
    return [case_map[name] for name in case_names]


def _measure_cold_layer_once(case: BenchmarkCase, layer: str) -> int:
    if layer == "backend":
        _warm_case_ogm(case)
    elif layer == "ogm":
        if case.uses_backend:
            _warm_rdflib_backend()
    else:
        raise ValueError(f"unknown cold layer: {layer}")

    return _time_once(case.operation)


def _measure_cold_layer_in_subprocess(case: BenchmarkCase, layer: str) -> int:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "evals.ogm.timing_baseline",
            "--_measure-cold-case",
            case.name,
            "--_cold-layer",
            layer,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "isolated cold benchmark run failed with exit code "
            f"{completed.returncode}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )
    return int(completed.stdout.strip())


def run_benchmark_suite(
    case_names: Sequence[str] | None = None,
    warmup_iterations: int = 5,
    measured_iterations: int = 25,
) -> list[BenchmarkResult]:
    selected_cases = _select_cases(case_names)

    results: list[BenchmarkResult] = []
    for case in selected_cases:
        backend_cold_ns = None
        if case.uses_backend:
            backend_cold_ns = _measure_cold_layer_in_subprocess(case, "backend")
        ogm_cold_ns = _measure_cold_layer_in_subprocess(case, "ogm")

        if case.uses_backend:
            _warm_rdflib_backend()
        _invalidate_case_ogm(case)
        _warm_case_ogm(case)
        for _ in range(warmup_iterations):
            case.operation()
        samples = [_time_once(case.operation) for _ in range(measured_iterations)]
        results.append(
            BenchmarkResult(
                name=case.name,
                description=case.description,
                backend_cold_ns=backend_cold_ns,
                ogm_cold_ns=ogm_cold_ns,
                warm_p50_ns=percentile_nearest_rank(samples, 0.50),
                warm_p95_ns=percentile_nearest_rank(samples, 0.95),
                warm_min_ns=min(samples),
                warm_max_ns=max(samples),
                sample_count=len(samples),
            )
        )
    return results


def aggregate_benchmark_runs(
    result_runs: Sequence[Sequence[BenchmarkResult]],
) -> list[BenchmarkResult]:
    if not result_runs:
        raise ValueError("aggregate_benchmark_runs requires at least one run")

    first_run = list(result_runs[0])
    if not first_run:
        return []

    expected_names = [result.name for result in first_run]
    for run in result_runs[1:]:
        names = [result.name for result in run]
        if names != expected_names:
            raise ValueError(
                "all benchmark runs must contain the same cases in the same order"
            )

    aggregated: list[BenchmarkResult] = []
    for index, template in enumerate(first_run):
        aligned = [run[index] for run in result_runs]
        aggregated.append(
            BenchmarkResult(
                name=template.name,
                description=template.description,
                backend_cold_ns=_median_optional_int(
                    [result.backend_cold_ns for result in aligned]
                ),
                ogm_cold_ns=_median_int([result.ogm_cold_ns for result in aligned]),
                warm_p50_ns=_median_int([result.warm_p50_ns for result in aligned]),
                warm_p95_ns=_median_int([result.warm_p95_ns for result in aligned]),
                warm_min_ns=_median_int([result.warm_min_ns for result in aligned]),
                warm_max_ns=_median_int([result.warm_max_ns for result in aligned]),
                sample_count=template.sample_count,
            )
        )
    return aggregated


def _result_from_dict(data: dict[str, int | str]) -> BenchmarkResult:
    backend_cold = data.get("backend_cold_ns")
    return BenchmarkResult(
        name=str(data["name"]),
        description=str(data["description"]),
        backend_cold_ns=None if backend_cold is None else int(backend_cold),
        ogm_cold_ns=int(data["ogm_cold_ns"]),
        warm_p50_ns=int(data["warm_p50_ns"]),
        warm_p95_ns=int(data["warm_p95_ns"]),
        warm_min_ns=int(data["warm_min_ns"]),
        warm_max_ns=int(data["warm_max_ns"]),
        sample_count=int(data["sample_count"]),
    )


def run_fresh_process_benchmark_suite(
    case_names: Sequence[str] | None = None,
    warmup_iterations: int = 5,
    measured_iterations: int = 25,
    fresh_process_runs: int = 3,
) -> list[BenchmarkResult]:
    if fresh_process_runs < 1:
        raise ValueError("fresh_process_runs must be at least 1")
    if fresh_process_runs == 1:
        return run_benchmark_suite(
            case_names=case_names,
            warmup_iterations=warmup_iterations,
            measured_iterations=measured_iterations,
        )

    result_runs: list[list[BenchmarkResult]] = []
    with tempfile.TemporaryDirectory(prefix="ogm_timing_baseline_") as tmp_dir:
        for run_index in range(fresh_process_runs):
            json_path = Path(tmp_dir) / f"run_{run_index + 1}.json"
            cmd = [
                sys.executable,
                "-m",
                "evals.ogm.timing_baseline",
                "--warmup",
                str(warmup_iterations),
                "--iterations",
                str(measured_iterations),
                "--json-out",
                str(json_path),
            ]
            if case_names is not None:
                for case_name in case_names:
                    cmd.extend(["--case", case_name])
            completed = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    "fresh-process benchmark run failed with exit code "
                    f"{completed.returncode}\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
                )
            result_runs.append(
                [
                    _result_from_dict(entry)
                    for entry in json.loads(json_path.read_text())
                ]
            )

    return aggregate_benchmark_runs(result_runs)


def _ns_to_ms(value_ns: int) -> float:
    return round(value_ns / 1_000_000, 3)


def _format_ns_ms(value_ns: int | None) -> str:
    if value_ns is None:
        return "n/a"
    return f"{_ns_to_ms(value_ns):.3f}"


def format_markdown_report(
    results: Sequence[BenchmarkResult],
    warmup_iterations: int,
    measured_iterations: int,
    fresh_process_runs: int = 1,
) -> str:
    lines = [
        "# OGM Timing Baseline",
        "",
        f"- Warmup iterations: {warmup_iterations}",
        f"- Measured iterations: {measured_iterations}",
    ]
    if fresh_process_runs > 1:
        lines.append(f"- Fresh-process runs: {fresh_process_runs}")
    lines.extend(
        [
            "",
            "| case | backend-cold ms | ogm-cold ms | warm p50 ms | warm p95 ms | warm min ms | warm max ms |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for result in results:
        lines.append(
            "| {name} | {backend_cold} | {ogm_cold} | {p50:.3f} | {p95:.3f} | {min_:.3f} | {max_:.3f} |".format(
                name=result.name,
                backend_cold=_format_ns_ms(result.backend_cold_ns),
                ogm_cold=_format_ns_ms(result.ogm_cold_ns),
                p50=_ns_to_ms(result.warm_p50_ns),
                p95=_ns_to_ms(result.warm_p95_ns),
                min_=_ns_to_ms(result.warm_min_ns),
                max_=_ns_to_ms(result.warm_max_ns),
            )
        )
    return "\n".join(lines)


def format_text_report(
    results: Sequence[BenchmarkResult],
    warmup_iterations: int,
    measured_iterations: int,
    fresh_process_runs: int = 1,
) -> str:
    lines = [
        (
            "OGM timing baseline "
            f"(warmup={warmup_iterations}, measured={measured_iterations}, "
            f"fresh_process_runs={fresh_process_runs})"
        ),
        "",
    ]
    for result in results:
        lines.append(
            (
                f"{result.name}: backend-cold={_format_ns_ms(result.backend_cold_ns)} ms, "
                f"ogm-cold={_format_ns_ms(result.ogm_cold_ns)} ms, "
                f"warm p50={_ns_to_ms(result.warm_p50_ns):.3f} ms, "
                f"warm p95={_ns_to_ms(result.warm_p95_ns):.3f} ms, "
                f"min={_ns_to_ms(result.warm_min_ns):.3f} ms, "
                f"max={_ns_to_ms(result.warm_max_ns):.3f} ms"
            )
        )
    return "\n".join(lines)


def _write_json(path: Path, results: Sequence[BenchmarkResult]) -> None:
    path.write_text(
        json.dumps([result.to_dict() for result in results], indent=2) + "\n",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run OGM timing baseline benchmarks.")
    parser.add_argument(
        "--_measure-cold-case",
        dest="measure_cold_case",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--_cold-layer",
        dest="cold_layer",
        choices=("backend", "ogm"),
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--case",
        action="append",
        dest="case_names",
        help="Run only the named benchmark case. May be passed multiple times.",
    )
    parser.add_argument("--warmup", type=int, default=5, dest="warmup_iterations")
    parser.add_argument(
        "--iterations", type=int, default=25, dest="measured_iterations"
    )
    parser.add_argument(
        "--fresh-process-runs",
        type=int,
        default=1,
        dest="fresh_process_runs",
    )
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args(argv)

    if args.measure_cold_case is not None:
        if args.cold_layer is None:
            raise ValueError("--_cold-layer is required with --_measure-cold-case")
        case = _case_map()[args.measure_cold_case]
        print(_measure_cold_layer_once(case, args.cold_layer))
        return 0

    if args.fresh_process_runs > 1:
        results = run_fresh_process_benchmark_suite(
            case_names=args.case_names,
            warmup_iterations=args.warmup_iterations,
            measured_iterations=args.measured_iterations,
            fresh_process_runs=args.fresh_process_runs,
        )
    else:
        results = run_benchmark_suite(
            case_names=args.case_names,
            warmup_iterations=args.warmup_iterations,
            measured_iterations=args.measured_iterations,
        )

    print(
        format_text_report(
            results,
            warmup_iterations=args.warmup_iterations,
            measured_iterations=args.measured_iterations,
            fresh_process_runs=args.fresh_process_runs,
        )
    )

    if args.json_out is not None:
        _write_json(args.json_out, results)
    if args.markdown_out is not None:
        args.markdown_out.write_text(
            format_markdown_report(
                results,
                warmup_iterations=args.warmup_iterations,
                measured_iterations=args.measured_iterations,
                fresh_process_runs=args.fresh_process_runs,
            )
            + "\n",
            encoding="utf-8",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
