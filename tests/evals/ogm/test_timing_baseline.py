from evals.ogm.timing_baseline import (
    BenchmarkResult,
    aggregate_benchmark_runs,
    build_default_cases,
    format_markdown_report,
    percentile_nearest_rank,
    run_benchmark_suite,
)


def test_default_benchmark_cases_cover_expected_workloads():
    cases = build_default_cases()

    assert [case.name for case in cases] == [
        "scalar_round_trip",
        "tuple_round_trip",
        "ndarray_round_trip",
        "recursive_pull_round_trip",
        "recursive_diff",
        "ontology_export",
    ]


def test_percentile_nearest_rank():
    assert percentile_nearest_rank([1, 2, 3, 4, 5], 0.50) == 3
    assert percentile_nearest_rank([1, 2, 3, 4, 5], 0.95) == 5


def test_benchmark_suite_returns_positive_timings_for_single_case():
    results = run_benchmark_suite(
        case_names=["ontology_export"],
        warmup_iterations=0,
        measured_iterations=1,
    )

    assert len(results) == 1
    result = results[0]
    assert result.name == "ontology_export"
    assert result.backend_cold_ns is None
    assert result.ogm_cold_ns > 0
    assert result.warm_p50_ns > 0
    assert result.warm_p95_ns > 0
    assert result.sample_count == 1

    report = format_markdown_report(
        results,
        warmup_iterations=0,
        measured_iterations=1,
    )
    assert "ontology_export" in report
    assert "backend-cold ms" in report
    assert "ogm-cold ms" in report


def test_benchmark_suite_supports_ndarray_case():
    results = run_benchmark_suite(
        case_names=["ndarray_round_trip"],
        warmup_iterations=0,
        measured_iterations=1,
    )

    assert len(results) == 1
    assert results[0].name == "ndarray_round_trip"
    assert results[0].backend_cold_ns is not None
    assert results[0].backend_cold_ns > 0
    assert results[0].ogm_cold_ns > 0


def test_aggregate_benchmark_runs_uses_metric_medians():
    run_1 = [
        BenchmarkResult(
            name="case_a",
            description="desc a",
            backend_cold_ns=10,
            ogm_cold_ns=12,
            warm_p50_ns=20,
            warm_p95_ns=30,
            warm_min_ns=15,
            warm_max_ns=35,
            sample_count=25,
        ),
        BenchmarkResult(
            name="case_b",
            description="desc b",
            backend_cold_ns=100,
            ogm_cold_ns=120,
            warm_p50_ns=200,
            warm_p95_ns=300,
            warm_min_ns=150,
            warm_max_ns=350,
            sample_count=25,
        ),
    ]
    run_2 = [
        BenchmarkResult(
            name="case_a",
            description="desc a",
            backend_cold_ns=11,
            ogm_cold_ns=13,
            warm_p50_ns=22,
            warm_p95_ns=33,
            warm_min_ns=14,
            warm_max_ns=38,
            sample_count=25,
        ),
        BenchmarkResult(
            name="case_b",
            description="desc b",
            backend_cold_ns=90,
            ogm_cold_ns=110,
            warm_p50_ns=210,
            warm_p95_ns=290,
            warm_min_ns=140,
            warm_max_ns=360,
            sample_count=25,
        ),
    ]
    run_3 = [
        BenchmarkResult(
            name="case_a",
            description="desc a",
            backend_cold_ns=12,
            ogm_cold_ns=11,
            warm_p50_ns=21,
            warm_p95_ns=31,
            warm_min_ns=13,
            warm_max_ns=37,
            sample_count=25,
        ),
        BenchmarkResult(
            name="case_b",
            description="desc b",
            backend_cold_ns=95,
            ogm_cold_ns=115,
            warm_p50_ns=205,
            warm_p95_ns=305,
            warm_min_ns=145,
            warm_max_ns=355,
            sample_count=25,
        ),
    ]

    aggregated = aggregate_benchmark_runs([run_1, run_2, run_3])

    assert aggregated == [
        BenchmarkResult(
            name="case_a",
            description="desc a",
            backend_cold_ns=11,
            ogm_cold_ns=12,
            warm_p50_ns=21,
            warm_p95_ns=31,
            warm_min_ns=14,
            warm_max_ns=37,
            sample_count=25,
        ),
        BenchmarkResult(
            name="case_b",
            description="desc b",
            backend_cold_ns=95,
            ogm_cold_ns=115,
            warm_p50_ns=205,
            warm_p95_ns=300,
            warm_min_ns=145,
            warm_max_ns=355,
            sample_count=25,
        ),
    ]


def test_format_markdown_report_includes_fresh_process_runs():
    report = format_markdown_report(
        [
            BenchmarkResult(
                name="case_a",
                description="desc a",
                backend_cold_ns=1_000_000,
                ogm_cold_ns=1_500_000,
                warm_p50_ns=2_000_000,
                warm_p95_ns=3_000_000,
                warm_min_ns=1_500_000,
                warm_max_ns=3_500_000,
                sample_count=25,
            )
        ],
        warmup_iterations=5,
        measured_iterations=25,
        fresh_process_runs=3,
    )

    assert "- Fresh-process runs: 3" in report
    assert "| case | backend-cold ms | ogm-cold ms |" in report
