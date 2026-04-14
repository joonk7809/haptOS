from typing import cast

from src.robotics.load_latency_benchmark import (
    build_load_latency_traces,
    run_load_latency_benchmark,
)


def test_load_latency_benchmark_is_deterministic_and_reports_distributions():
    first = run_load_latency_benchmark()
    second = run_load_latency_benchmark()

    assert first == second

    summary = cast(dict[str, object], first["summary"])
    traces = cast(list[dict[str, object]], first["traces"])
    degradation_counts = cast(dict[str, int], summary["degradation_counts"])
    policy_counts = cast(dict[str, int], summary["policy_counts"])
    latency_samples = cast(list[float], summary["latency_samples_us"])
    p50 = float(cast(float, summary["p50_latency_us"]))
    p95 = float(cast(float, summary["p95_latency_us"]))
    p99 = float(cast(float, summary["p99_latency_us"]))
    throughput = float(cast(float, summary["throughput_contacts_per_sec"]))
    active_throughput = float(cast(float, summary["active_throughput_contacts_per_sec"]))

    assert summary["sample_count"] == len(latency_samples)
    assert p50 <= p95 <= p99
    assert throughput > 0
    assert active_throughput >= throughput
    assert degradation_counts["load_shed"] > 0
    assert degradation_counts["contact_loss"] > 0
    assert policy_counts["dropped"] > 0
    assert any(int(cast(int, trace["total_batch_groups"])) > 0 for trace in traces)
    assert any(cast(dict[str, int], trace["degradation_counts"])["stale_input"] > 0 for trace in traces)


def test_load_latency_benchmark_uses_representative_multi_contact_traces():
    traces = build_load_latency_traces()

    assert [trace["trace_id"] for trace in traces] == [
        "warmup_quad",
        "overload_six_plus",
        "stale_input_and_contact_loss",
    ]
    assert all(len(cast(list[dict[str, object]], trace["records"])) >= 4 for trace in traces)
    assert any(len(cast(list[dict[str, object]], trace["records"])) >= 7 for trace in traces)
