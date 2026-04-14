"""Deterministic multi-contact latency benchmark for robotics traces."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import ceil
from typing import cast

from src.robotics.stream_runtime import DeterministicStreamingRuntime, StreamRuntimeConfig


@dataclass(frozen=True)
class LoadLatencyBenchmarkConfig:
    """Benchmark policy for deterministic load testing."""

    max_processing_contacts: int = 6
    hold_timeout_us: int = 80_000
    modeled_batch_size: int = 4


def _record(
    sequence_id: int,
    timestamp_us: int,
    *,
    body_part_id: int,
    force_normal: float,
    normalization_mode: str = "measured",
) -> dict[str, object]:
    return {
        "sequence_id": sequence_id,
        "stage": "normalized_contact",
        "timestamp_us": timestamp_us,
        "data": {
            "patch": {
                "body_part_id": body_part_id,
                "force_normal": force_normal,
                "force_shear": [0.02, 0.0],
                "velocity": [0.001, 0.0, 0.0],
                "contact_area": 0.0001,
                "material_hint": 2,
                "timestamp_us": timestamp_us,
            },
            "metadata": {
                "normalization_mode": normalization_mode,
            },
        },
    }


def build_load_latency_traces() -> list[dict[str, object]]:
    """Return representative deterministic multi-contact traces."""

    return [
        {
            "trace_id": "warmup_quad",
            "version": "replay_contract.v1",
            "metadata": {"controller_condition": "semantics", "environment": "replay"},
            "records": [
                _record(1, 100_000, body_part_id=10, force_normal=0.92),
                _record(2, 112_000, body_part_id=7, force_normal=0.88),
                _record(3, 124_000, body_part_id=13, force_normal=0.84),
                _record(4, 136_000, body_part_id=3, force_normal=0.68),
            ],
        },
        {
            "trace_id": "overload_six_plus",
            "version": "replay_contract.v1",
            "metadata": {"controller_condition": "semantics", "environment": "replay"},
            "records": [
                _record(1, 200_000, body_part_id=10, force_normal=0.91),
                _record(2, 212_000, body_part_id=7, force_normal=0.90),
                _record(3, 224_000, body_part_id=13, force_normal=0.89),
                _record(4, 236_000, body_part_id=16, force_normal=0.87),
                _record(5, 248_000, body_part_id=19, force_normal=0.86),
                _record(6, 260_000, body_part_id=3, force_normal=0.74),
                _record(7, 272_000, body_part_id=22, force_normal=0.62),
            ],
        },
        {
            "trace_id": "stale_input_and_contact_loss",
            "version": "replay_contract.v1",
            "metadata": {"controller_condition": "semantics", "environment": "replay"},
            "records": [
                _record(1, 300_000, body_part_id=10, force_normal=0.90),
                _record(2, 308_000, body_part_id=7, force_normal=0.88),
                _record(3, 316_000, body_part_id=10, force_normal=0.85, normalization_mode="held"),
                _record(4, 324_000, body_part_id=13, force_normal=0.84),
                _record(5, 332_000, body_part_id=3, force_normal=0.78),
                _record(6, 460_000, body_part_id=19, force_normal=0.93),
                _record(7, 472_000, body_part_id=22, force_normal=0.60),
                _record(8, 484_000, body_part_id=24, force_normal=0.58),
            ],
        },
    ]


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * percentile))
    return ordered[index]


def _round(value: float) -> float:
    return round(float(value), 6)


def _policy_counts(rendered_contacts: list[dict[str, object]]) -> dict[str, int]:
    counts = Counter(str(contact.get("policy_decision", "unknown")) for contact in rendered_contacts)
    return {key: int(counts.get(key, 0)) for key in ("neural", "lookup", "dropped", "held", "fresh")}


def _degradation_counts(degradations: list[dict[str, object]]) -> dict[str, int]:
    counts = Counter(str(item.get("kind", "unknown")) for item in degradations)
    return {key: int(counts.get(key, 0)) for key in ("load_shed", "stale_input", "contact_loss", "reordered_event")}


def _modeled_latency_us(
    *,
    rendered_contacts: list[dict[str, object]],
    degradations: list[dict[str, object]],
    batch_size: int,
) -> dict[str, object]:
    policy_counts = _policy_counts(rendered_contacts)
    degradation_counts = _degradation_counts(degradations)

    neural_contacts = policy_counts["neural"]
    lookup_contacts = policy_counts["lookup"]
    dropped_contacts = policy_counts["dropped"]
    active_contacts = len(rendered_contacts)
    batch_groups = ceil(neural_contacts / batch_size) if neural_contacts else 0

    latency_us = (
        180.0
        + active_contacts * 35.0
        + batch_groups * 620.0
        + neural_contacts * 125.0
        + lookup_contacts * 95.0
        + dropped_contacts * 30.0
        + degradation_counts["load_shed"] * 140.0
        + degradation_counts["stale_input"] * 65.0
        + degradation_counts["contact_loss"] * 170.0
        + degradation_counts["reordered_event"] * 180.0
    )

    useful_contacts = neural_contacts + lookup_contacts
    throughput_contacts_per_sec = (
        useful_contacts / (latency_us / 1_000_000.0) if latency_us > 0 else 0.0
    )
    active_throughput_contacts_per_sec = (
        active_contacts / (latency_us / 1_000_000.0) if latency_us > 0 else 0.0
    )

    return {
        "latency_us": _round(latency_us),
        "batch_groups": batch_groups,
        "policy_counts": policy_counts,
        "degradation_counts": degradation_counts,
        "active_contacts": active_contacts,
        "useful_contacts": useful_contacts,
        "throughput_contacts_per_sec": _round(throughput_contacts_per_sec),
        "active_throughput_contacts_per_sec": _round(active_throughput_contacts_per_sec),
    }


def _summarize_trace(
    trace_id: str,
    samples: list[dict[str, object]],
) -> dict[str, object]:
    latencies = [cast(float, sample["latency_us"]) for sample in samples]
    policy_counts: Counter[str] = Counter()
    degradation_counts: Counter[str] = Counter()
    total_active_contacts = 0
    total_useful_contacts = 0
    total_batch_groups = 0
    for sample in samples:
        policy_counts.update(cast(dict[str, int], sample["policy_counts"]))
        degradation_counts.update(cast(dict[str, int], sample["degradation_counts"]))
        total_active_contacts += cast(int, sample["active_contacts"])
        total_useful_contacts += cast(int, sample["useful_contacts"])
        total_batch_groups += cast(int, sample["batch_groups"])

    total_latency_us = sum(latencies)
    throughput_contacts_per_sec = (
        total_useful_contacts / (total_latency_us / 1_000_000.0) if total_latency_us else 0.0
    )

    return {
        "trace_id": trace_id,
        "sample_count": len(samples),
        "latency_samples_us": [_round(value) for value in latencies],
        "p50_latency_us": _percentile(latencies, 0.50),
        "p95_latency_us": _percentile(latencies, 0.95),
        "p99_latency_us": _percentile(latencies, 0.99),
        "throughput_contacts_per_sec": _round(throughput_contacts_per_sec),
        "total_active_contacts": total_active_contacts,
        "total_useful_contacts": total_useful_contacts,
        "total_batch_groups": total_batch_groups,
        "policy_counts": {key: int(policy_counts.get(key, 0)) for key in ("neural", "lookup", "dropped", "held", "fresh")},
        "degradation_counts": {key: int(degradation_counts.get(key, 0)) for key in ("load_shed", "stale_input", "contact_loss", "reordered_event")},
    }


def run_load_latency_benchmark(
    config: LoadLatencyBenchmarkConfig | None = None,
) -> dict[str, object]:
    """Replay deterministic traces and summarize load-sensitive latency."""

    config = config or LoadLatencyBenchmarkConfig()
    runtime = DeterministicStreamingRuntime(
        config=StreamRuntimeConfig(
            hold_timeout_us=config.hold_timeout_us,
            max_processing_contacts=config.max_processing_contacts,
        )
    )

    trace_results: list[dict[str, object]] = []
    latency_samples: list[float] = []
    aggregate_policy_counts: Counter[str] = Counter()
    aggregate_degradation_counts: Counter[str] = Counter()
    total_useful_contacts = 0
    total_active_contacts = 0
    total_batch_groups = 0

    for trace in build_load_latency_traces():
        replay = runtime.replay_stream(trace)
        samples: list[dict[str, object]] = []
        for output in cast(list[dict[str, object]], replay["outputs"]):
            sample = _modeled_latency_us(
                rendered_contacts=cast(list[dict[str, object]], output["rendered_contacts"]),
                degradations=cast(list[dict[str, object]], output["degradations"]),
                batch_size=config.modeled_batch_size,
            )
            samples.append(sample)
            latency_samples.append(cast(float, sample["latency_us"]))
            aggregate_policy_counts.update(cast(dict[str, int], sample["policy_counts"]))
            aggregate_degradation_counts.update(cast(dict[str, int], sample["degradation_counts"]))
            total_useful_contacts += cast(int, sample["useful_contacts"])
            total_active_contacts += cast(int, sample["active_contacts"])
            total_batch_groups += cast(int, sample["batch_groups"])

        trace_results.append(_summarize_trace(str(trace["trace_id"]), samples))

    total_latency_us = sum(latency_samples)
    throughput_contacts_per_sec = (
        total_useful_contacts / (total_latency_us / 1_000_000.0) if total_latency_us else 0.0
    )
    active_throughput_contacts_per_sec = (
        total_active_contacts / (total_latency_us / 1_000_000.0) if total_latency_us else 0.0
    )

    return {
        "benchmark_version": "robotics_multi_contact_latency.v1",
        "config": {
            "max_processing_contacts": config.max_processing_contacts,
            "hold_timeout_us": config.hold_timeout_us,
            "modeled_batch_size": config.modeled_batch_size,
        },
        "traces": trace_results,
        "summary": {
            "sample_count": len(latency_samples),
            "latency_samples_us": [_round(value) for value in latency_samples],
            "p50_latency_us": _percentile(latency_samples, 0.50),
            "p95_latency_us": _percentile(latency_samples, 0.95),
            "p99_latency_us": _percentile(latency_samples, 0.99),
            "throughput_contacts_per_sec": _round(throughput_contacts_per_sec),
            "active_throughput_contacts_per_sec": _round(active_throughput_contacts_per_sec),
            "total_useful_contacts": total_useful_contacts,
            "total_active_contacts": total_active_contacts,
            "total_batch_groups": total_batch_groups,
            "policy_counts": {key: int(aggregate_policy_counts.get(key, 0)) for key in ("neural", "lookup", "dropped", "held", "fresh")},
            "degradation_counts": {key: int(aggregate_degradation_counts.get(key, 0)) for key in ("load_shed", "stale_input", "contact_loss", "reordered_event")},
        },
        "benchmark_policy": {
            "load_shed_visible": True,
            "drop_policy": "keep the highest-priority contacts and report every dropped contact explicitly",
            "batch_policy": f"model neural batches at {config.modeled_batch_size} contacts per batch",
        },
    }


def render_load_latency_report(result: dict[str, object]) -> str:
    """Render a compact markdown report for evidence capture."""

    summary = cast(dict[str, object], result["summary"])
    traces = cast(list[dict[str, object]], result["traces"])

    lines = [
        "# Task 17 Robotics Load/Latency Benchmark",
        "",
        "## Scope",
        "- Deterministic replay of representative multi-contact robotics traces",
        "- Visible degradation policy reporting: load_shed, contact_loss, stale_input, reordered_event",
        "- Modeled batching under load with explicit batch-group counts",
        "",
        "## Overall Summary",
        f"- Samples: {summary['sample_count']}",
        f"- P50/P95/P99 latency (us): {summary['p50_latency_us']} / {summary['p95_latency_us']} / {summary['p99_latency_us']}",
        f"- Throughput (contacts/sec): {summary['throughput_contacts_per_sec']}",
        f"- Active throughput (contacts/sec): {summary['active_throughput_contacts_per_sec']}",
        f"- Policy counts: {summary['policy_counts']}",
        f"- Degradation counts: {summary['degradation_counts']}",
        "",
        "## Per-trace Breakdown",
        "| Trace | Samples | P50 | P95 | P99 | Throughput | Load shed | Dropped | Batch groups |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for trace in traces:
        degradations = cast(dict[str, int], trace["degradation_counts"])
        lines.append(
            "| {trace_id} | {sample_count} | {p50} | {p95} | {p99} | {throughput} | {load_shed} | {dropped} | {batch_groups} |".format(
                trace_id=trace["trace_id"],
                sample_count=trace["sample_count"],
                p50=trace["p50_latency_us"],
                p95=trace["p95_latency_us"],
                p99=trace["p99_latency_us"],
                throughput=trace["throughput_contacts_per_sec"],
                load_shed=degradations.get("load_shed", 0),
                dropped=cast(dict[str, int], trace["policy_counts"]).get("dropped", 0),
                batch_groups=trace["total_batch_groups"],
            )
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "- The benchmark keeps degradation visible instead of suppressing drops or contact-loss events.",
            "- Batch-group counts stay explicit so throughput gains under higher contact pressure remain auditable.",
            "- This is a deterministic CI-safe load model, not a wall-clock hardware claim.",
        ]
    )
    return "\n".join(lines)
