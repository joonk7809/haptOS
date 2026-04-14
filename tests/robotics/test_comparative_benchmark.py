from pathlib import Path
from typing import cast

# pyright: reportIndexIssue=false, reportUnknownArgumentType=false, reportUnknownVariableType=false

from src.robotics import (
    CONDITIONS,
    ComparativeBenchmarkHarness,
    MinimalGraspStabilizationController,
    load_benchmark_fixture,
)


FIXTURES_DIR = Path(__file__).parent / "fixtures"
EPISODES = load_benchmark_fixture(FIXTURES_DIR / "comparative_benchmark_cases.json")


def test_controller_stub_stays_external_facing():
    controller = MinimalGraspStabilizationController()

    assert controller.__class__.__module__ == "src.robotics.grasp_stabilization_controller"


def test_comparative_benchmark_runs_all_four_conditions_deterministically():
    harness = ComparativeBenchmarkHarness()

    first = harness.run(EPISODES)
    second = ComparativeBenchmarkHarness().run(EPISODES)
    first_episode_results = cast(list[dict[str, object]], first["episode_results"])

    assert first == second
    assert first["conditions"] == list(CONDITIONS)
    assert len(first_episode_results) == len(EPISODES) * len(CONDITIONS)


def test_comparative_benchmark_captures_required_metric_groups():
    result = ComparativeBenchmarkHarness().run(EPISODES)
    summaries = cast(dict[str, dict[str, object]], result["condition_summaries"])

    for condition in CONDITIONS:
        summary = summaries[condition]
        control_performance = cast(dict[str, object], summary["control_performance"])
        recovery = cast(dict[str, object], summary["recovery"])
        transfer = cast(dict[str, object], summary["transfer"])
        latency = cast(dict[str, object], summary["latency"])
        assert set(summary) == {"episode_count", "control_performance", "recovery", "transfer", "latency"}
        assert summary["episode_count"] == len(EPISODES)
        assert "success_rate" in control_performance
        assert "median_recovery_latency_us" in recovery
        assert "generalization_gap" in transfer
        assert "mean_observation_latency_us" in latency


def test_semantics_condition_outperforms_weaker_feedback_conditions():
    summaries = cast(dict[str, dict[str, object]], ComparativeBenchmarkHarness().run(EPISODES)["condition_summaries"])

    semantics = summaries["semantics"]
    feature_vector = summaries["feature-vector"]
    raw_contact = summaries["raw-contact"]
    no_feedback = summaries["no-feedback"]

    assert semantics["control_performance"]["success_rate"] > raw_contact["control_performance"]["success_rate"]
    assert semantics["control_performance"]["success_rate"] > no_feedback["control_performance"]["success_rate"]
    assert semantics["transfer"]["unseen_success_rate"] >= feature_vector["transfer"]["unseen_success_rate"]
    assert semantics["recovery"]["failure_to_recover_rate"] <= raw_contact["recovery"]["failure_to_recover_rate"]


def test_episode_results_are_machine_readable_and_condition_scoped():
    results = cast(list[dict[str, object]], ComparativeBenchmarkHarness().run(EPISODES)["episode_results"])
    first = results[0]

    assert set(first) >= {
        "benchmark_version",
        "episode_id",
        "object_family",
        "object_id",
        "perturbation_script_id",
        "controller_condition",
        "success",
        "recovery_latency_us",
        "peak_slip_excursion",
        "final_pose_error",
        "grip_effort_integral",
        "contact_loss_count",
        "notes",
    }
    assert {result["controller_condition"] for result in results} == set(CONDITIONS)


def test_optional_sidecar_experiment_stays_explicit_and_machine_readable():
    experiment = ComparativeBenchmarkHarness().run_optional_sidecar_experiment(EPISODES)
    summaries = cast(dict[str, dict[str, object]], experiment["variant_summaries"])
    deltas = cast(dict[str, dict[str, object]], experiment["paired_deltas"])

    assert experiment["controller_condition"] == "semantics"
    assert experiment["variants"] == ["deterministic-ingress", "heuristic-sidecar"]
    assert experiment["experiment_policy"]["default_state"] == "disabled"
    assert len(cast(list[dict[str, object]], experiment["episode_results"])) == len(EPISODES) * 2

    deterministic = summaries["deterministic-ingress"]
    sidecar = summaries["heuristic-sidecar"]
    assert deterministic["ingress_sidecar"] == {
        "enabled": False,
        "strategy_id": None,
        "mean_assisted_frame_count": 0.0,
        "mean_assisted_field_count": 0.0,
        "mean_assisted_force_shear_count": 0.0,
        "mean_assisted_velocity_count": 0.0,
    }
    assert sidecar["ingress_sidecar"]["enabled"] is True
    assert sidecar["ingress_sidecar"]["strategy_id"] == "heuristic_sparse_field_sidecar"
    assert set(deltas) == {"control_performance", "recovery", "ingress_sidecar"}
    assert "mean_assisted_field_count_delta" in deltas["ingress_sidecar"]
