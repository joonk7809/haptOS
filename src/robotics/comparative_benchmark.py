"""Deterministic comparative benchmark harness for grasp stabilization."""

# pyright: reportAny=false, reportArgumentType=false, reportGeneralTypeIssues=false, reportIndexIssue=false, reportUnannotatedClassAttribute=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Literal, cast

from src.converter.feature_extractor_v2 import FeatureExtractorV2
from src.core.schemas import ContactPatch, SensationParams
from src.robotics.controller_observation_adapter import (
    ObservationMetadata,
    SemanticObservationAdapter,
)
from src.robotics.evaluation_harness import TraceReplayHarness
from src.robotics.grasp_stabilization_controller import (
    ControllerFeedback,
    MinimalGraspStabilizationController,
)
from src.robotics.sparse_sensor_ingress import (
    EmbodimentConfig,
    HeuristicSparseSensorIngressSidecar,
    IngressFrame,
    ProprioFrame,
    SparseSensorFrame,
    SparseSensorIngressAdapter,
    SparseTaxelReading,
    SurfaceConfig,
    TaxelConfig,
)


BenchmarkCondition = Literal["no-feedback", "raw-contact", "feature-vector", "semantics"]
TransferSplit = Literal["seen", "unseen"]

CONDITIONS: tuple[BenchmarkCondition, ...] = (
    "no-feedback",
    "raw-contact",
    "feature-vector",
    "semantics",
)
INGRESS_EXPERIMENT_VARIANTS: tuple[str, ...] = (
    "deterministic-ingress",
    "heuristic-sidecar",
)

_FRICTION_FACTOR = {"low": 0.18, "medium": 0.09, "high": 0.03}
_COMPLIANCE_FACTOR = {"rigid": 0.02, "semi-compliant": 0.08, "compliant": 0.16}
_LATENCY_US = {
    "no-feedback": 0,
    "raw-contact": 1_000,
    "feature-vector": 3_000,
    "semantics": 8_000,
}


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _vector_from_direction(direction: str) -> tuple[float, float]:
    return {
        "+x": (1.0, 0.0),
        "-x": (-1.0, 0.0),
        "+y": (0.0, 1.0),
        "-y": (0.0, -1.0),
        "+yaw": (0.6, 0.6),
        "-yaw": (-0.6, -0.6),
        "+z": (0.0, 0.0),
        "-z": (0.0, 0.0),
    }[direction]


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * percentile))
    return ordered[index]


@dataclass(frozen=True)
class BenchmarkObjectFixture:
    object_id: str
    family: str
    geometry_class: str
    size_bucket: str
    nominal_mass_bucket: str
    friction_bucket: str
    compliance_bucket: str
    material_hint: int


@dataclass(frozen=True)
class PerturbationEvent:
    disturbance_type: str
    direction: str
    amplitude: float
    start_step: int
    duration_steps: int


@dataclass(frozen=True)
class BenchmarkEpisodeFixture:
    episode_id: str
    split: TransferSplit
    perturbation_script_id: str
    nominal_grip: float
    steps: int
    dt_us: int
    object_fixture: BenchmarkObjectFixture
    perturbations: tuple[PerturbationEvent, ...]


@dataclass(frozen=True)
class _DisturbanceState:
    total: float
    tangential: float
    rotational: float
    vertical: float
    direction: tuple[float, float]
    active: bool


@dataclass
class _PlantState:
    grip_command: float
    previous_grip_command: float
    slip_level: float = 0.0
    pose_error: float = 0.0
    contact_present: bool = True
    dropped: bool = False
    saturated_steps: int = 0


def load_benchmark_fixture(path: str | Path) -> list[BenchmarkEpisodeFixture]:
    payload = cast(dict[str, object], json.loads(Path(path).read_text()))
    episodes = cast(list[dict[str, object]], payload.get("episodes", []))
    fixtures: list[BenchmarkEpisodeFixture] = []

    for episode in episodes:
        object_payload = cast(dict[str, object], episode["object_fixture"])
        perturbations_payload = cast(list[dict[str, object]], episode.get("perturbations", []))
        fixtures.append(
            BenchmarkEpisodeFixture(
                episode_id=str(episode["episode_id"]),
                split=cast(TransferSplit, episode["split"]),
                perturbation_script_id=str(episode["perturbation_script_id"]),
                nominal_grip=float(episode["nominal_grip"]),
                steps=int(episode["steps"]),
                dt_us=int(episode["dt_us"]),
                object_fixture=BenchmarkObjectFixture(
                    object_id=str(object_payload["object_id"]),
                    family=str(object_payload["family"]),
                    geometry_class=str(object_payload["geometry_class"]),
                    size_bucket=str(object_payload["size_bucket"]),
                    nominal_mass_bucket=str(object_payload["nominal_mass_bucket"]),
                    friction_bucket=str(object_payload["friction_bucket"]),
                    compliance_bucket=str(object_payload["compliance_bucket"]),
                    material_hint=int(object_payload["material_hint"]),
                ),
                perturbations=tuple(
                    PerturbationEvent(
                        disturbance_type=str(item["disturbance_type"]),
                        direction=str(item["direction"]),
                        amplitude=float(item["amplitude"]),
                        start_step=int(item["start_step"]),
                        duration_steps=int(item["duration_steps"]),
                    )
                    for item in perturbations_payload
                ),
            )
        )

    return fixtures


class ComparativeBenchmarkHarness:
    """Run the same grasp-stabilization task under four feedback conditions."""

    benchmark_version: str = "comparative_grasp_benchmark.v1"

    def __init__(self, *, model_seed: int = 7) -> None:
        self._semantic_runtime = TraceReplayHarness(model_seed=model_seed)

    def run(self, fixtures: list[BenchmarkEpisodeFixture]) -> dict[str, object]:
        episode_results: list[dict[str, object]] = []
        for condition in CONDITIONS:
            for fixture in fixtures:
                episode_results.append(self._run_episode(condition, fixture))

        return {
            "benchmark_version": self.benchmark_version,
            "conditions": list(CONDITIONS),
            "episode_count": len(fixtures),
            "episode_results": episode_results,
            "condition_summaries": {
                condition: self._summarize_condition(condition, episode_results)
                for condition in CONDITIONS
            },
        }

    def run_optional_sidecar_experiment(
        self,
        fixtures: list[BenchmarkEpisodeFixture],
    ) -> dict[str, object]:
        baseline_adapter = self._benchmark_ingress_adapter(fixtures=fixtures)
        sidecar_adapter = self._benchmark_ingress_adapter(
            fixtures=fixtures,
            sidecar=HeuristicSparseSensorIngressSidecar(),
        )
        episode_results = [
            self._run_ingress_variant_episode(
                fixture,
                variant="deterministic-ingress",
                adapter=baseline_adapter,
            )
            for fixture in fixtures
        ]
        episode_results.extend(
            self._run_ingress_variant_episode(
                fixture,
                variant="heuristic-sidecar",
                adapter=sidecar_adapter,
            )
            for fixture in fixtures
        )

        variant_summaries = {
            variant: self._summarize_ingress_variant(variant, episode_results)
            for variant in INGRESS_EXPERIMENT_VARIANTS
        }
        return {
            "benchmark_version": self.benchmark_version,
            "controller_condition": "semantics",
            "variants": list(INGRESS_EXPERIMENT_VARIANTS),
            "episode_count": len(fixtures),
            "experiment_policy": {
                "default_state": "disabled",
                "promotion_rule": (
                    "Keep the sidecar opt-in until manual review shows measurable benchmark value "
                    "without weakening provenance or semantic-boundary discipline."
                ),
                "benchmark_caveat": (
                    "Comparative results still use per-frame semantic inference inside the existing harness; "
                    "they do not prove longer-horizon temporal semantic benefits."
                ),
            },
            "episode_results": episode_results,
            "variant_summaries": variant_summaries,
            "paired_deltas": self._ingress_variant_deltas(variant_summaries),
        }

    def _run_episode(
        self,
        condition: BenchmarkCondition,
        fixture: BenchmarkEpisodeFixture,
    ) -> dict[str, object]:
        controller = MinimalGraspStabilizationController()
        controller.reset(nominal_grip=fixture.nominal_grip)
        feature_extractor = FeatureExtractorV2()
        semantic_adapter = SemanticObservationAdapter()
        self._semantic_runtime.reset()

        state = _PlantState(
            grip_command=fixture.nominal_grip,
            previous_grip_command=fixture.nominal_grip,
        )
        stable_slip_threshold = 0.2
        hold_envelope = 0.22
        peak_slip = 0.0
        grip_effort_integral = 0.0
        contact_loss_count = 0
        contact_loss_duration_us = 0
        recovery_latency_us: int | None = None
        failure_reason = "completed"
        perturbation_started_at: int | None = None

        for step_index in range(fixture.steps):
            timestamp_us = (step_index + 1) * fixture.dt_us
            disturbance = self._disturbance_for_step(fixture, step_index)
            patch = self._build_patch(fixture, state, disturbance, timestamp_us)
            feedback = self._feedback_for_condition(
                condition=condition,
                fixture=fixture,
                patch=patch,
                feature_extractor=feature_extractor,
                semantic_adapter=semantic_adapter,
            )
            action = controller.step(feedback)

            next_state = self._advance_plant(
                fixture=fixture,
                state=state,
                disturbance=disturbance,
                action_grip=action.grip_command,
            )

            if state.contact_present and not next_state.contact_present:
                contact_loss_count += 1
            if not next_state.contact_present:
                contact_loss_duration_us += fixture.dt_us
            if disturbance.active and perturbation_started_at is None:
                perturbation_started_at = timestamp_us
            if (
                perturbation_started_at is not None
                and recovery_latency_us is None
                and not disturbance.active
                and next_state.contact_present
                and next_state.slip_level <= stable_slip_threshold
                and next_state.pose_error <= hold_envelope
                and action.grip_command <= state.grip_command + 0.02
            ):
                recovery_latency_us = timestamp_us - perturbation_started_at

            peak_slip = max(peak_slip, next_state.slip_level)
            grip_effort_integral += action.grip_command * (fixture.dt_us / 1_000_000.0)

            if next_state.dropped:
                failure_reason = "drop"
                state = next_state
                break

            if action.saturated and next_state.slip_level > 0.8:
                failure_reason = "controller_saturation"
            state = next_state

        success = bool(
            not state.dropped
            and state.contact_present
            and state.pose_error <= hold_envelope
            and state.slip_level <= stable_slip_threshold
        )
        if not success and failure_reason == "completed":
            failure_reason = "failed_post_perturbation_hold"

        return {
            "benchmark_version": self.benchmark_version,
            "episode_id": fixture.episode_id,
            "object_family": fixture.object_fixture.family,
            "object_id": fixture.object_fixture.object_id,
            "geometry_class": fixture.object_fixture.geometry_class,
            "size_bucket": fixture.object_fixture.size_bucket,
            "nominal_mass_bucket": fixture.object_fixture.nominal_mass_bucket,
            "friction_bucket": fixture.object_fixture.friction_bucket,
            "compliance_bucket": fixture.object_fixture.compliance_bucket,
            "perturbation_script_id": fixture.perturbation_script_id,
            "transfer_split": fixture.split,
            "controller_condition": condition,
            "success": success,
            "recovery_latency_us": recovery_latency_us,
            "peak_slip_excursion": round(peak_slip, 6),
            "final_pose_error": round(state.pose_error, 6),
            "grip_effort_integral": round(grip_effort_integral, 6),
            "contact_loss_count": contact_loss_count,
            "contact_loss_duration_us": contact_loss_duration_us,
            "observation_latency_mean_us": _LATENCY_US[condition],
            "observation_latency_max_us": _LATENCY_US[condition],
            "notes": failure_reason,
        }

    def _build_patch(
        self,
        fixture: BenchmarkEpisodeFixture,
        state: _PlantState,
        disturbance: _DisturbanceState,
        timestamp_us: int,
    ) -> ContactPatch:
        if not state.contact_present:
            return ContactPatch(
                body_part_id=10,
                force_normal=0.0,
                force_shear=(0.0, 0.0),
                velocity=(0.0, 0.0, 0.0),
                contact_area=0.0,
                material_hint=fixture.object_fixture.material_hint,
                timestamp_us=timestamp_us,
            )

        normal_force = max(0.0, 0.18 + (state.grip_command * 1.7) - (_COMPLIANCE_FACTOR[fixture.object_fixture.compliance_bucket] * 0.35))
        shear_scale = state.slip_level * (0.14 + disturbance.tangential * 0.18 + disturbance.rotational * 0.1)
        direction_x, direction_y = disturbance.direction
        return ContactPatch(
            body_part_id=10,
            force_normal=round(normal_force, 6),
            force_shear=(round(shear_scale * direction_x, 6), round(shear_scale * direction_y, 6)),
            velocity=(
                round(state.slip_level * 0.028 * direction_x, 6),
                round(state.slip_level * 0.028 * direction_y, 6),
                0.0,
            ),
            contact_area=round(0.00006 + max(0.0, state.grip_command - 0.1) * 0.00005, 8),
            material_hint=fixture.object_fixture.material_hint,
            timestamp_us=timestamp_us,
        )

    def _feedback_for_condition(
        self,
        *,
        condition: BenchmarkCondition,
        fixture: BenchmarkEpisodeFixture,
        patch: ContactPatch,
        feature_extractor: FeatureExtractorV2,
        semantic_adapter: SemanticObservationAdapter,
        ingress_metadata: dict[str, object] | None = None,
    ) -> ControllerFeedback:
        if condition == "no-feedback":
            return ControllerFeedback(
                condition=condition,
                observation_latency_us=0,
                contact_present=True,
                grip_load=fixture.nominal_grip,
                slip_indicator=0.0,
                deformation_risk=0.0,
                confidence=0.0,
            )

        if condition == "raw-contact":
            shear_magnitude = (patch.force_shear[0] ** 2 + patch.force_shear[1] ** 2) ** 0.5
            slip_speed = ((patch.velocity[0] ** 2 + patch.velocity[1] ** 2) ** 0.5) * 1000.0
            slip_indicator = _clamp((shear_magnitude * 4.0) + (slip_speed / 40.0), 0.0, 1.0)
            grip_load = _clamp(patch.force_normal / 1.9, 0.0, 1.0)
            deformation_risk = self._deformation_risk(fixture, grip_load)
            return ControllerFeedback(
                condition=condition,
                observation_latency_us=_LATENCY_US[condition],
                contact_present=patch.force_normal > 0.01,
                grip_load=grip_load,
                slip_indicator=slip_indicator,
                deformation_risk=deformation_risk,
                confidence=0.58,
            )

        if condition == "feature-vector":
            features = feature_extractor.extract(patch)
            grip_load = _clamp(float(features[0]) / 1.9, 0.0, 1.0)
            slip_indicator = _clamp((float(features[3]) / 35.0) + max(0.0, float(features[2])) * 0.12, 0.0, 1.0)
            deformation_risk = self._deformation_risk(fixture, grip_load)
            return ControllerFeedback(
                condition=condition,
                observation_latency_us=_LATENCY_US[condition],
                contact_present=bool(features[8] or features[9] or features[10] or features[11] or grip_load > 0.05),
                grip_load=grip_load,
                slip_indicator=slip_indicator,
                deformation_risk=deformation_risk,
                confidence=0.74,
            )

        self._semantic_runtime.renderer.reset()
        filtered_contacts = self._semantic_runtime.router.route([patch])
        if filtered_contacts:
            sensation = self._semantic_runtime.renderer.render(filtered_contacts)[patch.body_part_id]
        else:
            sensation = self._empty_sensation(timestamp_us=patch.timestamp_us, body_part_id=patch.body_part_id)
        observation = semantic_adapter.adapt(
            sensation,
            ObservationMetadata(
                observation_timestamp_us=patch.timestamp_us + _LATENCY_US[condition],
                provenance_source="replay",
                ingress_confidence=float((ingress_metadata or {}).get("overall_confidence", 0.96)),
                freshness_confidence=1.0 if ingress_metadata is not None else 0.92,
                calibration_version=str((ingress_metadata or {}).get("calibration_version", "benchmark.v1")),
                defaults_applied=tuple(cast(list[str], (ingress_metadata or {}).get("defaults_applied", []))),
                normalization_mode=str((ingress_metadata or {}).get("normalization_mode", "measured")),
            ),
        )
        deformation_risk = self._deformation_risk(fixture, observation.pressure_magnitude)
        return ControllerFeedback(
            condition=condition,
            observation_latency_us=observation.observation_latency_us,
            contact_present=observation.contact_present,
            grip_load=observation.pressure_magnitude,
            slip_indicator=observation.slip_risk,
            deformation_risk=deformation_risk,
            confidence=observation.semantic_confidence,
        )

    @staticmethod
    def _empty_sensation(*, timestamp_us: int, body_part_id: int) -> SensationParams:
        return SensationParams(
            impact_intensity=0.0,
            impact_sharpness=0.0,
            impact_trigger=False,
            resonance_intensity=0.0,
            resonance_brightness=0.0,
            resonance_sustain=0.0,
            texture_roughness=0.0,
            texture_density=0.0,
            texture_depth=0.0,
            slip_speed=0.0,
            slip_direction=(0.0, 0.0),
            slip_grip=0.0,
            pressure_magnitude=0.0,
            pressure_spread=0.0,
            body_part_id=body_part_id,
            timestamp_us=timestamp_us,
        )

    @staticmethod
    def _deformation_risk(fixture: BenchmarkEpisodeFixture, grip_load: float) -> float:
        threshold = {
            "rigid": 0.95,
            "semi-compliant": 0.72,
            "compliant": 0.58,
        }[fixture.object_fixture.compliance_bucket]
        return _clamp((grip_load - threshold) / 0.25, 0.0, 1.0)

    def _advance_plant(
        self,
        *,
        fixture: BenchmarkEpisodeFixture,
        state: _PlantState,
        disturbance: _DisturbanceState,
        action_grip: float,
    ) -> _PlantState:
        required_grip = fixture.nominal_grip + _FRICTION_FACTOR[fixture.object_fixture.friction_bucket] + disturbance.total * 0.42
        grip_margin = action_grip - required_grip
        slip_growth = disturbance.total * 0.78 + max(0.0, -grip_margin) * 1.05 + _FRICTION_FACTOR[fixture.object_fixture.friction_bucket] * 0.2
        slip_recovery = max(0.0, grip_margin) * (0.95 - _COMPLIANCE_FACTOR[fixture.object_fixture.compliance_bucket])
        slip_level = _clamp((state.slip_level * 0.46) + slip_growth - slip_recovery, 0.0, 1.4)
        pose_error = _clamp(
            (state.pose_error * 0.52) + (slip_level * 0.32) + (disturbance.rotational * 0.18) + (disturbance.vertical * 0.1) - max(0.0, grip_margin) * 0.14,
            0.0,
            1.4,
        )
        contact_present = action_grip > 0.08 and slip_level < 1.18
        saturated_steps = state.saturated_steps + 1 if action_grip >= 0.999 else 0
        dropped = bool(
            not contact_present
            or slip_level > 1.12
            or pose_error > 1.02
            or (saturated_steps >= 3 and slip_level > 0.82)
        )
        return _PlantState(
            grip_command=action_grip,
            previous_grip_command=state.grip_command,
            slip_level=slip_level,
            pose_error=pose_error,
            contact_present=contact_present and not dropped,
            dropped=dropped,
            saturated_steps=saturated_steps,
        )

    @staticmethod
    def _disturbance_for_step(
        fixture: BenchmarkEpisodeFixture,
        step_index: int,
    ) -> _DisturbanceState:
        tangential = 0.0
        rotational = 0.0
        vertical = 0.0
        direction_x = 0.0
        direction_y = 0.0
        active = False

        for event in fixture.perturbations:
            if event.start_step <= step_index < event.start_step + event.duration_steps:
                active = True
                dx, dy = _vector_from_direction(event.direction)
                direction_x += dx * event.amplitude
                direction_y += dy * event.amplitude
                if event.disturbance_type == "translation":
                    tangential += event.amplitude
                elif event.disturbance_type == "rotation":
                    rotational += event.amplitude
                elif event.disturbance_type == "vertical":
                    vertical += event.amplitude

        direction_norm = max(1e-6, (direction_x**2 + direction_y**2) ** 0.5)
        return _DisturbanceState(
            total=tangential + rotational + vertical,
            tangential=tangential,
            rotational=rotational,
            vertical=vertical,
            direction=(direction_x / direction_norm, direction_y / direction_norm),
            active=active,
        )

    def _summarize_condition(
        self,
        condition: BenchmarkCondition,
        episode_results: list[dict[str, object]],
    ) -> dict[str, object]:
        scoped = [result for result in episode_results if result["controller_condition"] == condition]
        return self._summarize_episode_group(scoped)

    def _summarize_episode_group(
        self,
        scoped: list[dict[str, object]],
    ) -> dict[str, object]:
        recoveries = [int(result["recovery_latency_us"]) for result in scoped if result["recovery_latency_us"] is not None]
        successes = [bool(result["success"]) for result in scoped]
        seen = [result for result in scoped if result["transfer_split"] == "seen"]
        unseen = [result for result in scoped if result["transfer_split"] == "unseen"]
        seen_recoveries = [int(result["recovery_latency_us"]) for result in seen if result["recovery_latency_us"] is not None]
        unseen_recoveries = [int(result["recovery_latency_us"]) for result in unseen if result["recovery_latency_us"] is not None]

        seen_success_rate = sum(bool(result["success"]) for result in seen) / len(seen)
        unseen_success_rate = sum(bool(result["success"]) for result in unseen) / len(unseen)
        median_recovery = median(recoveries) if recoveries else None
        seen_median = median(seen_recoveries) if seen_recoveries else None
        unseen_median = median(unseen_recoveries) if unseen_recoveries else None

        return {
            "episode_count": len(scoped),
            "control_performance": {
                "success_rate": round(sum(successes) / len(successes), 6),
                "mean_peak_slip_excursion": round(sum(float(result["peak_slip_excursion"]) for result in scoped) / len(scoped), 6),
                "mean_final_pose_error": round(sum(float(result["final_pose_error"]) for result in scoped) / len(scoped), 6),
                "mean_grip_effort_integral": round(sum(float(result["grip_effort_integral"]) for result in scoped) / len(scoped), 6),
                "mean_contact_loss_count": round(sum(int(result["contact_loss_count"]) for result in scoped) / len(scoped), 6),
            },
            "recovery": {
                "median_recovery_latency_us": median_recovery,
                "p90_recovery_latency_us": _percentile(recoveries, 0.9),
                "failure_to_recover_rate": round(1.0 - (len(recoveries) / len(scoped)), 6),
            },
            "transfer": {
                "seen_success_rate": round(seen_success_rate, 6),
                "unseen_success_rate": round(unseen_success_rate, 6),
                "seen_median_recovery_latency_us": seen_median,
                "unseen_median_recovery_latency_us": unseen_median,
                "generalization_gap": round(seen_success_rate - unseen_success_rate, 6),
            },
            "latency": {
                "mean_observation_latency_us": round(sum(int(result["observation_latency_mean_us"]) for result in scoped) / len(scoped), 6),
                "max_observation_latency_us": max(int(result["observation_latency_max_us"]) for result in scoped),
            },
        }

    def _run_ingress_variant_episode(
        self,
        fixture: BenchmarkEpisodeFixture,
        *,
        variant: str,
        adapter: SparseSensorIngressAdapter,
    ) -> dict[str, object]:
        controller = MinimalGraspStabilizationController()
        controller.reset(nominal_grip=fixture.nominal_grip)
        feature_extractor = FeatureExtractorV2()
        semantic_adapter = SemanticObservationAdapter()
        self._semantic_runtime.reset()

        state = _PlantState(
            grip_command=fixture.nominal_grip,
            previous_grip_command=fixture.nominal_grip,
        )
        stable_slip_threshold = 0.2
        hold_envelope = 0.22
        peak_slip = 0.0
        grip_effort_integral = 0.0
        contact_loss_count = 0
        contact_loss_duration_us = 0
        recovery_latency_us: int | None = None
        failure_reason = "completed"
        perturbation_started_at: int | None = None
        assisted_frame_count = 0
        assisted_field_count = 0
        assisted_force_shear_count = 0
        assisted_velocity_count = 0
        sidecar_strategy: str | None = None

        for step_index in range(fixture.steps):
            timestamp_us = (step_index + 1) * fixture.dt_us
            disturbance = self._disturbance_for_step(fixture, step_index)
            dense_patch = self._build_patch(fixture, state, disturbance, timestamp_us)
            sparse_frame = self._benchmark_sparse_frame(
                fixture=fixture,
                patch=dense_patch,
                step_index=step_index,
            )
            ingress_frame = self._benchmark_ingress_output(adapter=adapter, frame=sparse_frame)
            patch = ingress_frame.patch if ingress_frame is not None else self._empty_patch(fixture, timestamp_us)

            if ingress_frame is not None:
                sidecar = ingress_frame.metadata.sidecar
                sidecar_strategy = sidecar.strategy_id or sidecar_strategy
                if sidecar.used:
                    assisted_frame_count += 1
                    assisted_field_count += len(sidecar.assisted_fields)
                    assisted_force_shear_count += int("force_shear" in sidecar.assisted_fields)
                    assisted_velocity_count += int("velocity" in sidecar.assisted_fields)

            feedback = self._feedback_for_condition(
                condition="semantics",
                fixture=fixture,
                patch=patch,
                feature_extractor=feature_extractor,
                semantic_adapter=semantic_adapter,
                ingress_metadata=None if ingress_frame is None else ingress_frame.metadata.to_dict(),
            )
            action = controller.step(feedback)

            next_state = self._advance_plant(
                fixture=fixture,
                state=state,
                disturbance=disturbance,
                action_grip=action.grip_command,
            )

            if state.contact_present and not next_state.contact_present:
                contact_loss_count += 1
            if not next_state.contact_present:
                contact_loss_duration_us += fixture.dt_us
            if disturbance.active and perturbation_started_at is None:
                perturbation_started_at = timestamp_us
            if (
                perturbation_started_at is not None
                and recovery_latency_us is None
                and not disturbance.active
                and next_state.contact_present
                and next_state.slip_level <= stable_slip_threshold
                and next_state.pose_error <= hold_envelope
                and action.grip_command <= state.grip_command + 0.02
            ):
                recovery_latency_us = timestamp_us - perturbation_started_at

            peak_slip = max(peak_slip, next_state.slip_level)
            grip_effort_integral += action.grip_command * (fixture.dt_us / 1_000_000.0)

            if next_state.dropped:
                failure_reason = "drop"
                state = next_state
                break

            if action.saturated and next_state.slip_level > 0.8:
                failure_reason = "controller_saturation"
            state = next_state

        success = bool(
            not state.dropped
            and state.contact_present
            and state.pose_error <= hold_envelope
            and state.slip_level <= stable_slip_threshold
        )
        if not success and failure_reason == "completed":
            failure_reason = "failed_post_perturbation_hold"

        return {
            "benchmark_version": self.benchmark_version,
            "episode_id": fixture.episode_id,
            "object_family": fixture.object_fixture.family,
            "object_id": fixture.object_fixture.object_id,
            "geometry_class": fixture.object_fixture.geometry_class,
            "size_bucket": fixture.object_fixture.size_bucket,
            "nominal_mass_bucket": fixture.object_fixture.nominal_mass_bucket,
            "friction_bucket": fixture.object_fixture.friction_bucket,
            "compliance_bucket": fixture.object_fixture.compliance_bucket,
            "perturbation_script_id": fixture.perturbation_script_id,
            "transfer_split": fixture.split,
            "controller_condition": "semantics",
            "ingress_variant": variant,
            "sidecar_enabled": variant == "heuristic-sidecar",
            "sidecar_strategy": sidecar_strategy,
            "success": success,
            "recovery_latency_us": recovery_latency_us,
            "peak_slip_excursion": round(peak_slip, 6),
            "final_pose_error": round(state.pose_error, 6),
            "grip_effort_integral": round(grip_effort_integral, 6),
            "contact_loss_count": contact_loss_count,
            "contact_loss_duration_us": contact_loss_duration_us,
            "observation_latency_mean_us": _LATENCY_US["semantics"],
            "observation_latency_max_us": _LATENCY_US["semantics"],
            "assisted_frame_count": assisted_frame_count,
            "assisted_field_count": assisted_field_count,
            "assisted_force_shear_count": assisted_force_shear_count,
            "assisted_velocity_count": assisted_velocity_count,
            "notes": failure_reason,
        }

    @staticmethod
    def _benchmark_sparse_frame(
        *,
        fixture: BenchmarkEpisodeFixture,
        patch: ContactPatch,
        step_index: int,
    ) -> SparseSensorFrame:
        include_shear = step_index % 2 == 0
        include_velocity = step_index % 2 == 1
        tangential_force = None
        if include_shear and math.hypot(*patch.force_shear) > 0.0:
            tangential_force = patch.force_shear

        surface_velocities: dict[str, tuple[float, float, float]] = {}
        if include_velocity and math.hypot(patch.velocity[0], patch.velocity[1]) > 0.0:
            surface_velocities["benchmark_digit_pad"] = patch.velocity

        tactile: tuple[SparseTaxelReading, ...] = ()
        if patch.force_normal > 0.0:
            tactile = (
                SparseTaxelReading(
                    taxel_id="benchmark_taxel",
                    raw_value=patch.force_normal,
                    tangential_force_n=tangential_force,
                ),
            )

        return SparseSensorFrame(
            sequence_id=step_index + 1,
            source_timestamp_us=patch.timestamp_us,
            ingress_timestamp_us=patch.timestamp_us,
            tactile=tactile,
            proprio=ProprioFrame(surface_velocities_m_s=surface_velocities),
            normalization_mode="aggregated",
            object_id=fixture.object_fixture.object_id,
        )

    @staticmethod
    def _benchmark_ingress_output(
        *,
        adapter: SparseSensorIngressAdapter,
        frame: SparseSensorFrame,
    ) -> IngressFrame | None:
        outputs = adapter.adapt(frame)
        if not outputs:
            return None
        return outputs[0]

    @staticmethod
    def _benchmark_ingress_adapter(
        *,
        fixtures: list[BenchmarkEpisodeFixture],
        sidecar: HeuristicSparseSensorIngressSidecar | None = None,
    ) -> SparseSensorIngressAdapter:
        material_registry = {
            fixture.object_fixture.object_id: fixture.object_fixture.material_hint
            for fixture in fixtures
        }
        embodiment = EmbodimentConfig(
            calibration_version="benchmark_ingress.v1",
            surfaces={
                "benchmark_digit_pad": SurfaceConfig(
                    surface_id="benchmark_digit_pad",
                    body_part_id=10,
                    fallback_body_part_id=10,
                    robot_link_name="benchmark_digit_link",
                    source_frame_id="benchmark_digit_contact",
                    taxel_ids=("benchmark_taxel",),
                )
            },
            taxels={
                "benchmark_taxel": TaxelConfig(
                    taxel_id="benchmark_taxel",
                    surface_id="benchmark_digit_pad",
                    footprint_area_m2=0.00008,
                    deadzone=0.01,
                )
            },
            material_registry=material_registry,
        )
        return SparseSensorIngressAdapter(embodiment, sidecar=sidecar)

    @staticmethod
    def _empty_patch(
        fixture: BenchmarkEpisodeFixture,
        timestamp_us: int,
    ) -> ContactPatch:
        return ContactPatch(
            body_part_id=10,
            force_normal=0.0,
            force_shear=(0.0, 0.0),
            velocity=(0.0, 0.0, 0.0),
            contact_area=0.0,
            material_hint=fixture.object_fixture.material_hint,
            timestamp_us=timestamp_us,
        )

    def _summarize_ingress_variant(
        self,
        variant: str,
        episode_results: list[dict[str, object]],
    ) -> dict[str, object]:
        scoped = [result for result in episode_results if result["ingress_variant"] == variant]
        summary = self._summarize_episode_group(scoped)
        summary["ingress_sidecar"] = {
            "enabled": bool(scoped and scoped[0]["sidecar_enabled"]),
            "strategy_id": next(
                (cast(str, result["sidecar_strategy"]) for result in scoped if result["sidecar_strategy"]),
                None,
            ),
            "mean_assisted_frame_count": round(sum(int(result["assisted_frame_count"]) for result in scoped) / len(scoped), 6),
            "mean_assisted_field_count": round(sum(int(result["assisted_field_count"]) for result in scoped) / len(scoped), 6),
            "mean_assisted_force_shear_count": round(sum(int(result["assisted_force_shear_count"]) for result in scoped) / len(scoped), 6),
            "mean_assisted_velocity_count": round(sum(int(result["assisted_velocity_count"]) for result in scoped) / len(scoped), 6),
        }
        return summary

    @staticmethod
    def _ingress_variant_deltas(
        variant_summaries: dict[str, dict[str, object]],
    ) -> dict[str, object]:
        baseline = variant_summaries["deterministic-ingress"]
        sidecar = variant_summaries["heuristic-sidecar"]
        baseline_control = cast(dict[str, object], baseline["control_performance"])
        sidecar_control = cast(dict[str, object], sidecar["control_performance"])
        baseline_recovery = cast(dict[str, object], baseline["recovery"])
        sidecar_recovery = cast(dict[str, object], sidecar["recovery"])
        baseline_sidecar = cast(dict[str, object], baseline["ingress_sidecar"])
        sidecar_sidecar = cast(dict[str, object], sidecar["ingress_sidecar"])
        return {
            "control_performance": {
                "success_rate_delta": round(float(sidecar_control["success_rate"]) - float(baseline_control["success_rate"]), 6),
                "mean_peak_slip_excursion_delta": round(float(sidecar_control["mean_peak_slip_excursion"]) - float(baseline_control["mean_peak_slip_excursion"]), 6),
            },
            "recovery": {
                "failure_to_recover_rate_delta": round(float(sidecar_recovery["failure_to_recover_rate"]) - float(baseline_recovery["failure_to_recover_rate"]), 6),
            },
            "ingress_sidecar": {
                "mean_assisted_frame_count_delta": round(float(sidecar_sidecar["mean_assisted_frame_count"]) - float(baseline_sidecar["mean_assisted_frame_count"]), 6),
                "mean_assisted_field_count_delta": round(float(sidecar_sidecar["mean_assisted_field_count"]) - float(baseline_sidecar["mean_assisted_field_count"]), 6),
            },
        }


__all__ = [
    "CONDITIONS",
    "BenchmarkEpisodeFixture",
    "BenchmarkObjectFixture",
    "ComparativeBenchmarkHarness",
    "PerturbationEvent",
    "load_benchmark_fixture",
]
