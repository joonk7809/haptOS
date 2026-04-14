from __future__ import annotations

# pyright: reportAttributeAccessIssue=false, reportMissingImports=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportAny=false, reportExplicitAny=false, reportInvalidStringEscapeSequence=false, reportUnusedCallResult=false

import json
from pathlib import Path
from typing import Any, cast

import pytest

from src.core.schemas import SensationParams
from src.robotics import ObservationMetadata, SemanticObservationAdapter
from src.robotics.controller_observation_adapter import (
    ControllerObservationV1,
    MIN_DT_US,
    NormalizationMode,
    ProvenanceSource,
)


FIXTURES_DIR = Path(__file__).parent / "fixtures"
CASES = cast(dict[str, Any], json.loads((FIXTURES_DIR / "controller_observation_cases.json").read_text()))["cases"]
FORBIDDEN_KEYS = {
    "joint_targets",
    "torque_targets",
    "gripper_delta",
    "impedance_command",
    "reward",
    "advantage",
    "cost_to_go",
    "policy_state",
    "rnn_hidden",
    "critic_value",
    "q_value",
    "force_history",
    "phase_impact",
    "phase_hold",
    "phase_slip",
    "phase_release",
    "translator_state",
    "driver_queue_depth",
    "actuator_feedback",
}


def _sensation(payload: dict[str, Any]) -> SensationParams:
    slip_direction = cast(list[float], payload["slip_direction"])
    return SensationParams(
        impact_intensity=float(payload["impact_intensity"]),
        impact_sharpness=float(payload["impact_sharpness"]),
        impact_trigger=bool(payload["impact_trigger"]),
        resonance_intensity=float(payload["resonance_intensity"]),
        resonance_brightness=float(payload["resonance_brightness"]),
        resonance_sustain=float(payload["resonance_sustain"]),
        texture_roughness=float(payload["texture_roughness"]),
        texture_density=float(payload["texture_density"]),
        texture_depth=float(payload["texture_depth"]),
        slip_speed=float(payload["slip_speed"]),
        slip_direction=(float(slip_direction[0]), float(slip_direction[1])),
        slip_grip=float(payload["slip_grip"]),
        pressure_magnitude=float(payload["pressure_magnitude"]),
        pressure_spread=float(payload["pressure_spread"]),
        body_part_id=int(payload["body_part_id"]),
        timestamp_us=int(payload["timestamp_us"]),
    )


def _metadata(payload: dict[str, Any]) -> ObservationMetadata:
    return ObservationMetadata(
        observation_timestamp_us=int(payload["observation_timestamp_us"]),
        provenance_source=cast(ProvenanceSource, payload["provenance_source"]),
        ingress_confidence=float(payload["ingress_confidence"]),
        freshness_confidence=float(payload["freshness_confidence"]),
        calibration_version=str(payload["calibration_version"]),
        defaults_applied=tuple(cast(list[str], payload["defaults_applied"])),
        normalization_mode=cast(NormalizationMode, payload["normalization_mode"]),
    )


def _normalized(observation: ControllerObservationV1) -> dict[str, object]:
    data = observation.to_dict()
    for key, value in list(data.items()):
        if isinstance(value, float):
            data[key] = round(value, 6)
    data["defaults_applied"] = list(cast(tuple[str, ...], data["defaults_applied"]))
    return data


def test_controller_observation_adapter_matches_contract_fixtures():
    adapter = SemanticObservationAdapter()

    for case in cast(list[dict[str, Any]], CASES):
        adapter.reset()
        for step in cast(list[dict[str, Any]], case["sequence"]):
            observation = adapter.adapt(
                _sensation(cast(dict[str, Any], step["sensation"])),
                _metadata(cast(dict[str, Any], step["metadata"])),
            )
            assert _normalized(observation) == cast(dict[str, Any], step["expected"])


def test_controller_observation_adapter_is_deterministic_and_body_local():
    adapter = SemanticObservationAdapter()
    sensation_a0 = _sensation(
        {
            "impact_intensity": 0.0,
            "impact_sharpness": 0.0,
            "impact_trigger": False,
            "resonance_intensity": 0.1,
            "resonance_brightness": 0.1,
            "resonance_sustain": 0.1,
            "texture_roughness": 0.0,
            "texture_density": 0.0,
            "texture_depth": 0.1,
            "slip_speed": 0.0,
            "slip_direction": [0.0, 0.0],
            "slip_grip": 0.0,
            "pressure_magnitude": 0.2,
            "pressure_spread": 0.1,
            "body_part_id": 10,
            "timestamp_us": 1_000,
        }
    )
    sensation_b0 = _sensation(
        {
            "impact_intensity": 0.0,
            "impact_sharpness": 0.0,
            "impact_trigger": False,
            "resonance_intensity": 0.0,
            "resonance_brightness": 0.0,
            "resonance_sustain": 0.0,
            "texture_roughness": 0.0,
            "texture_density": 0.0,
            "texture_depth": 0.0,
            "slip_speed": 0.0,
            "slip_direction": [0.0, 0.0],
            "slip_grip": 0.0,
            "pressure_magnitude": 0.0,
            "pressure_spread": 0.0,
            "body_part_id": 3,
            "timestamp_us": 1_100,
        }
    )
    sensation_a1 = _sensation(
        {
            "impact_intensity": 0.0,
            "impact_sharpness": 0.0,
            "impact_trigger": False,
            "resonance_intensity": 0.0,
            "resonance_brightness": 0.0,
            "resonance_sustain": 0.0,
            "texture_roughness": 0.0,
            "texture_density": 0.0,
            "texture_depth": 0.0,
            "slip_speed": 0.0,
            "slip_direction": [0.0, 0.0],
            "slip_grip": 0.0,
            "pressure_magnitude": 0.4,
            "pressure_spread": 0.1,
            "body_part_id": 10,
            "timestamp_us": 1_600,
        }
    )
    metadata = _metadata(
        {
            "observation_timestamp_us": 2_000,
            "provenance_source": "sensed",
            "ingress_confidence": 0.9,
            "freshness_confidence": 0.95,
            "calibration_version": "fixture.v1",
            "defaults_applied": [],
            "normalization_mode": "measured",
        }
    )

    first_run = [
        _normalized(adapter.adapt(sensation_a0, metadata)),
        _normalized(adapter.adapt(sensation_b0, metadata)),
        _normalized(adapter.adapt(sensation_a1, metadata)),
    ]

    adapter.reset()
    second_run = [
        _normalized(adapter.adapt(sensation_a0, metadata)),
        _normalized(adapter.adapt(sensation_b0, metadata)),
        _normalized(adapter.adapt(sensation_a1, metadata)),
    ]

    assert first_run == second_run
    assert first_run[1]["contact_transition"] == "none"
    assert first_run[2]["contact_transition"] == "stay"
    assert first_run[2]["load_rate_per_s"] == 200.0


def test_controller_observation_adapter_bounds_outputs_and_avoids_action_leakage():
    adapter = SemanticObservationAdapter()
    observation = adapter.adapt(
        _sensation(
            {
                "impact_intensity": 0.0,
                "impact_sharpness": 0.0,
                "impact_trigger": False,
                "resonance_intensity": 0.0,
                "resonance_brightness": 0.0,
                "resonance_sustain": 0.0,
                "texture_roughness": 0.0,
                "texture_density": 0.0,
                "texture_depth": 0.2,
                "slip_speed": 1.0,
                "slip_direction": [-1.0, 0.0],
                "slip_grip": 1.0,
                "pressure_magnitude": 0.6,
                "pressure_spread": 0.4,
                "body_part_id": 7,
                "timestamp_us": 10_000,
            }
        ),
        _metadata(
            {
                "observation_timestamp_us": 11_500,
                "provenance_source": "simulated",
                "ingress_confidence": 1.0,
                "freshness_confidence": 0.85,
                "calibration_version": "fixture.v2",
                "defaults_applied": ["contact_area", "velocity"],
                "normalization_mode": "interpolated",
            }
        ),
    )

    data = observation.to_dict()

    assert FORBIDDEN_KEYS.isdisjoint(data.keys())
    assert 0.0 <= cast(float, data["slip_risk"]) <= 1.0
    assert 0.0 <= cast(float, data["semantic_confidence"]) <= 1.0
    assert data["slip_event"] is True
    assert data["schema_version"] == "controller_observation.v1"


def test_controller_observation_adapter_uses_minimum_dt_floor_for_load_rate():
    adapter = SemanticObservationAdapter()
    first = adapter.adapt(
        _sensation(
            {
                "impact_intensity": 0.0,
                "impact_sharpness": 0.0,
                "impact_trigger": False,
                "resonance_intensity": 0.0,
                "resonance_brightness": 0.0,
                "resonance_sustain": 0.0,
                "texture_roughness": 0.0,
                "texture_density": 0.0,
                "texture_depth": 0.1,
                "slip_speed": 0.0,
                "slip_direction": [0.0, 0.0],
                "slip_grip": 0.0,
                "pressure_magnitude": 0.2,
                "pressure_spread": 0.1,
                "body_part_id": 5,
                "timestamp_us": 100_000,
            }
        ),
        _metadata(
            {
                "observation_timestamp_us": 100_050,
                "provenance_source": "replay",
                "ingress_confidence": 1.0,
                "freshness_confidence": 1.0,
                "calibration_version": "fixture.v1",
                "defaults_applied": [],
                "normalization_mode": "held",
            }
        ),
    )
    second = adapter.adapt(
        _sensation(
            {
                "impact_intensity": 0.0,
                "impact_sharpness": 0.0,
                "impact_trigger": False,
                "resonance_intensity": 0.0,
                "resonance_brightness": 0.0,
                "resonance_sustain": 0.0,
                "texture_roughness": 0.0,
                "texture_density": 0.0,
                "texture_depth": 0.1,
                "slip_speed": 0.0,
                "slip_direction": [0.0, 0.0],
                "slip_grip": 0.0,
                "pressure_magnitude": 0.3,
                "pressure_spread": 0.1,
                "body_part_id": 5,
                "timestamp_us": 100_100,
            }
        ),
        _metadata(
            {
                "observation_timestamp_us": 100_120,
                "provenance_source": "replay",
                "ingress_confidence": 1.0,
                "freshness_confidence": 1.0,
                "calibration_version": "fixture.v1",
                "defaults_applied": [],
                "normalization_mode": "held",
            }
        ),
    )

    assert first.load_rate_per_s == 0.0
    assert second.load_rate_per_s == pytest.approx((0.3 - 0.2) / (MIN_DT_US / 1_000_000.0))
    assert second.load_trend == "increasing"


def test_controller_observation_adapter_rejects_out_of_range_metadata_confidence():
    adapter = SemanticObservationAdapter()

    with pytest.raises(ValueError, match=r"ingress_confidence must be within \[0, 1\]"):
        adapter.adapt(
            _sensation(
                {
                    "impact_intensity": 0.0,
                    "impact_sharpness": 0.0,
                    "impact_trigger": False,
                    "resonance_intensity": 0.0,
                    "resonance_brightness": 0.0,
                    "resonance_sustain": 0.0,
                    "texture_roughness": 0.0,
                    "texture_density": 0.0,
                    "texture_depth": 0.0,
                    "slip_speed": 0.0,
                    "slip_direction": [0.0, 0.0],
                    "slip_grip": 0.0,
                    "pressure_magnitude": 0.0,
                    "pressure_spread": 0.0,
                    "body_part_id": 1,
                    "timestamp_us": 0,
                }
            ),
            _metadata(
                {
                    "observation_timestamp_us": 0,
                    "provenance_source": "sensed",
                    "ingress_confidence": 1.1,
                    "freshness_confidence": 0.5,
                    "calibration_version": "fixture.v1",
                    "defaults_applied": [],
                    "normalization_mode": "measured",
                }
            ),
        )
