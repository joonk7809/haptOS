from __future__ import annotations

from typing import cast

from src.core.schemas import SensationParams
from src.robotics import DeterministicStreamingRuntime, ObservationMetadata, SemanticObservationAdapter, StreamRuntimeConfig


def _sensation(
    *,
    body_part_id: int,
    timestamp_us: int,
    pressure_magnitude: float,
) -> SensationParams:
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
        pressure_magnitude=pressure_magnitude,
        pressure_spread=0.1,
        body_part_id=body_part_id,
        timestamp_us=timestamp_us,
    )


def test_controller_observation_policy_survives_metadata_and_defaults():
    adapter = SemanticObservationAdapter()
    observation = adapter.adapt(
        _sensation(body_part_id=10, timestamp_us=100_000, pressure_magnitude=0.25),
        ObservationMetadata(
            observation_timestamp_us=100_200,
            provenance_source="sensed",
            ingress_confidence=0.9,
            freshness_confidence=0.8,
            calibration_version="robot-hand.v1",
            defaults_applied=("velocity",),
            normalization_mode="measured",
        ),
    )

    data = observation.to_dict()
    policy = cast(dict[str, object], data["policy"])

    assert data["ingress_confidence"] == 0.9
    assert data["freshness_confidence"] == 0.8
    assert policy == {
        "policy_version": "robotics_policy.v1",
        "contact_present": True,
        "contact_state": "active",
        "contact_transition": "enter",
        "provenance_source": "sensed",
        "confidence_basis": "semantic_confidence",
        "confidence_value": 0.8,
        "confidence_sources": {"ingress_confidence": 0.9, "freshness_confidence": 0.8},
        "normalization_mode": "measured",
        "defaults_applied": ["velocity"],
        "calibration_version": "robot-hand.v1",
        "aggregation_policy": "independent_per_body_part",
        "contradiction_policy": "preserve_all_inputs",
        "ownership": (
            "HAPTOS aggregates contact evidence, provenance, and deterministic contact budgeting; "
            "the downstream controller owns multimodal fusion, policy state, and action selection."
        ),
    }


def test_stream_runtime_emits_explicit_contact_loss_and_multi_finger_policy():
    runtime = DeterministicStreamingRuntime(config=StreamRuntimeConfig(max_processing_contacts=1))
    trace: dict[str, object] = {
        "trace_id": "policy_layer_trace",
        "version": "replay_contract.v1",
        "metadata": {},
        "records": [
            {
                "sequence_id": 1,
                "stage": "normalized_contact",
                "timestamp_us": 100_000,
                "data": {
                    "patch": {
                        "body_part_id": 10,
                        "force_normal": 0.8,
                        "force_shear": [0.02, 0.0],
                        "velocity": [0.001, 0.0, 0.0],
                        "contact_area": 0.0001,
                        "material_hint": 2,
                        "timestamp_us": 100_000,
                    },
                    "metadata": {
                        "overall_confidence": 0.95,
                        "field_provenance": {"force_normal": "measured"},
                        "defaults_applied": [],
                        "calibration_version": "fixture.v1",
                        "normalization_mode": "measured",
                    },
                },
            },
            {
                "sequence_id": 2,
                "stage": "normalized_contact",
                "timestamp_us": 105_000,
                "data": {
                    "patch": {
                        "body_part_id": 7,
                        "force_normal": 0.7,
                        "force_shear": [0.01, 0.0],
                        "velocity": [0.001, 0.0, 0.0],
                        "contact_area": 0.0001,
                        "material_hint": 2,
                        "timestamp_us": 105_000,
                    },
                    "metadata": {
                        "overall_confidence": 0.9,
                        "field_provenance": {"force_normal": "measured"},
                        "defaults_applied": [],
                        "calibration_version": "fixture.v1",
                        "normalization_mode": "measured",
                    },
                },
            },
            {
                "sequence_id": 3,
                "stage": "normalized_contact",
                "timestamp_us": 121_500,
                "data": {
                    "patch": {
                        "body_part_id": 3,
                        "force_normal": 0.6,
                        "force_shear": [0.01, 0.0],
                        "velocity": [0.001, 0.0, 0.0],
                        "contact_area": 0.0001,
                        "material_hint": 2,
                        "timestamp_us": 121_500,
                    },
                    "metadata": {
                        "overall_confidence": 0.88,
                        "field_provenance": {"force_normal": "measured"},
                        "defaults_applied": [],
                        "calibration_version": "fixture.v1",
                        "normalization_mode": "measured",
                    },
                },
            },
        ],
    }

    replay: dict[str, object] = runtime.replay_stream(trace)
    outputs = cast(list[dict[str, object]], replay["outputs"])
    third_tick = outputs[2]

    contact_events = cast(list[dict[str, object]], third_tick["contact_events"])
    aggregation_summary = cast(dict[str, object], third_tick["aggregation_summary"])
    rendered_contacts = cast(list[dict[str, object]], third_tick["rendered_contacts"])

    assert contact_events == [
        {
            "event": "contact_lost",
            "body_part_id": 10,
            "source_sequence_id": 1,
            "source_timestamp_us": 100_000,
            "timestamp_us": 121_500,
            "contact_present": False,
            "contact_state": "lost",
            "contact_transition": "exit",
            "field_provenance": {"force_normal": "measured"},
            "overall_confidence": 0.95,
            "defaults_applied": [],
            "calibration_version": "fixture.v1",
            "normalization_mode": "measured",
        }
    ]
    assert aggregation_summary == {
        "active_contact_count": 2,
        "selected_contact_count": 1,
        "dropped_contact_count": 1,
        "selected_body_part_ids": [7],
        "dropped_body_part_ids": [3],
        "priority_order_body_part_ids": [7, 3],
        "policy": {
            "multi_finger_policy": "independent_per_body_part",
            "contradiction_policy": "preserve_all_inputs",
            "budget_policy": "drop_lowest_priority",
            "tie_break_order": ["priority_score_desc", "body_part_id_asc", "timestamp_us_asc"],
            "ownership": (
                "HAPTOS aggregates contacts, provenance, and budgeted selection; the downstream controller "
                "owns multimodal fusion, policy state, and actions."
            ),
        },
    }

    rendered = next(contact for contact in rendered_contacts if contact["policy_decision"] == "neural")
    policy = cast(dict[str, object], rendered["policy"])
    assert policy["confidence_basis"] == "overall_confidence"
    assert policy["confidence_value"] == 0.9
    assert rendered["field_provenance"] == {"force_normal": "measured"}
    assert rendered["overall_confidence"] == 0.9
