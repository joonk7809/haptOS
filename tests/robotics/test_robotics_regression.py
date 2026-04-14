from __future__ import annotations

# pyright: reportAny=false, reportExplicitAny=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportArgumentType=false, reportIndexIssue=false, reportUnnecessaryCast=false

import json
import math
from pathlib import Path
from typing import Any, cast

import pytest

from src.core.schemas import SensationParams
from src.robotics import (
    DeterministicStreamingRuntime,
    ObservationMetadata,
    SemanticObservationAdapter,
    SparseSensorFrame,
    SparseSensorIngressAdapter,
    SparseTaxelReading,
    StreamRuntimeConfig,
    SurfaceConfig,
    TaxelConfig,
    TraceReplayHarness,
    EmbodimentConfig,
    ProprioFrame,
)


FIXTURES_DIR = Path(__file__).parent / "fixtures"
TRACE_CASES = cast(list[dict[str, Any]], json.loads((FIXTURES_DIR / "trace_cases.json").read_text())["cases"])
GOLDEN_CASES = cast(list[dict[str, Any]], json.loads((FIXTURES_DIR / "golden_outputs.json").read_text())["cases"])
CONTROLLER_CASES = cast(list[dict[str, Any]], json.loads((FIXTURES_DIR / "controller_observation_cases.json").read_text())["cases"])


def _regression_adapter() -> SparseSensorIngressAdapter:
    embodiment = EmbodimentConfig(
        calibration_version="regression.v1",
        surfaces={
            "digit_a_pad": SurfaceConfig(
                surface_id="digit_a_pad",
                body_part_id=10,
                fallback_body_part_id=10,
                robot_link_name="digit_a_link",
                source_frame_id="digit_a_contact",
                taxel_ids=("a0", "a1"),
            ),
            "digit_b_pad": SurfaceConfig(
                surface_id="digit_b_pad",
                body_part_id=None,
                fallback_body_part_id=3,
                robot_link_name="digit_b_link",
                source_frame_id="digit_b_contact",
                taxel_ids=("b0",),
            ),
        },
        taxels={
            "a0": TaxelConfig("a0", "digit_a_pad", footprint_area_m2=0.00005, deadzone=0.05),
            "a1": TaxelConfig("a1", "digit_a_pad", footprint_area_m2=0.00005, deadzone=0.05),
            "b0": TaxelConfig("b0", "digit_b_pad", footprint_area_m2=None, gain=1.0, deadzone=0.05),
        },
        material_registry={"wood_block": 2},
    )
    return SparseSensorIngressAdapter(embodiment)


def _make_frame(**overrides: Any) -> SparseSensorFrame:
    tactile = tuple(
        SparseTaxelReading(
            taxel_id=str(sample["taxel_id"]),
            raw_value=float(sample["raw_value"]),
            tangential_force_n=None if sample.get("tangential_force_n") is None else tuple(sample["tangential_force_n"]),
        )
        for sample in cast(list[dict[str, Any]], overrides.pop("tactile"))
    )
    proprio_payload = cast(dict[str, Any], overrides.pop("proprio", {}))
    return SparseSensorFrame(
        sequence_id=int(overrides.pop("sequence_id")),
        source_timestamp_us=int(overrides.pop("source_timestamp_us")),
        ingress_timestamp_us=int(overrides.pop("ingress_timestamp_us")),
        normalization_mode=str(overrides.pop("normalization_mode", "measured")),
        object_id=cast(str | None, overrides.pop("object_id", None)),
        missing_taxel_ids=tuple(cast(list[str], overrides.pop("missing_taxel_ids", []))),
        tactile=tactile,
        proprio=ProprioFrame(
            surface_velocities_m_s={
                key: _triple(value)
                for key, value in cast(dict[str, list[float]], proprio_payload.get("surface_velocities_m_s", {})).items()
            }
        ),
    )


def _triple(value: list[float]) -> tuple[float, float, float]:
    return float(value[0]), float(value[1]), float(value[2])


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
        provenance_source=cast(Any, payload["provenance_source"]),
        ingress_confidence=float(payload["ingress_confidence"]),
        freshness_confidence=float(payload["freshness_confidence"]),
        calibration_version=str(payload["calibration_version"]),
        defaults_applied=tuple(cast(list[str], payload["defaults_applied"])),
        normalization_mode=cast(Any, payload["normalization_mode"]),
    )


def test_robotics_semantic_packets_keep_canonical_header_and_size():
    trace_map = {case["case_id"]: cast(dict[str, Any], case["trace"]) for case in TRACE_CASES}
    golden_map = {case["case_id"]: cast(list[dict[str, Any]], case["replay"]["outputs"]) for case in GOLDEN_CASES}

    harness = TraceReplayHarness()
    for case_id in sorted(golden_map):
        replay = harness.replay_trace(trace_map[case_id])
        assert len(replay["outputs"]) == len(golden_map[case_id])

        for output, expected in zip(replay["outputs"], golden_map[case_id]):
            assert output["semantic_packet_hex"] == expected["semantic_packet_hex"]
            packet_hex = output["semantic_packet_hex"]
            if packet_hex is None:
                continue

            packet = bytes.fromhex(cast(str, packet_hex))
            assert len(packet) == 38
            assert packet[:2] == b"\xbbf"

            restored = SensationParams.from_bytes(packet)
            assert restored.to_bytes().hex() == packet_hex
            assert restored.body_part_id == output["body_part_id"]
            assert restored.timestamp_us == output["timestamp_us"]


def test_robotics_sparse_ingress_bounds_low_information_and_unknown_defaults():
    adapter = _regression_adapter()
    frame = _make_frame(
        sequence_id=12,
        source_timestamp_us=200000,
        ingress_timestamp_us=205000,
        normalization_mode="defaulted",
        object_id=None,
        missing_taxel_ids=["b1"],
        tactile=[
            {"taxel_id": "b0", "raw_value": 0.4, "tangential_force_n": None},
        ],
        proprio={"surface_velocities_m_s": {}},
    )

    outputs = adapter.adapt(frame, include_filtered_contact=True)
    assert len(outputs) == 1
    output = outputs[0]

    assert output.patch.body_part_id == 3
    assert math.isfinite(output.patch.force_normal)
    assert output.patch.force_normal == pytest.approx(0.4)
    assert output.patch.force_shear == (0.0, 0.0)
    assert output.patch.velocity == (0.0, 0.0, 0.0)
    assert output.patch.contact_area == 0.0
    assert output.patch.material_hint == 0
    assert output.metadata.body_part_mapping == "inferred"
    assert output.metadata.field_provenance["force_shear"] == "defaulted"
    assert output.metadata.field_provenance["velocity"] == "defaulted"
    assert output.metadata.field_provenance["contact_area"] == "defaulted"
    assert output.metadata.field_provenance["material_hint"] == "unknown"
    assert set(output.metadata.defaults_applied) == {"force_shear", "velocity", "contact_area", "material_hint"}
    assert 0.0 <= output.metadata.overall_confidence <= 1.0
    assert output.filtered_contact is not None
    assert output.filtered_contact.patch.body_part_id == 3


def test_robotics_sparse_ingress_rejects_nan_normal_force_and_sanitizes_other_nan_inputs():
    adapter = _regression_adapter()

    omitted = adapter.adapt(
        _make_frame(
            sequence_id=99,
            source_timestamp_us=300000,
            ingress_timestamp_us=300100,
            normalization_mode="measured",
            object_id="wood_block",
            tactile=[
                {"taxel_id": "a0", "raw_value": float("nan"), "tangential_force_n": [float("nan"), 0.0]},
            ],
            proprio={"surface_velocities_m_s": {"digit_a_pad": [float("nan"), 0.0, 0.0]}},
        )
    )
    assert omitted == []

    sanitized = adapter.adapt(
        _make_frame(
            sequence_id=100,
            source_timestamp_us=301000,
            ingress_timestamp_us=301500,
            normalization_mode="defaulted",
            object_id=None,
            tactile=[
                {"taxel_id": "b0", "raw_value": 0.4, "tangential_force_n": [float("nan"), 0.2]},
            ],
            proprio={"surface_velocities_m_s": {"digit_b_pad": [float("nan"), 0.0, 0.0]}},
        )
    )
    assert len(sanitized) == 1
    patch = sanitized[0].patch
    assert patch.force_normal == pytest.approx(0.4)
    assert patch.force_shear == (0.0, 0.0)
    assert patch.velocity == (0.0, 0.0, 0.0)
    assert patch.contact_area == 0.0
    assert all(math.isfinite(value) for value in (patch.force_normal, patch.contact_area, *patch.force_shear, *patch.velocity))


def test_robotics_stream_runtime_emits_explicit_contact_loss_and_remains_deterministic():
    trace = {
        "trace_id": "regression_contact_loss",
        "version": "replay_contract.v1",
        "metadata": {"controller_condition": "semantics", "environment": "replay"},
        "records": [
            {
                "sequence_id": 1,
                "stage": "normalized_contact",
                "timestamp_us": 100000,
                "data": {
                    "patch": {
                        "body_part_id": 10,
                        "force_normal": 0.8,
                        "force_shear": [0.02, 0.0],
                        "velocity": [0.001, 0.0, 0.0],
                        "contact_area": 0.00009,
                        "material_hint": 3,
                        "timestamp_us": 100000,
                    },
                    "metadata": {"normalization_mode": "measured"},
                },
            },
            {
                "sequence_id": 2,
                "stage": "normalized_contact",
                "timestamp_us": 121000,
                "data": {
                    "patch": {
                        "body_part_id": 7,
                        "force_normal": 0.2,
                        "force_shear": [0.0, 0.0],
                        "velocity": [0.0, 0.0, 0.0],
                        "contact_area": 0.0,
                        "material_hint": 0,
                        "timestamp_us": 121000,
                    },
                    "metadata": {"normalization_mode": "measured"},
                },
            },
        ],
    }
    runtime = DeterministicStreamingRuntime(config=StreamRuntimeConfig(max_processing_contacts=4))

    first = runtime.replay_stream(trace)
    second = DeterministicStreamingRuntime(config=StreamRuntimeConfig(max_processing_contacts=4)).replay_stream(trace)

    assert first == second
    outputs = cast(list[dict[str, Any]], first["outputs"])
    lost_tick = next(output for output in outputs if any(event["kind"] == "contact_loss" for event in cast(list[dict[str, Any]], output["degradations"])))
    assert any(event["kind"] == "contact_loss" for event in lost_tick["degradations"])
    assert any(event["event"] == "contact_lost" for event in lost_tick["contact_events"])
    assert all(contact["body_part_id"] != 10 for contact in lost_tick["rendered_contacts"])


def test_robotics_controller_observations_stay_deterministic_and_bounded():
    case = next(case for case in CONTROLLER_CASES if case["case_id"] == "contact_entry_and_stay")
    adapter = SemanticObservationAdapter()

    first = [
        adapter.adapt(_sensation(cast(dict[str, Any], step["sensation"])), _metadata(cast(dict[str, Any], step["metadata"]))).to_dict()
        for step in cast(list[dict[str, Any]], case["sequence"])
    ]

    adapter.reset()
    second = [
        adapter.adapt(_sensation(cast(dict[str, Any], step["sensation"])), _metadata(cast(dict[str, Any], step["metadata"]))).to_dict()
        for step in cast(list[dict[str, Any]], case["sequence"])
    ]

    assert first == second
    for observation in first:
        assert 0.0 <= cast(float, observation["semantic_confidence"]) <= 1.0
        assert 0.0 <= cast(float, observation["slip_risk"]) <= 1.0
