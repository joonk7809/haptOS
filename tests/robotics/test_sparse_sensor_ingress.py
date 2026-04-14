from __future__ import annotations

# pyright: reportAttributeAccessIssue=false, reportMissingImports=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownParameterType=false, reportExplicitAny=false, reportAny=false, reportGeneralTypeIssues=false

import json
from pathlib import Path
from typing import Any, cast

from src.robotics import DeterministicStreamingRuntime, TraceReplayHarness
from src.robotics.sparse_sensor_ingress import (
    EmbodimentConfig,
    HeuristicSparseSensorIngressSidecar,
    ProprioFrame,
    SparseSensorFrame,
    SparseSensorIngressAdapter,
    SparseTaxelReading,
    SurfaceConfig,
    TaxelConfig,
)


FIXTURES_DIR = Path(__file__).parent / "fixtures"
CASES = cast(dict[str, Any], json.loads((FIXTURES_DIR / "sparse_ingress_cases.json").read_text()))["cases"]


def _adapter() -> SparseSensorIngressAdapter:
    return _make_adapter()


def _make_adapter(*, with_sidecar: bool = False) -> SparseSensorIngressAdapter:
    embodiment = EmbodimentConfig(
        calibration_version="fixture.v1",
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
                taxel_ids=("b0", "b1"),
            ),
        },
        taxels={
            "a0": TaxelConfig("a0", "digit_a_pad", footprint_area_m2=0.00006, deadzone=0.05),
            "a1": TaxelConfig("a1", "digit_a_pad", footprint_area_m2=0.00004, deadzone=0.05),
            "b0": TaxelConfig("b0", "digit_b_pad", footprint_area_m2=None, gain=0.5, deadzone=0.05),
            "b1": TaxelConfig("b1", "digit_b_pad", footprint_area_m2=None, gain=0.5, deadzone=0.05),
        },
        material_registry={
            "wood_block": 2,
        },
    )
    return SparseSensorIngressAdapter(
        embodiment,
        sidecar=HeuristicSparseSensorIngressSidecar() if with_sidecar else None,
    )


def _frame(payload: dict[str, Any]) -> SparseSensorFrame:
    proprio_payload = cast(dict[str, Any], payload.get("proprio", {}))
    tactile = tuple(
        SparseTaxelReading(
            taxel_id=str(sample["taxel_id"]),
            raw_value=float(sample["raw_value"]),
            tangential_force_n=None
            if sample.get("tangential_force_n") is None
            else _pair(cast(list[float], sample["tangential_force_n"])),
        )
        for sample in cast(list[dict[str, Any]], payload["tactile"])
    )
    return SparseSensorFrame(
        sequence_id=int(payload["sequence_id"]),
        source_timestamp_us=int(payload["source_timestamp_us"]),
        ingress_timestamp_us=int(payload["ingress_timestamp_us"]),
        normalization_mode=str(payload["normalization_mode"]),
        object_id=cast(str | None, payload.get("object_id")),
        missing_taxel_ids=tuple(cast(list[str], payload.get("missing_taxel_ids", []))),
        tactile=tactile,
        proprio=ProprioFrame(
            surface_velocities_m_s={
                key: _triple(value)
                for key, value in cast(dict[str, list[float]], proprio_payload.get("surface_velocities_m_s", {})).items()
            }
        ),
    )


def _pair(value: list[float]) -> tuple[float, float]:
    return float(value[0]), float(value[1])


def _triple(value: list[float]) -> tuple[float, float, float]:
    return float(value[0]), float(value[1]), float(value[2])


def test_sparse_sensor_adapter_matches_fixture_contracts():
    adapter = _adapter()
    for case in cast(list[dict[str, Any]], CASES):
        outputs = adapter.adapt(_frame(cast(dict[str, Any], case["frame"])), include_filtered_contact=True)
        expected = cast(dict[str, Any], case["expected"])
        if "patches" in expected:
            assert len(outputs) == int(expected["patches"])
            continue

        assert len(outputs) == 1
        output = outputs[0]
        assert output.patch.to_dict() == {
            "body_part_id": expected["patch"]["body_part_id"],
            "force_normal": expected["patch"]["force_normal"],
            "force_shear_x": expected["patch"]["force_shear"][0],
            "force_shear_y": expected["patch"]["force_shear"][1],
            "velocity_x": expected["patch"]["velocity"][0],
            "velocity_y": expected["patch"]["velocity"][1],
            "velocity_z": expected["patch"]["velocity"][2],
            "contact_area": expected["patch"]["contact_area"],
            "material_hint": expected["patch"]["material_hint"],
            "timestamp_us": expected["patch"]["timestamp_us"],
        }
        assert output.metadata.to_dict() == expected["metadata"]
        assert output.filtered_contact is not None
        assert output.filtered_contact.patch.body_part_id == output.patch.body_part_id


def test_sparse_sensor_adapter_emits_router_owned_filtered_contact():
    adapter = _adapter()
    case = next(case for case in CASES if case["case_id"] == "aggregated_measured_cluster")
    output = adapter.adapt(_frame(cast(dict[str, Any], case["frame"])), include_filtered_contact=True)[0]

    assert output.filtered_contact is not None
    assert output.filtered_contact.rendering_tier == 1
    assert output.filtered_contact.cue_mask == 0b11111


def test_sparse_sensor_sidecar_only_assists_weak_fields_and_stays_opt_in():
    measured_shear_frame = SparseSensorFrame(
        sequence_id=21,
        source_timestamp_us=410000,
        ingress_timestamp_us=410000,
        normalization_mode="aggregated",
        object_id="wood_block",
        tactile=(
            SparseTaxelReading("a0", raw_value=0.8, tangential_force_n=(0.06, 0.0)),
        ),
        proprio=ProprioFrame(surface_velocities_m_s={}),
    )
    measured_velocity_frame = SparseSensorFrame(
        sequence_id=22,
        source_timestamp_us=420000,
        ingress_timestamp_us=420000,
        normalization_mode="aggregated",
        object_id="wood_block",
        tactile=(
            SparseTaxelReading("a0", raw_value=0.8, tangential_force_n=None),
        ),
        proprio=ProprioFrame(surface_velocities_m_s={"digit_a_pad": (0.01, 0.0, 0.0)}),
    )

    baseline = _make_adapter()
    sidecar = _make_adapter(with_sidecar=True)

    baseline_velocity = baseline.adapt(measured_shear_frame)[0]
    assisted_velocity = sidecar.adapt(measured_shear_frame)[0]
    assert baseline_velocity.patch.force_normal == assisted_velocity.patch.force_normal
    assert baseline_velocity.patch.velocity == (0.0, 0.0, 0.0)
    assert assisted_velocity.patch.velocity[0] > 0.0
    assert assisted_velocity.metadata.field_provenance["velocity"] == "inferred"
    assert assisted_velocity.metadata.sidecar.to_dict() == {
        "used": True,
        "strategy_id": "heuristic_sparse_field_sidecar",
        "strategy_version": "v1",
        "assisted_fields": ["velocity"],
    }

    baseline_shear = baseline.adapt(measured_velocity_frame)[0]
    assisted_shear = sidecar.adapt(measured_velocity_frame)[0]
    assert baseline_shear.patch.force_normal == assisted_shear.patch.force_normal
    assert baseline_shear.patch.force_shear == (0.0, 0.0)
    assert assisted_shear.patch.force_shear[0] > 0.0
    assert assisted_shear.metadata.field_provenance["force_shear"] == "inferred"
    assert assisted_shear.metadata.sidecar.assisted_fields == ("force_shear",)


def test_sparse_sensor_sidecar_never_invents_contact_without_normal_force():
    adapter = _make_adapter(with_sidecar=True)
    frame = SparseSensorFrame(
        sequence_id=23,
        source_timestamp_us=430000,
        ingress_timestamp_us=430000,
        normalization_mode="measured",
        object_id="wood_block",
        tactile=(
            SparseTaxelReading("a0", raw_value=0.0, tangential_force_n=(0.2, 0.0)),
        ),
        proprio=ProprioFrame(surface_velocities_m_s={"digit_a_pad": (0.02, 0.0, 0.0)}),
    )

    assert adapter.adapt(frame) == []


def test_sparse_sensor_adapter_trace_feeds_existing_runtime_and_harness():
    adapter = _adapter()
    case_ids = {"aggregated_measured_cluster", "defaulted_sparse_contact"}
    frames = [
        _frame(cast(dict[str, Any], case["frame"]))
        for case in CASES
        if case["case_id"] in case_ids
    ]
    trace = adapter.to_trace(
        "sparse_adapter_trace",
        frames,
        metadata={"controller_condition": "semantics", "environment": "replay"},
    )

    harness_replay = TraceReplayHarness().replay_trace(trace)
    runtime_replay = DeterministicStreamingRuntime().replay_stream(trace)
    runtime_outputs = cast(list[dict[str, object]], runtime_replay["outputs"])

    assert [output["timestamp_us"] for output in harness_replay["outputs"]] == [101000, 205000]
    assert runtime_outputs[0]["accepted"] is True
    assert runtime_outputs[1]["accepted"] is True
    defaulted_contact = cast(list[dict[str, object]], runtime_outputs[1]["rendered_contacts"])[0]
    input_policy = cast(dict[str, object], defaulted_contact["input_policy"])
    assert input_policy["normalization_mode"] == "defaulted"
