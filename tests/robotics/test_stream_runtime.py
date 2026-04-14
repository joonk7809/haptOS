from copy import deepcopy

# pyright: reportAttributeAccessIssue=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownArgumentType=false

from src.robotics import DeterministicStreamingRuntime, StreamRuntimeConfig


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


def _trace(records: list[dict[str, object]]) -> dict[str, object]:
    return {
        "trace_id": "stream_runtime_case",
        "version": "replay_contract.v1",
        "metadata": {
            "controller_condition": "semantics",
            "environment": "replay",
        },
        "records": records,
    }


def test_stream_runtime_is_replay_deterministic():
    trace = _trace(
        [
            _record(1, 100_000, body_part_id=10, force_normal=0.9),
            _record(2, 105_000, body_part_id=7, force_normal=0.8),
            _record(3, 110_000, body_part_id=3, force_normal=0.7, normalization_mode="held"),
        ]
    )
    config = StreamRuntimeConfig(max_processing_contacts=2)

    first = DeterministicStreamingRuntime(config=config).replay_stream(deepcopy(trace))
    second = DeterministicStreamingRuntime(config=config).replay_stream(deepcopy(trace))

    assert first == second


def test_stream_runtime_surfaces_stale_inputs_and_load_shedding():
    trace = _trace(
        [
            _record(1, 100_000, body_part_id=10, force_normal=0.9),
            _record(2, 105_000, body_part_id=7, force_normal=0.8),
            _record(3, 110_000, body_part_id=3, force_normal=0.7, normalization_mode="held"),
        ]
    )
    runtime = DeterministicStreamingRuntime(
        config=StreamRuntimeConfig(max_processing_contacts=1)
    )

    replay = runtime.replay_stream(trace)
    third_tick = replay["outputs"][2]
    rendered_contacts = third_tick["rendered_contacts"]
    degradations = third_tick["degradations"]

    body10 = next(contact for contact in rendered_contacts if contact["body_part_id"] == 10)
    body7 = next(contact for contact in rendered_contacts if contact["body_part_id"] == 7)
    body3 = next(contact for contact in rendered_contacts if contact["body_part_id"] == 3)

    assert body10["input_policy"] == {
        "normalization_mode": "measured",
        "staleness_us": 10_000,
        "held": True,
    }
    assert body10["policy_decision"] == "neural"
    assert body7["policy_decision"] == "dropped"
    assert body3["policy_decision"] == "dropped"
    assert {degradation["kind"] for degradation in degradations} == {"stale_input", "load_shed"}


def test_stream_runtime_logs_reordered_events_without_hiding_them():
    trace = _trace(
        [
            _record(1, 100_000, body_part_id=10, force_normal=0.9),
            _record(1, 101_000, body_part_id=7, force_normal=0.8),
        ]
    )
    runtime = DeterministicStreamingRuntime()

    replay = runtime.replay_stream(trace)
    second_tick = replay["outputs"][1]

    assert second_tick["accepted"] is False
    assert second_tick["degradations"][0]["kind"] == "reordered_event"
    assert replay["runtime_log"][0]["kind"] == "reordered_event"


def test_stream_runtime_logs_contact_loss_after_hold_timeout():
    trace = _trace(
        [
            _record(1, 100_000, body_part_id=10, force_normal=0.9),
            _record(2, 121_000, body_part_id=7, force_normal=0.8),
        ]
    )
    runtime = DeterministicStreamingRuntime()

    replay = runtime.replay_stream(trace)
    second_tick = replay["outputs"][1]

    assert any(degradation["kind"] == "contact_loss" for degradation in second_tick["degradations"])
    assert all(contact["body_part_id"] != 10 for contact in second_tick["rendered_contacts"])
