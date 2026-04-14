from pathlib import Path
from typing import cast

from src.robotics import TraceReplayHarness, load_case_map


FIXTURES_DIR = Path(__file__).parent / "fixtures"
TRACE_CASES = load_case_map(FIXTURES_DIR / "trace_cases.json")
GOLDEN_CASES = load_case_map(FIXTURES_DIR / "golden_outputs.json")


def _trace(case_id: str) -> dict[str, object]:
    return cast(dict[str, object], TRACE_CASES[case_id]["trace"])


def _golden_replay(case_id: str) -> dict[str, object]:
    return cast(dict[str, object], GOLDEN_CASES[case_id]["replay"])


def test_all_trace_cases_have_matching_golden_outputs():
    assert set(TRACE_CASES) == set(GOLDEN_CASES)


def test_trace_replay_matches_golden_outputs():
    for case_id, trace_case in TRACE_CASES.items():
        harness = TraceReplayHarness()
        replay = harness.replay_trace(cast(dict[str, object], trace_case["trace"]))
        assert replay == _golden_replay(case_id)


def test_sparse_input_case_never_invents_an_impact_trigger():
    harness = TraceReplayHarness()
    replay = harness.replay_trace(_trace("sparse_input_degradation"))
    outputs = cast(list[dict[str, object]], replay["outputs"])
    for frame in outputs:
        if frame["routed"]:
            shaped = cast(dict[str, object], frame["shaped_sensation"])
            assert shaped["impact_trigger"] is False


def test_contact_loss_case_ends_with_routing_drop():
    harness = TraceReplayHarness()
    replay = harness.replay_trace(_trace("contact_loss"))
    outputs = cast(list[dict[str, object]], replay["outputs"])
    assert outputs[-1]["routed"] is False


def test_replay_rejects_patch_timestamp_mismatch():
    harness = TraceReplayHarness()
    trace = _trace("nominal_grasp")
    records = cast(list[dict[str, object]], trace["records"])
    mutated = {
        **trace,
        "records": [
            {
                **records[0],
                "data": {
                    **cast(dict[str, object], records[0]["data"]),
                    "patch": {
                        **cast(dict[str, object], cast(dict[str, object], records[0]["data"])["patch"]),
                        "timestamp_us": 999999,
                    },
                },
            },
            *records[1:],
        ],
    }

    try:
        _ = harness.replay_trace(mutated)
    except ValueError as exc:
        assert str(exc) == "Patch timestamp must match record timestamp"
    else:  # pragma: no cover - defensive
        raise AssertionError("Expected replay_trace to reject mismatched patch timestamp")
