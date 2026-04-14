from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast


FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _load_json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text()))


def test_robotics_fixture_manifest_records_governance_fields():
    manifest = _load_json(FIXTURES_DIR / "fixture_manifest.json")

    assert manifest["manifest_version"] == "robotics_fixture_manifest.v1"
    assert len(manifest["fixture_groups"]) == 3

    for group in cast(list[dict[str, Any]], manifest["fixture_groups"]):
        assert group["artifact_class"] == "committed"
        assert group["provenance"]
        assert isinstance(group["object_families"], list) and group["object_families"]
        assert isinstance(group["perturbation_classes"], list) and group["perturbation_classes"]
        assert isinstance(group["transfer_split_labels"], list) and group["transfer_split_labels"]
        assert isinstance(group["sparsity_regimes"], list) and group["sparsity_regimes"]
        assert isinstance(group["contact_uncertainty_coverage"], list) and group["contact_uncertainty_coverage"]


def test_comparative_benchmark_fixture_covers_multiple_families_and_transfer_splits():
    comparative = _load_json(FIXTURES_DIR / "comparative_benchmark_cases.json")
    episodes = cast(list[dict[str, Any]], comparative["episodes"])

    families = {cast(str, episode["object_fixture"]["family"]) for episode in episodes}
    perturbation_classes = {
        cast(str, perturbation["disturbance_type"])
        for episode in episodes
        for perturbation in cast(list[dict[str, Any]], episode["perturbations"])
    }
    splits = {cast(str, episode["split"]) for episode in episodes}

    assert len(families) > 1
    assert len(perturbation_classes) > 1
    assert splits == {"seen", "unseen"}


def test_robotics_fixture_manifest_stays_artifact_light_and_non_external():
    manifest = _load_json(FIXTURES_DIR / "fixture_manifest.json")
    groups = cast(list[dict[str, Any]], manifest["fixture_groups"])

    assert {group["artifact_class"] for group in groups} <= {"committed", "generated", "mocked"}
    assert all(group["artifact_class"] != "downloaded" for group in groups)
    assert {group["fixture"] for group in groups} == {
        "comparative_benchmark_cases.json",
        "trace_cases.json",
        "sparse_ingress_cases.json",
    }
