from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


HAS_LEGACY_CHECKPOINTS = all(
    (ROOT / path).exists()
    for path in [
        "models/checkpoints/nn_v0_best.pt",
        "models/checkpoints/nn_v1_best.pt",
    ]
)

HAS_HAND_MODELS = any(
    (ROOT / path).exists()
    for path in [
        "assets/hand_models/simple_hand.xml",
        "assets/hand_models/detailed_hand.xml",
        "assets/hand_models/haptos_humanoid.xml",
    ]
)

HAS_SOUNDFILE = _has_module("soundfile")
HAS_MATPLOTLIB = _has_module("matplotlib")


def pytest_ignore_collect(collection_path, config):
    path = Path(str(collection_path))
    rel = path.relative_to(ROOT).as_posix()

    # Optional dependency tests.
    if rel in {
        "tests/integration/test_audio.py",
        "tests/integration/test_sync.py",
    } and not (HAS_SOUNDFILE and HAS_MATPLOTLIB):
        return True

    # Missing helper modules / exploratory harnesses not present in this repo snapshot.
    if rel in {
        "tests/integration/test_hand_poses.py",
        "tests/integration/test_pose_comparison.py",
        "tests/integration/test_scenarios.py",
    }:
        return True

    # Avoid duplicate basename collision with integration/test_full_pipeline.py.
    if rel == "tests/phase1/test_full_pipeline.py":
        return True

    # Artifact-heavy legacy paths: checkpoints/assets required.
    if rel in {
        "tests/validation/test_canonical_scenarios.py",
        "tests/validation/test_performance.py",
        "tests/phase1/test_integration.py",
        "tests/phase1/test_renderer_integration.py",
        "tests/phase1/test_neural_renderer.py",
        "tests/phase2/test_multi_contact_hand.py",
        "tests/integration/test_combined_system.py",
        "tests/integration/test_synthetic_expert.py",
        "tests/integration/test_validation.py",
    } and not HAS_LEGACY_CHECKPOINTS:
        return True

    if rel in {
        "tests/integration/test_detailed_hand.py",
        "tests/integration/test_hand_simulation.py",
        "tests/integration/test_hand_visual.py",
        "tests/integration/test_multi_contact_engine.py",
        "tests/integration/test_physics.py",
        "tests/integration/test_physics_visual.py",
        "tests/integration/test_run_diagnostic.py",
    } and not HAS_HAND_MODELS:
        return True

    return False
