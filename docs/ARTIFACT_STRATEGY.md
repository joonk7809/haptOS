# HAPTOS Artifact Strategy

This document defines how non-code artifacts are handled in HAPTOS.

The goal is simple:

- CI must not depend on missing local files
- new contributors must know which artifacts are optional vs required
- public demos must degrade gracefully when optional artifacts are absent
- large research artifacts must not silently become part of the core contract

---

## 1. Artifact classes

Every artifact must be classified as exactly one of these:

### A. Committed
Small, deterministic, repo-owned artifacts that are required for tests, docs, or packaging.

Examples:
- tiny test fixtures
- protocol reference files
- minimal example configs
- firmware source files

### B. Generated
Produced locally by training, export, conversion, tuning, logging, or test runs.
These should be reproducible from code and should not be required for the canonical CI path.

Examples:
- logs
- plots
- intermediate datasets
- exported weights tied to a local run

### C. Downloaded
Large or external artifacts obtained out-of-band.
These must never be silently assumed by the default public path.

Examples:
- full model checkpoints
- large MuJoCo model bundles
- third-party datasets

### D. Mocked
Replaced by synthetic or artifact-light stand-ins for CI and trusted smoke tests.

Examples:
- untrained v2 model fallback
- mock hardware driver
- tiny committed fixtures instead of full datasets

---

## 2. Current repo decisions

| Artifact class | Current examples | Policy |
|---|---|---|
| **Canonical semantic smoke path** | `tests/integration/test_public_semantic_api.py` | **Mocked**. Must work without trained checkpoints or hand-model assets. |
| **Legacy v0/v1 checkpoints** | `models/checkpoints/nn_v0_best.pt`, `nn_v1_best.pt` | **Downloaded or generated**, not required for canonical CI. Legacy tests must be gated when absent. |
| **v2 checkpoint** | `models/checkpoints/nn_v2_best.pt` | **Optional downloaded/generated**. Public renderer may use it if present, otherwise fall back to untrained v2 model. |
| **Hand/full-body MuJoCo models** | `assets/hand_models/*.xml`, humanoid assets | **Optional downloaded/committed later**. Public simulation demos must fail clearly when absent. |
| **Minimal scene XMLs already in repo** | `assets/contact_scene.xml`, `assets/texture_scan.xml` | **Committed**. These are small repo-owned assets. |
| **Research datasets** | `data/**/*.h5`, `data/**/*.json`, `data/temp_scenarios/*.xml` | **Generated research artifacts**. Not part of the canonical package contract. Small committed fixtures are acceptable; new large generated outputs should not be added casually. |
| **Tiny model/test fixtures** | `tests/test_model.pt` | **Committed fixture**. Allowed because it is small and test-oriented. |
| **Firmware sources** | `firmware/*.ino`, `firmware/*.h` | **Committed**. Repo-owned source artifacts. |
| **Exported firmware weights** | `firmware/weights.h` | **Generated-but-versionable**. Canonical export now defaults to v2 headers, but firmware-side runtime consumption is still mixed. Commit only when tied to a specific firmware/runtime release or reproducible export step. |
| **Logs/plots/debug output** | `logs/*`, generated images/json | **Generated only**. Never required for tests or package usage. |

---

## 3. CI policy

The trusted default CI path must satisfy all of the following:

1. **No trained checkpoints required**
2. **No hand-model assets required**
3. **No optional audio/GUI dependencies required**
4. **No external downloads required**
5. **No duplicate-test-name collection issues**

This means:

- canonical tests should use mocked or artifact-light paths
- optional or legacy tests must be gated when their prerequisites are absent
- artifact-dependent tests may exist, but they are not the default truth path

---

## 4. Public package policy

For the maintained public `haptos` package:

- `haptos.Renderer()` must remain usable without a trained checkpoint
- `haptos.Driver(driver_type="mock")` must remain usable without hardware
- `haptos.demo()` may require simulation assets, but it must fail clearly and truthfully when they are absent
- examples must not claim turnkey behavior if they depend on optional downloaded artifacts

---

## 5. Rules for adding new artifacts

Before adding any artifact, answer:

1. Is it **required** for canonical CI?
2. Is it **small and deterministic** enough to commit?
3. Can it be replaced with a **mock or tiny fixture**?
4. If external, is there a **clear acquisition path**?
5. Does documentation explicitly state whether it is committed, generated, downloaded, or mocked?

If those answers are unclear, do not add the artifact yet.

---

## 6. Open decisions still remaining

These are not blockers for the current canonical path, but they should be resolved later:

1. Whether to commit a **minimal hand-model demo asset** for public simulation examples
2. Whether to publish a **small trusted v2 checkpoint** for better out-of-box public demos
3. Whether to add a formal **artifact bootstrap/download script** for optional research/demo assets
4. Whether `firmware/weights.h` should be generated in CI or versioned only at release time

---

## 7. Practical summary

Today, the repo truth is:

- **Canonical semantic tests and public semantic smoke path work without external artifacts**
- **Legacy and optional flows are allowed, but they are not the default truth path**
- **Missing checkpoints/assets are now treated as optional prerequisites, not hidden assumptions**
- **Firmware-side semantic packet decoding is verified in-repo, but embedded semantic inference is not**
- **Firmware-side semantic packet decoding and basic semantic synthesis mapping are verified in-repo, but embedded semantic inference is not**
