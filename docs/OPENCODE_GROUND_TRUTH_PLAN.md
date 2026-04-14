# HAPTOS OpenCode Ground Truth Plan

## Purpose

This document is the working ground truth for future OpenCode-driven development.

It answers four questions:

1. What HAPTOS is trying to become
2. What is actually true in the repo today
3. Where the current drift is
4. What sequence of work should happen next

Use this document as the default source of truth when mission-level docs, README language, examples, and implementation disagree.

---

## 1. Strategic Reading: Past, Current, Future

### Past

The repo began as a research-heavy two-phase haptic synthesis system:

- physics/contact/audio generation
- NN_v0 baseline prediction
- NN_v1 delta refinement
- `CueParams` as the primary output contract

That history is still visible in:

- `README.md`
- `src/inference/neural_renderer.py`
- `src/inference/combined_predictor.py`
- `src/models/nn_v0.py`
- `src/hardware/driver_manager.py`
- many `tests/phase1/*` and validation tests built around `CueParams`

### Current

The repo is now in a transitional state between two architectural generations.

The newer platform direction is real and partially implemented:

- `SensationParams` exists in `src/core/schemas.py`
- `NeuralRendererService_v2` exists in `src/inference/neural_renderer_v2.py`
- body adaptation exists in `src/rendering/somatotopic_shaper.py`
- translators exist in `src/hardware/translators.py`
- semantic pipeline tests exist, especially `tests/integration/test_full_pipeline.py`, `tests/sensation/test_sensation_schema.py`, `tests/rendering/test_somatotopic_shaping.py`, and `tests/hardware/test_translators.py`

But the public package and newcomer experience still center the old path:

- `src/haptos/__init__.py` documents `CueParams` as Layer 2 output
- `src/haptos/renderer.py` returns `Dict[int, CueParams]`
- `src/haptos/driver.py` accepts `CueParams`
- `src/haptos/quickstart.py` and examples assume legacy runtime + missing assets/checkpoints

### Future

The mission, engineering guardrails, and execution plan all point to the same intended future:

```text
ContactPatch -> FeatureExtractor_v2 -> NeuralRenderer_v2 -> SensationParams
             -> somatotopic shaping -> translator -> hardware encoding
```

That future is correct.

The main problem is not architectural uncertainty anymore.
The problem is repo truthfulness and migration discipline.

---

## 2. Ground Truth: What Is True Today

### True

These statements are supported by the current repo:

1. **HAPTOS now wants to be a tactile semantics platform, not only a research model repo.**
   - Supported by `docs/MISSION.md`, `docs/ENGINEERING_GUARDRAILS.md`, and `docs/EXECUTION_PLAN.md`.

2. **`SensationParams` is the intended canonical abstraction.**
   - Supported by docs and by real implementation in `src/core/schemas.py`.

3. **A real v2 semantic path exists.**
   - `src/inference/neural_renderer_v2.py`
   - `src/rendering/somatotopic_shaper.py`
   - `src/hardware/translators.py`

4. **The repo still exposes legacy `CueParams` as the public API.**
   - `src/haptos/__init__.py`
   - `src/haptos/renderer.py`
   - `src/haptos/driver.py`

5. **Packaging and import discipline are still research-repo style, not platform-package style.**
   - many `from src...` imports across public modules and tests
   - many `sys.path.append('src')` usages in training scripts, demos, and tests

6. **The validation story is split.**
   - legacy validation exists around `CueParams`
   - semantic validation exists around `SensationParams`
   - there is not yet one clearly designated trusted platform smoke path at the package level

### Not Yet True

These claims should **not** be treated as repo truth today:

1. **The public `haptos` package is already centered on semantics.**
   - False today.

2. **Quickstart/demo flows are reliable for newcomers out of the box.**
   - False today; expected assets and checkpoints are missing from repo paths used by examples.

3. **Full-body expansion is already implemented as described in docs.**
   - `docs/FULL_BODY_IMPLEMENTATION.md` references files like `src/routing/humanoid_body_mapping.py` and `src/routing/full_body_homunculus.py` that are not present.

4. **Real hardware support is product-ready.**
   - False today; `DriverManager` only implements mock and raises `NotImplementedError` otherwise.

5. **README is an accurate map of present-day platform behavior.**
   - Previously false; now substantially corrected. Remaining gaps are deeper firmware/training evolution, not public-package truthfulness.

---

## 3. Critique

### A. The mission is stronger than the product surface

The high-level strategy is good.

`docs/MISSION.md` is clear, ambitious, and actually disciplined: touch as a semantic medium between contact physics and hardware. The problem is that the installable package still behaves like the old research stack.

That statement was accurate at the start of this plan, but it is no longer the main blocker. The installable/public package now behaves like the semantic runtime by default; the remaining lag is deeper firmware/runtime modernization and older research-lineage modules.

This means the repo's **thinking** is ahead of the repo's **surface area**.

### B. The codebase has already made the key architecture decision, but has not enforced it

The docs repeatedly say:

- `SensationParams` is canonical
- v2 is canonical
- `CueParams` is legacy compatibility

That used to be true. The public package now defaults to the semantic runtime, so the remaining migration work is concentrated in legacy firmware/runtime and research-lineage modules.

### C. Truthfulness is the main engineering gap

The largest issue is not missing model sophistication.
It is that different repo surfaces tell different stories:

- mission/guardrails/execution plan -> semantics platform
- README -> semantic platform with current-state caveats
- public SDK -> semantic runtime by default
- integration tests -> both worlds
- full-body doc -> partially aspirational, partially nonexistent

This creates decision drag for every future session.

### D. The repo is still optimized for working from the repo root

The package exists in `src/haptos/`, but many modules still import via `from src...`, and many scripts/tests still use `sys.path.append('src')`.

That means HAPTOS is not yet behaving like a clean Python package; it is still behaving like a research workspace that also happens to have packaging metadata.

### E. Validation exists, but trust is fragmented

There are meaningful semantic tests already. That is a major positive.

The situation is materially better now:

- `haptos` exposes the semantic runtime by default
- there is a public semantic smoke path
- serial transport, multi-driver orchestration, scaling primitives, export, and firmware semantic packet helpers are all test-covered

The remaining fragmentation is concentrated in legacy firmware inference and optional artifact-heavy/demo flows, not in the main package/runtime boundary.

### F. Artifact and asset strategy is not explicit enough

Examples and quickstarts expect:

- `assets/hand_models/*.xml`
- `models/checkpoints/*.pt`

Those paths are not present in this repo snapshot. That makes the public experience brittle and weakens confidence in every example.

### G. Full-body planning is ahead of implementation truth

`docs/FULL_BODY_IMPLEMENTATION.md` may still be useful as design intent, but it should not currently be treated as implementation truth. It references files that do not exist and should be relabeled until the code catches up.

---

## 4. Ground-Truth Product Decision

For future development, treat the following as settled:

### Canonical architecture

```text
ContactPatch -> FilteredContact -> NeuralRendererService_v2 -> SensationParams
             -> somatotopic_shaper.shape() -> hardware.translators -> driver/runtime
```

### Legacy status

The following are legacy compatibility / research lineage components, not product center:

- `CueParams`
- `src/inference/neural_renderer.py`
- `src/inference/combined_predictor.py`
- `src/models/nn_v0.py`
- driver flows that only accept `CueParams`
- phase1 validation that is not explicitly preserved for migration reasons

### Public API direction

The `haptos` package should expose semantic objects and a semantic runtime first.

### Truthfulness rule

If docs and code disagree, OpenCode should prefer:

1. current runnable code
2. this ground-truth plan
3. execution plan / guardrails
4. older README or aspirational docs

---

## 5. OpenCode Work Plan

This is the recommended execution order.

Do not skip ahead unless an earlier step is blocking on something external.

### Phase 1 — Fix the trust boundary

**Goal:** Make the repo honest for newcomers and future contributors.

#### Tasks

1. Rewrite `README.md` to clearly separate:
   - current platform truth
   - legacy research path
   - target architecture

2. Update `src/haptos/__init__.py` docstring and exports so the package no longer presents `CueParams` as the center.

3. Mark legacy vs canonical files explicitly in docstrings/comments:
   - canonical: v2 semantic pipeline
   - legacy: v0/v1 cue pipeline

4. Relabel `docs/FULL_BODY_IMPLEMENTATION.md` as design/spec if referenced files are absent.

5. Make examples honest about prerequisites and current support level.

#### Exit criteria

- newcomer can identify canonical runtime in under five minutes
- README matches package direction
- no public-facing doc implies that missing assets or unsupported flows are turnkey

---

### Phase 2 — Clean packaging and imports

**Goal:** Make HAPTOS behave like a package instead of a repo-root-only workspace.

#### Tasks

1. Remove `sys.path.append('src')` from maintained code paths.
2. Replace `from src...` imports in `src/haptos/*` first.
3. Convert internal imports to package-safe module paths.
4. Ensure `pyproject.toml` entrypoints point at code that actually works.
5. Update tests to run without repo-root import hacks where feasible.

#### Exit criteria

- public package imports do not depend on `from src...`
- core semantic tests run from installed package context or package-safe import context
- examples do not rely on accidental cwd assumptions

**Status:** largely completed for maintained public paths.

---

### Phase 3 — Make the canonical runtime real at the package boundary

**Goal:** `haptos` should expose the semantic pipeline, not just document it.

#### Tasks

1. Rework `src/haptos/renderer.py` so the default renderer emits `SensationParams`.
2. Rework `src/haptos/driver.py` so it can accept semantic inputs and perform shaping/translation internally, or introduce a canonical runtime wrapper that does.
3. Decide whether to:
   - repoint `Renderer` to v2, or
   - add a new semantic renderer/runtime and explicitly mark the old one legacy.

Preferred direction: repoint the public API to v2 and keep a clearly named legacy adapter if needed.

4. Update `src/haptos/quickstart.py` to run only the supported semantic path.

#### Exit criteria

- `import haptos` leads to semantic runtime by default
- public example path no longer returns `CueParams`
- legacy path is explicit and quarantined

**Status:** completed.

---

### Phase 4 — Build one trusted smoke path

**Goal:** Establish a single fast, artifact-light validation spine.

#### Tasks

1. Promote one end-to-end semantic smoke test to canonical status.
2. Ensure it covers:
   - `ContactPatch`
   - filtering/routing
   - v2 rendering
   - shaping
   - translation
   - mock runtime/driver boundary

3. Split tests conceptually into:
   - `platform`
   - `legacy`
   - `hardware`
   - `research/integration`

4. Make the platform smoke test independent of missing model checkpoints where possible.

#### Exit criteria

- one semantic smoke path is easy to run and trustworthy
- semantic regression tests are fast and stable
- legacy tests do not masquerade as platform truth

---

### Phase 5 — Explicit artifact strategy

**Goal:** End hidden dependencies on local files.

#### Tasks

1. Decide for each artifact whether it is:
   - committed
   - generated
   - downloaded
   - mocked

2. Cover at minimum:
   - model checkpoints
   - MuJoCo assets
   - demo fixtures
   - firmware expectations

3. Make quickstart degrade gracefully when optional artifacts are missing.

#### Exit criteria

- examples fail clearly, not mysteriously
- tests do not silently depend on untracked local artifacts

---

### Phase 6 — Then resume deeper architecture work

Only after Phases 1-5 are complete should OpenCode spend serious effort on:

- full-body scaling
- multi-driver orchestration
- performance optimization
- retraining / improved labels
- embodied intelligence workflows
- human-subject / psychophysical validation preparation

Reason: without a trustworthy package boundary, all of those improvements land on unstable ground.

---

## 6. What OpenCode Should Not Do

1. Do **not** add new public features on top of `CueParams`.
2. Do **not** keep both runtimes feeling equally official.
3. Do **not** expand demos before the semantic smoke path is trustworthy.
4. Do **not** claim full-body or hardware readiness that the repo cannot demonstrate.
5. Do **not** spend major effort on advanced optimization before repo truthfulness and packaging are fixed.

---

## 7. Recommended Immediate Backlog

If OpenCode starts working from this document, the first four implementation tasks should be:

1. **README and doc truthfulness pass**
2. **Public package import cleanup (`src/haptos/*`)**
3. **Canonical semantic runtime at package boundary**
4. **Trusted semantic smoke test + artifact cleanup**

That is the shortest path to converting HAPTOS from a mixed research/platform repo into a coherent platform foundation.

---

## 8. One-Sentence Ground Truth

HAPTOS is no longer deciding what it wants to be; it has already chosen a semantic-platform architecture, and the next job is to make the package, docs, examples, and tests tell that same truth consistently.
