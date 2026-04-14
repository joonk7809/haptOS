# HAPTOS

HAPTOS is a **tactile semantics platform** that converts contact physics into structured, hardware-agnostic haptic sensations.

**Canonical pipeline:**

```text
ContactPatch -> FilteredContact -> SensationParams -> shaping -> translator -> hardware/runtime
```

---

## Repo Status

This repository is in a **transitional state between two architectural generations**.

### Canonical direction

The intended platform architecture is the v2 semantic pipeline:

```text
ContactPatch -> FeatureExtractorV2 -> NeuralRenderer_v2 -> SensationParams
             -> somatotopic_shaper.shape() -> hardware.translators -> driver/runtime
```

### What is true today

- `SensationParams` exists and is implemented in `src/core/schemas.py`
- The v2 semantic pipeline exists in internal modules
- Somatotopic shaping and hardware translators are implemented
- Semantic tests exist across `tests/converter/`, `tests/rendering/`, `tests/sensation/`, and `tests/hardware/`
- Host-side scaling primitives (`contact_prioritizer`, batched rendering, scalable renderer, multi-driver orchestration) are now covered by artifact-light automated tests
- The weights export utility now supports canonical v2 header generation and is covered by tests
- A firmware-side canonical `SensationParams` packet decoder now exists (`firmware/sensation_protocol.h`) and is verified with host-compilable tests
- A canonical semantic receiver/synthesis path now exists in firmware (`firmware/HaptosSemanticReceiver.ino`, `firmware/sensation_synth.h`) with host-compilable helper tests

### What is not yet true today

- The public `haptos` package now centers `SensationParams`, but legacy `CueParams` still remain for compatibility
- Real serial hardware support is still not implemented in the main public driver path
- `src/haptos/quickstart.py` and several examples assume assets/checkpoints that are not present in this repo snapshot
- `docs/FULL_BODY_IMPLEMENTATION.md` is a design/spec document, not current implementation truth
- Firmware-side consumption of exported weights is still mixed: canonical semantic packet decoding and basic semantic synthesis mapping are verified, but `firmware/inference_core.h` / `HaptosRuntime.ino` remain legacy-oriented

If you are looking for the repo ground truth, start with:

- `AGENTS.md`
- `ARCHITECTURE.md`
- `docs/MISSION.md`
- `docs/ENGINEERING_GUARDRAILS.md`
- `docs/EXECUTION_PLAN.md`
- `docs/ARTIFACT_STRATEGY.md`
- `docs/robotics/ROBOTICS_PATH.md`

---

## Robotics Path

HAPTOS provides a **truthful robotics path** for hand-level grasp stabilization.

The canonical robotics pipeline is:

```text
[Robot Sensors] -> Sparse Sensor Ingress -> HAPTOS Semantic Runtime -> Controller Observation -> [Robot Policy]
```

For the current status, evidence, and phase gates for expansion, see:
- [HAPTOS Robotics Path: Hand-Level Proving Ground](docs/robotics/ROBOTICS_PATH.md)

---

## What HAPTOS Is

HAPTOS is not primarily an effect library or a device-specific driver.

It is an abstraction layer that aims to keep **tactile meaning** stable across:

- different bodies
- different actuator types
- different firmware implementations
- different applications

The strategic asset is the semantic middle layer:

```text
contact physics -> tactile semantics -> hardware encoding
```

---

## Canonical Architecture

### Layer 1 — Physics + Routing

- `ContactPatch` represents raw contact from simulation/sensing
- `SomatotopicRouter` turns that into `FilteredContact`
- body-specific thresholds, cue masks, and hardware tiers are assigned here

### Layer 2 — Neural Perception

- `FeatureExtractorV2` builds a 14-dimensional feature vector
- `NeuralRenderer_v2` predicts `SensationParams`
- onset detection is deterministic FSM logic, not a learned output

### Layer 3 — Body Adaptation + Hardware

- `somatotopic_shaper.shape()` adapts sensation to body location
- translators map semantics to specific actuator capabilities:
  - VCA
  - LRA
  - ERM
- output becomes `SynthesisCommand`

---

## Legacy vs Canonical

### Canonical / platform path

- `src/core/schemas.py` (`SensationParams`, `SynthesisCommand`)
- `src/converter/feature_extractor_v2.py`
- `src/models/nn_v2.py`
- `src/inference/neural_renderer_v2.py`
- `src/rendering/somatotopic_shaper.py`
- `src/hardware/translators.py`
- `src/routing/somatotopic_router.py`

### Legacy / compatibility path

These files remain for backward compatibility, migration, or research lineage, but they are **not** the product center for future work:

- `CueParams`
- `src/models/nn_v0.py`
- `src/inference/neural_renderer.py`
- `src/inference/combined_predictor.py`
- `src/inference/adapters.py`
- `src/hardware/mock_driver.py` (supports semantic packets and legacy compatibility)
- `src/hardware/driver_manager.py` (supports semantic packets and legacy compatibility)

Do not build new platform features on the legacy path.

---

## Getting Started

### Installation

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e .[dev]
pip install -e .[hardware]
pip install -e .[viz]
```

### Important newcomer warning

The current public `haptos.demo()` / example flow is **not yet a trusted turnkey path** in this repo snapshot.

Several public-facing demos expect files that are not present here, including some of:

- `assets/hand_models/*.xml`
- `models/checkpoints/*.pt`

So today, treat the examples as **illustrative**, not guaranteed out-of-the-box demos.

### Best current reading order

1. `AGENTS.md`
2. `ARCHITECTURE.md`
3. `docs/MISSION.md`
4. `docs/ENGINEERING_GUARDRAILS.md`
5. `docs/EXECUTION_PLAN.md`

### Best current code path to inspect

If you want the real platform story, read these files in order:

1. `src/core/schemas.py`
2. `src/converter/feature_extractor_v2.py`
3. `src/inference/neural_renderer_v2.py`
4. `src/rendering/somatotopic_shaper.py`
5. `src/hardware/translators.py`

---

## Example: Artifact-light semantic path

The most truthful code example today is to work directly with the canonical internal modules.

```python
from core.schemas import ContactPatch, FilteredContact
from inference.neural_renderer_v2 import NeuralRendererService_v2
from routing.somatotopic_router import Homunculus
from rendering.somatotopic_shaper import shape
from hardware.translators import create_translator

patch = ContactPatch(
    body_part_id=10,
    force_normal=2.0,
    force_shear=(0.2, 0.0),
    velocity=(0.0, 0.0, 0.0),
    contact_area=0.0002,
    material_hint=1,
    timestamp_us=1_000_000,
)

contact = FilteredContact(
    patch=patch,
    rendering_tier=1,
    cue_mask=FilteredContact.CUE_ALL,
)

renderer = NeuralRendererService_v2(model_path=None)  # untrained model, useful for smoke paths
sensation = renderer.render([contact])[10]

homunculus = Homunculus()
body = homunculus.lookup(10)
shaped = shape(sensation, body)

translator = create_translator(tier=body.rendering_tier)
command = translator.translate(shaped, body)
```

This does **not** prove perceptual quality, but it does exercise the canonical semantic stack without depending on legacy checkpoints.

---

## Tests

Current useful test areas include:

- `tests/converter/`
- `tests/rendering/`
- `tests/sensation/`
- `tests/hardware/`
- `tests/integration/`
- `tests/validation/`

Keep in mind that the test suite currently spans both canonical and legacy paths.
Not every passing test should be interpreted as platform truth.

---

## Documentation Map

- `AGENTS.md` — repo ground truth for ongoing development
- `ARCHITECTURE.md` — detailed architecture walkthrough
- `docs/MISSION.md` — product/mission north star
- `docs/ENGINEERING_GUARDRAILS.md` — anti-drift rules
- `docs/EXECUTION_PLAN.md` — cleanup and migration sequence
- `docs/ARTIFACT_STRATEGY.md` — committed/generated/downloaded/mocked artifact policy
- `docs/MIGRATION_SENSATIONPARAMS.md` — legacy-to-canonical migration guide
- `docs/FULL_BODY_IMPLEMENTATION.md` — aspirational design/spec for future full-body work
- `firmware/FIRMWARE_SPEC.md` — protocol and firmware design

---

## Development Priorities

The current priority order is:

1. Make public docs and package surfaces truthful
2. Move the public package toward `SensationParams`
3. Clean import/package boundaries
4. Build one trusted end-to-end semantic smoke path
5. Only then resume deeper full-body and hardware expansion

---

## License

MIT
