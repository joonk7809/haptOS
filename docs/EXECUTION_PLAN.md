# HAPTOS Execution Plan

## Purpose

This document converts the mission and engineering guardrails into a repo-specific plan.

It is intended to answer:

- what we are standardizing on
- what we are deprecating
- what we should clean up first
- how engineering should organize work
- which file areas should change next

Use this together with:

- [MISSION.md](/Users/joon/ycarus/HaptOS-v1-main/docs/MISSION.md)
- [ENGINEERING_GUARDRAILS.md](/Users/joon/ycarus/HaptOS-v1-main/docs/ENGINEERING_GUARDRAILS.md)

## Decision Summary

These are the working decisions for the next phase of HAPTOS.

### D1. `SensationParams` is the canonical platform abstraction

The stable middle layer is tactile semantics, represented by `SensationParams`.

This is the long-term contract between:

- physics and contact understanding
- learned perception
- shaping and translation
- hardware and firmware

### D2. `CueParams` becomes legacy compatibility, not the product center

`CueParams` may remain temporarily for:

- backward compatibility
- model export validation
- legacy experiments
- firmware transition

It should not continue to define the public architecture.

### D3. The canonical platform runtime is the v2 path

The intended runtime is:

```text
ContactPatch -> FeatureExtractorV2 -> NeuralRenderer_v2 -> SensationParams
             -> somatotopic shaping -> translator -> hardware encoding
```

This should be the path reflected in:

- SDK APIs
- docs
- tests
- examples
- demos

### D4. Public APIs should expose semantic objects, not legacy synthesis instructions

Public SDK surfaces should bias toward:

- `ContactPatch`
- `FilteredContact`
- `SensationParams`
- hardware/runtime abstractions that encode those semantics downstream

Public APIs should stop centering `CueParams`.

### D5. Embodied intelligence is the proving ground

The fastest legitimate wedge is embodied intelligence and contact-rich research.

That means we prioritize:

- simulation-first pipelines
- repeatable evaluation
- hardware-agnostic semantics
- measurable transfer

Human-facing haptics remains a major destination, but it should not force premature claims of product readiness.

## Current Repo Reality

The repo currently mixes two architectural generations.

### What already aligns with the target

- `ContactPatch` as a physically grounded input
- `SensationParams` as a tactile semantics representation
- v2 feature extraction and neural rendering
- somatotopic shaping
- translator-based hardware mapping
- public `haptos` package defaults to the semantic runtime
- semantic mock and serial driver paths are implemented
- host-side scaling primitives are implemented and test-covered
- multi-driver orchestration is implemented and test-covered
- v2 weights export is implemented and test-covered
- firmware-side semantic packet decoding and semantic synthesis helpers are implemented and test-covered
- semantic schema/runtime regression coverage exists across `tests/`

### What currently creates drift

- packaging/import structure is fragile
- some legacy runtime and firmware paths still coexist with the canonical semantic runtime
- physical-device behavior is still not hardware-validated in CI
- full-body physical assets/models remain incomplete or aspirational in places
- firmware embedded inference/runtime still mixes generations (`inference_core.h`, `HaptosRuntime.ino`)

## Repo-Level Architectural Choices

### 1. Public package direction

The `src/haptos/` package should become the clean public platform surface.

It should represent the canonical runtime, not a wrapper around the old research path.

### 2. Legacy isolation

Legacy v0/v1 stack components should be clearly scoped as legacy.

Candidate legacy areas:

- `src/inference/combined_predictor.py`
- `src/inference/neural_renderer.py`
- `src/inference/adapters.py`
- `src/models/nn_v0.py`
- training and data generation flows tied specifically to `CueParams`

This does not necessarily mean deletion now.
It does mean they should stop defining the main architecture.

### 3. Device runtime separation

The codebase should preserve this downstream flow:

```text
SensationParams -> shaping -> translation -> protocol/driver -> firmware
```

This separation matters because hardware-specific decisions should not leak back into the semantic layer.

### 4. Truthful documentation

A document can describe either:

- current reality
- or target architecture

It must say which one it is.

The repo should stop mixing aspirational and current-state language without labels.

## Ownership Map

### Platform Core

Primary directories:

- `src/core/`
- `src/haptos/`
- `pyproject.toml`
- key architecture docs

Responsibilities:

- schema stability
- public API contracts
- packaging
- versioned migration boundaries

### Perception and Intelligence

Primary directories:

- `src/converter/`
- `src/models/`
- `src/inference/`
- `src/training/`
- `src/data_generator/`
- `src/tuning/`

Responsibilities:

- feature extraction
- semantic prediction
- training and evaluation
- embodied intelligence workflows

### Device Runtime

Primary directories:

- `src/rendering/`
- `src/hardware/`
- `firmware/`

Responsibilities:

- shaping
- translator logic
- protocol definitions
- driver interfaces
- firmware encoding

### Validation

Primary directories:

- `tests/`
- validation docs and fixtures

Responsibilities:

- trusted smoke paths
- platform regression tests
- latency checks
- transfer checks

## Cleanup Tracks

### Track 1: Public Surface Cleanup

Goal:
Make the public package truthful, minimal, and aligned with the canonical semantics architecture.

Primary files:

- `src/haptos/__init__.py`
- `src/haptos/renderer.py`
- `src/haptos/driver.py`
- `src/haptos/simulation.py`
- `src/haptos/quickstart.py`
- `src/haptos/homunculus.py`
- `pyproject.toml`

Key actions:

- remove public references that imply `CueParams` is the long-term output
- stop exposing broken or misleading example flows
- eliminate public reliance on `from src...` style imports
- define one supported end-to-end public path

Status:

- major progress complete
- public `haptos` surface now defaults to semantic runtime
- remaining work is mostly example/artifact ergonomics, not architectural direction

### Track 2: Runtime Consolidation

Goal:
Reduce the codebase from two co-equal runtimes to one platform runtime plus legacy compatibility.

Primary files:

- `src/inference/neural_renderer_v2.py`
- `src/models/nn_v2.py`
- `src/converter/feature_extractor_v2.py`
- `src/rendering/somatotopic_shaper.py`
- `src/hardware/translators.py`
- legacy v0/v1 runtime files

Key actions:

- declare v2 as canonical in code comments and docs
- keep legacy files operational only if needed for migration or training
- avoid adding new platform features to legacy runtime
- define a deprecation boundary for `CueParams`

Status:

- major progress complete on host/runtime side
- remaining runtime split is concentrated in legacy firmware inference and older research-lineage modules

### Track 3: Import and Packaging Cleanup

Goal:
Make the repo usable as an actual package, not only as a repo-root research workspace.

Primary files:

- `pyproject.toml`
- all modules using `sys.path.append('src')`
- public package modules that import `src.*`

Key actions:

- remove `sys.path.append('src')`
- convert imports to package-safe module paths
- ensure entrypoints reflect code that actually runs
- ensure examples do not require accidental repo-root assumptions

Status:

- maintained public code paths have been cleaned substantially
- broader research/legacy modules still contain older import patterns

### Track 4: Truthful Docs and Examples

Goal:
Align all docs with either current runtime or explicitly labeled target runtime.

Primary files:

- `README.md`
- `ARCHITECTURE.md`
- `docs/MIGRATION_SENSATIONPARAMS.md`
- `docs/FULL_BODY_IMPLEMENTATION.md`
- quickstart and demo docs

Key actions:

- separate current status from target architecture
- mark unsupported features honestly
- update examples to match canonical runtime
- stop documenting nonexistent parameters or flows

Status:

- major progress complete
- core docs now distinguish current truth from target architecture
- remaining work is keeping planning docs synchronized as deeper firmware/training work lands

### Track 5: Artifact Strategy

Goal:
Make model checkpoints, assets, and fixtures explicit and reproducible.

Status:

- artifact policy is now documented
- canonical CI path is artifact-light
- remaining work is optional asset/bootstrap ergonomics rather than hidden assumptions

Primary areas:

- demo assets
- trained checkpoints
- fixture model files
- firmware expectations

Key actions:

- choose which artifacts are committed, generated, downloaded, or mocked
- ensure tests do not silently depend on missing local files
- ensure demos degrade gracefully when optional artifacts are absent

### Track 6: Validation Spine

Goal:
Create one trusted platform path with repeatable tests.

Target test path:

```text
ContactPatch -> SensationParams -> shaping -> translation -> mock driver/protocol
```

Key actions:

- add a platform smoke test around the canonical runtime
- distinguish legacy tests from platform tests
- keep schema, translation, and protocol tests fast and reliable
- only add broader scenario tests once the spine is trusted

## Immediate File-Level Decisions

### `src/haptos/__init__.py`

Should describe the semantic architecture, not the legacy `CueParams` path.

Decision:

- stop presenting `CueParams` as the central public output
- update the examples to reflect filtered contacts and semantic outputs

### `src/haptos/renderer.py`

Currently behaves like a wrapper around the old runtime.

Decision:

- either repoint this to the v2 renderer
- or explicitly mark it as legacy and introduce a canonical semantic renderer wrapper

Preferred direction:

- `Renderer` should emit `SensationParams`

### `src/haptos/driver.py`

Currently centers the old driver input contract.

Decision:

- the public driver layer should accept semantic inputs or a higher-level runtime object, then handle shaping and translation downstream

Preferred direction:

- keep hardware encoding behind the driver/runtime boundary

### `src/haptos/quickstart.py`

This file should represent the single trusted demo path.

Decision:

- it must only show flows that actually run with committed or clearly managed artifacts
- it should demonstrate the canonical semantic runtime, not a broken legacy wrapper path

### `src/inference/neural_renderer_v2.py`

This should become the main semantic rendering service.

Decision:

- this is the center of the canonical runtime unless replaced by a cleaner wrapper

### `src/inference/neural_renderer.py`

Decision:

- legacy compatibility only
- no new platform-facing features unless required for migration

### `src/core/schemas.py`

Decision:

- keep both schemas for now if necessary
- but treat `SensationParams` as the strategic semantic contract
- document `CueParams` as legacy compatibility

### `tests/`

Decision:

- split tests conceptually into `platform`, `legacy`, `hardware`, and `research/integration`
- platform tests should be artifact-light and fast

## Phased Plan

### Phase 1: Refocus the public story

Objective:
Make the codebase honest about what the platform is.

Deliverables:

- public docs point to tactile semantics
- public examples stop implying broken legacy flows
- migration and architecture docs distinguish current vs target state
- `SensationParams` is declared canonical

### Phase 2: Clean package and imports

Objective:
Make the repo installable and internally consistent.

Deliverables:

- import paths cleaned up
- `sys.path.append('src')` removed from maintained paths
- public package modules use package-safe imports
- entrypoints align with actual runtime behavior

### Phase 3: Consolidate runtime around v2

Objective:
Make one runtime trustworthy.

Deliverables:

- canonical semantic renderer path
- driver/runtime boundary aligned with shaping and translation
- legacy path contained and documented

### Phase 4: Establish the validation spine

Objective:
Create a trustworthy platform core.

Deliverables:

- one end-to-end smoke test
- schema and translator regression coverage
- protocol path validated through mock runtime

### Phase 5: Expand embodied intelligence workflows

Objective:
Use the cleaned platform to support research and transfer.

Deliverables:

- task-focused evaluation loops
- clearer data and model lifecycle
- transfer checks across tasks, body regions, or hardware abstractions

## What We Should Not Do Right Now

- do not add more public features on the legacy `CueParams` path
- do not add more undocumented parallel runtimes
- do not claim serial hardware or full-body readiness where the runtime is not yet truthfully packaged
- do not expand demos faster than we can maintain one trusted path
- do not collapse semantic and hardware-specific concerns back together

## Success Criteria

We will know this refocus is working when:

- a newcomer can identify the canonical runtime in under five minutes
- docs, examples, and package APIs all describe the same architecture
- one end-to-end semantic pipeline runs reliably
- legacy compatibility is explicit rather than accidental
- new engineering decisions naturally reinforce the contact-to-semantics contract

## Next Working Pass

The next implementation pass should focus on:

1. public API and docs cleanup
2. packaging/import cleanup
3. canonical runtime selection in `src/haptos/`
4. trusted platform smoke tests

That sequence creates the least drift while giving the team a stable base for deeper architectural work.
