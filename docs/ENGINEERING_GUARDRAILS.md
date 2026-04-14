# HAPTOS Engineering Guardrails

## Purpose

This document translates the mission into organizational, architectural, and engineering constraints.

Use it when making decisions about:

- codebase cleanup
- architecture changes
- roadmap sequencing
- ownership boundaries
- model and hardware integration

If [MISSION.md](/Users/joon/ycarus/HaptOS-v1-main/docs/MISSION.md) explains why HAPTOS exists, this document explains how engineering should avoid drift.

## Core Invariant

The most important invariant in HAPTOS is:

```text
contact physics -> tactile semantics -> hardware encoding
```

The middle layer is the strategic asset.

It should remain stable even if we change:

- neural model family
- actuator type
- packet format
- firmware implementation
- inference backend
- simulator or sensor source

If a change improves a model but weakens the contact-to-semantics contract, it is probably not a good platform decision.

## Architecture North Star

### Canonical runtime

The canonical runtime should be the perceptual v2 pipeline:

```text
ContactPatch -> Feature extraction -> SensationParams -> shaping -> translator -> hardware/runtime
```

This should be treated as the platform path.

### Legacy runtime

The older `CueParams` path should be treated as one of:

- transitional compatibility
- research legacy
- migration burden to retire

It should not remain a co-equal architecture indefinitely.

### Stable boundaries

The boundaries we should preserve are:

1. Physics/contact layer
   Raw contact, motion, material, body location, timing.

2. Tactile semantics layer
   Hardware-agnostic meaning such as impact, resonance, texture, slip, and pressure.

3. Body/context adaptation layer
   Somatotopic shaping, safety limits, context scaling.

4. Device translation layer
   Deterministic mapping into actuator-specific commands, packets, and firmware behavior.

## Engineering Principles

### Prefer semantic stability over model cleverness

A better model is valuable only if it preserves or improves the semantics contract.

### Keep learned and deterministic responsibilities separate

Learned systems should infer tactile meaning.
Deterministic systems should handle shaping, safety, translation, and protocol behavior unless there is a strong reason otherwise.

### Be honest about status

Docs, examples, demos, and packaging must reflect what actually runs.
A platform with overstated readiness accumulates architectural debt quickly.

### Optimize for transfer

A result that only works on one model, one scene, or one actuator is a research artifact, not yet a platform capability.

### Optimize for evaluation

Every major subsystem should have measurable success criteria:

- fidelity
- latency
- stability
- portability
- controllability
- task usefulness

## Different Evidence Bars

We should use the same mission with different acceptance bars.

### Embodied intelligence track

Allowed:

- black-box models
- weak interpretability
- simulation-first iteration
- faster loops and provisional metrics

Required:

- contact grounding
- measurable interfaces
- reproducibility
- transfer testing across tasks, bodies, or hardware proxies

### Human HCI track

Allowed:

- iterative perceptual heuristics
- staged hardware rollout

Required:

- psychophysical validation
- comfort and fatigue awareness
- consistency and trust
- safety constraints
- user-facing repeatability

## Organization Recommendations

The cleanest long-term organization is by layer ownership, not by isolated demos.

### 1. Platform Core

Owns:

- schemas
- public runtime contracts
- packaging
- compatibility boundaries
- architecture docs

### 2. Perception and Intelligence

Owns:

- feature extraction
- model architectures
- training pipelines
- evaluation datasets
- embodied intelligence integration

### 3. Device Runtime

Owns:

- shaping
- translators
- protocol definitions
- firmware interfaces
- drivers and synchronization

### 4. Validation

Owns:

- end-to-end test scenarios
- latency/performance benchmarks
- transfer evaluations
- human-study scaffolding when applicable

## Codebase Cleanup Priorities

### Priority 1: Choose the canonical platform path

Decide that `SensationParams` is the primary platform representation and reflect that everywhere:

- docs
- SDK
- tests
- examples
- migration language

### Priority 2: Remove boundary confusion

Reduce the number of parallel concepts that mean nearly the same thing.

Examples:

- legacy `CueParams` vs `SensationParams`
- old renderer vs v2 renderer
- public SDK path vs internal research path

### Priority 3: Eliminate import and packaging hacks

Remove patterns like:

- `sys.path.append('src')`
- cross-package `from src...` assumptions in public package code
- examples that only work from repo root

### Priority 4: Make docs truthful

Examples, quickstarts, and migration guides should match reality.
Anything aspirational should be labeled as planned, not presented as current platform behavior.

### Priority 5: Manage artifacts explicitly

Model checkpoints, demo assets, fixture data, and firmware expectations need a clear strategy:

- checked in
- generated by script
- downloaded by setup
- or mocked in tests

### Priority 6: Build one trusted end-to-end path

There should be a single smoke-tested path that proves the platform story:

```text
simulated or sensed contact -> semantics -> shaping -> translator -> driver or mock runtime
```

If this path is reliable, the rest of the system can evolve around it.

## Architectural Decision Rules

Before introducing a new subsystem, ask:

1. Which layer owns this concern?
2. Is this semantic, translational, or device-specific?
3. Does it belong in the stable middle layer or at the edges?
4. Will it generalize across hardware and tasks?
5. Can we evaluate it independently?

If the ownership or layer is unclear, the design is probably not mature enough yet.

## Planning Horizons

### Horizon 1: Refocus and make truthful

Goals:

- unify around tactile semantics
- fix docs and public surfaces
- clean packaging and imports
- identify canonical runtime

### Horizon 2: Strengthen the proving ground

Goals:

- improve embodied intelligence workflows
- make contact-to-semantics evaluation repeatable
- validate transfer across tasks and hardware abstractions

### Horizon 3: Expand to validated human haptics

Goals:

- psychophysical calibration
- user studies
- comfort and consistency constraints
- product-quality device loops

## Immediate Engineering Choices

If we were choosing today, the best default choices are:

- Treat `SensationParams` as the canonical platform abstraction.
- Treat translators and firmware as encoders of shared semantics, not separate product definitions.
- Treat embodied intelligence as the first proving ground.
- Keep human-facing haptics as a major destination with a higher validation bar.
- Prefer fewer, cleaner, testable runtime paths over multiple overlapping architectures.

## Decision Filter

When unsure, ask:

Does this make the tactile semantic layer clearer, more stable, more measurable, or more portable?

If not, it is probably drift.
