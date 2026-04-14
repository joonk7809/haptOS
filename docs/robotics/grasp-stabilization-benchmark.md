# Grasp Stabilization Benchmark (Hand-Level Proving Ground)

## Status
Canonical benchmark spec for the first robotics proving phase.

## Purpose
This benchmark tests whether HAPTOS tactile semantics improve **hand-level grasp stabilization under perturbation**.

It is the first proving ground for robotics use of HAPTOS and is intentionally narrow:

- **In scope**: one robotic hand, grasp maintenance, disturbance rejection, contact recovery, transfer across held objects and perturbations
- **Out of scope**: whole-body behavior, locomotion, arm-level planning, in-hand reorientation, general manipulation policy research

Broader robotics expansion is **gated on this hand-level proof**. No full-body benchmark work should be treated as on the critical path until this benchmark shows clear value.

## Benchmark Question
Given the same robot hand, controller class, and sparse sensing budget, does HAPTOS improve grasp stability and recovery compared with weaker tactile representations?

## Canonical Task Definition
The task is a static grasp-and-hold benchmark with external perturbations.

1. The hand approaches and closes around a test object.
2. The object must enter a stable held state for a short pre-perturbation dwell.
3. A deterministic perturbation schedule is applied.
4. The controller must prevent drop, prevent uncontrolled slip, and recover stable hold if disturbed.
5. The episode ends after the perturbation window or on failure.

This benchmark evaluates tactile value for **stabilization**, not for object acquisition speed or dexterous repositioning.

## Scope and Sensor Profile
- **Embodiment**: single hand only
- **Minimum sensing profile**: sparse taxels + proprioception
- **Semantic contract**: `ContactPatch -> SensationParams` with `SensationParams` unchanged
- **Controller consumption**: via the separate controller observation adapter, not by exposing HAPTOS internals

## Object Families
The benchmark must include at least these hand-level object families:

1. **Rigid primitives**
   - Examples: cylinder, box, sphere
   - Purpose: establish baseline grasp stabilization on simple geometry
2. **Low-friction household forms**
   - Examples: smooth bottle, coated can, smooth rectangular case
   - Purpose: force slip-sensitive control behavior
3. **Compliant / crushable objects**
   - Examples: foam block, soft bottle, deformable cup
   - Purpose: test whether the representation supports recovery without over-squeezing

Harness fixtures should tag each object with at least:

- family
- geometry class
- size bucket (small / medium / large)
- nominal mass bucket
- friction bucket (low / medium / high)
- compliance bucket (rigid / semi-compliant / compliant)

## Episode Structure
Each episode uses the same phase timing unless a later harness document explicitly overrides it:

1. **Acquire window**: up to 2.0 s to establish grasp
2. **Pre-perturbation dwell**: 0.5 s of stable hold
3. **Perturbation window**: 2.0 s with scheduled disturbances
4. **Post-perturbation hold**: 0.5 s to confirm recovery

Terminate early on hard failure:

- object dropped
- object leaves hand workspace bounds
- uncontrolled slip exceeds failure threshold
- controller saturates for a fixed safety window without re-stabilizing

## Perturbation Protocol
The canonical perturbation protocol is a **three-stage disturbance schedule** applied after stable hold is achieved.

### Stage A: Tangential translation pulses
- 4 pulses
- each pulse: 100 ms
- inter-pulse gap: 150 ms
- direction set: +x, -x, +y, -y in object frame
- amplitude levels: easy / medium / hard

### Stage B: Wrist-frame rotational disturbance
- 2 signed yaw disturbances
- each disturbance: 150 ms
- gap: 200 ms
- amplitude levels: easy / medium / hard

### Stage C: Vertical load shock
- 1 downward or upward load transient
- duration: 120 ms
- amplitude levels: easy / medium / hard

All perturbations must be deterministic and replayable from a fixture file. Later harness work should store them as timestamped events with amplitude, direction, and disturbance type.

## Success and Failure Criteria
### Primary success metric
**Episode success rate**: fraction of episodes that finish without drop and with stable hold restored by episode end.

An episode counts as success only if all are true:

- no drop event occurred
- object pose remained within the allowed hold envelope at episode end
- slip magnitude returned below the stable-slip threshold during the post-perturbation hold

### Recovery metric
**Recovery latency**: elapsed time from perturbation onset to return to stable hold.

Stable hold recovery means all of the following are simultaneously true for a fixed dwell window:

- slip estimate remains below threshold
- object pose error returns within the hold envelope
- commanded grip no longer trends upward as an emergency correction

Report median, P90, and failure-to-recover rate.

### Transfer metric
**Held-out transfer score**: relative episode success and recovery latency on unseen object/perturbation combinations versus seen combinations.

At minimum, hold out:

- one object family member per family
- one perturbation amplitude-direction combination per stage

Transfer reporting must include:

- seen success rate
- unseen success rate
- seen median recovery latency
- unseen median recovery latency
- generalization gap

## Secondary Measurements
These are required for harness logging even if they are not the headline metric:

- peak slip excursion per perturbation
- cumulative object pose deviation during perturbation window
- drop count
- re-grasp count (should be zero in this benchmark; nonzero implies benchmark escape)
- grip effort integral during episode
- contact-loss events and duration

## Baseline Matrix
The benchmark must compare exactly these four conditions:

1. **no-feedback**
   - controller runs without tactile feedback beyond nominal open-loop grasp policy or proprio-only fallback
2. **raw-contact**
   - controller consumes raw sparse contact/taxel values and proprioception
3. **feature-vector**
   - controller consumes `FeatureExtractorV2` outputs and proprioception
4. **semantics**
   - controller consumes `SensationParams`-derived observations and proprioception

The robot hand, controller family, training budget, perturbation schedule, and object set must remain matched across all four conditions.

## Canonical Comparison Rules
- Same train/validation/test split for every condition
- Same episode budget for every condition
- Same controller architecture class unless a harness doc explicitly justifies otherwise
- Same sparse sensing inputs upstream of representation conversion
- No hidden access to HAPTOS FSM internals, force-history buffers, or translator state

## Required Benchmark Outputs
Each benchmark run should emit a machine-readable summary suitable for later harness tasks:

- benchmark version
- object family and object ID
- perturbation script ID
- controller condition (`no-feedback`, `raw-contact`, `feature-vector`, `semantics`)
- success/failure label
- recovery latency
- peak slip excursion
- final pose error
- grip effort integral
- contact-loss count
- notes for deterministic failure reason

## Acceptance Signal for HAPTOS Value
This benchmark should be considered a positive proving result only if **semantics** shows a repeatable advantage over **raw-contact** and **feature-vector** on at least one of:

- higher episode success under matched perturbation difficulty
- lower median/P90 recovery latency
- smaller transfer gap on held-out objects or perturbations

Single-object wins or demo-only examples do not count as proof.

## Non-Claims
- This spec does **not** claim real-hardware readiness.
- This spec does **not** define a full robotics benchmark suite.
- This spec does **not** treat success here as evidence for whole-body or locomotion tasks.

## Follow-On Implementation Targets
Later engineering tasks should use this spec to build:

1. object fixture manifests
2. deterministic perturbation scripts
3. replayable benchmark episodes
4. result schemas and evidence capture
5. comparative harnesses for the four baseline conditions
