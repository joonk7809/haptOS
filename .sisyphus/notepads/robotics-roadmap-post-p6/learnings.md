# Learnings

 ## 2026-04-09: Robotics Boundary Definition
 - Clear boundaries prevent robotics scope creep from diluting the core semantic mission.
 - Naming integration seams (`sensor ingress adapter`, `controller observation adapter`) simplifies the onboarding process for new robot platforms.
 - A schema freeze at the start of a new phase provides the stability needed for parallel development of adapters and policies.

## 2026-04-09: Grasp Stabilization Benchmark Scope
- The first robotics benchmark stays hand-level and disturbance-focused so later harness work can measure semantic utility without expanding into general manipulation.
- A useful proving ground needs fixed object families, a replayable perturbation schedule, and matched comparison conditions (`no-feedback`, `raw-contact`, `feature-vector`, `semantics`).
- Recovery latency and held-out transfer gaps are required alongside success rate; otherwise the benchmark can overfit to a single easy grasp regime.

## 2026-04-09: Sparse-Sensor Ingress Contract
- `ContactPatch` can stay clean only if provenance, confidence, calibration version, and taxel membership live in an adapter-owned sidecar instead of the core schema.
- `FeatureExtractorV2` currently assumes fixed-rate history; robotics ingress therefore needs explicit rate normalization rather than passing through raw sparse sensor timing.
- The safest low-information behavior is asymmetric: default unknown shear/velocity/area/material explicitly, but omit the patch entirely when normal force itself cannot be trusted.

## 2026-04-09: Controller Observation Contract
- The safest controller-facing contract is a wrapper around canonical semantic fields plus a small deterministic summary layer, not a mutation of `SensationParams` itself.
- Short-horizon stabilization signals can stay audit-friendly if they use only the current semantic frame, explicit metadata, and at most the previous published observation for the same body part.
- Confidence belongs to provenance, freshness, and default-handling metadata; it must not come from hidden model belief or controller-side policy state.

## 2026-04-09: Replay and Observability Contract
- Replay and observability require a multi-stage trace contract that captures the state at every boundary: raw sensor, normalized contact, semantic output, and derived observation.
- Evidence integrity is maintained by enforcing monotonic timestamps, deterministic sequence IDs, and standardized path conventions under `.sisyphus/evidence/`.
- The contract now makes `sequence_id` and final QA evidence paths explicit in-schema and in-path.

## 2026-04-09: Timing Threshold Normalization
- A 1 kHz ingress clock keeps `force_delta` anchored to a 10 ms window, which preserves onset meaning across robotics sample rates.

## 2026-04-09: Semantic Evaluation Harness Spine
- A trustworthy first robotics harness can stay artifact-light by replaying stored `normalized_contact` records directly through `SomatotopicRouter -> NeuralRendererService_v2 -> shape() -> translator` with deterministic in-memory weights.
- Serializing shaped `SensationParams` to the canonical 38-byte packet and round-tripping them back to floats gives stable golden fixtures without depending on trained checkpoints or live simulation assets.
- Four seed cases are enough for the first spine: nominal grasp, perturbation slip, staged contact loss, and sparse-input degradation without fake onset.

## 2026-04-09: Task 8 Streaming Runtime
- A deterministic stream can preserve batching decisions without inventing a robotics-only stack by maintaining active canonical `ContactPatch` state per body part and replaying that active set through routing/prioritization/rendering on each ingress tick.
- Visible degradation is easier to audit when each tick emits both per-contact policy outcomes (`neural`, `lookup`, `dropped`, `held`) and explicit runtime log entries (`stale_input`, `contact_loss`, `reordered_event`, `load_shed`).

## 2026-04-09: Task 9 Sparse Taxel + Proprio Adapter
- The adapter can stay embodiment-agnostic by making every robot surface/taxel/body mapping a config object and emitting only canonical `ContactPatch` plus sidecar metadata.
- Confidence remains auditable when it is a deterministic roll-up of dropout, normalization mode, staleness, and explicit defaulted fields rather than a hidden model belief.
- Reusing the existing replay contract (`normalized_contact` records) lets sparse ingress feed both the harness and stream runtime without a second robotics-specific execution path.

## 2026-04-09: Task 10 Semantic Observation Adapter
- The controller-safe adapter can satisfy grasp-stabilization needs with just one frame of per-body memory: previous published observation is enough for `contact_transition`, `load_rate_per_s`, and `load_trend`.
- `contact_present` must ignore resonance-only energy so post-impact ringing does not masquerade as active grasp contact.
- Bound and audit-friendly confidence works best when the adapter validates metadata range upfront and derives `semantic_confidence` from explicit ingress/freshness values only.

## 2026-04-09: Task 11 Contact-Loss Semantics
- Explicit contact-loss handling is already implemented as a first-class runtime state, not an implicit absence.
- Aggregation must resolve contradictions deterministically so stale residual signals cannot override a confirmed loss.
- Provenance and confidence are carried through runtime and observation outputs so downstream consumers can audit why contact was kept or dropped.

## 2026-04-09: Task 12 Comparative Benchmark Harness
- The benchmark stays controller-light by normalizing each condition into a tiny `ControllerFeedback` surface and keeping the grip-only controller in `src/robotics/`, not inside semantic core modules.
- For CI-safe comparisons, fixture-driven perturbation episodes plus a deterministic lightweight plant are enough to produce per-condition control, recovery, transfer, and latency metrics without live simulation assets.
- The canonical semantic condition is more stable in this harness when semantic inference is treated as per-frame representation generation rather than depending on long hidden runtime carryover from previous benchmark steps.

## 2026-04-09: Task 13 Sparse-Input Regression Gate
- NaN safety is best enforced at the sparse ingress boundary: invalid normal force should drop the patch, while invalid shear/velocity/area values should default explicitly with provenance.
- The robotics regression suite should assert packet header/length stability from the replay harness, not just from schema unit tests, so semantic packet drift is caught where the robotics path consumes it.
- Low-information contact is safest when the adapter remains deterministic and bounded even as it falls back to explicit defaults and unknown material hints.

## 2026-04-09: Task 14 Four-Way Comparison
- In the current deterministic fixture set, the semantic condition is the only one that completes every episode successfully, even though it carries the highest observation latency.
- Raw-contact and feature-vector baselines improve some intermediate metrics but still fail the final post-perturbation hold checks under this harness.
- Reporting must preserve the caveat that the benchmark currently uses per-frame semantic inference, so longer-horizon temporal semantic carryover is not yet represented fully.

## 2026-04-10: Task 15 Transfer-Oriented Fixture Manifest
- A tiny committed manifest is enough to make robotics fixture governance explicit without adding new assets or widening the benchmark surface.
- Comparative benchmark diversity is best enforced at the fixture layer: multiple families, multiple perturbation classes, and seen/unseen splits are the signal.

## 2026-04-10: Task 16 Optional Ingress Sidecar
- The safest sidecar seam is cross-field completion, not contact invention: measured shear can seed missing velocity, and measured velocity can seed missing shear, while `force_normal` remains the hard gate for emission.
- Explicit sidecar audit metadata keeps the experiment reversible; downstream code can ignore it safely, but replay/debug tooling still sees exactly when assistance happened.
- The existing comparative harness is enough for an A/B experiment if the sidecar report stays honest about the current per-frame semantic-inference limitation.

## 2026-04-10: Task 17 Load / Latency Benchmark
- Deterministic multi-contact benchmarking is most trustworthy when it uses replay outputs plus an explicit load model instead of wall-clock timing noise.
- Load-shed, drop, stale-input, and contact-loss behavior must remain first-class reported outcomes rather than hidden behind a single latency median.
82: 
83: ## 2026-04-13: Task 18 Truthful Robotics Path
84: - Publishing a truthful robotics path requires grounding all claims in existing evidence (Task 14/17) and explicitly stating limitations (deterministic benchmark, per-frame inference).
85: - A "smoke test" example that exercises the full Ingress -> Runtime -> Observation path is the best way to prove the robotics spine is functional and ready for contributors.
86: - Phase gates provide a clear roadmap for moving from the current hand-level proving ground to hardware validation and full-body scaling.
87: 
88: ## 2026-04-13: Task 18 Diagnostics Fix
89: - Smoke test examples must explicitly handle optional fields (e.g., `filtered_contact`) and use type casting for Literal types (e.g., `NormalizationMode`) to pass strict static analysis.
90: 
91: ## 2026-04-13: Final QA Evidence
92: - Final QA evidence paths were materialized, grounding the robotics path in verified repo state.
