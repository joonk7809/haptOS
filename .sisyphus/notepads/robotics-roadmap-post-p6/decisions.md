# Decisions

 ## 2026-04-09: Robotics Extension Boundaries
 - HAPTOS is frozen as semantics middleware. It will not host robot policies, RL logic, or action spaces in core `src/`.
 - `SensationParams` is frozen in its 38-byte `0xBB 0x66` format for the first robotics proving phase.
 - Two explicit extension seams are established: `sensor ingress adapter` and `controller observation adapter`.

## 2026-04-09: Canonical Robotics Benchmark Scope
- The first canonical robotics benchmark is grasp stabilization under perturbation for a single hand only; full-body expansion is explicitly gated on success here.
- The benchmark comparison matrix is fixed to exactly four conditions: `no-feedback`, `raw-contact`, `feature-vector`, and `semantics`.
- The benchmark must track not just episode success, but also recovery latency and held-out transfer on unseen object/perturbation combinations.

## 2026-04-09: Sparse-Sensor Ingress Contract
- The robotics ingress adapter owns all robot-specific sensing concerns and must stop at canonical `ContactPatch` emission plus sidecar provenance metadata.
- `FilteredContact` remains canonical router output; ingress adapters may bundle it for convenience, but cue masks and rendering tiers must still come from `SomatotopicRouter` / `Homunculus`.
- The first robotics ingress contract normalizes sparse taxels + proprio onto a 1 kHz ingress clock so `FeatureExtractorV2.force_delta` keeps its intended ~10 ms meaning.
- Missing tangential force, velocity, area, or material information must degrade via explicit deterministic defaults or patch omission, never via hidden heuristics.

## 2026-04-09: Controller Observation Contract
- The controller-facing contract is `ControllerObservationV1`: canonical semantic pass-through fields plus deterministic summaries for `contact_present`, `contact_transition`, `slip_risk`, `slip_event`, `load_rate_per_s`, `load_trend`, and provenance/confidence fields.
- The only permitted short-horizon adapter memory is the previous published observation for the same `body_part_id`; force-history buffers, phase-FSM internals, and model hidden state are explicitly out of contract.
- HAPTOS owns semantic derivation and provenance roll-up; downstream controllers own multimodal fusion, policy state, and all action/reward logic.

## 2026-04-09: Replay and Observability Contract
- The canonical trace format for robotics is defined as a sequence of Stage Records within a Trace Envelope, supporting replay injection at any stage.
- Evidence storage is standardized under `.sisyphus/evidence/` with specific naming conventions to support automated auditing and benchmark reporting.
- Replay determinism is a requirement for all compliant HAPTOS robotics adapters.

## 2026-04-09: Timing Threshold Policy
- Robotics ingress will normalize to 1 kHz so the 10-frame `force_delta` window stays a 10 ms physical measure.

## 2026-04-09: Task 7 Harness Shape
- The initial robotics evaluation harness will inject only `normalized_contact` stage records and will explicitly avoid controller/policy logic.
- Golden outputs will be anchored on shaped semantic packet hex plus translated synthesis summaries, using deterministic untrained model weights instead of external checkpoints.
- Robotics fixture coverage for Task 7 is fixed to four deterministic replay cases: `nominal_grasp`, `perturbation`, `contact_loss`, and `sparse_input_degradation`.

## 2026-04-09: Task 8 Streaming Runtime Shape
- The deterministic streaming runtime extends the Task 7 harness spine instead of replacing it, reusing the canonical router, v2 renderer, shaper, and translators.
- Runtime policy is explicit and replayable: active contacts are held for at most 20 ms, non-monotonic records are dropped with `reordered_event` logs, and overload is surfaced as `load_shed` rather than silently skipping contacts.

## 2026-04-09: Task 9 Sparse Ingress Shape
- The concrete sparse sensor adapter will emit adapter-owned `IngressMetadata` sidecars and optional router-produced `FilteredContact`, but it will not mutate canonical schemas.
- The adapter's integration point is the existing `normalized_contact` replay record shape so harness/runtime consumers remain unchanged.
- Missing normal force remains a hard omission; missing shear, velocity, area, and material degrade via explicit defaults plus provenance labels.

## 2026-04-09: Task 10 Observation Adapter Shape
- `SemanticObservationAdapter` is the single deterministic implementation point for `ControllerObservationV1`, with no controller action/reward fields and no dependency on hidden HAPTOS internals.
- The adapter stores only the previous published observation per `body_part_id`; it does not keep force histories, phase state, or translator/runtime state.
- Metadata stays explicit via `ObservationMetadata`, and published `defaults_applied` preserves ingress/runtime ordering unchanged.

## 2026-04-09: Task 11 Contact-Loss Policy
- Contact loss is declared explicitly in the runtime/observation contract; the system must not infer continued contact from lingering semantics.
- Conflicting evidence is resolved by an explicit aggregation policy that prefers fresh, higher-confidence, non-stale inputs.
- Provenance and confidence remain part of published runtime and observation outputs so loss decisions stay explainable.

## 2026-04-09: Task 12 Benchmark Harness Shape
- The comparative benchmark implementation lives entirely under `src/robotics/` and `tests/robotics/`; no controller logic is embedded in canonical HAPTOS semantic modules.
- The four required conditions are fixed in code as `no-feedback`, `raw-contact`, `feature-vector`, and `semantics`, with one shared controller class consuming condition-normalized feedback.
- Benchmark outputs are machine-readable per-episode records plus per-condition summaries grouped into control-performance, recovery, transfer, and latency metrics.

## 2026-04-09: Task 13 Regression Gate Shape
- The robotics regression suite now treats canonical packet size/header checks as a replay-harness gate, not just a schema-level unit test.
- Sparse ingress uses explicit omission for untrusted normal force and explicit defaults for degraded shear/velocity/area/material paths.
- Controller-observation determinism remains a published contract: the same semantic sequence must reproduce identical observations after adapter reset.

## 2026-04-09: Task 14 Comparison Reporting
- Task 14 evidence is captured as machine-readable summary JSON plus short human-readable report/excerpt artifacts under `.sisyphus/evidence/`.
- The comparison report must stay truthful about the current harness limitation: semantic outputs are generated per frame, so temporal semantic carryover is not yet benchmarked as a first-class variable.

## 2026-04-10: Task 15 Transfer Fixture Governance
- Robotics transfer fixtures are governed by a committed manifest under `tests/robotics/fixtures/` rather than by implicit assumptions in the tests.
- The benchmark fixture contract stays CI-safe by rejecting downloaded artifacts and by keeping object-family diversity explicit.

## 2026-04-10: Task 16 Optional Ingress Sidecar
- The sidecar experiment lives entirely inside `src/robotics/sparse_sensor_ingress.py` as an adapter-owned seam; canonical schemas and downstream semantic/runtime modules remain unchanged.
- Sidecar use stays OFF by default and is audited explicitly via nested ingress metadata (`used`, `strategy_id`, `strategy_version`, `assisted_fields`).
- The first experiment only assists weak shear/velocity fields when one of them is already measured; it never fabricates contact when normal force is absent or untrusted.

## 2026-04-10: Task 17 Load / Latency Reporting
- Robotics latency evidence is captured as deterministic replay-based load modeling with explicit P50/P95/P99 metrics and visible degradation counts.
- The load benchmark keeps batching, drop policy, and `load_shed` behavior visible in evidence instead of optimizing them away for better headline numbers.
82: 
83: ## 2026-04-13: Task 18 Robotics Path Definition
84: - The robotics path is officially defined as `[Robot Sensors] -> Sparse Sensor Ingress -> HAPTOS Semantic Runtime -> Controller Observation -> [Robot Policy]`.
85: - `docs/robotics/ROBOTICS_PATH.md` is the canonical entry point for robotics development and truth.
86: - Expansion beyond hand-level grasp stabilization is gated on three milestones: Hardware Validation, Multi-Contact Scaling, and Temporal Semantic Integration.
