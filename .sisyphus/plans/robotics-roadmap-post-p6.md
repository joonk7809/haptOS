# Post-P6 Robotics / Physical-AI Roadmap for HAPTOS

## TL;DR

> **Quick Summary**: After P1-P6, HAPTOS should prove that `SensationParams` is not just a truthful internal abstraction but a useful, scalable tactile interface for robotic control under sparse sensing, real-time streaming, and contact-rich manipulation.
>
> **Deliverables**:
> - A hand-level robotics extension path that preserves the canonical invariant `contact physics -> tactile semantics -> hardware encoding`
> - A measurable grasp-stabilization proving ground using sparse taxels + proprioception
> - Explicit adapter boundaries for robot sensor ingress and controller-facing semantic consumption
> - Evaluation, replay, observability, latency, and transfer gates that prevent demo-driven drift
>
> **Estimated Effort**: XL
> **Parallel Execution**: YES - 3 major waves + final verification
> **Critical Path**: Task 1 -> Task 3 -> Task 9 -> Task 12 -> Task 14 -> Task 18 -> F1-F4

---

## Context

### Original Request
Create a high-cadence, high-detail roadmap extending the current P1-P6 queue so HAPTOS can become the tactile / feel layer for physical AI in robotics, especially dexterous-hand settings with minimal sensing for tactile adjustment during motor tasks.

### Interview Summary
**Key Discussions**:
- First proving-ground task family: **grasp stabilization**
- Minimal robotics sensing profile: **sparse taxels + proprioception**
- Primary milestone bar: **control performance**
- Automated test posture: **tests-after**, with agent-executed QA still mandatory

**Research Findings**:
- `AGENTS.md:394-433` defines the active queue P1-P6 and confirms deeper post-P6 work should include embodied-intelligence workflows, retraining, and scaling only after the canonical platform is stabilized.
- `docs/MISSION.md:25-42, 96-109, 188-201` makes embodied intelligence the first proving ground and requires architecture choices to stay legible in terms of manipulation, control, and transfer.
- `docs/ENGINEERING_GUARDRAILS.md:17-37, 40-75, 92-106, 239-295` requires stable semantic boundaries, transfer-oriented evaluation, deterministic translation/safety, and anti-drift decision filters.
- `docs/EXECUTION_PLAN.md:439-499` says embodied-intelligence expansion should happen only after a trustworthy runtime and validation spine exist.
- `examples/custom_homunculus.py:5-9` and `examples/grasp_demo.py:3-10` show robotics/manipulation is directionally aligned, but current examples are not yet the trusted path.

### Metis Review
**Identified Gaps** (addressed in this plan):
- Missing **sensor adapter boundary**: sparse robot sensing must map into `ContactPatch` without polluting core schemas.
- Missing **controller-consumer boundary**: robot control should consume semantic outputs through a separate observation adapter, not by mutating `SensationParams`.
- Missing **thesis test**: the roadmap must explicitly compare control performance using raw contact features vs `FeatureExtractorV2` output vs `SensationParams`.
- Missing **edge-case coverage**: sparse-input degeneration, light-grasp FSM dead zones, multi-contact coherence, contact-loss semantics, and variable sensor-rate effects must be planned directly.

---

## Work Objectives

### Core Objective
Turn HAPTOS into a robotics-ready tactile semantics middleware layer that remains faithful to the current v2 architecture while proving closed-loop control value in hand-level grasp stabilization under sparse sensing.

### Concrete Deliverables
- A post-P6 roadmap centered on **hand-level**, not full-body, robotic proving grounds
- Explicit **sensor-ingress**, **semantic-runtime**, and **controller-observation** boundaries
- A **comparative benchmark program** showing when tactile semantics outperforms or complements raw contact features
- A **truthful scaling path** from simulation to narrow sim-to-real pilots without schema drift

### Definition of Done
- [ ] A single trusted robotics extension path exists from sparse robot sensing to controller-consumable semantic observations without modifying the canonical `SensationParams` contract.
- [ ] Grasp-stabilization benchmarks define success metrics, perturbation protocols, and baseline comparisons.
- [ ] The roadmap includes latency, transfer, observability, and schema-stability gates that can be executed by agents.
- [ ] The plan keeps HAPTOS as semantics middleware, not end-to-end robot policy infrastructure.

### Must Have
- Preserve `SensationParams` as the stable semantic middle layer
- Keep learned components focused on contact/features -> semantics
- Keep shaping, translation, safety, schema, rate normalization, provenance, and packet behavior deterministic
- Prove control value at the hand level before reopening full-body ambitions
- Use truthful benchmarks, artifacts, and docs instead of demo-only claims

### Must NOT Have (Guardrails)
- No robot policy, RL, reward design, or motor-command logic in HAPTOS core `src/`
- No robot- or task-specific fields added to `SensationParams` to satisfy a single manipulation demo
- No full-body scaling work on the critical path before hand-level semantic utility is proven
- No claims of real-hardware readiness beyond what the repo can run and test truthfully
- No coupling of controller logic to HAPTOS internals such as force-history buffers or onset/FSM state

---

## Verification Strategy (MANDATORY)

> **ZERO HUMAN INTERVENTION** - ALL verification is agent-executed. No exceptions.
> Acceptance criteria requiring manual user testing are forbidden.

### Test Decision
- **Infrastructure exists**: YES
- **Automated tests**: Tests-after
- **Framework**: `pytest`
- **QA emphasis**: deterministic benchmark replay, schema checks, latency measurement, and comparative controller evidence

### QA Policy
Every task must include agent-executed QA scenarios and evidence paths.
Evidence saved to `.sisyphus/evidence/task-{N}-{scenario-slug}.{ext}`.

- **API / library / pipeline validation**: Use Bash with `python -m pytest`, small Python entrypoints, and protocol checks
- **CLI / runtime orchestration**: Use `interactive_bash` if a tmux session is required for streaming or replay loops
- **Benchmark evidence**: Save logs / JSON metrics / screenshots under `.sisyphus/evidence/`
- **Truthfulness checks**: verify docs and examples match actual executable paths

### Robotics-Specific Validation Gates
- **Schema stability gate**: `SensationParams` remains 38 bytes with header `0xBB 0x66`
- **Sparse-input gate**: degraded or partial robot sensing still produces bounded, non-NaN semantics or explicit deterministic fallbacks
- **Latency gate**: contact-to-observation P99 latency stays within budget under representative batched contact load
- **Comparative-value gate**: semantics-fed baselines are compared against raw-contact and feature-vector baselines
- **Transfer gate**: performance on unseen objects / perturbations is tracked explicitly, not inferred from training success

---

## Execution Strategy

### Parallel Execution Waves

> Maximize throughput by separating boundary-setting, runtime infrastructure, and proving-ground evaluation.
> The roadmap assumes P1-P6 are completed or nearly completed before these tasks are executed.

```text
Wave 1 (foundation / boundaries / measurable target):
├── Task 1: Freeze robotics extension boundaries and ADRs [writing]
├── Task 2: Specify grasp-stabilization proving ground [deep]
├── Task 3: Define sparse-sensor ingress contract [deep]
├── Task 4: Define controller observation contract [deep]
├── Task 5: Define replay / observability / evidence contract [unspecified-high]
└── Task 6: Make timing + FSM thresholds robotics-safe [unspecified-high]

Wave 2 (core runtime surfaces and adapters):
├── Task 7: Build semantic evaluation harness + golden traces [unspecified-high]
├── Task 8: Build deterministic streaming + replay runtime [deep]
├── Task 9: Implement sparse taxel + proprio ingress adapter [deep]
├── Task 10: Implement semantic observation adapter [deep]
├── Task 11: Implement provenance, contact-loss, and aggregation policy [unspecified-high]
└── Task 12: Build comparative controller benchmark harness [deep]

Wave 3 (proof, scaling gates, and truthful outward path):
├── Task 13: Add sparse-input and schema-stability regression suite [quick]
├── Task 14: Run raw-vs-feature-vs-semantics comparison [deep]
├── Task 15: Expand transfer-oriented datasets and perturbations [unspecified-high]
├── Task 16: Evaluate optional sensor-encoder sidecar without boundary drift [ultrabrain]
├── Task 17: Optimize latency / throughput / batching under load [unspecified-high]
└── Task 18: Publish truthful robotics path, examples, and phase gates [writing]

Wave FINAL (after all tasks — 4 parallel reviews):
├── F1: Plan compliance audit (oracle)
├── F2: Code quality + build/test review (unspecified-high)
├── F3: Real QA execution of all benchmark scenarios (unspecified-high)
└── F4: Scope fidelity / anti-drift review (deep)

Critical Path: 1 -> 3 -> 9 -> 12 -> 14 -> 18 -> F1-F4
Parallel Speedup: ~65-70% faster than strictly sequential execution
Max Concurrent: 6
```

### Dependency Matrix

- **1**: None -> 7, 9, 10, 11, 18
- **2**: None -> 7, 12, 14, 15, 18
- **3**: None -> 9, 11, 13, 15, 16
- **4**: None -> 10, 12, 14, 18
- **5**: None -> 7, 8, 12, 14, 18
- **6**: None -> 8, 9, 11, 13, 17
- **7**: 1, 2, 5 -> 12, 14, 15, 18
- **8**: 5, 6 -> 11, 12, 17
- **9**: 1, 3, 6 -> 11, 12, 13, 14, 15, 16
- **10**: 1, 4 -> 12, 14, 18
- **11**: 1, 3, 6, 8, 9 -> 12, 14, 17, 18
- **12**: 2, 4, 5, 7, 8, 9, 10, 11 -> 14, 15, 18
- **13**: 3, 6, 9 -> 14, 17, 18
- **14**: 2, 4, 5, 7, 9, 10, 11, 12, 13 -> 18
- **15**: 2, 3, 7, 9, 12 -> 16, 18
- **16**: 3, 9, 15 -> 18
- **17**: 6, 8, 11, 13 -> 18
- **18**: 1, 2, 4, 5, 7, 10, 11, 12, 13, 14, 15, 16, 17 -> F1-F4

### Agent Dispatch Summary

- **Wave 1**: 6 agents — T1 `writing`, T2-T4 `deep`, T5-T6 `unspecified-high`
- **Wave 2**: 6 agents — T7 `unspecified-high`, T8-T10-T12 `deep`, T11 `unspecified-high`
- **Wave 3**: 6 agents — T13 `quick`, T14 `deep`, T15 `unspecified-high`, T16 `ultrabrain`, T17 `unspecified-high`, T18 `writing`
- **FINAL**: 4 agents — F1 `oracle`, F2 `unspecified-high`, F3 `unspecified-high`, F4 `deep`

---

## TODOs

- [x] 1. Freeze robotics extension boundaries and ADRs

  **What to do**:
  - Write one architecture decision record that states HAPTOS remains semantics middleware, not a robot policy stack.
  - Define the two new extension seams explicitly: **sensor ingress adapter** and **controller observation adapter**.
  - Freeze `SensationParams` as unchanged during the first robotics proving phase and document the escalation path if a later schema version is truly required.

  **Must NOT do**:
  - Do not add robot-action, RL, or reward concerns to core runtime modules.
  - Do not introduce robot-specific fields into `SensationParams` or `ContactPatch` to satisfy one demo.

  **Recommended Agent Profile**:
  - **Category**: `writing`
    - Reason: primary output is architecture truthfulness, ADR language, and anti-drift guardrails.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `frontend-ui-ux`: no UI scope.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 2-6)
  - **Blocks**: 7, 9, 10, 11, 18
  - **Blocked By**: None

  **References**:
  - `AGENTS.md:394-433` - Current P1-P7 queue; use this to position post-P6 work without skipping the active cleanup sequence.
  - `docs/MISSION.md:25-42` - Embodied intelligence is the first proving ground; use this to justify why robotics is in-scope without replacing the human-facing mission.
  - `docs/MISSION.md:152-201` - Non-negotiable design principles and decision filter; use these as the rationale source for boundary-setting language.
  - `docs/ENGINEERING_GUARDRAILS.md:17-37` - Canonical invariant; use this to justify why the semantic middle layer must remain stable.
  - `docs/ENGINEERING_GUARDRAILS.md:60-75` - Stable boundary definitions; map the new adapters cleanly onto these layers.
  - `src/core/schemas.py:SensationParams` - Canonical semantic contract to freeze during the first robotics extension.
  - `firmware/FIRMWARE_SPEC.md:5-46` - Packet-level dependency on the 38-byte `SensationParams` layout; use this to justify schema conservatism.

  **Acceptance Criteria**:
  - [ ] An ADR or equivalent design doc names the robotics extension seams and states ownership boundaries.
  - [ ] The doc explicitly says no controller / policy logic belongs in core `src/`.
  - [ ] The doc includes a schema-freeze statement for `SensationParams` during the first proving phase.

  **QA Scenarios**:
  ```text
  Scenario: Boundary ADR is explicit and anti-drift
    Tool: Bash
    Preconditions: ADR/doc file created in planned docs path
    Steps:
      1. Run a grep/read check for terms "middleware", "sensor ingress adapter", and "controller observation adapter".
      2. Verify the same file contains a statement forbidding policy/RL logic in core `src/`.
      3. Verify the file references `SensationParams` stability and packet compatibility.
    Expected Result: All required boundary statements exist in one authoritative document.
    Failure Indicators: Missing adapter seam, missing schema-freeze language, or any wording implying HAPTOS owns robot action generation.
    Evidence: .sisyphus/evidence/task-1-boundary-adr.txt

  Scenario: Guardrail breach search stays clean
    Tool: Bash
    Preconditions: Proposed robotics docs and stubs exist
    Steps:
      1. Search changed core files for banned terms like "reward", "policy", "action head", or robot motor command types.
      2. Confirm no new core module imports robot-control frameworks.
    Expected Result: No controller-specific logic appears in the core semantics/runtime path.
    Failure Indicators: Any controller/RL concept added to canonical core modules.
    Evidence: .sisyphus/evidence/task-1-guardrail-search.txt
  ```

  **Evidence to Capture**:
  - [ ] ADR excerpt or doc path
  - [ ] Guardrail search output

  **Commit**: NO

- [x] 2. Specify grasp-stabilization proving ground

  **What to do**:
  - Define one canonical hand-level benchmark centered on grasp stabilization under perturbation.
  - Lock object set, perturbation schedule, success/failure metrics, and comparison baselines.
  - Keep the scope hand-level only; state that full-body expansion is gated on this benchmark proving semantic value.

  **Must NOT do**:
  - Do not define a vague "robotics benchmark" with no task, object, or perturbation details.
  - Do not jump to in-hand reorientation or whole-body manipulation in this first proving phase.

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: task requires careful decomposition of the first proving-ground benchmark and measurable success bars.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `writing`: benchmark semantics and technical gate design dominate over prose polish.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 3-6)
  - **Blocks**: 7, 12, 14, 15, 18
  - **Blocked By**: None

  **References**:
  - `docs/MISSION.md:36-38` - Mission requires touch to improve manipulation and action in real settings; benchmark should reflect this directly.
  - `docs/MISSION.md:188-201` - Architecture choices must be legible in terms of manipulation and measurable task value.
  - `docs/ENGINEERING_GUARDRAILS.md:92-106` - Evaluation categories (fidelity, latency, stability, portability, controllability, task usefulness) should shape the benchmark scoreboard.
  - `examples/grasp_demo.py:3-10` - Existing grasp framing; use this as directional context but not as proof of a trusted path.
  - `tests/phase2/test_multi_contact_hand.py:274-357` - Existing realistic grasp scenario; use this as a seed for object/contact timing structure.

  **Acceptance Criteria**:
  - [ ] Benchmark doc defines object set, perturbation types, success metric, recovery metric, and baseline variants.
  - [ ] Benchmark explicitly compares no-feedback, raw-contact, feature-vector, and `SensationParams`-fed control conditions.
  - [ ] Benchmark scope states hand-level only, with clear exit criteria for any later scale-up.

  **QA Scenarios**:
  ```text
  Scenario: Benchmark spec is concrete enough to execute
    Tool: Bash
    Preconditions: Benchmark spec file exists
    Steps:
      1. Read the spec and verify it names at least one object family, one perturbation protocol, one success metric, and one baseline matrix.
      2. Check that it includes grasp stabilization, not a generic "dexterous manipulation" umbrella.
      3. Verify the document includes an explicit hand-only scope statement.
    Expected Result: The spec is operational, narrow, and measurable.
    Failure Indicators: Missing object family, missing perturbation, missing baseline comparison, or hidden scope expansion.
    Evidence: .sisyphus/evidence/task-2-benchmark-spec.txt

  Scenario: Anti-scope-creep benchmark review
    Tool: Bash
    Preconditions: Benchmark spec file exists
    Steps:
      1. Search the spec for out-of-scope terms like "whole body", "locomotion", or "in-hand reorientation".
      2. Confirm these are either absent or explicitly deferred.
    Expected Result: The benchmark remains tightly scoped to grasp stabilization.
    Evidence: .sisyphus/evidence/task-2-scope-review.txt
  ```

  **Evidence to Capture**:
  - [ ] Benchmark spec output
  - [ ] Scope review output

  **Commit**: NO

- [x] 3. Define sparse-sensor ingress contract

  **What to do**:
  - Design the adapter interface that converts sparse taxels + proprioception into canonical `ContactPatch` / `FilteredContact` inputs.
  - Specify units, calibration hooks, provenance metadata, missing-field defaults, and how low-information sensors degrade gracefully.
  - Define where sensor-specific logic ends so everything upstream remains source-agnostic.

  **Must NOT do**:
  - Do not mutate `ContactPatch` to add robot-specific convenience fields.
  - Do not hide provenance, inferred values, or rate-normalization assumptions.

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: this is the key transfer boundary from real robotics sensing into the canonical semantics stack.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `ultrabrain`: not yet a hard research branch; first define clean interfaces.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1, 2, 4-6)
  - **Blocks**: 9, 11, 13, 15, 16
  - **Blocked By**: None

  **References**:
  - `src/core/schemas.py:ContactPatch` - Target contract for all real or simulated contact ingress.
  - `src/routing/somatotopic_router.py` - Existing body-part routing assumptions; adapter must hand off into the same canonical path.
  - `src/converter/feature_extractor_v2.py:61-82` - Force history and threshold assumptions; rate and force calibration must make these meaningful under robot sensor clocks.
  - `docs/ENGINEERING_GUARDRAILS.md:62-75` - Stable layer boundaries; use this to keep source-specific logic below the semantic runtime.
  - `examples/custom_homunculus.py:5-9` - Non-human bodies are a supported direction, which justifies body mapping without changing the semantic layer.

  **Acceptance Criteria**:
  - [ ] Adapter spec defines how sparse taxels + proprio populate every `ContactPatch` field or declare deterministic defaults / unknowns.
  - [ ] Spec includes calibration, provenance, and update-rate normalization rules.
  - [ ] Spec names the explicit transfer boundary between raw robot sensing and canonical semantics.

  **QA Scenarios**:
  ```text
  Scenario: Sparse-sensor mapping contract is complete
    Tool: Bash
    Preconditions: Sensor-ingress spec exists
    Steps:
      1. Read the contract and verify all `ContactPatch` fields are either populated, inferred with provenance, or explicitly defaulted.
      2. Check that units are named for force, velocity, area, timestamps, and material/confidence behavior.
      3. Confirm the spec includes update-rate normalization guidance.
    Expected Result: No canonical field is left ambiguous.
    Failure Indicators: Missing field mapping, hidden heuristic defaults, or no rate-normalization policy.
    Evidence: .sisyphus/evidence/task-3-ingress-contract.txt

  Scenario: Schema pollution check
    Tool: Bash
    Preconditions: Proposed adapter interfaces or stubs exist
    Steps:
      1. Search schema files for newly added robot-specific fields.
      2. Verify the adapter owns sensor-specific metadata outside the canonical schema.
    Expected Result: `ContactPatch` and `SensationParams` remain canonical and source-agnostic.
    Evidence: .sisyphus/evidence/task-3-schema-pollution.txt
  ```

  **Evidence to Capture**:
  - [ ] Field-mapping report
  - [ ] Schema pollution search output

  **Commit**: NO

- [x] 4. Define controller observation contract

  **What to do**:
  - Design a controller-facing observation adapter that derives machine-actionable signals from `SensationParams` without redefining the canonical schema.
  - Include short-horizon summaries for grasp stabilization such as contact present, slip risk/event, load trend, contact transition, and semantic confidence/provenance.
  - Decide what remains in HAPTOS vs what stays in downstream controllers.

  **Must NOT do**:
  - Do not reinterpret `SensationParams` as motor actions.
  - Do not allow controllers to depend directly on internal force-history or FSM implementation details.

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: this is the clean downstream-consumer boundary that preserves semantics while enabling control use.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `writing`: boundary logic matters more than prose.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1-3, 5-6)
  - **Blocks**: 10, 12, 14, 18
  - **Blocked By**: None

  **References**:
  - `src/core/schemas.py:SensationParams` - Source semantic object for downstream derivation.
  - `docs/MISSION.md:65-83` - Semantic layer must stay hardware-agnostic and measurable; derived observation must not replace the core abstraction.
  - `docs/ENGINEERING_GUARDRAILS.md:82-85` - Learned and deterministic responsibilities stay separate; the observation adapter should be deterministic first.
  - `AGENTS.md` section describing the five channels of `SensationParams` - use channel meanings as the only legal derivation source.

  **Acceptance Criteria**:
  - [ ] Observation contract lists every derived field and its deterministic source from `SensationParams` / metadata.
  - [ ] Contract explicitly forbids downstream dependence on hidden internal state.
  - [ ] Contract distinguishes semantic observations from robot actions and names controller ownership.

  **QA Scenarios**:
  ```text
  Scenario: Observation contract preserves semantic boundary
    Tool: Bash
    Preconditions: Observation adapter spec exists
    Steps:
      1. Read the contract and verify all observation fields derive from `SensationParams`, timestamps, or explicit metadata.
      2. Check that no field represents an action, reward, torque command, or controller-specific policy output.
      3. Verify the contract contains a sentence forbidding direct use of internal force-history/FSM buffers.
    Expected Result: The controller-facing API is derived, deterministic, and semantically bounded.
    Failure Indicators: Action leakage, hidden-state leakage, or undefined derived fields.
    Evidence: .sisyphus/evidence/task-4-observation-contract.txt

  Scenario: Derived-field audit
    Tool: Bash
    Preconditions: Observation adapter spec exists
    Steps:
      1. Build a table from the spec mapping each observation field to its source semantic channels.
      2. Confirm every mapping is explicit and reproducible.
    Expected Result: Every field has a legible derivation path.
    Evidence: .sisyphus/evidence/task-4-derived-field-audit.txt
  ```

  **Evidence to Capture**:
  - [ ] Observation contract excerpt
  - [ ] Derived-field audit

  **Commit**: NO

- [x] 5. Define replay / observability / evidence contract

  **What to do**:
  - Specify the canonical trace format for robotics benchmarking: raw sensor snapshot, normalized ingress contact, semantic output, derived observation, benchmark event, and latency stamps.
  - Define evidence conventions so every robotics benchmark can be replayed deterministically and audited later.
  - Standardize how perturbations, contact loss, aggregation events, and controller comparisons are logged.

  **Must NOT do**:
  - Do not allow one-off ad hoc logging per benchmark.
  - Do not record semantics without provenance, timestamps, or controller comparison context.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: this is systems observability and experimental reproducibility work across runtime, testing, and evidence.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `quick`: trace design touches multiple concerns and must be durable.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1-4, 6)
  - **Blocks**: 7, 8, 12, 14, 18
  - **Blocked By**: None

  **References**:
  - `docs/ENGINEERING_GUARDRAILS.md:96-106` - Evaluation categories that traces must support.
  - `docs/EXECUTION_PLAN.md:450-499` - Validation spine and trusted path expectations; replay/evidence should reinforce this sequence.
  - `src/inference/batched_renderer.py:27-65` - Existing batch path; trace design must support multi-contact runtime inspection.
  - `src/inference/scalable_renderer.py:48-139` - Existing scaling logic; use this to anticipate logging points for prioritization / degradation behavior.
  - `src/hardware/protocol_validator.py` - Existing round-trip protocol validation patterns useful for evidence-format thinking.

  **Acceptance Criteria**:
  - [ ] Trace spec defines required fields, timestamps, provenance, and comparison metadata.
  - [ ] Evidence naming/path conventions are documented for per-task and final benchmark replay.
  - [ ] Spec supports deterministic reconstruction of one benchmark run end-to-end.

  **QA Scenarios**:
  ```text
  Scenario: Trace contract covers full robotics path
    Tool: Bash
    Preconditions: Trace/evidence spec exists
    Steps:
      1. Read the spec and confirm it includes raw sensor input, normalized contact, semantic output, derived observation, benchmark result, and timestamps.
      2. Verify it includes controller variant labels for no-feedback/raw/features/semantics baselines.
      3. Confirm evidence file naming rules are present.
    Expected Result: One recorded run can be replayed and compared later.
    Failure Indicators: Missing stage logs, missing timestamps, or no controller comparison context.
    Evidence: .sisyphus/evidence/task-5-trace-contract.txt

  Scenario: Deterministic replay suitability review
    Tool: Bash
    Preconditions: Trace/evidence spec exists
    Steps:
      1. Check the spec for deterministic identifiers, monotonic timestamps, and ordering rules.
      2. Confirm it records enough data to reconstruct contact->semantics->observation evolution.
    Expected Result: Replay is possible without hidden state.
    Evidence: .sisyphus/evidence/task-5-replay-suitability.txt
  ```

  **Evidence to Capture**:
  - [ ] Trace contract summary
  - [ ] Replay suitability notes

  **Commit**: NO

- [x] 6. Make timing and FSM thresholds robotics-safe

  **What to do**:
  - Externalize and document the force thresholds, time windows, and sample-rate assumptions that currently reflect simulation-first settings.
  - Define how light-grasp contacts, variable update rates, and sparse sensing should affect phase detection and force-history meaning.
  - Ensure timing assumptions become configurable and measurable instead of silently baked into one environment.

  **Must NOT do**:
  - Do not keep 1 kHz / 0.5 N assumptions implicit when the robotics path may run at different rates and lower forces.
  - Do not replace deterministic onset/FSM behavior with opaque learned timing just to patch mismatch.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: this is a correctness/systems adaptation task touching timing, configuration, and validation.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `deep`: no new architecture branch is needed if the work stays focused on configuration and invariants.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 1 (with Tasks 1-5)
  - **Blocks**: 8, 9, 11, 13, 17
  - **Blocked By**: None

  **References**:
  - `src/converter/feature_extractor_v2.py:61-82` - Force history buffer and impact threshold assumptions that currently encode timing semantics.
  - `src/converter/feature_extractor_v2.py:187-207` - Phase transitions currently tied to fixed thresholds and hold timing.
  - `docs/ENGINEERING_GUARDRAILS.md:82-85` - Timing/safety should remain deterministic unless there is a strong reason otherwise.
  - `docs/MISSION.md:184-201` - Major layers should be measurable for controllability and transfer, which includes temporal assumptions.

  **Acceptance Criteria**:
  - [ ] A config or spec identifies all robotics-relevant timing / force thresholds and their units.
  - [ ] The plan defines how sample-rate normalization preserves the meaning of `force_delta` / phase transitions.
  - [ ] Light-grasp dead-zone behavior is addressed explicitly.

  **QA Scenarios**:
  ```text
  Scenario: Threshold inventory is complete
    Tool: Bash
    Preconditions: Threshold/timing spec or config exists
    Steps:
      1. Verify the document lists impact threshold, hold timing, history window meaning, and update-rate assumptions.
      2. Confirm each item includes units and default values.
    Expected Result: No robotics-relevant timing assumption is hidden.
    Failure Indicators: Missing thresholds, no units, or no sample-rate policy.
    Evidence: .sisyphus/evidence/task-6-threshold-inventory.txt

  Scenario: Light-grasp and variable-rate review
    Tool: Bash
    Preconditions: Threshold/timing spec exists
    Steps:
      1. Read the spec for explicit handling of 0.1-0.3N precision grasps and lower-rate sensor streams.
      2. Confirm the spec states how semantics should behave when phase detection confidence is low.
    Expected Result: Known robotics edge cases are not left implicit.
    Evidence: .sisyphus/evidence/task-6-light-grasp-review.txt
  ```

  **Evidence to Capture**:
  - [ ] Threshold inventory
  - [ ] Edge-case handling notes

  **Commit**: NO

- [x] 7. Build semantic evaluation harness and golden traces

  **What to do**:
  - Implement the first robotics evaluation harness that replays canonical grasp-stabilization traces through the semantic stack.
  - Create golden traces and expected outputs for bounded correctness, schema stability, and benchmark bookkeeping.
  - Make this harness the gate for later retraining, runtime changes, or robotics examples.

  **Must NOT do**:
  - Do not evaluate robotics additions only through ad hoc demos.
  - Do not tie the harness to one fragile asset-heavy environment.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: this is cross-cutting validation infrastructure touching tests, traces, and runtime expectations.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `quick`: evaluation harness is too consequential for a lightweight pass.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 8-12)
  - **Blocks**: 12, 14, 15, 18
  - **Blocked By**: 1, 2, 5

  **References**:
  - `docs/EXECUTION_PLAN.md:450-499` - Validation spine should become trustworthy before broader expansion.
  - `tests/validation/test_canonical_scenarios.py` - Existing validation philosophy; adapt the idea to the robotics benchmark path.
  - `tests/validation/test_performance.py` - Existing performance benchmarking patterns for measurable gates.
  - `src/inference/neural_renderer_v2.py:48-88` - Canonical rendering service entrypoint to exercise in the harness.
  - `src/hardware/protocol_validator.py` - Useful for round-trip and regression thinking.

  **Acceptance Criteria**:
  - [ ] Robotics evaluation harness runs from stored traces without requiring live simulation.
  - [ ] Golden traces exist for at least nominal grasp, perturbation, contact loss, and sparse-input degradation cases.
  - [ ] Harness records pass/fail metrics and evidence outputs deterministically.

  **QA Scenarios**:
  ```text
  Scenario: Golden-trace replay passes deterministically
    Tool: Bash
    Preconditions: Harness and golden traces exist
    Steps:
      1. Run the robotics evaluation test target with the golden trace fixtures.
      2. Verify the same pass/fail counts and key metrics are produced on repeated runs.
    Expected Result: Replay is deterministic and trace-driven.
    Failure Indicators: Nondeterministic outputs, missing evidence, or fixture dependence on unavailable assets.
    Evidence: .sisyphus/evidence/task-7-golden-replay.txt

  Scenario: Coverage of key robotics edge traces
    Tool: Bash
    Preconditions: Golden traces exist
    Steps:
      1. Enumerate fixture names.
      2. Confirm at least nominal, perturbation, contact-loss, and sparse-input cases exist.
    Expected Result: Core robotics edge cases are covered.
    Evidence: .sisyphus/evidence/task-7-trace-coverage.txt
  ```

  **Evidence to Capture**:
  - [ ] Replay output log
  - [ ] Fixture coverage listing

  **Commit**: NO

- [x] 8. Build deterministic streaming and replay runtime

  **What to do**:
  - Implement a streaming runtime path that accepts time-ordered ingress data, produces semantic outputs, and can replay identical streams later.
  - Preserve per-contact ordering, timestamps, and batching behavior explicitly.
  - Ensure runtime degradation under load is visible and auditable rather than hidden.

  **Must NOT do**:
  - Do not create a robotics-only runtime that bypasses the canonical semantic stack.
  - Do not hide dropped contacts, reordered events, or timing jitter.

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: this is the runtime spine connecting ingress, semantics, logging, and future benchmark execution.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `unspecified-high`: architecture sensitivity makes a deeper agent preferable.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 7, 9-12)
  - **Blocks**: 11, 12, 17
  - **Blocked By**: 5, 6

  **References**:
  - `src/inference/batched_renderer.py:27-65` - Existing batch-oriented rendering entrypoint and likely runtime insertion point.
  - `src/inference/scalable_renderer.py:48-139` - Existing prioritization/batching flow; reuse ideas without prematurely expanding to full-body scope.
  - `src/routing/contact_prioritizer.py:49` - Existing contact prioritization concept for graceful load handling.
  - `docs/ENGINEERING_GUARDRAILS.md:96-106` - Runtime must be measurable for stability, portability, and controllability.

  **Acceptance Criteria**:
  - [ ] Streaming runtime can ingest ordered traces and produce replayable output sequences.
  - [ ] Replay reproduces event ordering and benchmark-relevant metrics deterministically.
  - [ ] Load handling logs contact drops / prioritization decisions explicitly.

  **QA Scenarios**:
  ```text
  Scenario: Streaming and replay produce matching results
    Tool: Bash
    Preconditions: Streaming runtime and replay command exist
    Steps:
      1. Run one robotics trace through the live streaming path.
      2. Replay the recorded trace through the replay path.
      3. Compare event counts, timestamps/order, and benchmark summary metrics.
    Expected Result: Live and replay outputs match within documented tolerance.
    Failure Indicators: Event reordering, missing contacts, or divergent benchmark summary.
    Evidence: .sisyphus/evidence/task-8-stream-replay-compare.txt

  Scenario: Load degradation is visible
    Tool: Bash
    Preconditions: Stress trace with high contact count exists
    Steps:
      1. Run the runtime on the stress trace.
      2. Verify logs capture prioritization or dropped-contact events explicitly.
    Expected Result: Load behavior is explicit and auditable.
    Evidence: .sisyphus/evidence/task-8-load-visibility.txt
  ```

  **Evidence to Capture**:
  - [ ] Stream/replay comparison output
  - [ ] Load-visibility logs

  **Commit**: NO

- [x] 9. Implement sparse taxel and proprio ingress adapter

  **What to do**:
  - Implement the concrete adapter that turns sparse tactile contacts + proprioception into canonical contact inputs for the robotics benchmark path.
  - Attach provenance, confidence, and explicit unknown/default handling for fields the sensors cannot directly observe.
  - Keep the implementation reusable across different dexterous-hand embodiments.

  **Must NOT do**:
  - Do not hard-code one robot hand's geometry or controller assumptions into the canonical path.
  - Do not silently fabricate high-information fields with no provenance.

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: this is the critical real/sim sensor bridge and must be robustly generalized.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `quick`: too risky for the main robotics transfer boundary.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 7, 8, 10-12)
  - **Blocks**: 11, 12, 13, 14, 15, 16
  - **Blocked By**: 1, 3, 6

  **References**:
  - `src/core/schemas.py:ContactPatch` - Canonical target object to instantiate.
  - `src/converter/feature_extractor_v2.py:61-82, 106-153` - Downstream feature assumptions that make provenance and rate normalization essential.
  - `src/routing/somatotopic_router.py` - Body-part routing conventions the adapter must satisfy.
  - `examples/custom_homunculus.py:30-65` - Directional example of non-human body use; adapter should remain embodiment-aware but schema-stable.

  **Acceptance Criteria**:
  - [ ] Adapter emits canonical contact objects from sparse robotics input with explicit provenance/confidence.
  - [ ] Unknown or inferred fields are tracked deterministically instead of hidden.
  - [ ] Adapter remains hand-embodiment configurable rather than robot-model hard-coded.

  **QA Scenarios**:
  ```text
  Scenario: Sparse robot input produces canonical contacts
    Tool: Bash
    Preconditions: Adapter and a sample sparse tactile/proprio fixture exist
    Steps:
      1. Run the adapter on the fixture.
      2. Print resulting canonical contact objects.
      3. Verify required fields exist, timestamps are populated, and provenance for inferred/defaulted fields is present.
    Expected Result: Output is canonical, explicit, and machine-readable.
    Failure Indicators: Missing required fields, hidden defaults, or robot-specific leakage into canonical schema.
    Evidence: .sisyphus/evidence/task-9-adapter-output.txt

  Scenario: Low-information input degrades gracefully
    Tool: Bash
    Preconditions: Fixture with only normal-force-like sparse contact exists
    Steps:
      1. Run the adapter on the low-information fixture.
      2. Verify unknown/inferred values are marked and remain bounded.
      3. Confirm downstream canonical objects are still accepted by the renderer path or explicit fallback logic.
    Expected Result: Low-information sensing is visible but non-fatal.
    Evidence: .sisyphus/evidence/task-9-low-info-degradation.txt
  ```

  **Evidence to Capture**:
  - [ ] Adapter sample output
  - [ ] Low-information degradation report

  **Commit**: NO

- [x] 10. Implement semantic observation adapter

  **What to do**:
  - Implement the deterministic adapter that turns `SensationParams` plus metadata into controller-consumable semantic observations.
  - Provide short-horizon summaries useful for grasp stabilization without exposing hidden HAPTOS internals.
  - Keep the adapter generic enough for multiple hand controllers.

  **Must NOT do**:
  - Do not emit robot actions, torques, or policy-specific outputs.
  - Do not create an observation schema that only works for one benchmark controller.

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: the adapter must preserve semantics while making the output useful to downstream control systems.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `writing`: implementation and boundary discipline matter more.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 7-9, 11-12)
  - **Blocks**: 12, 14, 18
  - **Blocked By**: 1, 4

  **References**:
  - `src/core/schemas.py:SensationParams` - Canonical source object.
  - `src/hardware/translators.py` - Example of deterministic downstream translation from semantics; mirror the separation principle, not the hardware outputs.
  - `docs/MISSION.md:65-83` - Stable middle layer stays intact even when consumers vary.
  - `docs/ENGINEERING_GUARDRAILS.md:82-85` - Deterministic responsibilities stay explicit.

  **Acceptance Criteria**:
  - [ ] Observation adapter is deterministic and fully documented.
  - [ ] Every observation field traces back to semantic channels and metadata only.
  - [ ] The adapter is reusable across controller variants in the benchmark harness.

  **QA Scenarios**:
  ```text
  Scenario: Observation adapter output is deterministic and bounded
    Tool: Bash
    Preconditions: Adapter and sample semantic fixtures exist
    Steps:
      1. Feed fixed `SensationParams` examples into the adapter twice.
      2. Compare outputs for exact match.
      3. Confirm no output field exceeds documented bounds or becomes NaN.
    Expected Result: Repeatable, bounded controller observations.
    Failure Indicators: Non-determinism, NaN outputs, or hidden-state dependence.
    Evidence: .sisyphus/evidence/task-10-observation-output.txt

  Scenario: Action-leakage audit
    Tool: Bash
    Preconditions: Adapter code exists
    Steps:
      1. Search the adapter output schema and code for action-oriented names like torque, command, reward, or action.
      2. Confirm outputs are descriptive observations only.
    Expected Result: No robot-action leakage into the observation layer.
    Evidence: .sisyphus/evidence/task-10-action-leak-audit.txt
  ```

  **Evidence to Capture**:
  - [ ] Deterministic output sample
  - [ ] Action-leak audit

  **Commit**: NO

- [x] 11. Implement provenance, contact-loss, and aggregation policy

  **What to do**:
  - Build deterministic handling for contact loss, unknown sensor values, observation provenance, and multi-finger aggregation policy.
  - Decide explicitly what HAPTOS aggregates versus what the downstream controller must aggregate itself.
  - Make silent disappearance, missing keys, and conflicting finger semantics visible as first-class events.

  **Must NOT do**:
  - Do not leave contact loss implicit as a missing dictionary key with no event semantics.
  - Do not bury cross-finger contradictions or confidence collapse.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: this is correctness-heavy runtime behavior spanning semantics, logging, and benchmark stability.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `quick`: subtle edge cases make this too risky for a lightweight pass.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 7-10, 12)
  - **Blocks**: 12, 14, 17, 18
  - **Blocked By**: 1, 3, 6, 8, 9

  **References**:
  - `src/inference/neural_renderer_v2.py:88` - Render path currently returns per-body-part outputs; contact disappearance semantics must be layered carefully.
  - `src/routing/contact_prioritizer.py:49` - Existing prioritization logic informs explicit aggregation / drop policies.
  - `docs/ENGINEERING_GUARDRAILS.md:96-106` - Stability and controllability require visible provenance and failure modes.
  - `## Context -> Metis Review` - Use the plan's recorded gap summary to keep contact-loss, contradiction handling, and sparse-input bias in scope.

  **Acceptance Criteria**:
  - [ ] Contact loss has explicit runtime/event semantics.
  - [ ] Provenance/confidence rules are attached to sparse/inferred observations.
  - [ ] Aggregation policy clearly states HAPTOS vs controller responsibilities.

  **QA Scenarios**:
  ```text
  Scenario: Contact loss emits explicit event semantics
    Tool: Bash
    Preconditions: Runtime and observation adapter exist
    Steps:
      1. Replay a trace where one finger loses contact mid-grasp.
      2. Verify output includes an explicit contact-loss event or zeroed semantic observation with documented meaning.
    Expected Result: Contact disappearance is observable and deterministic.
    Failure Indicators: Silent missing-key behavior with no explicit event semantics.
    Evidence: .sisyphus/evidence/task-11-contact-loss.txt

  Scenario: Multi-finger contradiction handling is explicit
    Tool: Bash
    Preconditions: Trace with conflicting finger states exists
    Steps:
      1. Replay a trace where one finger indicates slip while another indicates stable hold.
      2. Verify provenance/aggregation output explains whether HAPTOS aggregates, passes through, or flags the conflict.
    Expected Result: Cross-finger contradictions are visible and policy-owned.
    Evidence: .sisyphus/evidence/task-11-multifinger-contradiction.txt
  ```

  **Evidence to Capture**:
  - [ ] Contact-loss event trace
  - [ ] Contradiction-handling trace

  **Commit**: NO

- [x] 12. Build comparative controller benchmark harness

  **What to do**:
  - Build the benchmark harness that runs the same grasp-stabilization task under four conditions: no tactile feedback, raw contact features, `FeatureExtractorV2` features, and `SensationParams` observations.
  - Keep controller logic minimal and external-facing so the comparison tests HAPTOS rather than bundling a proprietary policy into core.
  - Record control performance, recovery, transfer, and latency metrics per condition.

  **Must NOT do**:
  - Do not let the benchmark collapse into a single hand-tuned semantics-only demo.
  - Do not embed controller code in canonical HAPTOS modules.

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: this is the thesis test for whether semantic tactile abstraction helps robotic control.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `ultrabrain`: the benchmark should be disciplined and comparative before branching into novel research models.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 2 (with Tasks 7-11)
  - **Blocks**: 14, 15, 18
  - **Blocked By**: 2, 4, 5, 7, 8, 9, 10, 11

  **References**:
  - `docs/MISSION.md:96-109` - Touch should serve action; benchmark must evaluate real control usefulness.
  - `docs/ENGINEERING_GUARDRAILS.md:92-106` - Benchmark must report task usefulness, portability, stability, and controllability.
  - `src/converter/feature_extractor_v2.py` - One baseline source.
  - `src/core/schemas.py:SensationParams` - Semantics baseline source.
  - `tests/phase2/test_multi_contact_hand.py:301-357` - Existing grasp scenario structure to adapt.

  **Acceptance Criteria**:
  - [ ] Harness can execute and compare all four feedback conditions.
  - [ ] Output includes control-performance metrics and saved evidence per condition.
  - [ ] Controller code remains outside core semantic runtime modules.

  **QA Scenarios**:
  ```text
  Scenario: Four-way comparative benchmark runs end-to-end
    Tool: Bash
    Preconditions: Benchmark harness and required fixtures exist
    Steps:
      1. Run the comparative benchmark command.
      2. Verify results are produced for no-feedback, raw-contact, feature-vector, and semantics conditions.
      3. Confirm a metrics table and evidence files are saved.
    Expected Result: All four conditions execute under one reproducible harness.
    Failure Indicators: Missing condition, incomparable outputs, or controller logic living in core modules.
    Evidence: .sisyphus/evidence/task-12-comparative-benchmark.txt

  Scenario: Controller remains outside core path
    Tool: Bash
    Preconditions: Benchmark code exists
    Steps:
      1. Search changed core runtime files for benchmark/controller-specific code.
      2. Confirm controller implementation lives in examples, tests, or robotics-specific integration layers only.
    Expected Result: Core semantics stack remains controller-agnostic.
    Evidence: .sisyphus/evidence/task-12-controller-boundary.txt
  ```

  **Evidence to Capture**:
  - [ ] Comparative metrics table
  - [ ] Controller-boundary search

  **Commit**: YES
  - Message: `feat(robotics): add comparative grasp benchmark harness`
  - Files: `tests/robotics/*`, `src/robotics/*`, supporting docs
  - Pre-commit: `python -m pytest tests/robotics -v`

- [x] 13. Add sparse-input and schema-stability regression suite

  **What to do**:
  - Add regression tests covering schema size/header stability, sparse-input boundedness, NaN safety, and low-information contact handling.
  - Include tests for contact-loss events, explicit unknowns, and deterministic observation output.
  - Make these tests mandatory gates for all later robotics extensions.

  **Must NOT do**:
  - Do not rely on manual reasoning for schema stability or sparse-input safety.
  - Do not accept silent NaNs or out-of-range semantic values under degraded sensing.

  **Recommended Agent Profile**:
  - **Category**: `quick`
    - Reason: once boundaries exist, this is focused test authoring around a constrained set of invariants.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `deep`: architecture has already been decided upstream.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 14-18)
  - **Blocks**: 14, 17, 18
  - **Blocked By**: 3, 6, 9

  **References**:
  - `src/core/schemas.py:266-308, 562` - `SensationParams` binary/zero behavior that must stay stable.
  - `firmware/FIRMWARE_SPEC.md:32-46, 189-213` - Packet/header expectations that make schema drift costly.
  - `src/converter/feature_extractor_v2.py:61-82` - Sparse-input and threshold behavior to guard with tests.
  - `docs/ENGINEERING_GUARDRAILS.md:96-106` - Measurable invariants belong in automated tests, not tribal knowledge.

  **Acceptance Criteria**:
  - [ ] Tests assert 38-byte packet stability and header correctness.
  - [ ] Sparse-input cases produce bounded, non-NaN semantics or explicit documented fallbacks.
  - [ ] Regression suite covers contact-loss / unknown handling.

  **QA Scenarios**:
  ```text
  Scenario: Schema stability tests pass
    Tool: Bash
    Preconditions: Regression tests exist
    Steps:
      1. Run the schema-stability pytest target.
      2. Confirm assertions cover packet length and header bytes.
    Expected Result: Binary contract remains stable.
    Failure Indicators: Packet length drift, header mismatch, or missing assertions.
    Evidence: .sisyphus/evidence/task-13-schema-tests.txt

  Scenario: Sparse-input safety tests pass
    Tool: Bash
    Preconditions: Sparse-input regression tests exist
    Steps:
      1. Run sparse-input test cases.
      2. Confirm no NaNs, crashes, or out-of-range semantics are produced.
    Expected Result: Degraded sensing remains safe and explicit.
    Evidence: .sisyphus/evidence/task-13-sparse-safety.txt
  ```

  **Evidence to Capture**:
  - [ ] Schema regression output
  - [ ] Sparse-safety regression output

  **Commit**: YES
  - Message: `test(robotics): add schema and sparse-input regressions`
  - Files: `tests/robotics/*`, `tests/sensation/*`, supporting fixtures
  - Pre-commit: `python -m pytest tests/robotics -v`

- [x] 14. Run raw-vs-feature-vs-semantics comparison

  **What to do**:
  - Execute the thesis experiment comparing control performance under no tactile feedback, raw contact features, `FeatureExtractorV2` features, and semantic observations.
  - Analyze not only win rate but recovery speed, robustness to perturbation, transfer to unseen objects, and interpretability of failure modes.
  - Treat this as the go/no-go gate for claiming HAPTOS tactile semantics adds robotics value.

  **Must NOT do**:
  - Do not declare victory from a single success clip or one hand-tuned object.
  - Do not hide cases where semantics underperform raw or feature-vector baselines.

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: this is the central scientific/architectural validation task.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `writing`: interpretation matters, but the task is fundamentally benchmark execution and analysis.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 13, 15-18)
  - **Blocks**: 18
  - **Blocked By**: 2, 4, 5, 7, 9, 10, 11, 12, 13

  **References**:
  - `docs/MISSION.md:96-109` - Action usefulness is the right success bar.
  - `docs/ENGINEERING_GUARDRAILS.md:92-106` - Benchmark must also report stability, portability, controllability, and usefulness.
  - `src/converter/feature_extractor_v2.py` - Feature-vector baseline.
  - `src/core/schemas.py:SensationParams` - Semantics baseline.
  - `tests/phase2/test_multi_contact_hand.py:301-357` - Multi-contact grasp scenario seed.

  **Acceptance Criteria**:
  - [ ] Comparative report includes all four conditions with same perturbation/task setup.
  - [ ] Report contains quantitative control metrics and at least one transfer result on unseen objects or perturbations.
  - [ ] Failures and underperforming conditions are documented truthfully.

  **QA Scenarios**:
  ```text
  Scenario: Comparative report includes all required conditions
    Tool: Bash
    Preconditions: Benchmark results exist
    Steps:
      1. Read the metrics artifact.
      2. Confirm separate sections/rows for no-feedback, raw-contact, feature-vector, and semantics conditions.
      3. Verify each includes the same benchmark settings.
    Expected Result: Apples-to-apples comparison is documented.
    Failure Indicators: Missing condition, different benchmark settings, or hand-tuned incomparable runs.
    Evidence: .sisyphus/evidence/task-14-comparison-report.txt

  Scenario: Transfer metric is present
    Tool: Bash
    Preconditions: Comparative report exists
    Steps:
      1. Search the report for unseen-object or unseen-perturbation results.
      2. Confirm transfer performance is explicitly quantified.
    Expected Result: Comparison goes beyond in-distribution task success.
    Evidence: .sisyphus/evidence/task-14-transfer-metric.txt
  ```

  **Evidence to Capture**:
  - [ ] Comparative results artifact
  - [ ] Transfer metric excerpt

  **Commit**: YES
  - Message: `test(robotics): compare tactile feature baselines`
  - Files: benchmark reports, fixtures, comparison scripts/tests
  - Pre-commit: `python -m pytest tests/robotics -v`

- [x] 15. Expand transfer-oriented datasets and perturbations

  **What to do**:
  - Expand the robotics benchmark dataset to cover object variation, perturbation schedules, slip conditions, contact uncertainty, and sensor sparsity regimes.
  - Organize fixtures so later model or adapter changes are tested against transfer rather than memorization.
  - Make artifact strategy explicit: committed fixture, generated trace, downloaded asset, or mocked input.

  **Must NOT do**:
  - Do not create opaque dataset growth with no split logic or provenance.
  - Do not let one benchmark object become the hidden definition of success.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: this combines evaluation design, fixture governance, and transfer-minded expansion.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `deep`: scope is broader than a single algorithmic design problem.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 13, 14, 16-18)
  - **Blocks**: 16, 18
  - **Blocked By**: 2, 3, 7, 9, 12

  **References**:
  - `AGENTS.md:420-423` - Artifact strategy is already a current priority; reuse that discipline for robotics fixtures.
  - `docs/ENGINEERING_GUARDRAILS.md:92-106, 220-237` - Transfer and artifact management are explicit engineering principles.
  - `tests/integration/test_scenarios.py` - Existing scenario-library mindset for organizing canonical cases.
  - `tests/phase2/test_multi_contact_hand.py` - Existing multi-contact fixture logic to extend.

  **Acceptance Criteria**:
  - [ ] Dataset/fixture plan names transfer splits, perturbation classes, and provenance.
  - [ ] Each artifact is classified as committed, generated, downloaded, or mocked.
  - [ ] Benchmark suite no longer depends on a single object/task example.

  **QA Scenarios**:
  ```text
  Scenario: Transfer fixture inventory is explicit
    Tool: Bash
    Preconditions: Fixture manifest exists
    Steps:
      1. Read the manifest and verify objects, perturbations, sparsity regimes, and split labels are listed.
      2. Confirm each fixture has provenance and artifact strategy.
    Expected Result: Dataset growth is explicit and governable.
    Failure Indicators: No split logic, no provenance, or hidden artifact assumptions.
    Evidence: .sisyphus/evidence/task-15-fixture-manifest.txt

  Scenario: Single-object dependency is gone
    Tool: Bash
    Preconditions: Updated benchmark suite exists
    Steps:
      1. Enumerate benchmark fixtures used by the robotics suite.
      2. Confirm more than one object / perturbation family is exercised.
    Expected Result: Transfer-minded diversity exists in the benchmark set.
    Evidence: .sisyphus/evidence/task-15-benchmark-diversity.txt
  ```

  **Evidence to Capture**:
  - [ ] Fixture manifest output
  - [ ] Benchmark diversity listing

  **Commit**: NO

- [x] 16. Evaluate optional sensor-encoder sidecar without boundary drift

  **What to do**:
  - Explore an optional learned sidecar that enriches sparse robot sensing before the canonical semantic renderer when direct sparse-to-`ContactPatch` mapping proves insufficient.
  - Keep the sidecar strictly below the stable semantics boundary: sidecar -> canonical contact/features -> `SensationParams`.
  - Compare sidecar value against the deterministic ingress adapter, and adopt it only if it improves measured benchmark outcomes without obscuring provenance.

  **Must NOT do**:
  - Do not let the sidecar become an excuse to replace the semantic middle layer with end-to-end sensor->action learning.
  - Do not ship the sidecar as default without benchmark justification and traceability.

  **Recommended Agent Profile**:
  - **Category**: `ultrabrain`
    - Reason: this is the hardest conditional branch in the roadmap, where preserving architecture while solving sparse-sensing limits requires high-IQ constraint reasoning.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `deep`: acceptable, but this branch is the most conceptually failure-prone and needs sharper boundary discipline.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 13-15, 17-18)
  - **Blocks**: 18
  - **Blocked By**: 3, 9, 15

  **References**:
  - `src/models/nn_v2.py:33-48` - Canonical model input contract currently assumes 14-dim features; any sidecar must preserve or explicitly bridge to that contract.
  - `src/inference/neural_renderer_v2.py:48-88` - Canonical rendering service that must remain the semantic center even if a preprocessor sidecar exists.
  - `docs/ENGINEERING_GUARDRAILS.md:78-85` - Prefer semantic stability over model cleverness; learned pieces belong where they improve semantics, not where they erase boundaries.
  - `## Context -> Metis Review` - Use the recorded gap summary to justify the sidecar as a conditional fallback only when direct sparse-sensor ingress proves insufficient.

  **Acceptance Criteria**:
  - [ ] Sidecar branch is explicitly conditional, with documented trigger criteria.
  - [ ] Comparative evidence shows whether the sidecar improves the benchmark over deterministic ingress alone.
  - [ ] Architecture docs show the sidecar remains below the semantic boundary.

  **QA Scenarios**:
  ```text
  Scenario: Sidecar branch stays below semantic boundary
    Tool: Bash
    Preconditions: Sidecar design or prototype exists
    Steps:
      1. Read architecture docs or code paths for the sidecar.
      2. Confirm output feeds canonical contact/features or the existing semantic renderer interface, not robot actions.
    Expected Result: Learned enrichment stays at the edge, not across the whole stack.
    Failure Indicators: Sidecar outputs controller actions or bypasses the semantic runtime.
    Evidence: .sisyphus/evidence/task-16-sidecar-boundary.txt

  Scenario: Sidecar value is benchmarked, not assumed
    Tool: Bash
    Preconditions: Comparative evaluation exists
    Steps:
      1. Compare deterministic-ingress and sidecar-assisted benchmark metrics.
      2. Verify recommendation is backed by measured improvement or explicit rejection.
    Expected Result: Sidecar adoption is evidence-driven.
    Evidence: .sisyphus/evidence/task-16-sidecar-comparison.txt
  ```

  **Evidence to Capture**:
  - [ ] Boundary audit
  - [ ] Sidecar comparison metrics

  **Commit**: NO

- [x] 17. Optimize latency, throughput, and batching under load

  **What to do**:
  - Measure and optimize contact-to-observation latency under representative multi-contact robotics load.
  - Stress batching, prioritization, replay logging, and observation emission so the benchmark path reflects real control-loop constraints.
  - Record P50/P95/P99 latencies and explain degradation policies explicitly.

  **Must NOT do**:
  - Do not quote only single-contact median latency as robotics readiness proof.
  - Do not optimize away observability to make benchmark numbers look better.

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: performance, instrumentation, and runtime trade-offs span several modules and require careful execution.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `quick`: load/performance work is too cross-cutting for a trivial pass.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 13-16, 18)
  - **Blocks**: 18
  - **Blocked By**: 6, 8, 11, 13

  **References**:
  - `AGENTS.md` performance section - Current pipeline target is <15 ms total; robotics needs a stronger distributional latency story.
  - `src/inference/batched_renderer.py:65` - Batch inference path to stress.
  - `src/inference/scalable_renderer.py:132-139` - Existing batch-prioritization execution points.
  - `src/routing/contact_prioritizer.py:49` - Prioritization mechanism to expose under load.
  - `docs/ENGINEERING_GUARDRAILS.md:96-106` - Latency/stability are explicit evaluation dimensions.

  **Acceptance Criteria**:
  - [ ] Benchmark artifact reports P50/P95/P99 latency under representative multi-contact load.
  - [ ] Prioritization or dropped-contact behavior is visible in the results.
  - [ ] Latency budget is stated and either met or truthfully reported as unmet.

  **QA Scenarios**:
  ```text
  Scenario: Multi-contact latency benchmark runs
    Tool: Bash
    Preconditions: Latency benchmark command exists
    Steps:
      1. Run the benchmark on representative robotics traces with elevated contact count.
      2. Capture latency percentiles and throughput metrics.
    Expected Result: Distributional latency metrics are produced and saved.
    Failure Indicators: Only mean latency reported, missing tail distribution, or no stress workload.
    Evidence: .sisyphus/evidence/task-17-latency-benchmark.txt

  Scenario: Load-policy visibility is retained
    Tool: Bash
    Preconditions: Stress benchmark results exist
    Steps:
      1. Inspect logs/results for prioritization, queue pressure, or dropped-contact reporting.
      2. Confirm these remain visible after performance tuning.
    Expected Result: Performance optimizations do not erase debuggability.
    Evidence: .sisyphus/evidence/task-17-load-policy.txt
  ```

  **Evidence to Capture**:
  - [ ] Latency benchmark output
  - [ ] Load-policy logs

  **Commit**: YES
  - Message: `perf(robotics): tune semantic runtime under load`
  - Files: runtime, batching, prioritization, benchmark code
  - Pre-commit: `python -m pytest tests/robotics -v && python -m pytest tests/validation -v`

- [x] 18. Publish truthful robotics path, examples, and phase gates

  **What to do**:
  - Update roadmap/docs/examples so the repo clearly communicates the first robotics-ready path, its scope, and its remaining limits.
  - Publish explicit phase gates for when hand-level work can expand to broader embodiments or fuller hardware integration.
  - Ensure all outward-facing materials distinguish current proof, next milestone, and deferred ambitions.

  **Must NOT do**:
  - Do not present speculative sim-to-real or full-body readiness as if it already exists.
  - Do not leave robotics direction implied across scattered docs.

  **Recommended Agent Profile**:
  - **Category**: `writing`
    - Reason: this is truthfulness-critical documentation and outward-facing roadmap consolidation.
  - **Skills**: `[]`
  - **Skills Evaluated but Omitted**:
    - `deep`: the architecture is already decided; the main risk now is misleading communication.

  **Parallelization**:
  - **Can Run In Parallel**: YES
  - **Parallel Group**: Wave 3 (with Tasks 13-17)
  - **Blocks**: F1-F4
  - **Blocked By**: 1, 2, 4, 5, 7, 10, 11, 12, 13, 14, 15, 16, 17

  **References**:
  - `README.md` - Public project story must reflect the new robotics proving path truthfully.
  - `docs/MISSION.md` - Keep robotics framed as embodied-intelligence proving ground, not mission replacement.
  - `docs/ENGINEERING_GUARDRAILS.md:253-295` - Horizon framing and decision filter should be reflected in the outward roadmap.
  - `docs/EXECUTION_PLAN.md:461-499` - Existing embodied-intelligence expansion sequence to align with.
  - `examples/grasp_demo.py` and `examples/custom_homunculus.py` - Update these or add a truthful robotics example so the public path matches actual capability.

  **Acceptance Criteria**:
  - [ ] Public docs describe the hand-level robotics path, its benchmark, and its current limitations.
  - [ ] Phase gates define what must be true before scaling beyond the first proving ground.
  - [ ] Examples and docs do not overstate hardware or full-body readiness.

  **QA Scenarios**:
  ```text
  Scenario: Public docs align with real robotics path
    Tool: Bash
    Preconditions: Docs/examples updated
    Steps:
      1. Read README and robotics-facing docs.
      2. Verify they mention grasp stabilization, sparse taxels + proprio, comparative benchmarks, and current limitations.
      3. Confirm no text claims end-to-end robotics control ownership or full-body readiness.
    Expected Result: Public story matches actual planned capability.
    Failure Indicators: Overclaims, missing benchmark context, or hidden scope drift.
    Evidence: .sisyphus/evidence/task-18-doc-truthfulness.txt

  Scenario: Phase-gate checklist is explicit
    Tool: Bash
    Preconditions: Phase-gate section exists
    Steps:
      1. Read the gate checklist.
      2. Confirm it defines objective criteria for expanding beyond hand-level proof.
    Expected Result: Scaling is gated by evidence, not enthusiasm.
    Evidence: .sisyphus/evidence/task-18-phase-gates.txt
  ```

  **Evidence to Capture**:
  - [ ] Doc truthfulness review
  - [ ] Phase-gate checklist

  **Commit**: YES
  - Message: `docs(robotics): publish truthful post-p6 roadmap`
  - Files: `README.md`, robotics docs, examples, roadmap sections
  - Pre-commit: `python -m pytest tests/robotics -v`

---

## Final Verification Wave (MANDATORY — after ALL implementation tasks)

> 4 review agents run in parallel. All must approve. Present consolidated results to user and wait for explicit approval before completion.

- [x] F1. **Plan Compliance Audit** — `oracle`
  Verify every Must Have / Must NOT Have against actual implementation, traces, metrics, and evidence files.
  Output: `Must Have [N/N] | Must NOT Have [N/N] | Tasks [N/N] | VERDICT`

- [x] F2. **Code Quality Review** — `unspecified-high`
  Run type/build/lint/test commands appropriate to changed paths, then inspect changed code for schema drift, controller leakage into core, unbounded heuristics, and dead benchmark paths.
  Output: `Build [PASS/FAIL] | Lint [PASS/FAIL] | Tests [N pass/N fail] | VERDICT`

- [x] F3. **Real Manual QA** — `unspecified-high`
  Execute every QA scenario from every task, including sparse-sensor fallbacks, latency measurement, comparative benchmarks, and truthfulness of docs/examples. Save evidence to `.sisyphus/evidence/final-qa/`.
  Output: `Scenarios [N/N pass] | Integration [N/N] | Edge Cases [N tested] | VERDICT`

- [x] F4. **Scope Fidelity Check** — `deep`
  Ensure work stays within the semantics-middleware scope, with no hidden controller logic in core and no uncontrolled expansion into full-body or robot-stack ownership.
  Output: `Tasks [N/N compliant] | Contamination [CLEAN/N issues] | Unaccounted [CLEAN/N files] | VERDICT`

---

## Commit Strategy

- **Wave 1**: `docs(roadmap): define robotics extension boundaries`
- **Wave 2**: `feat(robotics): add semantic robotics runtime adapters`
- **Wave 3**: `test(robotics): add comparative benchmarks and gates`
- **Wave 3/Docs**: `docs(robotics): publish truthful hand-level roadmap and proof gates`

---

## Success Criteria

### Verification Commands
```bash
python -m pytest tests/robotics -v
python -m pytest tests/validation -v
python -m pytest tests/integration -v
```

### Final Checklist
- [x] All robotics extensions preserve the canonical semantic middle layer
- [x] Sensor ingress and controller observation boundaries are explicit and test-covered
- [x] Sparse-sensor grasp stabilization has benchmark definitions and comparative baselines
- [x] Latency, transfer, and schema-stability gates are automated
- [x] Docs and examples describe only what the repo can truthfully run
