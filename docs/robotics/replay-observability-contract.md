# Replay / Observability / Evidence Contract

## Status
Canonical observability and evidence spec for the first robotics proving phase.

## Purpose
This contract defines the canonical trace format and evidence conventions for HAPTOS robotics integration. It ensures that every benchmark episode is deterministic, replayable, and auditable across the entire pipeline: from raw sensor ingress to controller observation and benchmark result.

## Trace Envelope
A HAPTOS trace is a sequence of timestamped **Stage Records** wrapped in a single **Trace Envelope**.

```json
{
  "trace_id": "uuid-v4",
  "version": "replay_contract.v1",
  "metadata": {
    "robot_id": "string",
    "controller_condition": "no-feedback | raw-contact | feature-vector | semantics",
    "object_id": "string",
    "perturbation_script_id": "string",
    "start_timestamp_us": 123456789,
    "environment": "sim | real"
  },
  "records": [
    { "sequence_id": 1, "stage": "...", "timestamp_us": 123456789, "data": { ... } },
    ...
  ]
}
```

## Stage Records

### 1. Raw Sensor Snapshot (`raw_sensor`)
Captured at the ingress boundary before any HAPTOS processing.
- `sequence_id`: required per-record ordering key
- `source_taxel_values`: list of raw readings
- `proprio_state`: joint positions/velocities
- `source_timestamp_us`: original sensor clock
- `ingress_timestamp_us`: arrival time at adapter

### 2. Normalized Contact (`normalized_contact`)
Captured after ingress aggregation and rate-normalization (1 kHz).
- `patch`: canonical `ContactPatch`
- `metadata`: `IngressMetadata` (provenance, staleness, aggregation events)
- `aggregation_event`: description of cluster changes if any

### 3. Semantic Output (`semantic_output`)
Captured after neural rendering and somatotopic shaping.
- `sensation`: canonical `SensationParams`
- `shaping_applied`: boolean
- `prioritization_event`: `none | dropped | delayed`
- `latency_stamps`:
    - `extraction_us`: time spent in feature extraction
    - `inference_us`: time spent in neural model
    - `shaping_us`: time spent in somatotopic shaper

### 4. Derived Observation (`derived_observation`)
Captured after the controller observation adapter.
- `observation`: canonical `ControllerObservationV1`
- `memory_hit`: boolean (if previous state was used)

### 5. Benchmark Event (`benchmark_event`)
Captured during the episode to mark phase transitions or disturbances.
- `event_type`: `phase_transition | perturbation_onset | perturbation_offset | contact_loss`
- `phase`: `acquire | dwell | perturbation | recovery | hold`
- `perturbation_details`: `type, amplitude, direction` (if applicable)

### 6. Benchmark Result (`benchmark_result`)
Captured at episode termination.
- `success`: boolean
- `failure_reason`: `drop | pose_error | slip_timeout | safety_saturation | none`
- `metrics`:
    - `recovery_latency_ms`: float
    - `peak_slip_excursion`: float
    - `final_pose_error`: float
    - `grip_effort_integral`: float
    - `contact_loss_count`: int

## Ordering Rules
1. **Monotonicity**: All `timestamp_us` within a trace must be strictly monotonic.
2. **Causality**: For a single physical event, records must appear in order: `raw_sensor` -> `normalized_contact` -> `semantic_output` -> `derived_observation`.
3. **Deterministic IDs**: Every record must have a `sequence_id` unique within the trace to detect drops or reordering during transport.

## Evidence Paths
Evidence must be stored under `.sisyphus/evidence/` using the following conventions:

- **Task-level evidence**: `.sisyphus/evidence/tasks/{task_id}/{trace_id}.json`
- **Benchmark runs**: `.sisyphus/evidence/benchmarks/{benchmark_id}/{condition}/{trace_id}.json`
- **Final QA outputs**: `.sisyphus/evidence/final-qa/{qa_session_id}/summary.json`

Naming convention for trace files: `{timestamp}_{condition}_{object_id}_{result}.json`
Example: `20260409_143005_semantics_bottle_v1_success.json`

## Replay Requirements
A compliant HAPTOS replay harness must be able to:
1. **Inject at any stage**: Re-run the pipeline starting from `raw_sensor` snapshots or `normalized_contact` patches.
2. **Verify Determinism**: Re-running a trace through the same model/adapter versions must produce bit-identical `semantic_output` and `derived_observation` records.
3. **Simulate Latency**: Replay should respect the `latency_stamps` to evaluate controller stability under jitter or delay.
4. **Handle Contact Loss**: Replay must explicitly exercise the 20ms hold policy defined in the ingress contract.

## Non-Goals
- This contract does not define the binary serialization for high-speed transport (e.g., Protobuf/Flatbuffers).
- This contract does not define the visualization format for traces.
- This contract does not cover whole-body or multi-robot synchronization.

## Follow-On Implementation Targets
1. **Trace Logger**: A middleware component that captures these records with minimal overhead.
2. **Replay Injector**: A test utility that feeds traces back into the pipeline.
3. **Evidence Auditor**: A script that verifies trace integrity and success criteria for benchmark reporting.
