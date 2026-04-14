# Controller Observation Contract (`SensationParams` -> controller-facing observation)

## Status
Canonical adapter contract for the first robotics proving phase.

## Purpose
This contract defines the only supported controller-facing view of HAPTOS semantics for the hand-level grasp-stabilization proving ground.

- **Upstream of this contract**: canonical `SensationParams` plus explicit metadata/provenance sidecars
- **At this contract**: deterministic, audit-friendly controller observations derived only from current/prior published semantics, timestamps, and explicit metadata
- **Downstream of this contract**: controller state estimation, proprio/vision fusion, action selection, torque control, reward logic, and policy learning

This contract does **not** redefine `SensationParams`. It packages semantic state into a controller-safe observation surface.

## Boundary Rule
The observation adapter must:

1. consume canonical `SensationParams`
2. consume explicit metadata only when the metadata is already present in the runtime path
3. publish deterministic observation fields with explicit derivations

The observation adapter must **not**:

- reinterpret semantics as robot actions
- emit torque, position, impedance, or grasp commands
- expose reward terms, policy logits, or controller hidden state
- expose `FeatureExtractorV2` force-history buffers, phase-FSM internals, or model hidden activations
- depend on translator, firmware, or actuator state

## Allowed Inputs

### Canonical semantic input
```python
SensationParams(
    impact_intensity: float,
    impact_sharpness: float,
    impact_trigger: bool,
    resonance_intensity: float,
    resonance_brightness: float,
    resonance_sustain: float,
    texture_roughness: float,
    texture_density: float,
    texture_depth: float,
    slip_speed: float,
    slip_direction: tuple[float, float],
    slip_grip: float,
    pressure_magnitude: float,
    pressure_spread: float,
    body_part_id: int,
    timestamp_us: int,
)
```

### Required explicit metadata
The controller observation adapter may use only metadata that is already explicit and serializable outside the core schema.

```text
ObservationMetadata
- observation_timestamp_us: int          # controller-adapter publish time
- provenance_source: simulated | sensed | replay
- ingress_confidence: float [0,1]       # from ingress/runtime sidecar, never from hidden model state
- freshness_confidence: float [0,1]     # deterministic function of staleness policy upstream
- calibration_version: str
- defaults_applied: list[str]           # names of defaulted / inferred upstream fields
- normalization_mode: measured | aggregated | interpolated | held | defaulted
```

No additional latent/model-only confidence is allowed.

## Canonical Output Shape
```text
ControllerObservationV1
- schema_version: "controller_observation.v1"
- body_part_id: int
- sensation_timestamp_us: int
- observation_timestamp_us: int
- observation_latency_us: int

- impact_intensity: float
- impact_sharpness: float
- impact_trigger: bool
- resonance_intensity: float
- resonance_brightness: float
- resonance_sustain: float
- texture_roughness: float
- texture_density: float
- texture_depth: float
- slip_speed: float
- slip_direction_x: float
- slip_direction_y: float
- slip_grip: float
- pressure_magnitude: float
- pressure_spread: float

- contact_present: bool
- contact_transition: none | enter | stay | exit
- slip_risk: float [0,1]
- slip_event: bool
- load_rate_per_s: float
- load_trend: decreasing | stable | increasing

- semantic_confidence: float [0,1]
- provenance_source: simulated | sensed | replay
- normalization_mode: measured | aggregated | interpolated | held | defaulted
- defaults_applied: list[str]
- calibration_version: str
```

## Deterministic Derivation Rules

### Adapter memory rule
The only permitted short-horizon adapter state is the **previous published `ControllerObservationV1` for the same `body_part_id`**.

That state may be used only for:

- `contact_transition`
- `load_rate_per_s`
- `load_trend`

The adapter must not read or expose hidden runtime buffers such as force-history windows, phase labels, onset debounce state, or model activations.

### Constants
Use these fixed thresholds for v1:

- `CONTACT_EPS = 0.05`
- `SLIP_EVENT_SPEED = 0.35`
- `SLIP_RISK_W_SPEED = 0.7`
- `SLIP_RISK_W_GRIP = 0.3`
- `LOAD_TREND_RATE_EPS = 0.20` per second
- `MIN_DT_US = 1_000`

### Field-to-source mapping
| Observation field | Source | Deterministic rule |
|---|---|---|
| `schema_version` | contract constant | Always `controller_observation.v1`. |
| `body_part_id` | `SensationParams.body_part_id` | Pass through unchanged. |
| `sensation_timestamp_us` | `SensationParams.timestamp_us` | Pass through unchanged. |
| `observation_timestamp_us` | `ObservationMetadata.observation_timestamp_us` | Pass through unchanged; must be monotonic. |
| `observation_latency_us` | timestamps | `max(0, observation_timestamp_us - sensation_timestamp_us)`. |
| `impact_intensity` | `SensationParams.impact_intensity` | Pass through unchanged. |
| `impact_sharpness` | `SensationParams.impact_sharpness` | Pass through unchanged. |
| `impact_trigger` | `SensationParams.impact_trigger` | Pass through unchanged. |
| `resonance_intensity` | `SensationParams.resonance_intensity` | Pass through unchanged. |
| `resonance_brightness` | `SensationParams.resonance_brightness` | Pass through unchanged. |
| `resonance_sustain` | `SensationParams.resonance_sustain` | Pass through unchanged. |
| `texture_roughness` | `SensationParams.texture_roughness` | Pass through unchanged. |
| `texture_density` | `SensationParams.texture_density` | Pass through unchanged. |
| `texture_depth` | `SensationParams.texture_depth` | Pass through unchanged. |
| `slip_speed` | `SensationParams.slip_speed` | Pass through unchanged. |
| `slip_direction_x` | `SensationParams.slip_direction[0]` | Pass through unchanged. |
| `slip_direction_y` | `SensationParams.slip_direction[1]` | Pass through unchanged. |
| `slip_grip` | `SensationParams.slip_grip` | Pass through unchanged. |
| `pressure_magnitude` | `SensationParams.pressure_magnitude` | Pass through unchanged. |
| `pressure_spread` | `SensationParams.pressure_spread` | Pass through unchanged. |
| `contact_present` | impact/slip/pressure/texture semantics | `impact_trigger or pressure_magnitude >= CONTACT_EPS or slip_speed >= CONTACT_EPS or texture_depth >= CONTACT_EPS`. Resonance alone must not create contact presence. |
| `contact_transition` | current + previous `contact_present` | `enter` if previous false and current true; `exit` if previous true and current false; `stay` if both true; else `none`. First frame with no previous observation uses `enter`/`none` only. |
| `slip_risk` | `slip_speed`, `slip_grip`, `contact_present` | If not `contact_present`, `0.0`. Else `clamp(0.7 * slip_speed + 0.3 * slip_grip, 0.0, 1.0)`. |
| `slip_event` | `slip_speed`, `contact_present` | `contact_present and slip_speed >= SLIP_EVENT_SPEED`. |
| `load_rate_per_s` | current/previous `pressure_magnitude`, current/previous timestamps | If no previous observation for same body part, `0.0`. Else `(pressure_magnitude - prev.pressure_magnitude) / max((sensation_timestamp_us - prev.sensation_timestamp_us) / 1_000_000, MIN_DT_US / 1_000_000)`. |
| `load_trend` | `load_rate_per_s` | `increasing` if `load_rate_per_s > LOAD_TREND_RATE_EPS`; `decreasing` if `< -LOAD_TREND_RATE_EPS`; else `stable`. |
| `semantic_confidence` | explicit metadata only | `min(ingress_confidence, freshness_confidence)`. Must not use model logits, loss, or hidden activations. |
| `provenance_source` | `ObservationMetadata.provenance_source` | Pass through unchanged. |
| `normalization_mode` | `ObservationMetadata.normalization_mode` | Pass through unchanged. |
| `defaults_applied` | `ObservationMetadata.defaults_applied` | Pass through unchanged, preserving order from ingress/runtime. |
| `calibration_version` | `ObservationMetadata.calibration_version` | Pass through unchanged. |

## Semantic Meaning of the Short-Horizon Fields

### `contact_present`
Controller-safe binary contact summary derived from published semantics only. It indicates whether the semantic frame still represents an active contact relevant to stabilization.

### `contact_transition`
Short-horizon event summary for contact entry/exit without exposing the internal phase FSM. Controllers may react to `enter`/`exit`; they may not assume any direct mapping to HAPTOS internal phase labels.

### `slip_risk`
Continuous warning score for grasp stabilization. It combines current lateral-motion evidence (`slip_speed`) with semantic slipperiness (`slip_grip`) and remains bounded in `[0,1]`.

### `slip_event`
Boolean indicator of active slip-like motion. It is a derived observation, not a claim about hidden onset/FSM state.

### `load_rate_per_s` and `load_trend`
Short-horizon pressure evolution for stabilization logic. These fields summarize whether grasp load is increasing, stable, or decreasing using only timestamped semantic pressure magnitude.

### `semantic_confidence`
A provenance-aware usability score for the observation. It expresses upstream data quality/freshness only. It must never be interpreted as a model belief state or policy confidence.

## Ownership Boundary

### HAPTOS owns
- canonical `SensationParams`
- deterministic observation derivation from semantics
- deterministic confidence/provenance roll-up from explicit metadata
- timestamp propagation and latency reporting
- explicit unknown/default reporting

### Downstream controllers own
- fusion with proprioception, vision, or task context
- state estimation beyond the published observation contract
- contact-memory schemes beyond the single previous-observation rule used inside this adapter
- action generation, torque/position/impedance control, and safety envelopes
- reward functions, policy optimization, and controller-specific feature selection

HAPTOS provides tactile meaning. Controllers decide what to do with it.

## Explicitly Forbidden Fields
The following categories are forbidden from this contract:

- robot actions (`joint_targets`, `torque_targets`, `gripper_delta`, `impedance_command`)
- reward terms (`reward`, `advantage`, `cost_to_go`)
- controller internals (`policy_state`, `rnn_hidden`, `critic_value`, `q_value`)
- hidden HAPTOS internals (`force_history`, `phase_impact`, `phase_hold`, `phase_slip`, `phase_release`, onset debounce counters, feature vectors, model embeddings)
- hardware/runtime internals (`translator_state`, `driver_queue_depth`, `actuator_feedback`)

## Audit Rule
Every published field in `ControllerObservationV1` must be reproducible from:

1. the current `SensationParams`
2. the previous published observation for that same `body_part_id` when the mapping table explicitly allows it
3. explicit metadata listed in this document

If a proposed field requires any other source, it is out of contract for v1.

## Implementation Consequence for Follow-On Work
Task 10 should implement a deterministic observation adapter that:

1. accepts `SensationParams` plus `ObservationMetadata`
2. stores at most one previous published observation per `body_part_id`
3. computes the fields exactly as specified above
4. emits `ControllerObservationV1`
5. rejects any attempt to add action, reward, or hidden-state fields without a new reviewed contract version
