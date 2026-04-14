# Sparse-Sensor Ingress Contract (Taxels + Proprio -> ContactPatch)

## Status
Canonical adapter contract for the first robotics proving phase.

## Purpose
This contract defines the **only** supported boundary from hand-level robot sensing into the canonical HAPTOS runtime.

- **Upstream of this contract**: robot-specific taxel layouts, encoder formats, wrist/F/T sensors, frame conventions, calibration tables, and clock quirks
- **At this contract**: calibrated SI-unit `ContactPatch` objects plus explicit sidecar provenance
- **Downstream of this contract**: unchanged canonical HAPTOS flow (`SomatotopicRouter` -> `FilteredContact` -> `FeatureExtractorV2` -> `SensationParams`)

The adapter may be robot-specific. `ContactPatch` and `FilteredContact` remain source-agnostic.

## Boundary Rule
Sensor-specific logic ends once the adapter emits:

1. a canonical `ContactPatch`
2. adapter-owned provenance / calibration metadata outside the core schema
3. optionally, a `FilteredContact` created only by the existing `SomatotopicRouter` / `Homunculus`

The adapter must **not** add robot convenience fields to `ContactPatch` or `SensationParams`, and it must **not** invent cue masks, phases, or semantic channels.

## Canonical Output Shape

### Required canonical object
```python
ContactPatch(
    body_part_id: int,
    force_normal: float,          # N
    force_shear: (float, float),  # N, contact-plane x/y
    velocity: (float, float, float),  # m/s, contact-frame x/y/z
    contact_area: float,          # m^2
    material_hint: int,           # 0 = unknown
    timestamp_us: int,            # monotonic microseconds
)
```

### Required sidecar metadata (adapter-owned, not core schema)
Each emitted patch must travel with a sidecar record such as:

```text
IngressMetadata
- source_frame_id: str
- robot_link_name: str
- contributing_taxel_ids: list[str]
- calibration_version: str
- source_timestamp_us: int
- ingress_timestamp_us: int
- staleness_us: int
- normalization_mode: measured | aggregated | interpolated | held | defaulted
- overall_confidence: float [0,1]
- field_provenance:
    force_normal: measured | inferred | held | defaulted
    force_shear: measured | inferred | held | defaulted
    velocity: measured | inferred | held | defaulted
    contact_area: measured | inferred | held | defaulted
    material_hint: measured | registry | unknown
```

This metadata exists for replay, debugging, audits, and later controller-side confidence handling. It must not be hidden.

## Field Mapping Contract

| `ContactPatch` field | Population rule | Units / normalization | Deterministic fallback |
|---|---|---|---|
| `body_part_id` | Map the active taxel cluster or contacted robot surface to a stable integer body ID. Use a configured robot-surface -> HAPTOS body map; custom homunculus profiles are allowed for non-human hands. | integer ID, stable across runs | If no exact mapping exists, use a configured fallback ID for that surface and mark provenance `inferred`; never leave unset. |
| `force_normal` | Estimate compressive force along the local surface normal from calibrated taxels, F/T sensors, or taxel pressure × taxel area summed over the active cluster. | Newtons (N), non-negative, clipped at 0 minimum | If no reliable normal-force estimate exists, do **not** synthesize a fake contact. Emit no patch for that cluster and log the drop. |
| `force_shear` | Resolve tangential force in the contact plane from tangential taxels, wrist/F/T decomposition, or a deterministic load-sharing estimator. Components are `(Fx, Fy)` in the local contact frame. | Newtons (N) | Default to `(0.0, 0.0)` only when tangential sensing is absent; mark `defaulted`, not measured. |
| `velocity` | Compute relative contact-point velocity from proprioception and kinematic transforms, projected into the same local contact frame used for shear. `vx, vy` are tangential, `vz` is normal approach/separation. | meters/second (m/s) | Default to `(0.0, 0.0, 0.0)` when kinematic estimation is unavailable, with provenance `defaulted`. |
| `contact_area` | Use summed active taxel footprint if known; otherwise use a deterministic footprint interpolation over neighboring active cells. | square meters (m^2) | If footprint geometry is unavailable, default to `0.0` and mark `unknown/defaulted`. |
| `material_hint` | Read from an external object/environment registry when known. HAPTOS material IDs remain canonical: `0=unknown, 1=metal, 2=wood, 3=glass, 4=rubber, 5=plastic`. | canonical integer enum | Default to `0` (`unknown`). Never infer a material class silently from controller labels. |
| `timestamp_us` | Use the normalized ingress tick timestamp after clock sync and resampling. Timestamps must be monotonic and represent the frame presented to HAPTOS. | microseconds (us) | No fallback. Frames with non-monotonic timestamps must be dropped and logged. |

## `FilteredContact` Rule
`FilteredContact` is not a robot-specific adapter object. It is canonical routing output.

The adapter may expose a convenience bundle:

```text
IngressFrame = {
  patch: ContactPatch,
  metadata: IngressMetadata,
  filtered_contact: router.route([patch])[0]  # optional convenience
}
```

But `filtered_contact` must be produced only by the existing `SomatotopicRouter` / `Homunculus`:

- `rendering_tier` comes from `Homunculus.lookup(body_part_id)`
- `cue_mask` comes from `Homunculus.lookup(body_part_id)`
- no taxel-specific heuristic may override cue masks or tiers inside the ingress adapter

## Calibration Hooks
The adapter must expose deterministic calibration seams before canonical emission:

1. **Taxel bias / gain calibration**
   - per-taxel zero offset
   - per-taxel gain / pressure-to-force scale
   - deadzone threshold
2. **Taxel geometry calibration**
   - taxel center pose in link frame
   - taxel footprint area in `m^2`
   - local surface normal / contact-plane basis
3. **Proprio calibration**
   - encoder zero / joint sign convention
   - kinematic chain version
   - link pose transform validity
4. **Clock calibration**
   - source sensor clock -> ingress clock mapping
   - monotonic timestamp enforcement
5. **Body-map calibration**
   - robot surface / link / taxel-cluster -> `body_part_id`
   - matching custom homunculus profile version if non-default
6. **Material registry hook**
   - object or environment label -> canonical `material_hint`

Calibration outputs must be versioned and referenced in `IngressMetadata.calibration_version`.

## Update-Rate Normalization Policy
`FeatureExtractorV2` assumes a fixed-frame history (`force_delta = F_t - F_{t-10}` over roughly 10 ms), so sparse robot sensing must be rate-normalized before entering HAPTOS.

### Canonical ingress cadence
- Emit `ContactPatch` frames on a **1 kHz normalized ingress clock** when the robot platform can support it.
- If source sensors run faster than 1 kHz, bucket samples into 1 ms windows.
- If source sensors run slower than 1 kHz, resample onto the 1 ms ingress clock.

### Deterministic resampling rules
- **Force / area fields**: aggregate within each 1 ms bucket using calibrated mean over samples that land in the bucket.
- **Velocity**: use the kinematic estimate at the bucket boundary; if only lower-rate proprio is available, linearly interpolate poses first, then differentiate/project.
- **Material**: hold last known registry value until object identity changes.
- **Timestamp**: assign the bucket-end ingress timestamp.

### Slow-sensor hold policy
When source tactile updates are slower than 1 kHz:

- hold the latest measured `force_normal`, `force_shear`, and `contact_area` for at most **20 ms**
- mark metadata `normalization_mode=held`
- increase `staleness_us` each emitted frame
- after `staleness_us > 20_000`, stop emitting that contact and log explicit contact loss

This keeps downstream history bounded and prevents unbounded stale-contact hallucination.

## Low-Information Degradation Rules
Sparse sensing is allowed, but degradation must be explicit and bounded.

1. **No tangential sensing**
   - emit measured/inferred `force_normal`
   - default `force_shear=(0,0)` with provenance `defaulted`
2. **No reliable kinematic contact velocity**
   - emit `velocity=(0,0,0)` with provenance `defaulted`
3. **No area geometry**
   - emit `contact_area=0.0` with provenance `defaulted`
4. **Unknown material**
   - emit `material_hint=0`
5. **Partial taxel dropout inside an active cluster**
   - keep emitting one aggregated patch if `force_normal` remains measurable
   - lower `overall_confidence` and list missing taxels in metadata
6. **No reliable normal force**
   - emit no patch for that cluster
   - record the omission as ingress failure rather than inventing contact

The degradation goal is not perceptual quality. It is to keep the canonical runtime **truthful, finite, and non-NaN** under sparse or degraded sensing.

## Contact Aggregation Rule
The adapter may aggregate multiple taxels into one `ContactPatch` when they belong to the same contiguous contact cluster on one mapped body surface.

Aggregation must be deterministic:

- cluster membership is based on configured taxel adjacency plus a force threshold
- one cluster maps to one `ContactPatch`
- contributing taxel IDs are recorded in metadata
- if one physical grasp creates multiple disjoint clusters on the same hand, emit multiple patches rather than collapsing them silently

## Provenance and Confidence Requirements
Provenance is mandatory whenever a value is not directly measured.

Minimum required signals per patch:

- `overall_confidence` in `[0,1]`
- per-field provenance labels
- `staleness_us`
- contributing taxel IDs
- normalization mode
- calibration version

Confidence must not alter canonical fields directly. It is sidecar information for evaluation and downstream policy adapters.

## Handoff to Canonical Runtime
After the adapter emits `ContactPatch` plus sidecar metadata:

1. canonical `SomatotopicRouter` handles thresholding, `cue_mask`, and `rendering_tier`
2. canonical `FeatureExtractorV2` handles `force_delta`, phase FSM, and contact-duration history
3. canonical semantic/runtime modules remain unaware of robot taxel topology

This is the hard boundary. Robot sensing logic stays below it.

## Non-Goals
- No robot-specific fields added to `ContactPatch`
- No sparse-sensor confidence fields added to `SensationParams`
- No controller-policy logic in the ingress adapter
- No claim that this contract generalizes beyond the first hand-level robotics proving phase

## Implementation Consequence for Follow-On Work
Task 9 should implement this as an adapter layer that owns:

- taxel/proprio synchronization
- calibration application
- cluster aggregation
- provenance sidecars
- 1 kHz rate normalization

and then hands off only canonical `ContactPatch` objects into the existing HAPTOS runtime.
