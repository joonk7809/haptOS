# Robotics Timing and FSM Thresholds

## Status
Canonical robotics timing spec for ingress normalization and deterministic phase detection. This document mirrors the thresholds, windows, and default assumptions in `src/converter/feature_extractor_v2.py`.

## Purpose
Keep robotics contact timing truthful to physics while preserving the meaning of `force_delta`, phase transitions, and low-load grasp behavior across sensors with different native rates.

## Threshold Inventory

| Parameter | Value | Unit | Source behavior |
|---|---:|---|---|
| `NO_CONTACT` cutoff | `0.01` | N | Below this, the FSM returns `NO_CONTACT`. |
| `IMPACT_FORCE_THRESHOLD` | `0.5` | N | Rising-edge threshold for `IMPACT` from `NO_CONTACT`. |
| `RELEASE_THRESHOLD` | `0.25` | N | `0.5 × IMPACT_FORCE_THRESHOLD`; below this, prior contact can enter `RELEASE`. |
| `SLIP_SPEED_THRESHOLD` | `10.0` | mm/s | Tangential speed above this promotes `SLIP`. |
| `HOLD_TIME_MS` | `20` | ms | Minimum dwell before `IMPACT → HOLD`. |
| `force_history` window | `10` | frames | Per-body-part buffer for `force_delta = F_t - F_{t-10}`. |
| `contact_start_time` reset | on `NO_CONTACT` | per body part | Contact duration resets when phase drops to `NO_CONTACT`. |
| `material_hint=0` defaults | `hardness=0.5`, `friction=0.5`, `roughness=0.3` | normalized [0,1] | Unknown material fallback. |
| `material_stiffness=0` default | `1e4` | N/m | Unknown stiffness fallback for contact-area estimate. |

## Sample-Rate Normalization
`FeatureExtractorV2` assumes a **1 kHz canonical clock**. Robotics ingress should normalize to that clock before feature extraction.

- `force_delta` is a **10 ms physical window**, not a generic sample-count delta.
- At 1 kHz, the buffer is 10 frames, so `F_t - F_{t-10}` preserves the same time span.
- If the native sensor rate differs, resample/accumulate/hold so the effective window stays 10 ms per body part.
- Phase timing must stay physical: `HOLD_TIME_MS = 20 ms` and release hysteresis must not shrink or expand with jittery input rates.
- Do not mix body parts in the buffer; the history is per `body_part_id` only.

## Light-Grasp Behavior
Light grasps in the **0.1-0.3 N** range are below `IMPACT_FORCE_THRESHOLD` but above the no-contact cutoff.

- If they arrive **without a prior deterministic impact**, the FSM stays `NO_CONTACT`.
- `force_delta`, `normal_force`, `shear_magnitude`, and `contact_area` still carry measured values.
- The system should treat these cases as **low-confidence semantics** at the adapter/controller boundary, not as invented onset.
- If a prior `IMPACT` already occurred, the same thresholds still allow `HOLD`, `SLIP`, or `RELEASE` as the forces evolve.

## Deterministic FSM Policy
Onset detection remains deterministic and threshold-driven; it is **not learned**.

1. Phase flow is fixed: `NO_CONTACT → IMPACT → HOLD ⇄ SLIP → RELEASE → NO_CONTACT`.
2. `IMPACT` is a rising-edge event from `NO_CONTACT` over `0.5 N`.
3. `HOLD` requires `20 ms` of contact plus `slip_speed < 10 mm/s`.
4. `SLIP` is triggered by `slip_speed > 10 mm/s` during contact.
5. `RELEASE` uses the lower `0.25 N` hysteresis threshold to prevent chatter.
6. The 4-way phase one-hot omits `NO_CONTACT`; all zeros means no contact.

## Non-Goals
- Defining neural weights or perceptual channel mapping.
- Changing `SensationParams` schema, feature dimensions, or firmware packet format.
- Adding learned onset detection, confidence inference, or policy logic.
- Specifying robot motor safety limits or controller action spaces.

## Follow-On Implementation Targets
- Normalize robotics ingress to the 1 kHz canonical clock.
- Preserve the 10 ms `force_delta` window across all sensor rates.
- Add explicit tests for 0.1-0.3 N light grasps and no-fake-onset behavior.
- Document adapter-owned defaults for unknown material and unknown stiffness.
