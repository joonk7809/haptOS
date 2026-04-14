# AGENTS.md — HAPTOS Ground Truth for AI-Assisted Development

> **Purpose**: Single source of truth for any AI agent working in this codebase.
> When mission docs, README, examples, and code disagree, this document wins.
>
> **Last verified against repo**: April 2026

---

## 1. WHAT HAPTOS IS

HAPTOS is a **tactile semantics platform** — an abstraction layer that converts contact physics into structured, hardware-agnostic haptic sensations.

**One-sentence thesis**: If we can make tactile semantics a stable abstraction above contact physics and below application intent, then touch can become a major medium for embodied intelligence and human-computer interaction.

**Core pipeline** (the canonical invariant):

```
ContactPatch (physics) → SensationParams (perception) → SynthesisCommand (hardware)
```

**What it is NOT**:
- A library of canned vibration effects
- A device-specific motor driver
- A pure physics engine
- A generative model detached from contact reality

---

## 2. CANONICAL ARCHITECTURE

### The v2 Semantic Pipeline (CANONICAL — all new work uses this)

```
Layer 1: Physics + Routing
  MuJoCo (1kHz) → ContactPatch → SomatotopicRouter → FilteredContact

Layer 2: Neural Perception
  FilteredContact → FeatureExtractorV2 (14-dim) → NeuralRenderer_v2 → SensationParams

Layer 3: Body Adaptation + Hardware
  SensationParams → somatotopic_shaper.shape() → Translator (VCA/LRA/ERM) → SynthesisCommand → Driver
```

### Key Design Decisions (SETTLED — do not re-litigate)

| Decision | Rationale |
|----------|-----------|
| **SensationParams is the canonical abstraction** | Hardware-agnostic perceptual space; same 38 bytes across all actuator types |
| **Perception (learned) is separated from synthesis (deterministic)** | Network outputs perceptual parameters; translators handle hardware mapping. Adding new hardware never requires retraining |
| **Somatotopic shaping is applied AFTER neural rendering** | Single fingertip-referenced model (27K params) + deterministic body adaptation vs 12 body-specific models (331K params) |
| **Onset detection is deterministic (FSM), not learned** | Phase transition detection via rising-edge detector with 30ms debounce. Predictable, debuggable |
| **Analytical labels for Phase 1 training** | Physics-based labels via k1-k12 calibration constants. Bootstraps without human experiments |
| **CueParams is LEGACY** | Retained only for backward compatibility and migration. NOT the product center |

---

## 3. DATA CONTRACTS

### ContactPatch (Layer 1 output — physics)

```python
# src/core/schemas.py
ContactPatch:
    body_part_id: int           # MuJoCo geom ID
    force_normal: float         # [N]
    force_shear: (float, float) # Tangential [Fx, Fy] [N]
    velocity: (float, float, float)  # [vx, vy, vz] [m/s]
    contact_area: float         # [m²]
    material_hint: int          # 0=unknown, 1=metal, 2=wood, 3=glass, 4=rubber, 5=plastic
    timestamp_us: int           # Microsecond timestamp
```

### FilteredContact (Router output — biologically filtered)

```python
# src/core/schemas.py
FilteredContact:
    patch: ContactPatch
    rendering_tier: int         # 1=VCA, 2=LRA, 3=ERM
    cue_mask: int              # Bitmask: IMPACT=0b00001, RING=0b00010, TEXTURE=0b00100, SHEAR=0b01000, WEIGHT=0b10000
```

### SensationParams (Layer 2 output — perception, THE CANONICAL ABSTRACTION)

```python
# src/core/schemas.py — 38-byte binary, header 0xBB 0x66
SensationParams:
    # Impact Channel (transient)
    impact_intensity: float     # 0=none, 1=max. Amplitude of transient
    impact_sharpness: float     # 0=soft thud, 1=hard click. Maps to freq downstream
    impact_trigger: bool        # Onset event flag (set by FSM, NOT by network)

    # Resonance Channel (material vibration)
    resonance_intensity: float  # Ringing magnitude after impact
    resonance_brightness: float # 0=dark/low freq, 1=bright/high freq
    resonance_sustain: float    # 0=damped/dead, 1=long ring

    # Texture Channel (surface feel)
    texture_roughness: float    # 0=smooth glass, 1=sandpaper
    texture_density: float      # 0=sparse bumps, 1=fine grain
    texture_depth: float        # 0=shallow, 1=deep grooves

    # Slip Channel (lateral motion)
    slip_speed: float           # 0=static, 1=fast slide
    slip_direction: (float, float)  # Unit vector (x,y)
    slip_grip: float            # 0=sticky, 1=slippery

    # Pressure Channel (sustained force)
    pressure_magnitude: float   # 0=light touch, 1=heavy press
    pressure_spread: float      # 0=point contact, 1=diffuse

    # Metadata
    body_part_id: int
    timestamp_us: int
```

**All float values normalized [0.0, 1.0].** Slip direction is the exception (unit vector, can be negative).

### SynthesisCommand (Layer 3 output — hardware-specific)

```python
# src/core/schemas.py
SynthesisCommand:
    # Impact: decaying sine burst
    impact_amplitude, impact_frequency_hz, impact_decay_ms, impact_fire: bool
    # Resonance: damped oscillation
    resonance_amplitude, resonance_frequency_hz, resonance_decay_ms
    # Texture: bandpass-filtered noise
    texture_amplitude, texture_center_hz, texture_bandwidth_hz
    # Slip: AM noise
    slip_amplitude, slip_direction: (float,float), slip_modulation_hz
    # Pressure: sustained low-freq tone
    pressure_amplitude, pressure_frequency_hz
    # ERM-only
    erm_duty_cycle: float  # 0-1, Tier 3 only
```

### CueParams (LEGACY — 52-byte binary, header 0xAA 0x55)

**Do NOT build new features on CueParams.** It exists only for backward compatibility. See `docs/MIGRATION_SENSATIONPARAMS.md` for the mapping.

---

## 4. 14-DIMENSIONAL FEATURE VECTOR

The neural renderer takes a 14-dim feature vector extracted by `FeatureExtractorV2`:

```
[0]  normal_force        — Current normal force [N]
[1]  shear_magnitude     — |force_shear| [N]
[2]  force_delta         — F_t - F_{t-10} [N] (10-frame history buffer per body part)
[3]  slip_speed          — Tangential velocity [mm/s]
[4]  acceleration        — d(slip_speed)/dt [mm/s²] (placeholder: currently 0.0)
[5]  hardness            — Material hardness [0-1]
[6]  friction            — Friction coefficient [0-1]
[7]  roughness           — Surface roughness [0-1]
[8]  phase_impact        — One-hot: IMPACT phase
[9]  phase_hold          — One-hot: HOLD phase
[10] phase_slip          — One-hot: SLIP phase
[11] phase_release       — One-hot: RELEASE phase
[12] contact_duration    — Time in contact [ms]
[13] contact_area        — Hertzian estimate [m²]
```

**FSM Phase Detection**: `NO_CONTACT → IMPACT → HOLD ⇄ SLIP → RELEASE → NO_CONTACT`

---

## 5. NEURAL NETWORK ARCHITECTURE

### NeuralRenderer_v2 (`src/models/nn_v2.py`)

```
Input[14] → Trunk: Linear(14→128)→ReLU→Linear(128→128)→ReLU→Linear(128→64)→ReLU
                ↓
    ├─→ Impact Head (64→2):     intensity, sharpness         [sigmoid]
    ├─→ Resonance Head (64→3):  intensity, brightness, sustain [sigmoid]
    ├─→ Texture Head (64→3):    roughness, density, depth      [sigmoid]
    ├─→ Slip Head (64→4):       speed[sigmoid], dir_x[tanh→normalize], dir_y[tanh→normalize], grip[sigmoid]
    └─→ Pressure Head (64→2):   magnitude, spread              [sigmoid]

Total: 27,598 parameters (~110KB)
```

**Cue mask gating**: Disabled channels output zero. Per body part: palm has reduced texture (0b11011), torso has minimal detail (0b10001).

**Training**: AdamW (lr=1e-3, weight_decay=1e-4), weighted MSE loss (impact=2.0x, resonance=1.5x, texture=1.0x, slip=1.0x, pressure=0.5x).

---

## 6. SOMATOTOPIC SHAPING

### `src/rendering/somatotopic_shaper.py::shape(sensation, body)`

Three deterministic transformations, applied AFTER neural rendering:

1. **Amplitude Gain** — `gain = min(1.0 / body.sensitivity, 5.0)`
   - Fingertip (sens=1.0) → 1.0x | Palm (0.5) → 2.0x | Torso (0.2) → 5.0x
   - Applied to: impact_intensity, resonance_intensity, texture_depth, slip_speed, pressure_magnitude

2. **Frequency Compression** — `freq_ratio = (body.freq_max - body.freq_min) / (500 - 20)`
   - Fingertip → 1.00 | Palm → 0.56 | Torso → 0.17
   - Applied to: resonance_brightness, texture_density

3. **Spatial Filtering** — `spatial_factor = min(1.0, 2.0 / body.spatial_res_mm)`
   - Fingertip (2mm) → 1.00 | Palm (10mm) → 0.20 | Torso (45mm) → 0.04
   - Applied to: texture_roughness, texture_density

Final: `clamp_all(0.0, 1.0)`

---

## 7. HARDWARE TRANSLATORS

### `src/hardware/translators.py`

| Tier | Actuator | Strategy | Frequency | Channels |
|------|----------|----------|-----------|----------|
| 1 | VCA (Voice Coil) | Direct perceptual→synthesis | 20-500Hz full range | All 5 |
| 2 | LRA (Linear Resonant) | All channels → resonant carrier (~175Hz) | Fixed resonance | Amplitude/duration only |
| 3 | ERM (Eccentric Rotating Mass) | Collapse all to single duty cycle | ~50ms spin-up | Magnitude only |

**Factory**: `create_translator(tier=1)` returns the appropriate translator.

---

## 8. HOMUNCULUS (Body Part Properties)

### `src/routing/somatotopic_router.py::Homunculus`

Default table (key body parts):

| Body Part | Spatial Res (mm) | Freq Range (Hz) | Sensitivity | Tier | Cue Mask |
|-----------|-----------------|-----------------|-------------|------|----------|
| index_tip | 2.0 | 20-500 | 1.0 | VCA(1) | ALL |
| thumb_tip | 2.5 | 20-500 | 1.0 | VCA(1) | ALL |
| palm_center | 10.0 | 30-300 | 0.5 | LRA(2) | IMPACT+TEXTURE+WEIGHT |
| forearm | 30.0 | 50-200 | 0.3 | LRA(2) | IMPACT+WEIGHT |
| chest | 45.0 | 50-100 | 0.2 | ERM(3) | IMPACT+WEIGHT |
| foot_sole | 8.0 | 30-300 | 0.7 | LRA(2) | IMPACT+TEXTURE+WEIGHT |

**ID→Name mapping**: Hardcoded in `_id_to_name()`. Maps MuJoCo geom IDs → body part string names. Finger mid/prox segments fall back to tip properties.

---

## 9. MODULE MAP

```
src/
├── core/
│   └── schemas.py                  # ContactPatch, FilteredContact, CueParams(LEGACY), SensationParams, SynthesisCommand
├── converter/
│   ├── feature_extractor.py        # LEGACY: 13-dim extractor (v1)
│   └── feature_extractor_v2.py     # CANONICAL: 14-dim extractor + FSM phase detection
├── models/
│   ├── nn_v0.py                    # LEGACY: NN_v0 + NN_v1_Delta (CueParams output)
│   └── nn_v2.py                    # CANONICAL: NeuralRenderer_v2 (SensationParams output)
├── inference/
│   ├── neural_renderer.py          # LEGACY: CueParams-based renderer service
│   ├── neural_renderer_v2.py       # CANONICAL: SensationParams renderer service
│   ├── combined_predictor.py       # LEGACY: NN_v0+NN_v1 combined predictor
│   ├── adapters.py                 # LEGACY: CueParams adapter
│   ├── batched_renderer.py         # Batched inference for multiple contacts
│   ├── scalable_renderer.py        # Three-tier rendering for full body
│   ├── sensation_lookup.py         # Tier 3 lookup table (skip neural inference)
│   ├── predictor.py                # LEGACY: Single model predictor
│   ├── validator.py                # Validation utilities
│   └── weights_exporter.py         # Model export
├── rendering/
│   └── somatotopic_shaper.py       # CANONICAL: shape() — body adaptation (deterministic)
├── routing/
│   ├── somatotopic_router.py       # CANONICAL: Homunculus + SomatotopicRouter
│   └── contact_prioritizer.py      # Contact priority for full-body scaling
├── hardware/
│   ├── translators.py              # CANONICAL: VCA/LRA/ERM translators
│   ├── serial_driver.py            # Serial transport for physical runtime (experimental / not CI-validated)
│   ├── mock_driver.py              # Mock hardware driver (SensationParams + CueParams compatibility)
│   ├── driver_manager.py           # Multi-channel driver manager (SensationParams primary, CueParams compatibility)
│   ├── multi_driver_manager.py     # Full-body multi-segment driver
│   ├── body_segments.py            # Body segment definitions for multi-driver
│   └── protocol_validator.py       # Protocol validation
├── haptos/                         # PUBLIC PACKAGE (currently legacy-facing, needs migration)
│   ├── __init__.py                 # Exports CueParams (NEEDS UPDATE to SensationParams)
│   ├── renderer.py                 # Returns CueParams (NEEDS UPDATE to SensationParams)
│   ├── driver.py                   # Accepts CueParams (NEEDS UPDATE to SensationParams)
│   ├── simulation.py               # Physics + routing wrapper (OK)
│   ├── homunculus.py               # Homunculus wrapper (OK)
│   └── quickstart.py               # Demo (BROKEN: depends on missing model checkpoints)
├── training/
│   ├── train_v0.py                 # LEGACY: Phase 1 training (CueParams)
│   ├── train_v1.py                 # LEGACY: Phase 2 delta training
│   └── label_generator.py          # Analytical label generation for v2
├── data_generator/                 # Dataset generation utilities
├── tuning/                         # Expert tuning (synthetic + CLI)
├── physics/                        # MuJoCo engine wrappers
│   ├── mujoco_engine.py
│   └── multi_contact_engine.py
└── audio/                          # LEGACY: Audio synthesis (Phase 1 training signal)
```

---

## 10. CURRENT STATE vs TARGET STATE

### What is TRUE today ✓

- `SensationParams` schema exists and is fully implemented in `src/core/schemas.py`
- v2 pipeline works: FeatureExtractorV2 → NeuralRenderer_v2 → SensationParams
- Somatotopic shaping works: `shape(sensation, body)` is deterministic and tested
- Hardware translators work: VCA/LRA/ERM all produce valid SynthesisCommand
- Homunculus table exists with 12 body parts
- Integration tests exercise the v2 pipeline (`tests/phase1/test_full_pipeline.py`, `tests/integration/`)
- Schema serialization/deserialization works (38-byte SensationParams, 52-byte CueParams)
- Host-side scaling primitives exist and are test-covered: contact prioritization, batched rendering, scalable renderer routing, and multi-driver orchestration
- Weights export is verified for the canonical v2 model (`src/inference/weights_exporter.py`)
- Firmware-side canonical packet decoding exists and is test-covered (`firmware/sensation_protocol.h`)
- Firmware-side canonical semantic receiver helpers exist and are test-covered (`firmware/sensation_synth.h`, `firmware/HaptosSemanticReceiver.ino`)

### What is NOT true today ✗

- **Public package (`src/haptos/`) still centers CueParams** — `__init__.py` exports CueParams, `renderer.py` returns `Dict[int, CueParams]`, `driver.py` accepts CueParams
- **Quickstart/demo flows are broken** — depend on model checkpoints (`models/checkpoints/nn_v0_best.pt`, `nn_v1_best.pt`) and hand models (`assets/hand_models/`) that are NOT in the repo
- **README describes the old two-phase research system**, not the canonical v2 semantic platform
- **Full-body implementation is aspirational** — `docs/FULL_BODY_IMPLEMENTATION.md` references files (`src/routing/humanoid_body_mapping.py`, `src/routing/full_body_homunculus.py`) that DO NOT EXIST
- **Real serial transport exists but is not yet hardware-validated in CI** — `driver_type="serial"` is implemented, but physical-device behavior remains experimental
- **`mock_driver.py` and `driver_manager.py` now accept SensationParams** while preserving CueParams compatibility for legacy paths
- **Firmware inference implementation still mixes generations** — canonical `SensationParams` packet decoding and basic semantic synthesis mapping are implemented, but `firmware/inference_core.h` / `HaptosRuntime.ino` still reflect the older NN_v0-style runtime
- **Import discipline is research-repo style** — many `from src...` imports in package code, many `sys.path.append('src')` in scripts/tests

---

## 11. DEVELOPMENT RULES

### ABSOLUTE CONSTRAINTS

1. **SensationParams is canonical.** All new features target SensationParams, not CueParams.
2. **Learned perception, deterministic synthesis.** Neural networks learn physics→perception. Translators, shaping, and onset detection are deterministic.
3. **Do NOT add new features to CueParams or the v0/v1 pipeline.**
4. **Do NOT collapse semantic and hardware concerns.** SensationParams must remain hardware-agnostic.
5. **Do NOT claim readiness that the repo cannot demonstrate.** If it doesn't run, don't document it as working.

### IMPORT RULES

- Package code (`src/haptos/*`) must use relative imports or `haptos.*` — never `from src...`
- Internal modules can use `from src...` for now, but the goal is package-safe imports everywhere
- Eliminate `sys.path.append('src')` from all maintained code paths

### TESTING STRATEGY

- **Schema tests**: Serialization roundtrips, value ranges, cue masks
- **Pipeline tests**: ContactPatch → SensationParams → shaped → translated
- **Performance tests**: <15ms total pipeline latency at 100Hz
- **Body part tests**: Shaping factors correct for fingertip/palm/torso
- **Translator tests**: VCA/LRA/ERM produce valid SynthesisCommand
- Tests live in `tests/` organized by: `phase1/`, `integration/`, `hardware/`, `converter/`, `rendering/`, `sensation/`, `validation/`

### KEY INVARIANTS (NEVER VIOLATE)

1. All SensationParams float values in [0, 1] (except slip_direction which is a unit vector)
2. Shaping never removes information — only attenuates based on body capability
3. Translators are stateless pure functions: (sensation, body) → synthesis
4. Onset detection is deterministic FSM-based, not learned
5. Network outputs assume fingertip reference (body-agnostic rendering)
6. Cue mask is respected everywhere — disabled channels always output zero
7. Force history is per body part — no cross-contamination between contacts

---

## 12. FIRMWARE & PROTOCOL

- **Target hardware**: Teensy 4.1 (one per body segment)
- **Packet format**: 38-byte SensationParams with header `0xBB 0x66`, version byte, body part ID, timestamp, 14×float16 values, flags byte, XOR checksum
- **Legacy packet**: 52-byte CueParams with header `0xAA 0x55`
- **Body segments**: HEAD(0), TORSO(1), LEFT_ARM(2), RIGHT_ARM(3), LEFT_LEG(4), RIGHT_LEG(5)
- **Actuator tiers per segment**: Fingertips=VCA(Tier1), Palm/Sole=LRA(Tier2), Torso/Limbs=ERM(Tier3)
- **Serial**: 115200 baud for low-density segments, 230400 for arms (high actuator density)
- **Synthesis rates**: Tier 1/2 at 100Hz, Tier 3 at 50Hz per body part

See `firmware/FIRMWARE_SPEC.md` for full protocol specification.

---

## 13. PERFORMANCE CHARACTERISTICS

```
Feature Extraction:     0.06 ms
Neural Inference:       7.50 ms (27K params, CPU)
Somatotopic Shaping:    0.08 ms
Translation:            0.30 ms
────────────────────────────────
Total Pipeline:         7.94 ms (target: <15ms for 100Hz)
```

**Model**: 27,598 params × 4 bytes = 110 KB
**Packet**: 38 bytes @ 100Hz = 3.8 KB/s per channel

---

## 14. PRIORITY WORK QUEUE

The following work is needed, in priority order. Do NOT skip ahead.

### P1: Public Package Migration (HIGHEST)
- Update `src/haptos/__init__.py` to export SensationParams, not CueParams
- Update `src/haptos/renderer.py` to use NeuralRendererService_v2 → return SensationParams
- Update `src/haptos/driver.py` to accept SensationParams (shaping+translation internally)
- Update `src/haptos/quickstart.py` to use canonical v2 pipeline
- Update all `from src...` imports in haptos package to relative/package-safe imports

### P2: README & Doc Truthfulness
- README should describe the v2 semantic platform, not the old two-phase research system
- Label `docs/FULL_BODY_IMPLEMENTATION.md` as aspirational/spec (references missing files)
- All docs must distinguish current state from target architecture

### P3: Import & Packaging Cleanup
- Remove all `sys.path.append('src')` from maintained paths
- Ensure `pyproject.toml` entrypoints point to working code
- Examples must not require repo-root cwd assumptions

### P4: Trusted Smoke Test
- One artifact-light end-to-end test: ContactPatch → SensationParams → shaped → translated → mock driver
- Must work with untrained model (random weights) for CI
- Separate platform tests from legacy tests

### P5: Artifact Strategy
- Decide per artifact: committed / generated / downloaded / mocked
- Model checkpoints, MuJoCo hand models, demo fixtures, firmware configs
- Quickstart must degrade gracefully when optional artifacts are missing

### P6: Driver Layer Migration
- Real serial transport is implemented, but end-to-end physical hardware validation is still needed
- Need SensationParams-aware driver that handles shaping → translation → serialization internally

### P7: Then deeper work
- Full-body scaling (contact prioritizer, batched renderer, scalable renderer)
- Multi-driver orchestration
- Retraining with improved labels
- Embodied intelligence workflows
- Human perceptual validation

---

## 15. DECISION FILTER

When evaluating any change, ask:

1. Does this strengthen the contact→semantics→hardware pipeline?
2. Does it keep SensationParams as the stable middle layer?
3. Does it generalize across bodies, hardware, and tasks?
4. Does it make the repo MORE truthful (not less)?
5. Could this be measured for fidelity, latency, or transfer?

If the answer to most of these is no, it is probably drift.

---

## 16. FILE QUICK REFERENCE

### Must-read for any change
- `src/core/schemas.py` — All data contracts
- `ARCHITECTURE.md` — Pipeline architecture
- `docs/MISSION.md` — Why HAPTOS exists
- `docs/ENGINEERING_GUARDRAILS.md` — How to avoid drift

### Canonical pipeline files
- `src/converter/feature_extractor_v2.py` — 14-dim features + FSM
- `src/models/nn_v2.py` — NeuralRenderer_v2 (27K params)
- `src/inference/neural_renderer_v2.py` — Inference service wrapper
- `src/rendering/somatotopic_shaper.py` — Body adaptation
- `src/hardware/translators.py` — VCA/LRA/ERM translation
- `src/routing/somatotopic_router.py` — Homunculus + routing

### Public package (needs migration)
- `src/haptos/__init__.py`
- `src/haptos/renderer.py`
- `src/haptos/driver.py`

### Legacy (do NOT extend)
- `src/models/nn_v0.py`
- `src/inference/neural_renderer.py`
- `src/inference/combined_predictor.py`
- `src/inference/adapters.py`
- `src/hardware/mock_driver.py` (semantic primary, legacy-compatible)
- `src/hardware/driver_manager.py` (semantic primary, legacy-compatible)

### Config
- `pyproject.toml` — Package metadata, version 0.3.0, package-dir = src/
