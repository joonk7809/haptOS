# HAPTOS Robotics Path: Hand-Level Proving Ground

This document defines the truthful robotics path for HAPTOS, grounded in the current hand-level proving ground. It describes the implemented pipeline, existing evidence, and the phase gates required for expansion beyond the first hand-level proof.

---

## 1. The Canonical Robotics Path

HAPTOS acts as **tactile semantics middleware**. It does not own robot policy or motor control, but provides the stable tactile meaning those systems need.

The implemented path is:

```text
[Robot Sensors] -> Sparse Sensor Ingress -> HAPTOS Semantic Runtime -> Controller Observation -> [Robot Policy]
```

### A. Sparse Sensor Ingress
Maps robot-specific taxels and proprioception into SI-unit `ContactPatch` objects.
- **Contract**: [Sparse-Sensor Ingress Contract](sparse-sensor-ingress-contract.md)
- **Implementation**: `src/robotics/sparse_sensor_ingress.py`
- **Truth**: Normalizes all inputs to a 1 kHz canonical clock to preserve `force_delta` meaning.

### B. HAPTOS Semantic Runtime
Converts physics into hardware-agnostic semantics.
- **Architecture**: [Semantic pipeline](../../ARCHITECTURE.md#pipeline-architecture)
- **Implementation**: `src/inference/neural_renderer_v2.py`
- **Truth**: Uses the v2 neural renderer (27K params) to predict 14-dimensional `SensationParams`.

### C. Controller Observation
Maps semantics into a controller-safe observation surface.
- **Contract**: [Controller Observation Contract](controller-observation-contract.md)
- **Implementation**: `src/robotics/controller_observation_adapter.py`
- **Truth**: Derives `slip_risk`, `contact_transition`, and `load_trend` deterministically from semantics.

---

## 2. Current Evidence (Truthful Status)

The robotics path is currently validated only for **hand-level grasp stabilization** in a deterministic simulation harness.

### Headline Results (from Task 14 Comparative Benchmark)
In a fixture-driven benchmark of 6 episodes across rigid, low-friction, and compliant objects:
- **`semantics`** achieved a **100% success rate**.
- **`raw-contact`** and **`feature-vector`** achieved **0% success rate** (failed post-perturbation hold).
- **Median recovery latency**: 75ms for semantics vs 100ms for feature-vector (when it recovered).

### Performance (from Task 17 Load/Latency Benchmark)
- **Pipeline Latency**: ~8ms (P99 < 15ms target).
- **Throughput**: ~2000 contacts/sec on CPU.
- **Degradation**: Explicitly handles load-shedding and stale-input events rather than hiding them.

---

## 3. Current Limitations

- **Deterministic Benchmark**: Results are fixture-driven and do not yet represent physical hardware performance.
- **Per-Frame Inference**: The current benchmark harness treats semantic inference per frame; longer-horizon temporal effects are not yet fully explored.
- **Hand-Level Only**: No claim of whole-body, locomotion, or general manipulation readiness is made.
- **Modeled Latency**: Timing results use a deterministic load model, not wall-clock hardware timing.

---

## 4. Phase Gates for Expansion

Expansion beyond the hand-level proving ground is gated on these explicit milestones:

### Gate 1: Hardware Validation (Real-World Transfer)
- **Requirement**: Demonstrate that a policy trained on HAPTOS semantics transfers to a physical robotic hand without retraining the semantic model.
- **Success**: Physical grasp stabilization success rate > 80% under matched simulation perturbations.

### Gate 2: Multi-Contact / Full-Body Scaling
- **Requirement**: Validate the `contact_prioritizer` and `scalable_renderer` under high-density robotics load (e.g., full-body tactile skin).
- **Success**: Maintain < 20ms latency for 50+ simultaneous contacts with visible load-shedding policy.

### Gate 3: Temporal Semantic Integration
- **Requirement**: Move beyond per-frame inference to richer temporal semantic traces (e.g., slip-onset prediction).
- **Success**: Repeatable advantage in recovery latency (< 50ms) compared to per-frame baselines.

---

## 5. Examples and Implementation

- **Full Path Smoke Test**: `examples/robotics_path_smoke.py`
- **Comparative Benchmark**: `src/robotics/comparative_benchmark.py`
- **Load Benchmark**: `src/robotics/load_latency_benchmark.py`
- **Regression Suite**: `tests/robotics/test_robotics_regression.py`

---

## 6. Decision Filter for Robotics

When adding robotics features, ask:
1. Does this logic belong in the **middleware** (HAPTOS) or the **policy** (Robot)?
2. Does it respect the `SensationParams` 38-byte binary contract?
3. Is it grounded in the 1 kHz canonical clock?
4. Does it maintain the separation between learned perception and deterministic observation?

If it leaks robot-specific action or reward logic into `src/`, it is drift.
