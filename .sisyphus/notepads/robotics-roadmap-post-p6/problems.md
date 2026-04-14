# Problems

## 2026-04-09: Real sensor cadence vs fixed-rate feature history
- `FeatureExtractorV2` currently interprets 10 frames of history as roughly 10 ms, which is only true after fixed-rate ingress normalization.
- If future hardware cannot sustain or faithfully emulate the required normalized ingress cadence, follow-on work must decide whether to keep adapter-side resampling only or make the extractor time-aware without changing the canonical schema.

## 2026-04-09: Runtime overload semantics
- The current deterministic runtime can expose overload via `load_shed`, but future evidence work will need a tighter policy contract for when to prefer lookup degradation versus dropping routed contacts once later tasks add richer multi-contact controller observations.

## 2026-04-09: Benchmark semantic-state carryover
- The canonical semantic renderer has temporal state, which can dominate the signal in tiny deterministic benchmark episodes.
- The current harness sidesteps that by generating semantics per frame for comparative benchmarking, but later higher-fidelity work should decide whether benchmark-time semantic state should be replayed from a richer trace contract instead.

## 2026-04-09: Task 13 NaN handling boundary
- The sparse ingress layer must remain the only place where degraded tactile samples are normalized away; if later robotics stages start accepting NaNs directly, the regression gate should fail immediately.
- Any future robot sensor path that cannot distinguish invalid normal force from a real zero must keep the current behavior of omitting the patch rather than fabricating a contact.

## 2026-04-09: Task 14 Harness-result limitation
- The current comparative benchmark produces a clean semantics win, but it does so with per-frame semantic inference rather than a richer stateful semantic replay.
- Future result interpretation should avoid overstating this as proof of long-horizon semantic state advantages until the benchmark replay contract is expanded.

## 2026-04-10: Task 16 Sidecar evaluation scope
- The current sidecar benchmark can show explicit assisted-field counts and downstream control deltas, but it still cannot answer whether a learned sidecar would help under richer temporal semantic carryover because the harness resets semantic inference per frame.

## 2026-04-10: Task 17 Load-model limitation
- The current latency benchmark is deterministic and CI-safe because it models replay-time latency from explicit policy decisions and batch groups rather than measuring physical wall-clock runtime.
- Later hardware-facing work should add a separate measured-runtime benchmark, but it must preserve the same visible degradation accounting.
