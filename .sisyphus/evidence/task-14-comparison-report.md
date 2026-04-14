# Task 14 Comparative Benchmark Report

## Scope
- Benchmark: hand-level grasp stabilization under perturbation
- Conditions: `no-feedback`, `raw-contact`, `feature-vector`, `semantics`
- Episodes: 6 fixture-driven episodes across seen/unseen rigid, low-friction, and compliant object families

## Headline Result
In the current deterministic benchmark harness, **`semantics` is the only condition that succeeds across all episodes**.

### Success rate
| Condition | Success rate |
|---|---:|
| no-feedback | 0.000000 |
| raw-contact | 0.000000 |
| feature-vector | 0.000000 |
| semantics | 1.000000 |

### Recovery
| Condition | Median recovery latency (us) | Failure-to-recover rate |
|---|---:|---:|
| no-feedback | n/a | 1.000000 |
| raw-contact | n/a | 1.000000 |
| feature-vector | 100000 | 0.833333 |
| semantics | 75000 | 0.000000 |

### Transfer
| Condition | Seen success | Unseen success | Generalization gap |
|---|---:|---:|---:|
| no-feedback | 0.000000 | 0.000000 | 0.000000 |
| raw-contact | 0.000000 | 0.000000 | 0.000000 |
| feature-vector | 0.000000 | 0.000000 | 0.000000 |
| semantics | 1.000000 | 1.000000 | 0.000000 |

### Latency
| Condition | Mean observation latency (us) |
|---|---:|
| no-feedback | 0 |
| raw-contact | 1000 |
| feature-vector | 3000 |
| semantics | 8000 |

## Interpretation
- `no-feedback` fails completely, which is expected under perturbation because the controller receives no tactile correction signal.
- `raw-contact` improves peak slip and final pose error relative to `no-feedback`, but still fails all episodes in this harness.
- `feature-vector` improves further and occasionally recovers, but still fails all final hold checks in this fixture set.
- `semantics` carries the heaviest latency cost, yet it is the only condition that achieves stable recovery and successful post-perturbation hold in every episode.

## Failure-mode Notes
- The non-semantic conditions consistently fail with `failed_post_perturbation_hold` rather than explicit drop/contact-loss events.
- The semantic condition reduces peak slip and final pose error enough to remain inside the hold envelope on all fixture episodes.

## Truthfulness / Limitation
- This result is **fixture-driven and deterministic**, not a physical-hardware claim.
- The benchmark currently treats semantic inference **per frame** rather than replaying a richer long-horizon semantic-state trace.
- That design likely **understates or alters** longer-horizon temporal semantic effects, so the result supports the current hand-level proving ground only.

## Artifacts
- Machine-readable summary: `.sisyphus/evidence/task-14-comparative-benchmark.json`
- Transfer excerpt: `.sisyphus/evidence/task-14-transfer-excerpt.md`
