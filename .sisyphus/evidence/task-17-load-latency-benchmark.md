# Task 17 Robotics Load/Latency Benchmark

## Scope
- Deterministic replay of representative multi-contact robotics traces
- Visible degradation policy reporting: load_shed, contact_loss, stale_input, reordered_event
- Modeled batching under load with explicit batch-group counts

## Overall Summary
- Samples: 19
- P50/P95/P99 latency (us): 1280.0 / 2350.0 / 2555.0
- Throughput (contacts/sec): 2067.669173
- Active throughput (contacts/sec): 2105.263158
- Policy counts: {'neural': 48, 'lookup': 7, 'dropped': 1, 'held': 0, 'fresh': 0}
- Degradation counts: {'load_shed': 1, 'stale_input': 1, 'contact_loss': 4, 'reordered_event': 0}

## Per-trace Breakdown
| Trace | Samples | P50 | P95 | P99 | Throughput | Load shed | Dropped | Batch groups |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| warmup_quad | 4 | 1280.0 | 1410.0 | 1410.0 | 2096.436059 | 0 | 0 | 4 |
| overload_six_plus | 7 | 1440.0 | 2555.0 | 2555.0 | 2264.150943 | 1 | 1 | 10 |
| stale_input_and_contact_loss | 8 | 1220.0 | 1640.0 | 1640.0 | 1817.264008 | 0 | 0 | 8 |

## Interpretation
- The benchmark keeps degradation visible instead of suppressing drops or contact-loss events.
- Batch-group counts stay explicit so throughput gains under higher contact pressure remain auditable.
- This is a deterministic CI-safe load model, not a wall-clock hardware claim.
