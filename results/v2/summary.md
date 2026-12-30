CPU-only measurements.

| Questions | Pipeline | Accuracy | Multi-hop accuracy | Hallucination rate | Refusal accuracy | Latency p50 (s) | Latency p95 (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| main | vector | 95.8% | 100.0% | 16.7% | 83.3% | 31.1 | 101.3 |
| main | graph | 83.3% | 85.7% | 0.0% | 100.0% | 17.1 | 114.4 |
| main | hybrid | 87.5% | 78.6% | 0.0% | 100.0% | 47.3 | 156.9 |
| heldout | vector | 91.7% | 83.3% | 0.0% | 100.0% | 26.0 | 151.1 |
| heldout | graph | 91.7% | 83.3% | 0.0% | 100.0% | 14.8 | 110.7 |
| heldout | hybrid | 91.7% | 100.0% | 25.0% | 75.0% | 51.1 | 159.7 |
