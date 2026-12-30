# Results

All measurements are CPU-only. [summary.csv](v2/summary.csv) in each run directory
aggregates the corresponding [per_question.csv](v2/per_question.csv).

| Directory | Contents |
| --- | --- |
| [v1](v1/) | Original run: 24 main questions, whole-document dense retrieval, strict validation |
| [v2](v2/) | Fixed run: the same 24 main questions plus 12 held-out questions |

Each directory contains:

- `summary.csv` and `summary.md`: metrics per pipeline; v2 separates `main` and `heldout`.
- `per_question.csv`: every question, answer, score, latency and retrieved context.
- `extraction.csv`: extraction and validation metrics, including ablations.
- `run_metadata.json`: models, hardware, dataset fingerprint and run timing.
- `accuracy_by_hop.png`, `latency.png`, `extraction_f1.png`: charts. Accuracy and latency charts show the main questions.
- `artifacts/graph.ttl` and `artifacts/graph_provenance.json`: the graph used by that run.

v2 also contains [before_after.csv](v2/before_after.csv) and
[before_after.png](v2/before_after.png).

Raw model extractions are in [v1/artifacts](v1/artifacts/):
`qwen_schema.json`, `qwen_prompt_subset.json` and `llama_schema_subset.json`.
v2 reused these exact extractions, so they are stored only once.
[v1/artifacts](v1/artifacts/) stores strict validation results;
[v2/artifacts](v2/artifacts/) stores both strict and repaired validation results.
The Qwen 4-document subset reuses the first four records of `qwen_schema.json`;
its scores are in `extraction.csv`.

Embedding vectors and model-call caches are excluded from the repository because
they can be regenerated. New benchmark runs go to the ignored `results/fresh/`
directory by default.

```bash
python scripts/make_report.py --results results/v1
python scripts/make_report.py --results results/v2 --baseline results/v1
```
