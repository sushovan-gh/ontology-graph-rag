# Ontology GraphRAG

[![CI](https://github.com/sushovan-gh/ontology-graph-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/sushovan-gh/ontology-graph-rag/actions/workflows/ci.yml) ![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white) ![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?logo=ollama&logoColor=white) ![RDFlib](https://img.shields.io/badge/RDFlib-7.6.0-4B8BBE) ![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

![Ontology GraphRAG before and after retrieval fixes: accuracy on 24 questions rose from 33.3% to 95.8% for vector-based search, 37.5% to 83.3% for graph RAG, and 45.8% to 87.5% for hybrid. Graph RAG had the lowest improved median latency, 17.1 CPU seconds.](docs/assets/hero.png)

> Part of my [AI engineering portfolio](https://github.com/sushovan-gh).

Does turning documents into an ontology-checked knowledge graph help a local LLM answer multi-hop questions and say "I don't know"? This benchmark compares three pipelines on the same documents: **vector RAG**, **graph RAG** over an RDF graph, and a **hybrid** of the two. A local model extracts typed facts, an ontology decides which facts enter the graph, and all inference runs through Ollama with no API keys.

**Main result:** the first version (v1) failed on most multi-hop questions. After changing extraction validation, retrieval and answering, the second version (v2) got 23/24 (vector), 20/24 (graph) and 21/24 (hybrid) of the main questions right. On 12 held-out questions over the same corpus, each pipeline got 11/12. On this small synthetic corpus, building a graph did not give higher overall accuracy than improved text retrieval. The graph pipeline did make fewer unsupported answers on unanswerable questions.

## What Is Compared

| Pipeline | v1 | v2 (current) |
| --- | --- | --- |
| **Vector** | Exact cosine search over whole-document embeddings; top 5 documents | Up to 8 sentences ranked by BM25 and dense embeddings, following names from one sentence to the next |
| **Graph** | Qwen plans a 1–3 step path; SPARQL executes it; Qwen writes the answer | Qwen plans the path, with repair and one retry; a complete SPARQL result is returned directly |
| **Hybrid** | Graph facts plus top 3 vector documents | Graph facts and the SPARQL result, plus the same 8 retrieved sentences |

In v2, the pipeline still labeled **Vector** is no longer dense-only: it combines keyword search, dense search and name bridging. It is the pipeline that needs no extracted knowledge graph.

## Architecture

```mermaid
flowchart LR
    GEN[Synthetic generator] --> DOCS[15 documents]
    ONT[Ontology] --> EXT
    DOCS --> EXT[JSON-schema extraction<br/>Ollama qwen2.5:7b-instruct]
    EXT --> VAL[Grounding, majority-vote typing,<br/>direction repair, validation]
    ONT --> VAL
    VAL --> RDF[(RDFlib graph<br/>with document provenance)]
    DOCS --> EMB[Sentence index<br/>nomic-embed-text + BM25]

    Q[Question] --> PLAN[Qwen query planner]
    PLAN --> SPARQL[SPARQL path query]
    RDF --> SPARQL
    Q --> SRCH[Sentence retrieval<br/>with name bridging]
    EMB --> SRCH

    SPARQL -->|Graph| GA[SPARQL answer or refusal]
    SRCH -->|Vector| ANS[Qwen Chain / Answer prompt]
    SPARQL -->|Hybrid| ANS
    SRCH -->|Hybrid| ANS
    ANS --> OUT["Answer or refusal"]
```

See [docs/DESIGN.md](docs/DESIGN.md) for implementation details.

## Ontology and Dataset

The source of truth is [src/ontology_graph_rag/ontology.json](src/ontology_graph_rag/ontology.json); [ontology/company.owl.ttl](ontology/company.owl.ttl) is its OWL/RDFS export. All entity classes descend from `Entity`: `Person`, `Company`, `Product`, and `Location`, whose subclasses are `City` and `Country`.

| Relation | Domain | Range | Uniqueness |
| --- | --- | --- | --- |
| `worksFor` | Person | Company | One current employer per person |
| `leads` | Person | Company | One leader per company |
| `founded` | Person | Company | At most one founder per company |
| `makes` | Company | Product | One manufacturer per product |
| `headquarteredIn` | Company | City | One headquarters per company |
| `locatedIn` | City | Country | One country per city |

The same ontology defines the extraction JSON schema, validates triples and checks query paths. Domain and range are used as closed-world checks rather than to infer entity types.

The generator (seed 42) creates a fictional business world with 63 entities and **60 facts across 15 documents**. Names are invented and similar to one another, facts appear in active and passive voice, and every other document contains a negation that must not be extracted. Each hop of a multi-hop question comes from a different document.

> doc_001: Davina has its headquarters in the city of Kesilo. Riveto works for the company Corora. Velari does not lead Rivora. The product Corari is made by Renava. Velari leads the company Zarina.

| Question set | Questions | Answerable (1 / 2 / 3 hops) | Unanswerable | Runs |
| --- | ---: | --- | ---: | --- |
| Main (seed 42) | 24 | 18 (4 / 7 / 7) | 6 | v1, v2 |
| [Held-out](data/heldout/questions.jsonl) (seed 7) | 12 | 8 (2 / 3 / 3) | 4 | v2 |

Unanswerable questions ask about an omitted founder or an entity that does not exist. Gold facts and answers are used only for scoring and retrieval analysis; extraction, validation and retrieval do not receive them.

## Results (CPU Only)

All timings below are **CPU measurements** from an 8-core Xeon with no GPU. Models: `qwen2.5:7b-instruct` for extraction, planning and answers, `nomic-embed-text` for embeddings, and `llama3.1:8b-instruct-q4_K_M` for a comparison extraction. Decoding used temperature 0 and seed 42. There were no recorded errors in either run.

### Overall accuracy

Overall accuracy counts a correct entity for an answerable question and an exact `I don't know` for an unanswerable one.

| Pipeline | v1 main | v2 main | v2 held-out |
| --- | ---: | ---: | ---: |
| Vector | 33.3% (8/24) | 95.8% (23/24) | 91.7% (11/12) |
| Graph | 37.5% (9/24) | 83.3% (20/24) | 91.7% (11/12) |
| Hybrid | 45.8% (11/24) | 87.5% (21/24) | 91.7% (11/12) |

![Before and after comparison](results/v2/before_after.png)

### Breakdown

| Run and pipeline | Answerable | 1 hop | 2 hops | 3 hops | Multi-hop | False refusals | Hallucinations | Evidence recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 Vector | 16.7% | 50.0% | 14.3% | 0.0% | 7.1% | 50.0% | 16.7% | 42.6% |
| v1 Graph | 16.7% | 0.0% | 42.9% | 0.0% | 21.4% | 83.3% | 0.0% | 27.8% |
| v1 Hybrid | 27.8% | 50.0% | 42.9% | 0.0% | 21.4% | 61.1% | 0.0% | 58.3% |
| v2 Vector | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 16.7% | 100.0% |
| v2 Graph | 77.8% | 50.0% | 100.0% | 71.4% | 85.7% | 22.2% | 0.0% | 77.8% |
| v2 Hybrid | 83.3% | 100.0% | 57.1% | 100.0% | 78.6% | 0.0% | 0.0% | 100.0% |
| v2 Vector, held-out | 87.5% | 100.0% | 66.7% | 100.0% | 83.3% | 0.0% | 0.0% | 100.0% |
| v2 Graph, held-out | 87.5% | 100.0% | 66.7% | 100.0% | 83.3% | 12.5% | 0.0% | 87.5% |
| v2 Hybrid, held-out | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% | 25.0% | 100.0% |

Metric definitions:

- **Correct answer:** normalized exact match, ignoring case, whitespace and a final period. No LLM judge is used.
- **False refusals:** refusals divided by answerable questions.
- **Hallucinations:** any non-empty answer other than the exact refusal on an unanswerable question, divided by unanswerable questions. Refusal accuracy is the complement when there are no errors; both runs had none.
- **Evidence recall:** average fraction of the gold supporting documents present in the retrieved context, over answerable questions.

![v2 accuracy by hop on the main questions](results/v2/accuracy_by_hop.png)

### Latency (CPU)

Seconds per question, p50 / p95. These include query embedding and planning time. Graph and hybrid share one plan, and both are charged its full time.

| Pipeline | v1 main | v2 main | v2 held-out |
| --- | ---: | ---: | ---: |
| Vector | 9.2 / 103.5 | 31.1 / 101.3 | 26.0 / 151.1 |
| Graph | 18.5 / 117.4 | 17.1 / 114.4 | 14.8 / 110.7 |
| Hybrid | 25.1 / 121.2 | 47.3 / 156.9 | 51.1 / 159.7 |

![v2 latency on the main questions](results/v2/latency.png)

**Latency is not a like-for-like comparison between v1 and v2.** The runs happened at different times on a shared machine, and the pipelines changed. v1 often returned a short "I don't know" immediately or after a few tokens. In v2, vector and hybrid write out a reasoning chain first; on the main set, their final answer calls generated 830 and 668 tokens, compared with 107 and 109 in v1. v2 graph skips the final answer call entirely. v2 also reused extractions, question embeddings and some cached model calls, keeping their originally recorded durations. Held-out p95 values come from only 12 questions.

Indexing took 7.8 s for 15 documents in v1 and 15.2 s for 68 sentences in v2. Extracting all 15 documents with Qwen took 43.7 CPU minutes; v2 reused that extraction.

## Before and After: What Went Wrong in v1

### Extraction discarded many correct facts

v1 stored 41 of the 60 gold facts, all correct. Of the 14 gold facts that were not present as written in Qwen's raw output, **10 had actually been extracted in reverse**, for example `Kesari leads Melina` instead of `Melina leads Kesari`. Domain and range checks rejected them. The other **4 were never extracted**. Separately, Zarina and Veleko were each labeled a company in three documents and a person in one. v1 required every document to agree on an entity's type, which **blocked 5 more correct triples**.

**Fix:** each document gets one vote on an entity's type, and a strict majority wins; ties remain unresolved. If a triple violates the ontology but its reverse satisfies it, the triple is flipped. On the same raw Qwen output, this raised extraction recall from **68.3% to 93.3%** (41 to 56 of 60 facts) and F1 from **81.2% to 96.6%**, with precision still **100.0%**. The repair uses only extracted types. It works here because every relation connects two different classes.

### Text retrieval missed evidence

v1 embedded whole documents containing several unrelated facts, and dense embeddings did not reliably separate similar invented names such as Melina and Meluma. Vector evidence recall was 42.6%.

**Fix:** documents are split into 68 sentences. Retrieval starts from names in the question and, for up to three rounds, selects sentences containing current frontier names. Sentences are ranked by reciprocal-rank fusion of BM25 and cosine similarity. Names found in non-negated sentences extend the next round. Remaining slots are filled by fusing BM25 and dense rankings for the original question, up to 8 sentences. Vector evidence recall became 100.0% on both v2 sets.

The retrieval settings (**8 sentences, 3 per hop**) were **tuned on the 24 main questions** by measuring gold evidence recall. The 12 held-out questions were then used as a separate check, but they use the **same corpus** and the same question templates. v1 was not run on the held-out set.

### Query planning and answer generation

In v1, 2 of the 24 query plans did not type-check, leaving those questions with no graph evidence. The model also sometimes refused when the evidence was available: v1 graph refused 2 questions even though it had a complete path, and v1 hybrid did so on 2 questions as well.

**Fix:** an invalid plan gets the fewest direction flips that make it type-check, if that fix is unique; otherwise the planner gets one retry with feedback. The graph pipeline now returns the endpoint of a complete, unambiguous SPARQL path directly, and refuses if there is no complete path. Vector and hybrid ask Qwen to write a `Chain:` line followed by an `Answer:` line, while keeping the instruction to answer `I don't know` if a link is missing.

Several changes were made together, and only the extraction validator was evaluated as a separate before/after ablation. The question-answering gains therefore cannot be attributed to any single retrieval or prompt change.

## Extraction Ablation (CPU)

Both validation policies are applied to the same raw model output. The comparison runs use the first 4 documents (16 facts) and validate that subset on its own.

| Model | Decoding | Docs (facts) | Validation | Correct facts kept | Precision | Recall | F1 | Violations remaining before filtering | Correct facts rejected | Extraction (min) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 7B | schema | 15 (60) | strict (v1) | 41/60 | 100.0% | 68.3% | 81.2% | 16/57 | 5 | 43.7 |
| Qwen2.5 7B | schema | 15 (60) | repaired (v2) | 56/60 | 100.0% | 93.3% | 96.6% | 1/57 | 0 | 43.7 |
| Qwen2.5 7B | schema | 4 (16) | strict | 13/16 | 100.0% | 81.2% | 89.7% | 2/15 | 1 | 11.6 |
| Qwen2.5 7B | schema | 4 (16) | repaired | 14/16 | 100.0% | 87.5% | 93.3% | 1/15 | 1 | 11.6 |
| Qwen2.5 7B | prompt | 4 (16) | strict | 12/16 | 100.0% | 75.0% | 85.7% | 5/17 | 1 | 13.8 |
| Qwen2.5 7B | prompt | 4 (16) | repaired | 13/16 | 100.0% | 81.2% | 89.7% | 4/17 | 1 | 13.8 |
| Llama 3.1 8B | schema | 4 (16) | strict | 15/16 | 100.0% | 93.8% | 96.8% | 1/16 | 0 | 16.5 |
| Llama 3.1 8B | schema | 4 (16) | repaired | 16/16 | 100.0% | 100.0% | 100.0% | 0/16 | 0 | 16.5 |

![v2 extraction F1 before and after validation](results/v2/extraction_f1.png)

- The violation column counts violations after any direction repair and type voting, before remaining invalid triples are dropped. In repaired mode it is recorded in the CSV column `before_violations`, so that column is not the raw model output's violation count. No ontology violations remained after filtering in any run.
- Before validation, Qwen with schema decoding on all 15 documents had precision 80.7%, recall 76.7% and F1 78.6% (46 correct triples out of 57).
- On the 4-document subset, JSON-schema decoding did better than prompt-only decoding for Qwen. The prompt-only run included a misspelled predicate (`headsquarteredIn`). There were no parse failures or truncated extractions.
- Llama 3.1 8B extracted the subset better than Qwen but took longer. Llama was tested only on extraction and only on these 4 documents; all question answering used Qwen and the Qwen graph.
- Majority voting helps less on a small subset. In the first 4 documents, Veleko is declared a person once and a company once. That tie leaves a correct fact rejected even with repair.

## Remaining Failures in v2

| Question | Pipeline | Expected | Output | What happened |
| --- | --- | --- | --- | --- |
| `q_003`, `q_012`, `q_018`, `q_020` | Graph | Entity | `I don't know` | Each planned path was appropriate, but one of the 4 facts Qwen never extracted broke the chain. |
| `h_005` | Graph | `Fenari` | `I don't know` | Same cause: the country of Zaruma was never extracted. |
| `q_008` | Vector | `I don't know` | `Balava` | Asked who founded the company led by Rivuma. That founder is not in the corpus; the model crossed negated and unrelated sentences to another company's founder. |
| `q_009` | Hybrid | `Renora` | `Meleko -> worksFor -> makes -> Renora` | Correct entity, but no `Answer:` label. Scored as incorrect. |
| `q_010` | Hybrid | `Torilo` | `Zarava -> founded -> makes -> Torilo`, then `Torilo` on a second line | Correct entity, but no `Answer:` label. Scored as incorrect. |
| `q_014` | Hybrid | `Velari` | `Zarina` | The graph result named the right leader, but the model returned the company. |
| `h_003` | Vector | `Keseko` | `Corari` | All supporting documents were retrieved, but the model took a product made by a different company. |
| `h_010` | Hybrid | `I don't know` | `Fenora -> leads Davina -> founded by I don't know` | The output included the chain in the answer and had no `Answer:` label. It signals that the founder is unknown, but strict scoring counts it as a hallucination. This is the whole 25.0% (1/4) held-out hybrid hallucination rate. |

The reported scores keep these formatting failures; they were not corrected after the fact.

## Trade-offs

- **Improved text retrieval is a strong baseline here.** v2 vector retrieval needs no LLM extraction, which took 43.7 CPU minutes for just 15 documents, and it had the highest main-set accuracy. On the main unanswerable questions it refused 5/6, while graph and hybrid refused 6/6.
- **Graph RAG had the lowest median v2 latency and is the easiest to audit.** Every answer is tied to typed facts and source documents. It refused all 10 unanswerable questions across both v2 sets, but it depends completely on extraction completeness.
- **Hybrid is the slowest pipeline.** It answered all five v2 questions where the graph was missing a fact. The extra context did not always help: in `q_014` it returned a different entity from the correct graph result.
- **A production version would enforce the answer format.** Three of the four v2 hybrid failures were output-format problems. Constraining the final answer with a JSON schema, preferring the graph result when it is complete, or retrying malformed output are reasonable next steps, but none of them was evaluated here.

For a small, frequently changing corpus, I would start with sentence-level retrieval. I would add the graph when questions are predictable traversals, answers need to be traceable to specific facts, or an unsupported answer is more costly than a refusal.

## How to Run Locally

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/). The graph and vector index are embedded, so Docker is not needed.

```bash
git clone https://github.com/sushovan-gh/ontology-graph-rag.git
cd ontology-graph-rag

# Models. Llama is only needed for the extraction comparison.
ollama pull qwen2.5:7b-instruct              # about 4.7 GB
ollama pull nomic-embed-text                 # about 274 MB
ollama pull llama3.1:8b-instruct-q4_K_M      # optional, about 4.9 GB

uv venv --python 3.13
uv pip install -r requirements.txt
source .venv/bin/activate
```

Start Ollama with `ollama serve` if it is not already running. It must listen on `127.0.0.1:11434`. The client only connects to a local loopback server.

### Run the benchmark

```bash
python scripts/generate_dataset.py --seed 42 --heldout-seed 7

python scripts/run_benchmark.py \
  --output results/fresh \
  --heldout data/heldout \
  --baseline results/v1
```

The generator recreates the corpus and main questions in `data/generated/` and the 12 held-out questions, byte for byte, in `data/heldout/questions.jsonl`. The held-out file is also included in the repository.

A full run takes a few hours on CPU. On the machine used here, the final v1 invocation took 84 minutes and the v2 rerun, which reused extraction, took 53 minutes for 36 questions. Successful model calls are cached in `<output>/artifacts/cache/`, so rerunning the same command resumes interrupted work. New runs write to the ignored `results/fresh/` directory by default, preserving the published results.

Options:

- `--skip-ablations` runs only Qwen extraction and question answering; Llama is not required.
- `--limit 2 --skip-ablations --output results/fresh/smoke` is a smaller smoke test. It still extracts the full corpus.
- `--cache <directory>` shares a model-call cache between output directories.
- `--reuse-embeddings <file>` reuses main-question vectors from an earlier v1 `embeddings.json` if the inputs match.
- `BENCH_LOCK_FILE=<file>` sets the lock that serializes benchmark processes. The default is a file in the system temporary directory.

The current code implements v2. The v1 results are preserved as recorded data for comparison; the v1 pipeline is not included as a runnable option.

### Regenerate charts and run tests

```bash
python scripts/make_report.py --results results/v2 --baseline results/v1
python -m pytest -q
ruff check .
```

Tests and chart generation are offline and do not need Ollama. These are the checks run by [CI](.github/workflows/ci.yml).

## Project Layout

```text
src/ontology_graph_rag/
  ontology.json      # classes and relation rules
  ontology.py        # schema generation, validation and repair
  dataset.py         # deterministic corpus, main and held-out questions
  extraction.py      # constrained and prompt-only extraction
  graph.py           # RDFlib storage and SPARQL paths
  retrieval.py       # BM25 + dense sentence retrieval
  pipelines.py       # planning and the three pipelines
  ollama.py          # local Ollama client with caching
  benchmark.py       # resumable benchmark runner
  metrics.py         # deterministic scoring
  report.py          # tables and charts
ontology/            # OWL/RDFS export
data/heldout/        # 12 held-out questions
scripts/             # dataset, benchmark and report commands
tests/               # offline tests
results/
  v1/                # original run
  v2/                # run after the fixes, including held-out questions
```

See [results/README.md](results/README.md) for the contents of each results file.

## Limitations

- **Small synthetic corpus:** one corpus, 15 short templated English documents, one fact per sentence. Name bridging looks for capitalized single-word names, and graph linking uses exact normalized names without aliases. Results may differ on natural documents.
- **Tuning and overlap:** retrieval settings and the other fixes were developed from failures on the main questions. The held-out set contains new questions but the same corpus and templates, so it does not measure generalization to new documents.
- **Small samples:** one question is 4.2 percentage points on the main set and 8.3 on the held-out set. One hallucination is 16.7% of main unanswerable questions or 25.0% of held-out ones. Each configuration ran once.
- **Ontology limits:** an ontology-valid triple can still be false, for example `founded` instead of `leads`. Majority voting can fail when few documents mention an entity. Direction repair relies on relations whose domain and range do not overlap.
- **Restricted questions:** all questions follow paths of one to three relations and have at most one correct answer.
- **Hardware:** all timings are CPU-only and come from a shared machine. They are not representative of GPU serving, and v1 and v2 latencies should not be compared directly.

## License

[MIT](LICENSE)
