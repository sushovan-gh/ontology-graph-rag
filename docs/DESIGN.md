# Design: Ontology-grounded GraphRAG

This document describes the current pipeline (v2) and how it differs from the first
benchmark (v1). Measured results are in [the README](../README.md) and
[results](../results/README.md).

## Goal

Compare text retrieval, ontology-grounded graph retrieval and a hybrid on the same
synthetic corpus. Everything runs locally through Ollama. The client only accepts
loopback HTTP endpoints, disables proxies and redirects, and has no cloud fallback.

## Ontology

The domain is a fictional business ecosystem. The source of truth is
[src/ontology_graph_rag/ontology.json](../src/ontology_graph_rag/ontology.json);
[ontology/company.owl.ttl](../ontology/company.owl.ttl) is its OWL/RDFS export, and
a test checks that the two stay consistent.

Classes: `Entity`, with subclasses `Person`, `Company`, `Product` and `Location`.
`City` and `Country` are subclasses of `Location`.

| Relation | Domain | Range | Uniqueness |
| --- | --- | --- | --- |
| `worksFor` | Person | Company | One current employer per person |
| `leads` | Person | Company | One leader per company |
| `founded` | Person | Company | At most one founder per company |
| `makes` | Company | Product | One manufacturer per product |
| `headquarteredIn` | Company | City | One headquarters per company |
| `locatedIn` | City | Country | One country per city |

OWL/RDFS normally uses domain and range to infer types. This project instead applies
them as closed-world validation rules. Entity types must come from the extractor;
gold types are never supplied to extraction or validation.

## Dataset

`scripts/generate_dataset.py --seed 42 --heldout-seed 7` creates:

- 63 entities: 12 companies, 30 people, 12 products, 6 cities and 3 countries.
- 60 asserted facts distributed across 15 documents, four facts per document.
- 24 main questions: 4 one-hop, 7 two-hop, 7 three-hop and 6 unanswerable.
- 12 held-out questions over the same corpus: 2 one-hop, 3 two-hop, 3 three-hop and
  4 unanswerable. None repeats a main question.

The held-out file [data/heldout/questions.jsonl](../data/heldout/questions.jsonl)
is included in the repository. It was generated with a separate random generator
after the v2 fixes were developed. Reusing the corpus avoided another extraction
run, but means the held-out set does not test new documents.

Names are fictional and share prefixes as distractors. Facts use active and passive
paraphrases. Every other document also contains an explicit negation that the
extractor must not turn into a fact. No two facts supporting the same question
appear in the same document, so multi-hop questions require combining documents.

In the main set, four unanswerable questions ask for a founder whose existence was
omitted from the corpus, and two refer to entities that do not exist. The held-out
set has two of each. Answers are computed by traversing the generated facts, and
each answerable question is verified to have exactly one answer.

`documents.jsonl` contains only document IDs and text. Gold entities and triples
are stored separately in `ground_truth.json`; question files store questions and
evaluation labels. Pipelines receive only the question text from each question.
Gold evidence was used offline to choose v2 retrieval settings on the main questions.

## Extraction and storage

1. Qwen2.5 7B Instruct reads one document and returns entities with types and
   triples. Ollama's `format` receives a JSON schema derived from the ontology.
   The schema restricts predicates and entity classes.
2. Triples containing entities absent from the source document are rejected as
   ungrounded.
3. Entity types are resolved across documents.
   - **v1, strict:** every document must declare the same type.
   - **v2, repaired (default):** each document declaring an entity casts one vote.
     A type wins only with a strict majority. Ties remain unresolved.
4. With repair, a triple that violates domain or range is reversed if, and only if,
   the reversed triple satisfies the ontology. The validation record keeps the
   original triple as well as the repaired one.
5. Uniqueness conflicts cause all conflicting triples to be rejected.
6. Accepted triples enter an embedded **RDFlib** graph with document provenance.
   RDFlib provides standard RDF and SPARQL. A vector database server is unnecessary
   for this corpus; exact in-memory search avoids an additional service.

In v1, 60 gold facts became 41 stored facts. Ten gold facts had been extracted in
reverse and were rejected, five correct triples were rejected because Zarina and
Veleko had conflicting types, and four were never extracted. v2 recovered 15 facts
from the same raw extraction, storing 56.

The compact triple representation is a three-element JSON array. During the pilot
on Ollama 0.40.23, `prefixItems` worked for both models. Ollama rejected
`"items": false`, so the array length is bounded with `minItems` and `maxItems`.

An ontology-valid triple can still be false. Validation cannot detect every wrong
relation between correctly typed entities, and repair cannot recover facts that
were never extracted.

## Retrieval pipelines

| Pipeline | v1 | v2 |
| --- | --- | --- |
| Vector | Exact cosine search over `nomic-embed-text` embeddings; top 5 documents | Up to 8 sentences from fused BM25 and dense retrieval with name bridging |
| Graph | Link mentioned entities, ask Qwen for a 1–3 step path, check it, execute SPARQL, then ask Qwen for the answer | Same planning with direction repair and one retry; return a unique complete SPARQL result directly |
| Hybrid | Graph path facts, including partial paths, plus top 3 vector documents | Graph path facts and any SPARQL result, plus the same 8 sentences used by vector retrieval |

**Sentence retrieval.** The retriever starts with capitalized corpus names that
appear in the question. For up to 3 rounds it considers sentences mentioning the
current names and takes 3, ranked by reciprocal-rank fusion (constant 60) of BM25
and cosine similarity. Negated sentences do not extend the frontier. Remaining
capacity is filled from the fused ranking for the original question. The limit of
8 sentences and 3 per hop was chosen on the 24 main questions.

**Planning.** Qwen proposes a path of 1–3 relations, with a minus sign indicating
inverse traversal. If the path does not type-check from the linked entity, v2 applies
a unique minimal set of direction flips. If that fails, the planner gets one retry
with feedback. In v1, two invalid plans left their questions without graph evidence.
Graph and hybrid share one query plan per question to save CPU time; both receive
that plan's latency.

**Hybrid fallback.** If planning yields no valid path, hybrid adds up to 8 facts
adjacent to the linked entities.

**Answers.** v1 asked the model for only an entity name or `I don't know`. In v2,
vector and hybrid use the same prompt, which asks for a `Chain:` line and an
`Answer:` line. The scorer reads the text after the last `Answer:` label. Output
without that label is scored as written. The graph pipeline refuses without another
model call when no complete path exists. A complete graph result with multiple
endpoints would still be sent to the answer model; every answerable question in this
dataset has one answer.

Documents or sentences and questions are embedded in one initial phase because the
benchmark host's Ollama keeps only one model loaded. v2 reused the recorded v1
extractions and main-question embeddings.

## Metrics

| Metric | Definition |
| --- | --- |
| Answer accuracy | Correct answers and correct refusals divided by all questions in the split; answerable-only accuracy is also reported |
| Multi-hop accuracy | Accuracy on answerable two-hop and three-hop questions; also broken down by hop count |
| Hallucination rate | Non-empty answers other than the exact refusal to unanswerable questions, divided by unanswerable questions |
| Refusal accuracy | Exact refusals divided by unanswerable questions |
| False refusal rate | Refusals divided by answerable questions |
| Ontology violation rate | Malformed or ontology-invalid triples divided by emitted triples, before and after filtering |
| Extraction precision, recall, F1 | Micro scores over unique (document, triple) pairs against gold, before and after validation |
| Evidence recall | Fraction of gold supporting documents represented in retrieved context, for answerable questions |
| Latency | Nearest-rank p50 and p95 seconds per question, including recorded embedding and planning time; indexing time is reported separately |

Scoring is normalized exact match, ignoring case, whitespace and a final period.
Errors and empty responses are incorrect and never count as correct refusals.

In repaired mode, `before_violations` counts violations after type voting and
direction repair. It is therefore lower than the number of violations under strict
validation of the same raw output. Extraction precision, recall and F1 before
validation always use the original triples. The violation rate after filtering
should be zero by construction; it checks the filter, not the truth of retained facts.

## Benchmark runs

| Run | Model | Scope |
| --- | --- | --- |
| Main extraction | `qwen2.5:7b-instruct`, JSON schema | All 15 documents |
| Query planning | `qwen2.5:7b-instruct`, JSON schema | Each question, shared by graph and hybrid |
| Vector, graph, hybrid | `qwen2.5:7b-instruct` | Each question and pipeline; v2 graph usually needs no final LLM call |
| Prompt-only extraction ablation | `qwen2.5:7b-instruct` | First 4 documents |
| Model comparison extraction | `llama3.1:8b-instruct-q4_K_M`, JSON schema | Same 4 documents |

Both ablation runs are compared with the constrained Qwen extractions on the same
four documents, validated as a standalone subset. v2 evaluates every extraction
under both strict and repaired validation.

All measurements are from an 8-core CPU-only Xeon. The completed v1 invocation took
5,039 s and the v2 invocation took 3,164 s, including cached calls and extraction
ablations. These durations are not a controlled comparison: v2 included 12 additional
questions, reused extraction, and changed the pipelines. v1 frequently produced very
short refusals, whereas v2 vector and hybrid generate a chain before answering.

Successful model calls are checkpointed atomically, so rerunning the same command
resumes interrupted work. Cached calls retain their original measured latency.
The runner acquires a file lock so benchmark processes do not overlap; set
`BENCH_LOCK_FILE` to choose the lock file. On Linux it reuses the descriptor inherited
from an outer `flock` command on the same file, unless the outer command uses
`--close`.

New benchmark runs default to `results/fresh/`. Published runs are in `results/v1/`
and `results/v2/`.

## Dependencies

Runtime dependencies are RDFlib, its dependency pyparsing, NumPy and Matplotlib.
Tests use pytest, and linting uses Ruff. All are pinned in
[requirements.txt](../requirements.txt). No Python package download or model download
is needed for the offline tests once dependencies are installed. Dataset generation
is local.

## Limitations

The corpus is small, templated and synthetic. Entity linking uses exact normalized
names and does not handle aliases, and name bridging assumes capitalized single-word
names. Retrieval settings were tuned on the main questions, and the held-out questions
use the same corpus. A single seed and 36 questions provide only a coarse comparison:
one question changes overall accuracy by 4.2 percentage points on the main set and
8.3 on the held-out set. The findings should not be generalized to natural documents
without a larger evaluation.
