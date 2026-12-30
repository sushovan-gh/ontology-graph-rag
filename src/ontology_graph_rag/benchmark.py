"""Resumable local benchmark runner that writes only measured results."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import platform
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ontology_graph_rag.dataset import load_documents
from ontology_graph_rag.extraction import ExtractionRun, extract
from ontology_graph_rag.graph import RDFGraph
from ontology_graph_rag.metrics import extraction_metrics, score_answer, summarize_answers
from ontology_graph_rag.models import Document, Triple, read_jsonl, write_json
from ontology_graph_rag.ollama import OllamaClient
from ontology_graph_rag.ontology import Ontology, ValidationResult, validate
from ontology_graph_rag.pipelines import PIPELINES, Pipelines, plan_query
from ontology_graph_rag.retrieval import Passage, SentenceRetriever, split_sentences

PRIMARY_MODEL = "qwen2.5:7b-instruct"
COMPARISON_MODEL = "llama3.1:8b-instruct-q4_K_M"


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write tabular results, serializing nested lists without losing information."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (list, dict))
                    else value
                    for key, value in row.items()
                }
            )


def _hash(value: Any) -> str:
    """Fingerprint inputs to prevent reuse of embeddings from different data."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def embeddings(
    client: OllamaClient,
    passages: list[Passage],
    questions: list[dict[str, Any]],
    path: Path,
    reuse: dict[str, tuple[list[float], float]] | None = None,
) -> dict[str, Any]:
    """Embed sentences and questions together because the host keeps one model loaded.

    Question vectors (and their measured latency) in `reuse` come from an earlier run on
    identical inputs (see `reusable_query_vectors`), so a rerun only embeds what is new.
    """
    fingerprint = _hash(
        [
            "nomic-embed-text",
            [asdict(p) for p in passages],
            [[q["question_id"], q["question"]] for q in questions],
        ]
    )
    if path.exists():
        saved: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("fingerprint") == fingerprint:
            return saved

    previous = reuse or {}
    start = time.perf_counter()
    passage_vectors = client.embed(["search_document: " + p.text for p in passages])
    index_s = time.perf_counter() - start
    query_vectors: dict[str, list[float]] = {}
    query_times: dict[str, float] = {}
    reused = 0
    for q in questions:
        if q["question_id"] in previous:
            vector, seconds = previous[q["question_id"]]
            query_vectors[q["question_id"]] = vector
            query_times[q["question_id"]] = seconds
            reused += 1
            continue
        start = time.perf_counter()
        query_vectors[q["question_id"]] = client.embed(["search_query: " + q["question"]])[0]
        query_times[q["question_id"]] = time.perf_counter() - start
    print(f"Embedded {len(passages)} sentences; reused {reused} question vectors", flush=True)
    result = {
        "fingerprint": fingerprint,
        "passage_vectors": passage_vectors,
        "index_s": index_s,
        "query_vectors": query_vectors,
        "query_times": query_times,
    }
    write_json(path, result)
    return result


def reusable_query_vectors(
    path: Path, documents: list[Document], questions: list[dict[str, Any]]
) -> dict[str, tuple[list[float], float]]:
    """Load first-run question vectors only if that file was built from identical inputs.

    The first run fingerprinted documents plus question IDs and texts, so recomputing
    the same fingerprint proves the saved vectors belong to these exact questions.
    """
    if not path.exists():
        return {}
    saved = json.loads(path.read_text(encoding="utf-8"))
    expected = _hash(
        [
            "nomic-embed-text",
            [asdict(d) for d in documents],
            [[q["question_id"], q["question"]] for q in questions],
        ]
    )
    if saved.get("fingerprint") != expected:
        return {}
    return {
        qid: (vector, float(saved["query_times"][qid]))
        for qid, vector in saved["query_vectors"].items()
    }


def _extract_group(
    name: str,
    docs: list[Document],
    client: OllamaClient,
    ontology: Ontology,
    model: str,
    constrained: bool,
    gold: list[dict[str, str]],
    output: Path,
) -> tuple[list[ExtractionRun], dict[str, ValidationResult], list[dict[str, Any]]]:
    """Extract a group once, then score it with strict and repairing validation.

    Both policies read the same raw model output, so their difference is purely the
    validator's: strict reproduces the first run and repaired is the second-run graph.
    """
    runs: list[ExtractionRun] = []
    for i, doc in enumerate(docs, 1):
        runs.append(extract(doc, client, ontology, model, constrained))
        write_json(output / "artifacts" / f"{name}.json", [asdict(run) for run in runs])
        response = runs[-1].response
        print(
            f"{name}: extracted {i}/{len(docs)} documents "
            f"({doc.doc_id}, {response.latency_s:.1f}s wall, {response.output_tokens} tokens, "
            f"{len(runs[-1].extraction.triples)} triples, parse_ok={runs[-1].extraction.parse_ok}, "
            f"cached={response.cached}, error={response.error})",
            flush=True,
        )
    validations: dict[str, ValidationResult] = {}
    rows: list[dict[str, Any]] = []
    for policy, repair in (("strict", False), ("repaired", True)):
        validation = validate([run.extraction for run in runs], docs, ontology, repair=repair)
        validations[policy] = validation
        row = _extraction_row(f"{name}_{policy}", runs, validation, model, constrained, gold)
        rows.append(row)
        write_json(output / "artifacts" / f"{name}_{policy}_validation.json", asdict(validation))
    return runs, validations, rows


def _extraction_row(
    name: str,
    runs: list[ExtractionRun],
    validation: ValidationResult,
    model: str,
    constrained: bool,
    gold: list[dict[str, str]],
) -> dict[str, Any]:
    """Score one validation policy against the gold facts of the extracted documents."""
    ids = {run.extraction.doc_id for run in runs}
    truth = [
        (g["doc_id"], Triple(g["subject"], g["predicate"], g["object"]))
        for g in gold
        if g["doc_id"] in ids
    ]
    metrics = extraction_metrics(validation, truth)
    row: dict[str, Any] = {
        "run": name,
        "model": model,
        "decoding": "schema" if constrained else "prompt",
        "documents": len(runs),
        "extraction_s": sum(run.response.latency_s for run in runs),
        "parse_failures": sum(not run.extraction.parse_ok for run in runs),
        "errors": sum(run.response.error is not None for run in runs),
        "truncated": sum(run.response.done_reason == "length" for run in runs),
    }
    for key, value in metrics.items():
        if isinstance(value, dict):
            row.update({f"{key}_{k}": v for k, v in value.items()})
        else:
            row[key] = value
    return row


def _inherited_lock_fd(lock_path: Path) -> int | None:
    """Reuse an outer flock(1) descriptor on Linux, because opening the lock again deadlocks."""
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        return None
    target = lock_path.resolve()
    for entry in fd_dir.iterdir():
        try:
            fd = int(entry.name)
            if fd > 2 and os.readlink(entry) == str(target):
                return os.dup(fd)
        except (OSError, ValueError):
            continue
    return None


@dataclass(frozen=True)
class RunOptions:
    """Command-line options; new runs default to ignored results/fresh/."""

    data_dir: Path = Path("data/generated")
    output: Path = Path("results/fresh")
    limit: int | None = None
    ablations: bool = True
    cache_dir: Path | None = None
    heldout_dir: Path | None = None
    reuse_embeddings: Path | None = None
    cached_extraction_only: bool = False
    baseline: Path | None = None


def run(options: RunOptions) -> None:
    """Run the benchmark under the shared lock to avoid overlapping CPU measurements."""
    default_lock = (
        Path("/workspace/aep-bench.lock")
        if Path("/workspace/aep-bench.lock").exists()
        else Path(tempfile.gettempdir()) / "ontology-graph-rag.lock"
    )
    lock_path = Path(os.environ.get("BENCH_LOCK_FILE", str(default_lock)))
    inherited = _inherited_lock_fd(lock_path)
    handle = os.fdopen(inherited, "rb") if inherited is not None else lock_path.open("ab")
    with handle as lock:
        print(f"Waiting for benchmark lock: {lock_path}", flush=True)
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        _run_locked(options)


def _load_questions(options: RunOptions) -> list[dict[str, Any]]:
    """Tag main and held-out questions so they are always reported separately."""
    questions = [{**q, "split": "main"} for q in read_jsonl(options.data_dir / "questions.jsonl")]
    if options.limit is not None:
        if options.limit < 1:
            raise ValueError("--limit must be positive")
        questions = questions[: options.limit]
    if options.heldout_dir is not None:
        heldout = read_jsonl(options.heldout_dir / "questions.jsonl")
        if options.limit is not None:
            heldout = heldout[: options.limit]
        questions.extend({**q, "split": "heldout"} for q in heldout)
    return questions


def _run_locked(options: RunOptions) -> None:
    """Execute stages in model-friendly order and persist each completed answer."""
    started = time.perf_counter()
    output = options.output
    ontology = Ontology.load()
    documents = load_documents(options.data_dir)
    questions = _load_questions(options)
    truth = json.loads((options.data_dir / "ground_truth.json").read_text(encoding="utf-8"))

    artifacts = output / "artifacts"
    client = OllamaClient(
        cache_dir=options.cache_dir or artifacts / "cache",
        cache_only_prefixes=("extract:",) if options.cached_extraction_only else (),
    )
    passages = split_sentences(documents)
    reuse: dict[str, tuple[list[float], float]] = {}
    if options.reuse_embeddings is not None:
        main = [q for q in questions if q["split"] == "main"]
        reuse = reusable_query_vectors(options.reuse_embeddings, documents, main)
    embedded = embeddings(client, passages, questions, artifacts / "embeddings.json", reuse)
    retriever = SentenceRetriever(passages, embedded["passage_vectors"])

    runs, validations, extraction_rows = _extract_group(
        "qwen_schema",
        documents,
        client,
        ontology,
        PRIMARY_MODEL,
        True,
        truth["triples"],
        output,
    )
    if any(run.response.error for run in runs):
        raise SystemExit("Extraction failed or was missing from the cache; see the log.")
    graph = RDFGraph(validations["repaired"], ontology)
    graph.save(artifacts)
    pipelines = Pipelines(client, ontology, retriever, graph, PRIMARY_MODEL)

    rows: list[dict[str, Any]] = []
    for i, q in enumerate(questions, 1):
        text = q["question"]
        plan = plan_query(text, client, ontology, graph, PRIMARY_MODEL)
        for pipeline in PIPELINES:
            answer = pipelines.answer(
                pipeline,
                text,
                query_vector=embedded["query_vectors"][q["question_id"]],
                plan=plan if pipeline != "vector" else None,
            )
            shared = 0.0
            if pipeline in {"vector", "hybrid"}:
                shared += embedded["query_times"][q["question_id"]]
            if pipeline in {"graph", "hybrid"}:
                shared += plan.latency_s
            rows.append(
                {
                    "split": q["split"],
                    "question_id": q["question_id"],
                    "pipeline": pipeline,
                    "question": text,
                    "answerable": q["answerable"],
                    "hops": q["hops"],
                    "gold_answer": q["answer"],
                    "answer": answer.answer,
                    **score_answer(q, answer.answer, answer.error),
                    "latency_s": answer.latency_s + shared,
                    "output_tokens": answer.output_tokens,
                    "gold_evidence_doc_ids": q["evidence_doc_ids"],
                    "evidence_doc_ids": answer.evidence_doc_ids,
                    "error_message": answer.error,
                    "plan_start": plan.start if pipeline != "vector" else None,
                    "plan_path": list(plan.path) if pipeline != "vector" else None,
                    "plan_attempts": plan.attempts if pipeline != "vector" else None,
                    "context": answer.context,
                    "raw_output": answer.raw_output,
                }
            )
        write_csv(output / "per_question.csv", rows)
        details = "; ".join(
            f"{r['pipeline']}={r['answer']!r} correct={r['correct']} "
            f"{r['latency_s']:.1f}s error={r['error_message']}"
            for r in rows[-len(PIPELINES) :]
        )
        print(
            f"Answered {i}/{len(questions)} questions ({q['split']} {q['question_id']}): {details}",
            flush=True,
        )

    if options.ablations:
        subset = documents[:4]
        # Restrict the primary graph's extraction to the same subset for a fair comparison.
        subset_ids = {d.doc_id for d in subset}
        subset_runs = [r for r in runs if r.extraction.doc_id in subset_ids]
        for policy, repair in (("strict", False), ("repaired", True)):
            validation = validate([r.extraction for r in subset_runs], subset, ontology, repair)
            extraction_rows.append(
                _extraction_row(
                    f"qwen_schema_subset_{policy}",
                    subset_runs,
                    validation,
                    PRIMARY_MODEL,
                    True,
                    truth["triples"],
                )
            )
        for name, model, constrained in (
            ("qwen_prompt_subset", PRIMARY_MODEL, False),
            ("llama_schema_subset", COMPARISON_MODEL, True),
        ):
            _, _, group_rows = _extract_group(
                name, subset, client, ontology, model, constrained, truth["triples"], output
            )
            extraction_rows.extend(group_rows)

    write_csv(output / "extraction.csv", extraction_rows)
    splits = list(dict.fromkeys(q["split"] for q in questions))
    summary = [
        {
            "split": split,
            "pipeline": pipeline,
            **summarize_answers(
                [r for r in rows if r["pipeline"] == pipeline and r["split"] == split]
            ),
        }
        for split in splits
        for pipeline in PIPELINES
    ]
    write_csv(output / "summary.csv", summary)
    write_json(
        output / "run_metadata.json",
        {
            "finished_utc": datetime.now(UTC).isoformat(),
            "hardware": "CPU-only",
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "primary_model": PRIMARY_MODEL,
            "embedding_model": "nomic-embed-text",
            "retrieval_unit": "sentence",
            "graph_validation": "repaired",
            "documents": len(documents),
            "passages": len(passages),
            "questions": {split: sum(q["split"] == split for q in questions) for split in splits},
            "dataset_fingerprint": _hash([[asdict(d) for d in documents], questions, truth]),
            "embedding_index_s": embedded["index_s"],
            "current_invocation_s": time.perf_counter() - started,
            "cached_chat_calls": sum(call.cached for call in client.calls),
            "failed_chat_calls": sum(call.error is not None for call in client.calls),
            "chat_calls": len(client.calls),
            "ablations": options.ablations,
        },
    )
    from ontology_graph_rag.report import make_report

    make_report(output, options.baseline)

    # Infrastructure errors are not cached. Keep the partial report, but do not mark
    # the benchmark complete; rerunning retries only the failed model calls.
    failed = sum(call.error is not None for call in client.calls)
    if failed:
        raise SystemExit(
            f"{failed} model call(s) failed due to request errors. Rerun to retry them."
        )


def main() -> None:
    """Parse benchmark options; repeated invocations resume saved successful calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/generated"))
    parser.add_argument("--output", type=Path, default=Path("results/fresh"))
    parser.add_argument(
        "--limit", type=int, default=None, help="Use a separate output for smoke tests."
    )
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="Model-call cache (default <output>/artifacts/cache).",
    )
    parser.add_argument("--heldout", type=Path, default=None, help="Extra questions directory.")
    parser.add_argument(
        "--reuse-embeddings",
        type=Path,
        default=None,
        help="Earlier embeddings.json whose question vectors may be reused if inputs match.",
    )
    parser.add_argument(
        "--cached-extraction-only",
        action="store_true",
        help="Fail instead of re-extracting when an extraction is not in the cache.",
    )
    parser.add_argument(
        "--baseline", type=Path, default=None, help="Earlier results for before/after."
    )
    args = parser.parse_args()
    if args.limit is not None and args.output == Path("results"):
        parser.error("--limit requires a separate --output directory")
    run(
        RunOptions(
            data_dir=args.data,
            output=args.output,
            limit=args.limit,
            ablations=not args.skip_ablations,
            cache_dir=args.cache,
            heldout_dir=args.heldout,
            reuse_embeddings=args.reuse_embeddings,
            cached_extraction_only=args.cached_extraction_only,
            baseline=args.baseline,
        )
    )


if __name__ == "__main__":
    main()
