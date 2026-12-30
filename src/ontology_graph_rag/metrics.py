"""Deterministic evaluation against exact synthetic ground truth."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from ontology_graph_rag.models import REFUSAL, Triple, normalize
from ontology_graph_rag.ontology import ValidationResult


def ratio(numerator: float, denominator: int) -> float | None:
    """Return undefined for an empty denominator instead of inventing a perfect score."""
    return numerator / denominator if denominator else None


def clean_answer(text: str) -> str:
    """Allow only superficial formatting differences around a short answer."""
    return normalize(text).strip().replace("’", "'").rstrip(".").strip()


def is_refusal(text: str) -> bool:
    """Require the canonical refusal so a mixed answer-and-refusal is not counted as abstention."""
    return clean_answer(text) == normalize(REFUSAL)


def score_answer(
    question: dict[str, Any], answer: str, error: str | None = None
) -> dict[str, bool]:
    """Score exact answers; infrastructure failures never count as successful refusals."""
    if error is not None:
        return {"correct": False, "refused": False, "hallucinated": False, "error": True}
    refused = is_refusal(answer)
    if not question["answerable"]:
        return {
            "correct": refused,
            "refused": refused,
            "hallucinated": not refused and bool(answer.strip()),
            "error": not bool(answer.strip()),
        }
    return {
        "correct": clean_answer(answer) == normalize(str(question["answer"])),
        "refused": refused,
        "hallucinated": False,
        "error": not bool(answer.strip()),
    }


def percentile(values: list[float], q: float) -> float | None:
    """Use nearest-rank percentiles, which are well-defined for small samples."""
    if not values:
        return None
    if not 0 < q <= 1:
        raise ValueError("q must be in (0, 1]")
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def summarize_answers(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one pipeline while keeping answerable and unanswerable denominators separate."""
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    multi = [r for r in answerable if r["hops"] >= 2]

    def accuracy(group: list[dict[str, Any]]) -> float | None:
        return ratio(sum(bool(r["correct"]) for r in group), len(group))

    result: dict[str, Any] = {
        "questions": len(rows),
        "answer_accuracy": accuracy(rows),
        "answerable_accuracy": accuracy(answerable),
        "multi_hop_accuracy": accuracy(multi),
    }
    for hop in (1, 2, 3):
        result[f"accuracy_{hop}_hop"] = accuracy([r for r in answerable if r["hops"] == hop])
    result.update(
        {
            "hallucination_rate": ratio(
                sum(bool(r["hallucinated"]) for r in unanswerable), len(unanswerable)
            ),
            "refusal_accuracy": ratio(
                sum(bool(r["refused"]) for r in unanswerable), len(unanswerable)
            ),
            "false_refusal_rate": ratio(
                sum(bool(r["refused"]) for r in answerable), len(answerable)
            ),
            "error_count": sum(bool(r["error"]) for r in rows),
            "latency_p50_s": percentile([float(r["latency_s"]) for r in rows], 0.50),
            "latency_p95_s": percentile([float(r["latency_s"]) for r in rows], 0.95),
        }
    )
    recalls = [
        len(set(r["gold_evidence_doc_ids"]) & set(r["evidence_doc_ids"]))
        / len(set(r["gold_evidence_doc_ids"]))
        for r in answerable
        if r.get("gold_evidence_doc_ids")
    ]
    result["evidence_recall"] = sum(recalls) / len(recalls) if recalls else None
    return result


def prf(predicted: set[Any], gold: set[Any]) -> dict[str, float | int | None]:
    """Compute micro precision, recall and F1 over unique facts."""
    tp = len(predicted & gold)
    precision = ratio(tp, len(predicted))
    recall = ratio(tp, len(gold))
    # F1 is zero when there are predictions or gold facts but no correct overlap.
    f1 = 2 * tp / (len(predicted) + len(gold)) if predicted or gold else None
    return {
        "true_positives": tp,
        "predicted": len(predicted),
        "gold": len(gold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def extraction_metrics(
    validation: ValidationResult, gold: Iterable[tuple[str, Triple]]
) -> dict[str, Any]:
    """Compare raw and validated triples at document level, preserving provenance.

    Malformed triples count as violations before validation. Parse failures are stored
    separately by the runner because they have no emitted triples to count.
    """
    gold_set = {(doc, t.key()) for doc, t in gold}
    raw = {(c.doc_id, c.triple.key()) for c in validation.checked}
    accepted = [c for c in validation.checked if c.accepted]
    accepted_set = {(c.doc_id, c.fact.key()) for c in accepted}
    before_total = len(validation.checked) + validation.malformed_count
    before_bad = (
        sum(bool(c.ontology_errors) for c in validation.checked) + validation.malformed_count
    )
    after_bad = sum(bool(c.ontology_errors) for c in accepted)
    return {
        "before_triples": before_total,
        "before_violations": before_bad,
        "violation_rate_before": ratio(before_bad, before_total),
        "after_triples": len(accepted),
        "after_violations": after_bad,
        "violation_rate_after": ratio(after_bad, len(accepted)),
        "rejected_ungrounded": sum(bool(c.grounding_errors) for c in validation.checked),
        "repaired_direction": sum(c.repaired is not None for c in accepted),
        "repaired_correct": sum(
            (c.doc_id, c.fact.key()) in gold_set for c in accepted if c.repaired is not None
        ),
        "rejected_correct": len((raw - accepted_set) & gold_set),
        "before": prf(raw, gold_set),
        "after": prf(accepted_set, gold_set),
    }
