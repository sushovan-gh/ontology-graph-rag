"""Generate charts and a Markdown table exclusively from saved benchmark CSVs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _read(path: Path) -> list[dict[str, str]]:
    """Read benchmark CSV data without requiring pandas."""
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


BEFORE_AFTER_METRICS = (
    ("answer_accuracy", "Accuracy (all)"),
    ("answerable_accuracy", "Answerable accuracy"),
    ("multi_hop_accuracy", "Multi-hop accuracy"),
    ("accuracy_3_hop", "3-hop accuracy"),
    ("false_refusal_rate", "False refusal"),
    ("hallucination_rate", "Hallucination"),
    ("evidence_recall", "Evidence recall"),
    ("latency_p50_s", "Latency p50 (s)"),
)


def before_after(directory: Path, baseline: Path) -> None:
    """Compare the first run with this run, keeping held-out questions in their own column.

    The first run only had the main split, so only main-vs-main is a like-for-like change.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    old = {r["pipeline"]: r for r in _read(baseline / "summary.csv")}
    new = _read(directory / "summary.csv")
    rows: list[dict[str, str]] = []
    for pipeline, first in old.items():
        current = {r.get("split", "main"): r for r in new if r["pipeline"] == pipeline}
        for key, label in BEFORE_AFTER_METRICS:
            rows.append(
                {
                    "pipeline": pipeline,
                    "metric": key,
                    "label": label,
                    "v1_main": first.get(key, ""),
                    "v2_main": current.get("main", {}).get(key, ""),
                    "v2_heldout": current.get("heldout", {}).get(key, ""),
                }
            )
    with (directory / "before_after.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def value(text: str) -> float:
        return float(text) if text else float("nan")

    shown = BEFORE_AFTER_METRICS[1:3] + BEFORE_AFTER_METRICS[4:6]
    fig, axes = plt.subplots(1, len(shown), figsize=(14, 4.2), sharey=True)
    pipelines = list(old)
    series = (
        ("v1_main", "v1 (24 main)"),
        ("v2_main", "v2 (24 main)"),
        ("v2_heldout", "v2 (12 held-out)"),
    )
    for ax, (key, label) in zip(axes, shown, strict=True):
        for j, (column, name) in enumerate(series):
            ax.bar(
                [i + (j - 1) * 0.27 for i in range(len(pipelines))],
                [
                    value(
                        next(r[column] for r in rows if r["pipeline"] == p and r["metric"] == key)
                    )
                    for p in pipelines
                ],
                0.27,
                label=name,
                hatch="//" if column == "v2_heldout" else None,
            )
        ax.set_xticks(range(len(pipelines)), pipelines)
        ax.set_title(label)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Fraction")
    axes[0].legend(fontsize=8)
    fig.suptitle("Before vs after the fixes (CPU-only, qwen2.5:7b-instruct)")
    fig.tight_layout()
    fig.savefig(directory / "before_after.png", dpi=150)
    plt.close(fig)


def make_report(directory: Path, baseline: Path | None = None) -> None:
    """Create headless PNG charts; missing values remain missing rather than becoming zero."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_summary = _read(directory / "summary.csv")
    # Charts show the main split so they stay comparable with the first run.
    summary = [r for r in all_summary if r.get("split", "main") == "main"]
    extraction = _read(directory / "extraction.csv")

    def value(text: str) -> float:
        return float(text) if text else float("nan")

    fig, ax = plt.subplots(figsize=(9, 5))
    metrics = [
        ("accuracy_1_hop", "1 hop"),
        ("accuracy_2_hop", "2 hops"),
        ("accuracy_3_hop", "3 hops"),
        ("refusal_accuracy", "Correct refusal"),
    ]
    width = 0.8 / max(1, len(summary))
    for i, row in enumerate(summary):
        ax.bar(
            [j + i * width for j in range(len(metrics))],
            [value(row[key]) for key, _ in metrics],
            width=width,
            label=row["pipeline"],
        )
    ax.set_xticks([j + width * (len(summary) - 1) / 2 for j in range(len(metrics))])
    ax.set_xticklabels([label for _, label in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction")
    ax.set_title("Retrieval comparison (CPU-only)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "accuracy_by_hop.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = [r["pipeline"] for r in summary]
    ax.bar(
        [i - 0.2 for i in range(len(names))],
        [value(r["latency_p50_s"]) for r in summary],
        0.4,
        label="p50",
    )
    ax.bar(
        [i + 0.2 for i in range(len(names))],
        [value(r["latency_p95_s"]) for r in summary],
        0.4,
        label="p95",
    )
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel("Seconds per question")
    ax.set_title("Query latency (CPU-only)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(directory / "latency.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 5.5))
    # Put policy names on a separate line so the ablation labels remain readable.
    names = [
        r["run"]
        .replace("_subset", "\nsubset")
        .replace("_strict", "\nstrict")
        .replace("_repaired", "\nrepaired")
        for r in extraction
    ]
    ax.bar(
        [i - 0.2 for i in range(len(names))],
        [value(r["before_f1"]) for r in extraction],
        0.4,
        label="Before validation",
    )
    ax.bar(
        [i + 0.2 for i in range(len(names))],
        [value(r["after_f1"]) for r in extraction],
        0.4,
        label="After validation",
    )
    ax.set_xticks(range(len(names)), names, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Triple F1")
    ax.set_title("Extraction against ground truth (CPU-only)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=2)
    fig.tight_layout()
    fig.savefig(directory / "extraction_f1.png", dpi=150)
    plt.close(fig)

    columns = [
        ("split", "Questions"),
        ("pipeline", "Pipeline"),
        ("answer_accuracy", "Accuracy"),
        ("multi_hop_accuracy", "Multi-hop accuracy"),
        ("hallucination_rate", "Hallucination rate"),
        ("refusal_accuracy", "Refusal accuracy"),
        ("latency_p50_s", "Latency p50 (s)"),
        ("latency_p95_s", "Latency p95 (s)"),
    ]
    lines = [
        "CPU-only measurements.",
        "",
        "| " + " | ".join(label for _, label in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in all_summary:
        cells = []
        for key, _ in columns:
            raw = row.get(key, "main")
            if key in {"pipeline", "split"}:
                cells.append(raw)
            elif not raw:
                cells.append("n/a")
            elif key.startswith("latency"):
                cells.append(f"{float(raw):.1f}")
            else:
                cells.append(f"{float(raw):.1%}")
        lines.append("| " + " | ".join(cells) + " |")
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if baseline is not None and (baseline / "summary.csv").exists():
        before_after(directory, baseline)


def main() -> None:
    """Regenerate plots without rerunning any model calls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/v2"))
    parser.add_argument("--baseline", type=Path, default=None, help="Earlier run to compare.")
    args = parser.parse_args()
    make_report(args.results, args.baseline)


if __name__ == "__main__":
    main()
