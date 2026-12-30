"""Shared data records, keeping public inputs separate from evaluation gold."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REFUSAL = "I don't know"


def normalize(text: str) -> str:
    """Ignore harmless case and whitespace differences without merging distinct names."""
    return " ".join(text.casefold().split())


def contains_name(text: str, name: str) -> bool:
    """Match whole names so that one entity cannot match part of another entity."""
    key = normalize(name)
    if not key:
        return False
    return re.search(rf"(?<!\w){re.escape(key)}(?!\w)", normalize(text)) is not None


@dataclass(frozen=True, order=True)
class Triple:
    """A directed fact; frozen values allow exact set-based scoring."""

    subject: str
    predicate: str
    object: str

    def key(self) -> Triple:
        """Normalize entity spelling while preserving the controlled predicate vocabulary."""
        return Triple(normalize(self.subject), self.predicate, normalize(self.object))


@dataclass(frozen=True)
class Document:
    """Public corpus input, deliberately excluding all ground-truth annotations."""

    doc_id: str
    text: str


@dataclass(frozen=True)
class Edge:
    """A graph fact with provenance, so answers can be traced back to source text."""

    triple: Triple
    doc_ids: tuple[str, ...]


def write_json(path: Path, value: Any) -> None:
    """Replace a JSON file atomically so an interrupted run cannot corrupt a checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one serialized record per line."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write deterministic JSONL records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
