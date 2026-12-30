"""Sentence-level hybrid retrieval with entity bridging for the vector pipeline.

The first run embedded whole documents. Each document packs four or five unrelated
facts about invented names, so a question about one fact matched every document that
mentioned the same name, and dense embeddings barely separate near-identical made-up
names such as Melina and Meluma. Retrieving single sentences, adding exact-term BM25,
and following names from one retrieved sentence to the next fixes those three causes
without any graph or labels.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from ontology_graph_rag.models import Document

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"\w+")
_CAPITALIZED = re.compile(r"\b[A-Z][a-z]+\b")
_NEGATION = re.compile(r"\b(?:not|never|no)\b", re.IGNORECASE)
RRF_K = 60


@dataclass(frozen=True)
class Passage:
    """One sentence with its source document, so evidence recall stays document-level."""

    doc_id: str
    text: str


def split_sentences(documents: list[Document]) -> list[Passage]:
    """Split on sentence punctuation; the synthetic corpus states one fact per sentence."""
    return [
        Passage(doc.doc_id, sentence)
        for doc in documents
        for sentence in _SENTENCE_END.split(doc.text.strip())
        if sentence
    ]


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens; exact names must match exactly, which is BM25's job here."""
    return _TOKEN.findall(text.casefold())


class BM25:
    """Okapi BM25 over a fixed passage list (k1=1.2, b=0.75, the usual defaults)."""

    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75) -> None:
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / max(1, len(self.lengths))
        self.df = Counter(term for d in self.docs for term in d)
        self.k1 = k1
        self.b = b

    def idf(self, term: str) -> float:
        """Probabilistic IDF with +1 smoothing so common terms never score negative."""
        n = len(self.docs)
        return math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))

    def scores(self, query: str) -> list[float]:
        """Score every passage; the corpus is small enough that exhaustive scoring is exact."""
        terms = [t for t in set(tokenize(query)) if t in self.df]
        out: list[float] = []
        for doc, length in zip(self.docs, self.lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg)
            out.append(
                sum(self.idf(t) * doc[t] * (self.k1 + 1) / (doc[t] + norm) for t in terms if doc[t])
            )
        return out


def _unit(vector: list[float]) -> list[float]:
    """Normalize so a dot product is cosine similarity."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0 or not all(math.isfinite(v) for v in vector):
        raise ValueError("Embedding must be a finite non-zero vector")
    return [v / norm for v in vector]


def _ranks(scores: list[float], allowed: list[int]) -> list[int]:
    """Order allowed indices by score, breaking ties by corpus position for determinism."""
    return sorted(allowed, key=lambda i: (-scores[i], i))


def _rrf(rankings: list[list[int]]) -> list[int]:
    """Reciprocal-rank fusion: robust to BM25 and cosine scores living on different scales."""
    fused: Counter[int] = Counter()
    for ranking in rankings:
        for rank, index in enumerate(ranking):
            fused[index] += 1 / (RRF_K + rank + 1)
    return sorted(fused, key=lambda i: (-fused[i], i))


class SentenceRetriever:
    """Hybrid dense + BM25 sentence search that hops through names found in results."""

    def __init__(self, passages: list[Passage], vectors: list[list[float]]) -> None:
        if len(passages) != len(vectors):
            raise ValueError("Each passage must have one embedding")
        self.passages = list(passages)
        self.vectors = [_unit(v) for v in vectors]
        self.bm25 = BM25([p.text for p in passages])
        counts = Counter(name for p in passages for name in set(_CAPITALIZED.findall(p.text)))
        # A capitalized word that appears in many sentences ("The") is not a name.
        limit = max(2, int(0.3 * len(passages)))
        self.names = {name for name, n in counts.items() if n <= limit}
        self._mentions = [self.mentions(p.text) for p in passages]

    def mentions(self, text: str) -> set[str]:
        """Corpus names in a text; question words such as "Who" never occur in the corpus."""
        return {name for name in _CAPITALIZED.findall(text) if name in self.names}

    def search(
        self, question: str, query_vector: list[float], k: int = 8, per_hop: int = 3, hops: int = 3
    ) -> list[Passage]:
        """Retrieve up to `k` sentences, following bridge names for up to `hops` rounds.

        k=8 and per_hop=3 were chosen on the 24 main questions (gold evidence recall 1.0
        versus 0.86 with per_hop=2), which is why held-out questions are scored separately.
        Eight sentences are still less text than the first run's five whole documents.

        Each round only considers sentences that mention the current frontier names and
        ranks them by fusing BM25 (question plus frontier names) with cosine similarity
        to the question, which carries the relation words ("leads", "headquarters").
        Negated sentences can be returned but never extend the frontier, because they
        assert that a link does not exist. Leftover budget is filled by plain fusion.
        """
        query = _unit(query_vector)
        dense = [sum(a * b for a, b in zip(query, v, strict=True)) for v in self.vectors]
        everything = list(range(len(self.passages)))
        seen = self.mentions(question)
        frontier = set(seen)
        chosen: list[int] = []
        for _ in range(hops):
            if not frontier:
                break
            pool = [i for i in everything if i not in chosen and self._mentions[i] & frontier]
            lexical = self.bm25.scores(question + " " + " ".join(sorted(frontier)))
            picked = _rrf([_ranks(lexical, pool), _ranks(dense, pool)])[:per_hop]
            chosen.extend(picked)
            frontier = set()
            for i in picked:
                if not _NEGATION.search(self.passages[i].text):
                    frontier |= self._mentions[i] - seen
            seen |= frontier
        lexical = self.bm25.scores(question)
        for i in _rrf([_ranks(lexical, everything), _ranks(dense, everything)]):
            if len(chosen) >= k:
                break
            if i not in chosen:
                chosen.append(i)
        return [self.passages[i] for i in chosen[:k]]
