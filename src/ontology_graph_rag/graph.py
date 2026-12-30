"""Embedded RDF graph and bounded SPARQL path queries."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ontology_graph_rag.models import Edge, Triple, contains_name, normalize, write_json
from ontology_graph_rag.ontology import Ontology, ValidationResult


@dataclass(frozen=True)
class PathResult:
    """Edges and endpoints returned by a typed graph traversal."""

    edges: tuple[Edge, ...]
    endpoints: tuple[str, ...]
    complete: bool


class RDFGraph:
    """Store validated facts in RDFLib and retain source documents as provenance.

    RDFLib is imported lazily so dataset generation and validation remain usable
    with only the Python standard library.
    """

    def __init__(self, validation: ValidationResult, ontology: Ontology) -> None:
        from rdflib import RDF, RDFS, Graph, Literal, Namespace

        self.ontology = ontology
        self.ns = Namespace(ontology.namespace)
        self.graph: Any = Graph()
        self.graph.bind("ex", self.ns)
        self.entities = dict(validation.entities)
        self._labels: dict[str, str] = {}
        provenance: dict[Triple, list[str]] = defaultdict(list)

        for key, (name, kind) in sorted(self.entities.items()):
            node = self.node(key)
            self._labels[str(node)] = name
            self.graph.add((node, RDF.type, self.ns[kind]))
            self.graph.add((node, RDFS.label, Literal(name)))

        for checked in validation.checked:
            if not checked.accepted:
                continue
            t = checked.fact
            canonical = Triple(
                self.entities[normalize(t.subject)][0],
                t.predicate,
                self.entities[normalize(t.object)][0],
            )
            if checked.doc_id not in provenance[canonical]:
                provenance[canonical].append(checked.doc_id)
            self.graph.add((self.node(t.subject), self.ns[t.predicate], self.node(t.object)))
        self.edges: dict[Triple, Edge] = {
            t.key(): Edge(t, tuple(sorted(ids))) for t, ids in provenance.items()
        }

    def node(self, name: str) -> Any:
        """Create collision-resistant IRIs without trusting extracted text as URI syntax."""
        digest = hashlib.sha256(normalize(name).encode("utf-8")).hexdigest()[:24]
        return self.ns[f"entity_{digest}"]

    def link(self, question: str) -> list[str]:
        """Link known entity mentions, preferring longer names and question order.

        Only entities extracted from the corpus are used; gold entity lists are hidden.
        """
        text = normalize(question)
        matches = [name for _, (name, _) in self.entities.items() if contains_name(text, name)]
        matches.sort(key=lambda n: (text.find(normalize(n)), -len(normalize(n)), n))
        selected: list[str] = []
        for name in matches:
            # A shorter mention contained entirely in a longer mention is redundant.
            if any(
                normalize(name) != normalize(other) and contains_name(other, name)
                for other in matches
            ):
                continue
            selected.append(name)
        return selected

    def query_path(self, start: str, path: list[str]) -> PathResult:
        """Execute a 1–3 hop path as SPARQL, retaining partial evidence for hybrid retrieval."""
        key = normalize(start)
        if key not in self.entities:
            return PathResult((), (), False)
        if not self.ontology.check_path(self.entities[key][1], path):
            return PathResult((), (), False)

        # Keep the hop index so evidence can be shown in path order, as a readable chain.
        collected: dict[Triple, tuple[int, Edge]] = {}
        endpoints: tuple[str, ...] = ()
        complete = True
        for depth in range(1, len(path) + 1):
            patterns: list[str] = []
            for i, step in enumerate(path[:depth]):
                left = self.node(start).n3() if i == 0 else f"?v{i}"
                right = f"?v{i + 1}"
                if step.startswith("-"):
                    left, right = right, left
                    predicate = step[1:]
                else:
                    predicate = step
                patterns.append(f"{left} <{self.ontology.namespace}{predicate}> {right} .")
            variables = " ".join(f"?v{i + 1}" for i in range(depth))
            query = f"SELECT DISTINCT {variables} WHERE {{ {' '.join(patterns)} }}"
            rows = list(self.graph.query(query))
            if not rows:
                complete = False
                endpoints = ()
                break
            endpoints_set: set[str] = set()
            for row in rows:
                previous = self.entities[key][0]
                for i, step in enumerate(path[:depth]):
                    current = self._labels[str(row[i])]
                    if step.startswith("-"):
                        triple = Triple(current, step[1:], previous)
                    else:
                        triple = Triple(previous, step, current)
                    edge = self.edges.get(triple.key())
                    if edge is not None:
                        collected[triple.key()] = (i, edge)
                    previous = current
                endpoints_set.add(previous)
            endpoints = tuple(sorted(endpoints_set))
        ordered = tuple(e for _, e in sorted(collected.values(), key=lambda x: (x[0], x[1].triple)))
        return PathResult(ordered, endpoints, complete)

    def neighborhood(self, names: list[str], limit: int = 8) -> tuple[Edge, ...]:
        """Provide a bounded fallback when hybrid question planning cannot produce a path."""
        keys = {normalize(name) for name in names}
        matches = [
            edge
            for triple, edge in self.edges.items()
            if triple.subject in keys or triple.object in keys
        ]
        return tuple(sorted(matches, key=lambda e: e.triple)[:limit])

    def save(self, directory: Path) -> None:
        """Persist portable Turtle plus a separate provenance file for inspecting the index."""
        directory.mkdir(parents=True, exist_ok=True)
        self.graph.serialize(destination=str(directory / "graph.ttl"), format="turtle")
        write_json(
            directory / "graph_provenance.json",
            [
                {
                    "subject": e.triple.subject,
                    "predicate": e.triple.predicate,
                    "object": e.triple.object,
                    "doc_ids": list(e.doc_ids),
                }
                for _, e in sorted(self.edges.items())
            ],
        )
