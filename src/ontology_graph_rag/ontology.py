"""Load the ontology and derive extraction schemas, validation rules and OWL export."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

from ontology_graph_rag.models import Document, Triple, contains_name, normalize


@dataclass(frozen=True)
class Relation:
    """Rules for one predicate; functional flags describe uniqueness constraints."""

    name: str
    domain: str
    range: str
    description: str
    functional: bool = False
    inverse_functional: bool = False


class Ontology:
    """Single source of truth shared by extraction, validation and query planning."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.namespace: str = data["namespace"]
        self.classes: dict[str, dict[str, str]] = data["classes"]
        self.relations: dict[str, Relation] = {
            name: Relation(name=name, **spec) for name, spec in data["relations"].items()
        }

    @classmethod
    def load(cls) -> Ontology:
        """Load the bundled ontology without depending on the current working directory."""
        resource = files("ontology_graph_rag").joinpath("ontology.json")
        return cls(json.loads(resource.read_text(encoding="utf-8")))

    @property
    def entity_types(self) -> list[str]:
        """Return concrete leaf classes that the extractor may assign to entities."""
        parents = {spec.get("parent") for spec in self.classes.values()}
        return [name for name in self.classes if name not in parents]

    def is_a(self, child: str, parent: str) -> bool:
        """Follow class inheritance, so constraints on Location also accept cities."""
        seen: set[str] = set()
        current: str | None = child
        while current is not None and current in self.classes and current not in seen:
            if current == parent:
                return True
            seen.add(current)
            current = self.classes[current].get("parent")
        return False

    def describe(self) -> str:
        """Present the same compact vocabulary to extraction and question planning."""
        return "\n".join(
            f"- {r.name}: {r.domain} -> {r.range}. {r.description}" for r in self.relations.values()
        )

    def extraction_schema(self) -> dict[str, Any]:
        """Constrain vocabulary and shape while leaving type mismatches measurable.

        Domain and range are checked after decoding. Enforcing every semantic pair in
        the grammar would make the before-validation violation measurement disappear.
        """
        entity = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "type": {"type": "string", "enum": self.entity_types},
            },
            "required": ["name", "type"],
            "additionalProperties": False,
        }
        triple = {
            "type": "array",
            "prefixItems": [
                {"type": "string"},
                {"type": "string", "enum": list(self.relations)},
                {"type": "string"},
            ],
            "minItems": 3,
            "maxItems": 3,
            # maxItems closes the array; Ollama rejects a boolean "items": false schema.
            "description": "[subject, predicate, object]",
        }
        return {
            "type": "object",
            "properties": {
                "entities": {"type": "array", "items": entity, "maxItems": 20},
                "triples": {"type": "array", "items": triple, "maxItems": 12},
            },
            "required": ["entities", "triples"],
            "additionalProperties": False,
        }

    def check_triple(self, triple: Triple, types: dict[str, str]) -> list[str]:
        """Return every ontology violation of a triple, using extracted entity types only."""
        rel = self.relations.get(triple.predicate)
        if rel is None:
            return [f"unknown_predicate:{triple.predicate}"]
        errors: list[str] = []
        for role, entity, expected in (
            ("domain", triple.subject, rel.domain),
            ("range", triple.object, rel.range),
        ):
            actual = types.get(normalize(entity))
            if actual is None:
                errors.append(f"missing_{role}_type:{entity}")
            elif not self.is_a(actual, expected):
                errors.append(f"{role}:{triple.predicate}:{entity}:{actual}!={expected}")
        return errors

    def check_path(self, start_type: str, path: list[str]) -> bool:
        """Reject query paths whose steps cannot connect under the ontology.

        A leading minus sign denotes traversal against the stored edge direction.
        """
        if not 1 <= len(path) <= 3:
            return False
        current = start_type
        for step in path:
            inverse = step.startswith("-")
            rel = self.relations.get(step[1:] if inverse else step)
            if rel is None:
                return False
            source, target = (rel.range, rel.domain) if inverse else (rel.domain, rel.range)
            if not self.is_a(current, source):
                return False
            current = target
        return True

    def to_turtle(self) -> str:
        """Export an interoperable OWL/RDFS representation without a third-party parser."""
        lines = [
            f"@prefix ex: <{self.namespace}> .",
            "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
            "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
            "",
            f"<{self.namespace.rstrip('#')}> a owl:Ontology .",
            "",
        ]
        for name, spec in self.classes.items():
            lines.append(f"ex:{name} a owl:Class ;")
            if "parent" in spec:
                lines.append(f"    rdfs:subClassOf ex:{spec['parent']} ;")
            lines.append(f"    rdfs:comment {json.dumps(spec['description'])} .")
        lines.append("")
        for rel in self.relations.values():
            kinds = ["owl:ObjectProperty"]
            if rel.functional:
                kinds.append("owl:FunctionalProperty")
            if rel.inverse_functional:
                kinds.append("owl:InverseFunctionalProperty")
            lines.extend(
                [
                    f"ex:{rel.name} a {', '.join(kinds)} ;",
                    f"    rdfs:domain ex:{rel.domain} ;",
                    f"    rdfs:range ex:{rel.range} ;",
                    f"    rdfs:comment {json.dumps(rel.description)} .",
                ]
            )
        return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Extraction:
    """Parsed extraction for one document; malformed triples remain visible as violations."""

    doc_id: str
    entities: tuple[tuple[str, str], ...]
    triples: tuple[Triple, ...]
    malformed: tuple[str, ...] = ()
    parse_ok: bool = True


@dataclass(frozen=True)
class CheckedTriple:
    """Original triple annotated with all reasons it cannot enter the graph."""

    doc_id: str
    triple: Triple
    ontology_errors: tuple[str, ...]
    grounding_errors: tuple[str, ...] = ()
    repaired: Triple | None = None

    @property
    def accepted(self) -> bool:
        """Only schema-valid facts whose entities occur in the source are stored."""
        return not self.ontology_errors and not self.grounding_errors

    @property
    def fact(self) -> Triple:
        """The fact that enters the graph; raw output stays in `triple` for before-metrics."""
        return self.repaired or self.triple


@dataclass(frozen=True)
class ValidationResult:
    """Keep both accepted and rejected records to report before/after metrics."""

    entities: dict[str, tuple[str, str]]
    checked: tuple[CheckedTriple, ...]
    malformed_count: int


def parse_extraction(doc_id: str, content: str) -> Extraction:
    """Parse constrained or prompt-only output, preserving malformed data for scoring."""
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return Extraction(doc_id, (), (), parse_ok=False)
    if not isinstance(data, dict):
        return Extraction(doc_id, (), (), parse_ok=False)
    raw_entities = data.get("entities")
    raw_triples = data.get("triples")
    if not isinstance(raw_entities, list) or not isinstance(raw_triples, list):
        return Extraction(doc_id, (), (), parse_ok=False)

    entities: list[tuple[str, str]] = []
    malformed: list[str] = []
    for item in raw_entities:
        if (
            isinstance(item, dict)
            and isinstance(item.get("name"), str)
            and isinstance(item.get("type"), str)
            and item["name"].strip()
        ):
            entities.append((item["name"].strip(), item["type"].strip()))
        else:
            malformed.append("entity:" + json.dumps(item, ensure_ascii=False))

    triples: list[Triple] = []
    for item in raw_triples:
        if isinstance(item, dict):
            item = [item.get("subject"), item.get("predicate"), item.get("object")]
        if (
            isinstance(item, list)
            and len(item) == 3
            and all(isinstance(v, str) and v.strip() for v in item)
        ):
            triples.append(Triple(*(v.strip() for v in item)))
        else:
            malformed.append("triple:" + json.dumps(item, ensure_ascii=False))
    return Extraction(doc_id, tuple(entities), tuple(triples), tuple(malformed))


def _resolve_types(
    votes: dict[str, Counter[str]], ontology: Ontology, repair: bool
) -> dict[str, str]:
    """Pick one type per entity from per-document declarations.

    Strict mode needs unanimity. Repair mode accepts a strict majority of documents,
    because one document's local mistake (for example typing a company as a person
    after misreading "X employs Y") should not quarantine every fact about that entity.
    Ties stay unresolved, since there is no principled winner.
    """
    types: dict[str, str] = {}
    for key, counts in votes.items():
        ranked = counts.most_common()
        kind, top = ranked[0]
        if len(ranked) == 1 or (repair and top * 2 > sum(counts.values())):
            if kind in ontology.entity_types:
                types[key] = kind
    return types


def _swap_repair(triple: Triple, types: dict[str, str], ontology: Ontology) -> Triple | None:
    """Return the reversed triple when only the reversed direction satisfies the ontology.

    Every relation here links two disjoint classes, so a fact such as
    "Kesari leads Melina" (Company -> Person) can only mean "Melina leads Kesari".
    The repair uses extracted types, never gold labels, and refuses anything the
    reversed form cannot fully satisfy.
    """
    errors = ontology.check_triple(triple, types)
    if not errors or not all(e.startswith(("domain:", "range:")) for e in errors):
        return None
    swapped = Triple(triple.object, triple.predicate, triple.subject)
    return swapped if not ontology.check_triple(swapped, types) else None


def validate(
    extractions: list[Extraction],
    documents: list[Document],
    ontology: Ontology,
    repair: bool = False,
) -> ValidationResult:
    """Validate extractions across the corpus without consulting generated gold data.

    Conflicting type declarations and conflicting functional facts are quarantined
    entirely, because choosing the first document would make validation order-dependent.
    With `repair`, entity types come from a per-document majority vote and facts whose
    only error is a reversed direction are flipped instead of dropped (see helpers).
    """
    docs = {d.doc_id: d.text for d in documents}
    declarations: dict[str, set[str]] = defaultdict(set)
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    spellings: dict[str, str] = {}
    errors: dict[int, list[str]] = defaultdict(list)
    grounding: dict[int, list[str]] = defaultdict(list)
    records: list[tuple[str, Triple]] = []

    for extraction in extractions:
        seen: set[tuple[str, str]] = set()
        for name, kind in extraction.entities:
            key = normalize(name)
            if key and contains_name(docs[extraction.doc_id], name):
                declarations[key].add(kind)
                if (key, kind) not in seen:
                    # One vote per document, so repeating a name cannot outvote other documents.
                    seen.add((key, kind))
                    votes[key][kind] += 1
                if key not in spellings or name < spellings[key]:
                    spellings[key] = name
        for triple in extraction.triples:
            records.append((extraction.doc_id, triple))

    types = _resolve_types(votes, ontology, repair)
    entities = {key: (spellings[key], kind) for key, kind in types.items()}
    repairs: dict[int, Triple] = {}

    for i, (doc_id, triple) in enumerate(records):
        swapped = _swap_repair(triple, types, ontology) if repair else None
        if swapped is not None:
            repairs[i] = swapped
            triple = swapped
        errors[i].extend(ontology.check_triple(triple, types))
        rel = ontology.relations.get(triple.predicate)
        if rel is not None:
            for role, name in (("domain", triple.subject), ("range", triple.object)):
                key = normalize(name)
                kinds = declarations.get(key, set())
                if repair:
                    bad = bool(kinds) and key not in types
                else:
                    bad = len(kinds) > 1 or bool(kinds and not kinds <= set(ontology.entity_types))
                if bad:
                    errors[i].append(f"conflicting_or_unknown_{role}_type:{name}")
        for name in (triple.subject, triple.object):
            if not contains_name(docs[doc_id], name):
                grounding[i].append(f"entity_not_in_document:{name}")

    functional: dict[tuple[str, str], set[str]] = defaultdict(set)
    inverse: dict[tuple[str, str], set[str]] = defaultdict(set)
    for i, (_, triple) in enumerate(records):
        if errors[i] or grounding[i]:
            continue
        t = repairs.get(i, triple).key()
        rel = ontology.relations[t.predicate]
        if rel.functional:
            functional[(t.subject, t.predicate)].add(t.object)
        if rel.inverse_functional:
            inverse[(t.object, t.predicate)].add(t.subject)

    checked: list[CheckedTriple] = []
    for i, (doc_id, triple) in enumerate(records):
        t = repairs.get(i, triple).key()
        if not errors[i] and not grounding[i]:
            if len(functional.get((t.subject, t.predicate), set())) > 1:
                errors[i].append(f"functional_conflict:{t.predicate}")
            if len(inverse.get((t.object, t.predicate), set())) > 1:
                errors[i].append(f"inverse_functional_conflict:{t.predicate}")
        checked.append(
            CheckedTriple(doc_id, triple, tuple(errors[i]), tuple(grounding[i]), repairs.get(i))
        )

    malformed_count = sum(
        sum(item.startswith("triple:") for item in extraction.malformed)
        for extraction in extractions
    )
    return ValidationResult(entities, tuple(checked), malformed_count)
