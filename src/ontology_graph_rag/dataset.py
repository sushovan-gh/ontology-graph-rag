"""Deterministic synthetic corpus whose answers are derived from known facts."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from ontology_graph_rag.models import (
    Document,
    Triple,
    normalize,
    read_jsonl,
    write_json,
    write_jsonl,
)

TEMPLATES: dict[str, tuple[str, str]] = {
    "worksFor": ("{s} works for the company {o}.", "{o} employs a person named {s}."),
    "leads": ("{s} leads the company {o}.", "The leader of {o} is a person named {s}."),
    "founded": ("{s} founded the company {o}.", "The company {o} was founded by {s}."),
    "makes": ("{s} manufactures the product {o}.", "The product {o} is made by {s}."),
    "headquarteredIn": (
        "{s} has its headquarters in the city of {o}.",
        "The city of {o} hosts the headquarters of the company {s}.",
    ),
    "locatedIn": (
        "{s} is a city in the country of {o}.",
        "The country {o} contains the city {s}.",
    ),
}

NEGATIONS: dict[str, str] = {
    "worksFor": "{s} does not work for {o}.",
    "leads": "{s} does not lead {o}.",
    "founded": "{s} did not found {o}.",
    "makes": "{s} does not manufacture {o}.",
    "headquarteredIn": "{s} does not have its headquarters in {o}.",
    "locatedIn": "{s} is not located in {o}.",
}

# (question template, starting role, relation path)
ONE_HOP = [
    ("Who leads {x}?", "Company", ("-leads",)),
    ("Where are the headquarters of {x}?", "Company", ("headquarteredIn",)),
    ("Which company does {x} work for?", "Employee", ("worksFor",)),
    ("Which country is the city of {x} in?", "City", ("locatedIn",)),
]
TWO_HOP = [
    (
        "In which city is the company led by {x} headquartered?",
        "Leader",
        ("leads", "headquarteredIn"),
    ),
    ("Which product is made by the company that employs {x}?", "Employee", ("worksFor", "makes")),
    ("Who leads the company that makes {x}?", "Product", ("-makes", "-leads")),
    (
        "In which country does {x} have its headquarters?",
        "Company",
        ("headquarteredIn", "locatedIn"),
    ),
    ("Which product is made by the company founded by {x}?", "Founder", ("founded", "makes")),
    (
        "Which city hosts the headquarters of the company that makes {x}?",
        "Product",
        ("-makes", "headquarteredIn"),
    ),
    ("Who founded the company led by {x}?", "FoundedLeader", ("leads", "-founded")),
]
THREE_HOP = [
    (
        "In which country is the company led by {x} headquartered?",
        "Leader",
        ("leads", "headquarteredIn", "locatedIn"),
    ),
    (
        "In which country is the company that makes {x} headquartered?",
        "Product",
        ("-makes", "headquarteredIn", "locatedIn"),
    ),
    (
        "In which country is the company that employs {x} headquartered?",
        "Employee",
        ("worksFor", "headquarteredIn", "locatedIn"),
    ),
    (
        "In which country is the company founded by {x} headquartered?",
        "Founder",
        ("founded", "headquarteredIn", "locatedIn"),
    ),
]


def follow(
    triples: list[Triple], start: str, path: tuple[str, ...] | list[str]
) -> tuple[list[str], list[Triple]]:
    """Evaluate a path on known facts and return endpoints plus the supporting facts."""
    frontier = [start]
    support: list[Triple] = []
    for step in path:
        following: set[str] = set()
        for node in frontier:
            for t in triples:
                if step.startswith("-"):
                    if t.predicate == step[1:] and normalize(t.object) == normalize(node):
                        following.add(t.subject)
                        support.append(t)
                elif t.predicate == step and normalize(t.subject) == normalize(node):
                    following.add(t.object)
                    support.append(t)
        frontier = sorted(following)
    return frontier, list(dict.fromkeys(support))


def _names(count: int, rng: random.Random) -> list[str]:
    """Create fictional names with no substring containment, keeping entity linking unambiguous."""
    onsets = [
        "Vel",
        "Nor",
        "Tal",
        "Mir",
        "Cor",
        "Sel",
        "Dav",
        "Ren",
        "Bal",
        "Kes",
        "Lor",
        "Fen",
        "Tor",
        "Mel",
        "Zar",
        "Pel",
        "Riv",
        "San",
    ]
    ends = ["ora", "ina", "eko", "uma", "ari", "eto", "ilo", "ava"]
    pool = [a + b for a in onsets for b in ends]
    rng.shuffle(pool)
    chosen: list[str] = []
    used_onsets: dict[str, int] = defaultdict(int)
    # Similar prefixes create plausible distractors without creating identical names.
    for name in pool:
        if not any(name in other or other in name for other in chosen):
            onset = name[:3]
            if used_onsets[onset] < 5:
                chosen.append(name)
                used_onsets[onset] += 1
        if len(chosen) == count:
            return chosen
    raise ValueError(f"Cannot generate {count} distinct names")


def _pack(facts: list[Triple], rng: random.Random, capacity: int = 4) -> list[list[Triple]]:
    """Distribute facts so every hop needed by a question occurs in a different document.

    This forces multi-hop retrieval to combine evidence across documents.
    """
    count = (len(facts) + capacity - 1) // capacity
    # Separate every pair of facts that can support the same evaluation question,
    # including inverse traversals and non-adjacent hops.
    conflicts: dict[Triple, set[Triple]] = {fact: set() for fact in facts}
    starts = sorted({name for fact in facts for name in (fact.subject, fact.object)})
    paths = {tuple(path) for _, _, path in ONE_HOP + TWO_HOP + THREE_HOP}
    for path in paths:
        for start in starts:
            _, support = follow(facts, start, path)
            for i, first in enumerate(support):
                for second in support[i + 1 :]:
                    conflicts[first].add(second)
                    conflicts[second].add(first)
    for _ in range(100):
        bins: list[list[Triple]] = [[] for _ in range(count)]
        order = list(facts)
        rng.shuffle(order)
        success = True
        for fact in order:
            choices = [
                i
                for i, bucket in enumerate(bins)
                if len(bucket) < capacity and not any(f in conflicts[fact] for f in bucket)
            ]
            if not choices:
                success = False
                break
            rng.shuffle(choices)
            # Prefer documents containing fewer facts of the same relation, mixing topics.
            choices.sort(
                key=lambda i: (
                    len(bins[i]),
                    sum(f.predicate == fact.predicate for f in bins[i]),
                )
            )
            bins[choices[0]].append(fact)
        if success:
            return [bucket for bucket in bins if bucket]
    raise RuntimeError("Could not distribute facts into separate documents")


def generate(seed: int = 42) -> dict[str, Any]:
    """Build 60 facts about 12 companies and 24 questions: 18 answerable and 6 unanswerable."""
    rng = random.Random(seed)
    names = iter(_names(65, rng))
    entities: dict[str, str] = {}
    roles: dict[str, list[str]] = defaultdict(list)
    facts: list[Triple] = []

    def entity(kind: str, role: str | None = None) -> str:
        name = next(names)
        entities[name] = kind
        roles[role or kind].append(name)
        return name

    countries = [entity("Country") for _ in range(3)]
    cities = [entity("City") for _ in range(6)]
    for i, city in enumerate(cities):
        facts.append(Triple(city, "locatedIn", countries[i // 2]))

    for i in range(12):
        company = entity("Company")
        leader = entity("Person", "Leader")
        employee = entity("Person", "Employee")
        product = entity("Product")
        facts.extend(
            [
                Triple(leader, "leads", company),
                Triple(employee, "worksFor", company),
                Triple(company, "makes", product),
                Triple(company, "headquarteredIn", cities[i % len(cities)]),
            ]
        )
        if i < 6:
            founder = entity("Person", "Founder")
            facts.append(Triple(founder, "founded", company))
            roles["FoundedLeader"].append(leader)
        else:
            roles["UnknownFounderCompany"].append(company)
            roles["UnknownFounderLeader"].append(leader)
            roles["UnknownFounderProduct"].append(product)

    unknown = [next(names), next(names)]
    buckets = _pack(facts, rng)
    documents: list[Document] = []
    gold: list[dict[str, str]] = []
    fact_docs: dict[Triple, str] = {}

    for i, bucket in enumerate(buckets):
        doc_id = f"doc_{i + 1:03d}"
        sentences = [
            rng.choice(TEMPLATES[t.predicate]).format(s=t.subject, o=t.object) for t in bucket
        ]
        # Explicit negation tests whether extraction records only asserted facts.
        if i % 2 == 0:
            source = rng.choice(bucket)
            alternatives = sorted(
                t.object
                for t in facts
                if t.predicate == source.predicate and t.object != source.object
            )
            if alternatives:
                false_object = rng.choice(alternatives)
                if Triple(source.subject, source.predicate, false_object) not in facts:
                    sentences.append(
                        NEGATIONS[source.predicate].format(s=source.subject, o=false_object)
                    )
        rng.shuffle(sentences)
        documents.append(Document(doc_id, " ".join(sentences)))
        for t in bucket:
            gold.append({**_triple_dict(t), "doc_id": doc_id})
            fact_docs[t] = doc_id

    questions: list[dict[str, Any]] = []
    used: set[str] = set()

    def add(
        template: str,
        role: str,
        path: tuple[str, ...],
        answerable: bool,
        category: str,
        start: str | None = None,
    ) -> None:
        candidates = [start] if start is not None else list(roles[role])
        rng.shuffle(candidates)
        for candidate in candidates:
            text = template.format(x=candidate)
            if text in used:
                continue
            answers, support = follow(facts, candidate, path)
            if answerable and len(answers) != 1:
                continue
            if not answerable and answers:
                continue
            used.add(text)
            questions.append(
                {
                    "question_id": f"q_{len(questions) + 1:03d}",
                    "question": text,
                    "answerable": answerable,
                    "hops": len(path),
                    "category": category,
                    "answer": answers[0] if answerable else None,
                    # Gold paths and evidence are for evaluation only; pipelines receive text.
                    "start": candidate,
                    "path": list(path),
                    "evidence_doc_ids": list(dict.fromkeys(fact_docs[t] for t in support)),
                }
            )
            return
        raise RuntimeError(f"No question could be generated for template: {template}")

    for template, role, path in ONE_HOP:
        add(template, role, path, True, "1-hop")
    for template, role, path in TWO_HOP:
        add(template, role, path, True, "2-hop")
    for i in range(7):
        template, role, path = THREE_HOP[i % len(THREE_HOP)]
        add(template, role, path, True, "3-hop")

    missing = [
        ("Who founded the company {x}?", "UnknownFounderCompany", ("-founded",)),
        ("Who founded the company led by {x}?", "UnknownFounderLeader", ("leads", "-founded")),
        ("Who founded the company led by {x}?", "UnknownFounderLeader", ("leads", "-founded")),
        (
            "Who founded the company that makes {x}?",
            "UnknownFounderProduct",
            ("-makes", "-founded"),
        ),
    ]
    for i, (template, role, path) in enumerate(missing):
        add(template, role, path, False, "unanswerable", roles[role][i])
    add("Who leads {x}?", "", ("-leads",), False, "unanswerable", unknown[0])
    add(
        "In which country is the company that makes {x} headquartered?",
        "",
        ("-makes", "headquarteredIn", "locatedIn"),
        False,
        "unanswerable",
        unknown[1],
    )
    rng.shuffle(questions)
    for i, question in enumerate(questions):
        question["question_id"] = f"q_{i + 1:03d}"

    return {
        "seed": seed,
        "documents": [{"doc_id": d.doc_id, "text": d.text} for d in documents],
        "entities": entities,
        "triples": gold,
        "questions": questions,
    }


def generate_heldout(
    truth: dict[str, Any], existing: set[str], seed: int = 7
) -> list[dict[str, Any]]:
    """Sample unseen questions over the same corpus with an independent random generator.

    Re-extracting a new corpus would cost about 45 CPU minutes, so the held-out set reuses
    the corpus and its extracted graph. It checks that the second-run fixes were not tuned
    to the 24 original questions; it does not test transfer to new document text.
    Returns 8 answerable (2 one-hop, 3 two-hop, 3 three-hop) and 4 unanswerable questions.
    """
    rng = random.Random(seed)
    facts = [Triple(t["subject"], t["predicate"], t["object"]) for t in truth["triples"]]
    fact_docs = {
        Triple(t["subject"], t["predicate"], t["object"]): t["doc_id"] for t in truth["triples"]
    }
    entities: dict[str, str] = truth["entities"]
    roles: dict[str, list[str]] = defaultdict(list)
    for name, kind in entities.items():
        roles[kind].append(name)
    founded = {t.object for t in facts if t.predicate == "founded"}
    for t in facts:
        role = {"leads": "Leader", "worksFor": "Employee", "founded": "Founder"}.get(t.predicate)
        if role:
            roles[role].append(t.subject)
        if t.predicate == "leads":
            roles["FoundedLeader" if t.object in founded else "UnknownFounderLeader"].append(
                t.subject
            )
        if t.predicate == "makes" and t.subject not in founded:
            roles["UnknownFounderProduct"].append(t.object)
    roles["UnknownFounderCompany"] = [c for c in roles["Company"] if c not in founded]
    for names in roles.values():
        names.sort()

    questions: list[dict[str, Any]] = []
    used = set(existing)

    def add(template: str, candidates: list[str], path: tuple[str, ...], category: str) -> None:
        answerable = category != "unanswerable"
        pool = list(candidates)
        rng.shuffle(pool)
        for candidate in pool:
            text = template.format(x=candidate)
            answers, support = follow(facts, candidate, path)
            if text in used or (answerable and len(answers) != 1) or (not answerable and answers):
                continue
            used.add(text)
            questions.append(
                {
                    "question_id": f"h_{len(questions) + 1:03d}",
                    "question": text,
                    "answerable": answerable,
                    "hops": len(path),
                    "category": category,
                    "answer": answers[0] if answerable else None,
                    "start": candidate,
                    "path": list(path),
                    "evidence_doc_ids": list(dict.fromkeys(fact_docs[t] for t in support)),
                }
            )
            return
        raise RuntimeError(f"No unseen held-out question for template: {template}")

    for templates, count, category in (
        (ONE_HOP, 2, "1-hop"),
        (TWO_HOP, 3, "2-hop"),
        (THREE_HOP, 3, "3-hop"),
    ):
        for template, role, path in rng.sample(templates, count):
            add(template, roles[role], path, category)
    missing = [
        ("Who founded the company {x}?", "UnknownFounderCompany", ("-founded",)),
        ("Who founded the company led by {x}?", "UnknownFounderLeader", ("leads", "-founded")),
        (
            "Who founded the company that makes {x}?",
            "UnknownFounderProduct",
            ("-makes", "-founded"),
        ),
    ]
    for template, role, path in rng.sample(missing, 2):
        add(template, roles[role], path, "unanswerable")
    known = [normalize(n) for n in entities]
    unknown = [
        n
        for n in _names(65, random.Random(seed))
        if not any(normalize(n) in k or k in normalize(n) for k in known)
    ]
    for template, path in (
        ("Who leads {x}?", ("-leads",)),
        ("Which company does {x} work for?", ("worksFor",)),
    ):
        add(template, unknown, path, "unanswerable")
    return questions


def _triple_dict(t: Triple) -> dict[str, str]:
    """Serialize a fact using explicit field names."""
    return {"subject": t.subject, "predicate": t.predicate, "object": t.object}


def save_dataset(data: dict[str, Any], output: Path) -> None:
    """Separate public documents from labels to make accidental leakage less likely."""
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "documents.jsonl", data["documents"])
    write_json(
        output / "ground_truth.json",
        {"seed": data["seed"], "entities": data["entities"], "triples": data["triples"]},
    )
    write_jsonl(output / "questions.jsonl", data["questions"])
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False).encode("utf-8")
    write_json(
        output / "manifest.json",
        {
            "seed": data["seed"],
            "sha256": hashlib.sha256(canonical).hexdigest(),
            "documents": len(data["documents"]),
            "entities": len(data["entities"]),
            "triples": len(data["triples"]),
            "questions": len(data["questions"]),
        },
    )


def load_documents(directory: Path) -> list[Document]:
    """Load only the public corpus used by retrieval and extraction."""
    return [Document(**row) for row in read_jsonl(directory / "documents.jsonl")]


def main() -> None:
    """Generate the benchmark corpus locally without models or network access."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("data/generated"))
    parser.add_argument(
        "--heldout-seed",
        type=int,
        default=None,
        help="Also write unseen questions over the same corpus to <output>/../heldout.",
    )
    args = parser.parse_args()
    data = generate(args.seed)
    save_dataset(data, args.output)
    print(
        f"Wrote {len(data['documents'])} documents, {len(data['triples'])} facts "
        f"and {len(data['questions'])} questions to {args.output}"
    )
    if args.heldout_seed is not None:
        heldout = generate_heldout(
            data, {q["question"] for q in data["questions"]}, args.heldout_seed
        )
        target = args.output.parent / "heldout"
        write_jsonl(target / "questions.jsonl", heldout)
        print(f"Wrote {len(heldout)} held-out questions to {target}")


if __name__ == "__main__":
    main()
