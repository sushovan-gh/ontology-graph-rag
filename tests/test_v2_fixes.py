"""Regression tests for the causes found in the first full run."""

import importlib.util
import json
import unittest
from pathlib import Path
from typing import Any

from ontology_graph_rag.dataset import follow, generate, generate_heldout
from ontology_graph_rag.metrics import extraction_metrics
from ontology_graph_rag.models import Document, Triple, read_jsonl
from ontology_graph_rag.ollama import ChatResult
from ontology_graph_rag.ontology import Ontology, parse_extraction, validate
from ontology_graph_rag.pipelines import parse_answer, plan_query, repair_path_direction
from ontology_graph_rag.retrieval import Passage, SentenceRetriever, split_sentences


def _extraction(doc_id: str, entities: dict[str, str], triples: list[list[str]]):  # type: ignore[no-untyped-def]
    payload = {
        "entities": [{"name": n, "type": t} for n, t in entities.items()],
        "triples": triples,
    }
    return parse_extraction(doc_id, json.dumps(payload))


class RepairValidationTests(unittest.TestCase):
    """Direction flips and one-off type mistakes cost 19 correct facts in the first run."""

    def setUp(self) -> None:
        self.ontology = Ontology.load()
        self.docs = [
            Document("d1", "Kesari employs Mirava. Melina leads the company Kesari."),
            Document("d2", "Kesari makes Taleto."),
            Document("d3", "Kesari has its headquarters in Zaruma."),
        ]

    def test_reversed_triple_is_flipped_only_in_repair_mode(self) -> None:
        extracted = [
            _extraction(
                "d1",
                {"Kesari": "Company", "Melina": "Person", "Mirava": "Person"},
                [["Kesari", "leads", "Melina"], ["Kesari", "worksFor", "Mirava"]],
            )
        ]
        strict = validate(extracted, self.docs, self.ontology)
        self.assertFalse(any(c.accepted for c in strict.checked))
        repaired = validate(extracted, self.docs, self.ontology, repair=True)
        self.assertEqual(
            [c.fact for c in repaired.checked if c.accepted],
            [Triple("Melina", "leads", "Kesari"), Triple("Mirava", "worksFor", "Kesari")],
        )
        gold = [("d1", Triple("Melina", "leads", "Kesari"))]
        metrics = extraction_metrics(repaired, gold)
        self.assertEqual(metrics["repaired_direction"], 2)
        self.assertEqual(metrics["repaired_correct"], 1)
        # Raw output is still scored as emitted, so "before" metrics do not move.
        self.assertEqual(metrics["before"]["true_positives"], 0)

    def test_unrepairable_triple_stays_rejected(self) -> None:
        extracted = [_extraction("d1", {"Kesari": "Company"}, [["Kesari", "founded", "Kesari"]])]
        result = validate(extracted, self.docs, self.ontology, repair=True)
        self.assertFalse(result.checked[0].accepted)
        self.assertIsNone(result.checked[0].repaired)

    def test_majority_type_vote(self) -> None:
        extracted = [
            _extraction("d1", {"Kesari": "Person", "Melina": "Person"}, []),
            _extraction(
                "d2", {"Kesari": "Company", "Taleto": "Product"}, [["Kesari", "makes", "Taleto"]]
            ),
            _extraction("d3", {"Kesari": "Company", "Zaruma": "City"}, []),
        ]
        self.assertFalse(validate(extracted, self.docs, self.ontology).checked[0].accepted)
        result = validate(extracted, self.docs, self.ontology, repair=True)
        self.assertTrue(result.checked[0].accepted)
        self.assertEqual(result.entities["kesari"], ("Kesari", "Company"))

    def test_type_tie_stays_quarantined(self) -> None:
        extracted = [
            _extraction("d1", {"Kesari": "Person"}, []),
            _extraction(
                "d2", {"Kesari": "Company", "Taleto": "Product"}, [["Kesari", "makes", "Taleto"]]
            ),
        ]
        result = validate(extracted, self.docs, self.ontology, repair=True)
        self.assertFalse(result.checked[0].accepted)


class RetrievalTests(unittest.TestCase):
    """Whole-document dense retrieval missed gold evidence in 15 of 18 answerable questions."""

    def setUp(self) -> None:
        docs = [
            Document("a", "Kesari employs Mirava. Melina leads the company Kesari."),
            Document("b", "Meluma does not lead Toreko. Meluma leads the company Corava."),
            Document("c", "The city of Davuma hosts the headquarters of the company Corava."),
            Document("d", "The country Selina contains the city Davuma. Toreko makes Loreko."),
        ]
        self.passages = split_sentences(docs)
        # Identical vectors make dense similarity uninformative, isolating lexical behaviour.
        self.retriever = SentenceRetriever(self.passages, [[1.0, 0.0]] * len(self.passages))

    def test_sentence_split(self) -> None:
        self.assertEqual(len(self.passages), 7)
        self.assertEqual(self.passages[1], Passage("a", "Melina leads the company Kesari."))

    def test_bm25_prefers_the_asked_relation(self) -> None:
        scores = self.retriever.bm25.scores("Who leads Kesari?")
        best = max(range(len(scores)), key=lambda i: scores[i])
        self.assertEqual(self.passages[best].text, "Melina leads the company Kesari.")

    def test_bridging_reaches_every_hop(self) -> None:
        hits = self.retriever.search(
            "In which country is the company led by Meluma headquartered?", [1.0, 0.0], k=4
        )
        self.assertTrue({"b", "c", "d"} <= {h.doc_id for h in hits})

    def test_negated_sentence_does_not_extend_frontier(self) -> None:
        hits = self.retriever.search(
            "Which product does Meluma's company make?", [1.0, 0.0], k=3, per_hop=2, hops=2
        )
        self.assertNotIn("Toreko makes Loreko.", [h.text for h in hits[:2]])


class AnswerAndPlanTests(unittest.TestCase):
    def test_parse_answer(self) -> None:
        self.assertEqual(parse_answer("Chain: a -> b\nAnswer: Selina."), "Selina.")
        self.assertEqual(parse_answer("**Answer:** I don't know"), "I don't know")
        self.assertEqual(parse_answer("Selina"), "Selina")
        self.assertEqual(parse_answer("Chain: x -> Answer: I don't know"), "I don't know")

    def test_path_direction_repair(self) -> None:
        ontology = Ontology.load()
        self.assertEqual(
            repair_path_direction(ontology, "Person", ["-leads", "-founded"]),
            ["leads", "-founded"],
        )
        self.assertEqual(repair_path_direction(ontology, "Person", ["leads"]), ["leads"])
        # worksFor then headquarteredIn cannot start from a company under any flip.
        self.assertIsNone(
            repair_path_direction(ontology, "Company", ["worksFor", "headquarteredIn"])
        )

    def test_planner_retry_after_type_error(self) -> None:
        class Sequence:
            def __init__(self, replies: list[str]) -> None:
                self.replies = replies
                self.users: list[str] = []

            def chat(self, model: str, system: str, user: str, **kwargs: Any) -> ChatResult:
                self.users.append(user)
                return ChatResult(self.replies[len(self.users) - 1], 1.0)

        class Graph:
            entities = {"pelora": ("Pelora", "Person")}

            def link(self, question: str) -> list[str]:
                return ["Pelora"]

        client = Sequence(
            [
                json.dumps({"entity": "Pelora", "path": ["makes", "-founded"]}),
                json.dumps({"entity": "Pelora", "path": ["leads", "-founded"]}),
            ]
        )
        plan = plan_query(
            "Who founded the company led by Pelora?", client, Ontology.load(), Graph()
        )  # type: ignore[arg-type]
        self.assertEqual(
            (plan.start, plan.path, plan.attempts), ("Pelora", ("leads", "-founded"), 2)
        )
        self.assertIn("Pelora is a Person", client.users[1])
        no_retry = plan_query(
            "Who founded the company led by Pelora?",
            Sequence(client.replies),
            Ontology.load(),
            Graph(),
            retry=False,
        )  # type: ignore[arg-type]
        self.assertIsNone(no_retry.start)


class HeldoutTests(unittest.TestCase):
    def test_heldout_is_unseen_deterministic_and_correct(self) -> None:
        data = generate(42)
        existing = {q["question"] for q in data["questions"]}
        heldout = generate_heldout(data, existing, 7)
        self.assertEqual(heldout, generate_heldout(data, existing, 7))
        self.assertEqual(len(heldout), 12)
        self.assertFalse(existing & {q["question"] for q in heldout})
        published = Path(__file__).resolve().parents[1] / "data" / "heldout" / "questions.jsonl"
        # The committed questions must match what the documented command regenerates.
        self.assertEqual(read_jsonl(published), heldout)
        facts = [Triple(t["subject"], t["predicate"], t["object"]) for t in data["triples"]]
        for q in heldout:
            answers, _ = follow(facts, q["start"], q["path"])
            self.assertEqual(answers, [q["answer"]] if q["answerable"] else [])


@unittest.skipUnless(importlib.util.find_spec("rdflib"), "needs rdflib")
class GraphOrderTests(unittest.TestCase):
    def test_edges_follow_path_order(self) -> None:
        from ontology_graph_rag.graph import RDFGraph

        ontology = Ontology.load()
        doc = Document("d1", "Zed leads Acme. Acme is based in Bry. Bry is in Ark.")
        extracted = _extraction(
            "d1",
            {"Zed": "Person", "Acme": "Company", "Bry": "City", "Ark": "Country"},
            [
                ["Bry", "locatedIn", "Ark"],
                ["Acme", "headquarteredIn", "Bry"],
                ["Zed", "leads", "Acme"],
            ],
        )
        graph = RDFGraph(validate([extracted], [doc], ontology), ontology)
        result = graph.query_path("Zed", ["leads", "headquarteredIn", "locatedIn"])
        self.assertEqual(
            [e.triple.predicate for e in result.edges], ["leads", "headquarteredIn", "locatedIn"]
        )
