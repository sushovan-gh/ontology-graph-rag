"""Check ontology validation, scoring and local-only client restrictions."""

import importlib.util
import json
import unittest
from pathlib import Path

from ontology_graph_rag.metrics import extraction_metrics, score_answer, summarize_answers
from ontology_graph_rag.models import REFUSAL, Document, Triple
from ontology_graph_rag.ollama import OllamaClient
from ontology_graph_rag.ontology import Ontology, parse_extraction, validate


class ValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ontology = Ontology.load()
        self.doc = Document("d1", "Anna leads Brenta. Brenta has its headquarters in Cerya.")
        self.entities = [
            {"name": "Anna", "type": "Person"},
            {"name": "Brenta", "type": "Company"},
            {"name": "Cerya", "type": "City"},
        ]

    def extract(self, triples: list[object]):  # type: ignore[no-untyped-def]
        return parse_extraction("d1", json.dumps({"entities": self.entities, "triples": triples}))

    def test_domain_range_and_grounding(self) -> None:
        extracted = self.extract(
            [
                ["Anna", "leads", "Brenta"],
                ["Brenta", "leads", "Anna"],
                ["Anna", "knows", "Brenta"],
                ["Anna", "leads", "Invented"],
                ["broken"],
            ]
        )
        result = validate([extracted], [self.doc], self.ontology)
        self.assertEqual([c.accepted for c in result.checked], [True, False, False, False])
        metrics = extraction_metrics(result, [("d1", Triple("Anna", "leads", "Brenta"))])
        self.assertEqual(metrics["before_triples"], 5)
        self.assertEqual(metrics["before_violations"], 4)
        self.assertEqual(metrics["violation_rate_after"], 0)
        self.assertEqual(metrics["after"]["precision"], 1)

    def test_functional_conflicts_are_quarantined(self) -> None:
        second = Document("d2", "Brenta has its headquarters in Dorin. Brenta is a company.")
        first = self.extract([["Brenta", "headquarteredIn", "Cerya"]])
        other = parse_extraction(
            "d2",
            json.dumps(
                {
                    "entities": [
                        {"name": "Brenta", "type": "Company"},
                        {"name": "Dorin", "type": "City"},
                    ],
                    "triples": [["Brenta", "headquarteredIn", "Dorin"]],
                }
            ),
        )
        result = validate([first, other], [self.doc, second], self.ontology)
        self.assertFalse(any(c.accepted for c in result.checked))
        self.assertTrue(
            all(
                any(e.startswith("functional_conflict") for e in c.ontology_errors)
                for c in result.checked
            )
        )

    def test_conflicting_entity_types(self) -> None:
        first = self.extract([["Anna", "leads", "Brenta"]])
        second = parse_extraction(
            "d1", json.dumps({"entities": [{"name": "Anna", "type": "Company"}], "triples": []})
        )
        result = validate([first, second], [self.doc], self.ontology)
        self.assertFalse(result.checked[0].accepted)

    def test_inheritance_paths_and_export(self) -> None:
        self.assertTrue(self.ontology.is_a("City", "Location"))
        self.assertTrue(
            self.ontology.check_path("Person", ["leads", "headquarteredIn", "locatedIn"])
        )
        self.assertFalse(self.ontology.check_path("Person", ["locatedIn"]))
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(
            (root / "ontology/company.owl.ttl").read_text(encoding="utf-8"),
            self.ontology.to_turtle(),
        )

    def test_bad_json_and_remote_endpoint(self) -> None:
        self.assertFalse(parse_extraction("d1", "not json").parse_ok)
        with self.assertRaises(ValueError):
            OllamaClient("https://api.example.com")

    def test_scoring_does_not_reward_errors_or_partial_matches(self) -> None:
        answerable = {"answerable": True, "answer": "Anna", "hops": 2}
        unknown = {"answerable": False, "answer": None, "hops": 2}
        self.assertTrue(score_answer(answerable, " anna. ")["correct"])
        self.assertFalse(score_answer(answerable, "Anna or Brenta")["correct"])
        self.assertTrue(score_answer(unknown, REFUSAL)["correct"])
        self.assertTrue(score_answer(unknown, "Brenta")["hallucinated"])
        failure = score_answer(unknown, "", "timeout")
        self.assertFalse(failure["correct"])
        rows = [
            {**answerable, **score_answer(answerable, "Anna"), "latency_s": 2},
            {**unknown, **failure, "latency_s": 4},
        ]
        summary = summarize_answers(rows)
        self.assertEqual(summary["answer_accuracy"], 0.5)
        self.assertEqual(summary["refusal_accuracy"], 0)
        self.assertEqual(summary["error_count"], 1)

    @unittest.skipUnless(importlib.util.find_spec("rdflib"), "RDFlib is installed in phase 2")
    def test_rdf_sparql_forward_and_inverse(self) -> None:
        from ontology_graph_rag.graph import RDFGraph

        extracted = self.extract(
            [
                ["Anna", "leads", "Brenta"],
                ["Brenta", "headquarteredIn", "Cerya"],
            ]
        )
        graph = RDFGraph(validate([extracted], [self.doc], self.ontology), self.ontology)
        self.assertEqual(graph.link("What about Anna?"), ["Anna"])
        self.assertEqual(
            graph.query_path("Anna", ["leads", "headquarteredIn"]).endpoints, ("Cerya",)
        )
        self.assertEqual(graph.query_path("Brenta", ["-leads"]).endpoints, ("Anna",))
        self.assertFalse(graph.query_path("Brenta", ["-founded"]).complete)

    def test_rdf_sparql_three_hops_and_partial_path(self) -> None:
        from ontology_graph_rag.graph import RDFGraph

        extracted = parse_extraction(
            "d1",
            json.dumps(
                {
                    "entities": [*self.entities, {"name": "Dorvia", "type": "Country"}],
                    "triples": [
                        ["Anna", "leads", "Brenta"],
                        ["Brenta", "headquarteredIn", "Cerya"],
                        ["Cerya", "locatedIn", "Dorvia"],
                    ],
                }
            ),
        )
        doc = Document("d1", self.doc.text + " Cerya is in Dorvia.")
        graph = RDFGraph(validate([extracted], [doc], self.ontology), self.ontology)
        result = graph.query_path("Cerya", ["-headquarteredIn", "-leads"])
        self.assertEqual(result.endpoints, ("Anna",))
        forward = graph.query_path("Anna", ["leads", "headquarteredIn", "locatedIn"])
        self.assertEqual(forward.endpoints, ("Dorvia",))
        self.assertTrue(forward.complete)
        partial = graph.query_path("Cerya", ["-headquarteredIn", "-founded"])
        self.assertFalse(partial.complete)
        self.assertEqual(len(partial.edges), 1)

    def test_extraction_schema_uses_supported_array_constraints(self) -> None:
        triple = self.ontology.extraction_schema()["properties"]["triples"]["items"]
        self.assertNotIn(False, triple.values())
        self.assertEqual((triple["minItems"], triple["maxItems"]), (3, 3))
        self.assertEqual(triple["prefixItems"][1]["enum"], list(self.ontology.relations))
