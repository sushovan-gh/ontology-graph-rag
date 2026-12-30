"""Exercise retrieval and question planning with fake stores and model responses."""

import json
import unittest
from typing import Any

from ontology_graph_rag.graph import PathResult
from ontology_graph_rag.models import REFUSAL, Edge, Triple, contains_name
from ontology_graph_rag.ollama import ChatResult
from ontology_graph_rag.ontology import Ontology
from ontology_graph_rag.pipelines import Pipelines, plan_query
from ontology_graph_rag.retrieval import Passage, SentenceRetriever


class FakeClient:
    """Return predetermined responses and remember prompts for leakage checks."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.prompts: list[str] = []

    def chat(self, model: str, system: str, user: str, **kwargs: Any) -> ChatResult:
        self.prompts.append(user)
        return ChatResult(self.content, 1.0)


class FakeGraph:
    """Provide a one-edge graph without requiring the optional RDF dependency."""

    def __init__(self) -> None:
        self.entities = {"anna": ("Anna", "Person"), "brenta": ("Brenta", "Company")}
        self.edge = Edge(Triple("Anna", "leads", "Brenta"), ("d1",))

    def link(self, question: str) -> list[str]:
        return [name for name, _ in self.entities.values() if contains_name(question, name)]

    def query_path(self, start: str, path: list[str]) -> PathResult:
        return PathResult((self.edge,), ("Brenta",), True)

    def neighborhood(self, names: list[str], limit: int = 8) -> tuple[Edge, ...]:
        return (self.edge,) if names else ()


class PipelineTests(unittest.TestCase):
    def test_three_pipelines(self) -> None:
        client = FakeClient(json.dumps({"entity": "Anna", "path": ["leads"]}))
        graph = FakeGraph()
        ontology = Ontology.load()
        index = SentenceRetriever(
            [Passage("d2", "Unrelated text."), Passage("d1", "Anna leads Brenta.")],
            [[0.0, 1.0], [1.0, 0.0]],
        )
        self.assertEqual(index.search("Anna?", [1.0, 0.0], k=1)[0].doc_id, "d1")
        question = "Which company does Anna lead?"
        plan = plan_query(question, client, ontology, graph)
        self.assertEqual(plan.start, "Anna")
        pipelines = Pipelines(client, ontology, index, graph)  # type: ignore[arg-type]
        client.content = "Chain: Anna leads Brenta\nAnswer: Brenta"
        vector = pipelines.answer("vector", question, query_vector=[1.0, 0.0])
        calls = len(client.prompts)
        graph_answer = pipelines.answer("graph", question, plan=plan)
        # A complete single-endpoint SPARQL path is the answer; no LLM call is needed.
        self.assertEqual(len(client.prompts), calls)
        hybrid = pipelines.answer("hybrid", question, query_vector=[1.0, 0.0], plan=plan)
        self.assertEqual((vector.answer, graph_answer.answer, hybrid.answer), ("Brenta",) * 3)
        self.assertIn("Documents:", vector.context)
        self.assertNotIn("Graph facts:", vector.context)
        self.assertIn("Graph facts:", graph_answer.context)
        self.assertNotIn("Documents:", graph_answer.context)
        self.assertIn("Graph facts:", hybrid.context)
        self.assertIn("returned: Brenta", hybrid.context)
        self.assertIn("Documents:", hybrid.context)

        client.content = json.dumps({"entity": "Zed", "path": ["leads"]})
        missing = plan_query("Which company does Zed lead?", client, ontology, graph)
        calls = len(client.prompts)
        refused = pipelines.answer("graph", "Which company does Zed lead?", plan=missing)
        self.assertEqual(refused.answer, REFUSAL)
        self.assertEqual(len(client.prompts), calls)

    def test_invalid_vectors(self) -> None:
        with self.assertRaises(ValueError):
            SentenceRetriever([Passage("d1", "text")], [[0.0, 0.0]])
