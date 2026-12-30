"""Verify that generated labels are deterministic, complete and genuinely multi-hop."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from ontology_graph_rag.dataset import follow, generate, load_documents, save_dataset
from ontology_graph_rag.models import Triple, contains_name
from ontology_graph_rag.ontology import Ontology


class DatasetTests(unittest.TestCase):
    def test_determinism_and_size(self) -> None:
        data = generate(42)
        self.assertEqual(data, generate(42))
        self.assertNotEqual(data, generate(43))
        self.assertEqual(len(data["documents"]), 15)
        self.assertEqual(len(data["triples"]), 60)
        self.assertEqual(
            Counter(q["category"] for q in data["questions"]),
            {"1-hop": 4, "2-hop": 7, "3-hop": 7, "unanswerable": 6},
        )

    def test_gold_across_seeds(self) -> None:
        ontology = Ontology.load()
        for seed in range(5):
            with self.subTest(seed=seed):
                data = generate(seed)
                facts = [Triple(t["subject"], t["predicate"], t["object"]) for t in data["triples"]]
                docs = {d["doc_id"]: d["text"] for d in data["documents"]}
                locations = {}
                for fact, raw in zip(facts, data["triples"], strict=True):
                    self.assertEqual(
                        ontology.check_triple(
                            fact, {k.casefold(): v for k, v in data["entities"].items()}
                        ),
                        [],
                    )
                    locations[fact] = raw["doc_id"]
                    self.assertTrue(contains_name(docs[raw["doc_id"]], fact.subject))
                    self.assertTrue(contains_name(docs[raw["doc_id"]], fact.object))
                for q in data["questions"]:
                    answers, support = follow(facts, q["start"], q["path"])
                    if q["answerable"]:
                        self.assertEqual(answers, [q["answer"]])
                        self.assertEqual(len(set(locations[t] for t in support)), q["hops"])
                        self.assertEqual(
                            set(q["evidence_doc_ids"]), {locations[t] for t in support}
                        )
                    else:
                        self.assertEqual(answers, [])
                        self.assertIsNone(q["answer"])

    def test_public_documents_exclude_gold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            data = generate()
            save_dataset(data, output)
            self.assertEqual(len(load_documents(output)), 15)
            first = json.loads((output / "documents.jsonl").read_text().splitlines()[0])
            self.assertEqual(set(first), {"doc_id", "text"})
