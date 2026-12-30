"""Extract entities and relations locally using ontology-constrained JSON output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from ontology_graph_rag.models import Document
from ontology_graph_rag.ollama import ChatResult
from ontology_graph_rag.ontology import Extraction, Ontology, parse_extraction


class ChatModel(Protocol):
    """Allow offline tests to substitute recorded or fake model responses."""

    def chat(
        self,
        model: str,
        system: str,
        user: str,
        *,
        schema: dict[str, Any] | None = None,
        num_predict: int = 64,
        num_ctx: int = 4096,
        cache_namespace: str = "",
    ) -> ChatResult:
        """Return one model response."""
        ...


@dataclass(frozen=True)
class ExtractionRun:
    """Retain the raw response alongside parsed data for auditing and error analysis."""

    extraction: Extraction
    response: ChatResult


def extraction_prompt(ontology: Ontology) -> str:
    """Build one shared prompt so schema and prompt-only runs differ only in decoding."""
    return (
        "Extract all explicitly stated facts and entities from the document. "
        "Ignore negated, uncertain, or hypothetical statements. Do not infer facts.\n"
        f"Entity types: {', '.join(ontology.entity_types)}.\n"
        f"Relations (subject -> object):\n{ontology.describe()}\n"
        'Return only JSON: {"entities":[{"name":"Name","type":"Person"}],'
        '"triples":[["Subject","predicate","Object"]]}. '
        "Use names exactly as written. Include every named entity, and write each triple "
        "in the direction defined by its relation."
    )


def extract(
    document: Document,
    client: ChatModel,
    ontology: Ontology,
    model: str = "qwen2.5:7b-instruct",
    constrained: bool = True,
) -> ExtractionRun:
    """Extract one document; infrastructure errors are recorded rather than hidden."""
    response = client.chat(
        model,
        extraction_prompt(ontology),
        document.text,
        schema=ontology.extraction_schema() if constrained else None,
        num_predict=512,
        cache_namespace=f"extract:{document.doc_id}:{'schema' if constrained else 'prompt'}",
    )
    if response.error is not None:
        parsed = Extraction(document.doc_id, (), (), parse_ok=False)
    else:
        parsed = parse_extraction(document.doc_id, response.content)
    return ExtractionRun(parsed, response)
