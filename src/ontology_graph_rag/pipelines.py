"""Vector, graph and hybrid question answering with a shared final answer prompt."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal, Protocol

from ontology_graph_rag.extraction import ChatModel
from ontology_graph_rag.graph import PathResult
from ontology_graph_rag.models import REFUSAL, Edge, normalize
from ontology_graph_rag.ontology import Ontology
from ontology_graph_rag.retrieval import SentenceRetriever

PipelineName = Literal["vector", "graph", "hybrid"]
PIPELINES: tuple[PipelineName, ...] = ("vector", "graph", "hybrid")

# v1 asked for a bare name. With three separate facts in context, the 7B model often
# refused rather than chain them silently (it refused even with the full graph path).
# Writing the chain first makes each hop explicit; the strict refusal rule is kept.
ANSWER_PROMPT = (
    "Answer the question using only the provided context. A sentence saying that something "
    "is NOT true is never evidence for it.\n"
    "Start from the entity named in the question and follow one fact at a time until you "
    "reach the answer. Each fact must state the exact relationship the question asks about; "
    "a different relationship is not enough (who leads a company does not tell you who "
    "founded it).\n"
    "Use one fact per step of the question and stop as soon as the chain answers it: "
    "the answer is the last entity of the chain.\n"
    "Reply in exactly two lines:\n"
    "Chain: the facts you used, in order, separated by ' -> '\n"
    "Answer: the exact name of the answering entity, copied from the context\n"
    f"If any link of the chain is missing from the context, reply 'Answer: {REFUSAL}'."
)
# Not anchored to a line start: the model sometimes appends "-> Answer: X" to the chain.
_ANSWER_LABEL = re.compile(r"\**answer\**\s*:", re.IGNORECASE)


def parse_answer(text: str) -> str:
    """Take the text after the last 'Answer:' label; without one, keep the raw text.

    Keeping unlabeled output verbatim means it is scored as written, so a parser
    failure can never turn into a correct answer or a refusal.
    """
    labels = list(_ANSWER_LABEL.finditer(text))
    if not labels:
        return text.strip()
    tail = text[labels[-1].end() :].strip().splitlines()
    return tail[0].strip().strip("*\"' ") if tail else ""


def repair_path_direction(ontology: Ontology, start_type: str, path: list[str]) -> list[str] | None:
    """Flip the fewest step directions that make a path type-check, if exactly one does.

    The planner's commonest mistake was a correct relation in the wrong direction (for
    example -leads from a person). Like triple repair, this only uses ontology types,
    and an ambiguous fix (two equally small flips) is refused rather than guessed.
    """
    if ontology.check_path(start_type, path):
        return path
    for size in range(1, len(path) + 1):
        fixes = []
        for flips in combinations(range(len(path)), size):
            candidate = [
                (s[1:] if s.startswith("-") else f"-{s}") if i in flips else s
                for i, s in enumerate(path)
            ]
            if ontology.check_path(start_type, candidate):
                fixes.append(candidate)
        if fixes:
            return fixes[0] if len(fixes) == 1 else None
    return None


class GraphStore(Protocol):
    """Graph operations needed by retrieval, independent of the storage implementation."""

    entities: dict[str, tuple[str, str]]

    def link(self, question: str) -> list[str]:
        """Find entities mentioned in a question."""
        ...

    def query_path(self, start: str, path: list[str]) -> PathResult:
        """Traverse a directed relation path."""
        ...

    def neighborhood(self, names: list[str], limit: int = 8) -> tuple[Edge, ...]:
        """Return a bounded set of adjacent facts."""
        ...


@dataclass(frozen=True)
class QueryPlan:
    """LLM-predicted traversal; never populated from evaluation labels."""

    start: str | None
    path: tuple[str, ...]
    latency_s: float
    error: str | None = None
    attempts: int = 1


@dataclass
class Answer:
    """Per-question output and the evidence used to produce it."""

    answer: str
    latency_s: float
    evidence_doc_ids: list[str] = field(default_factory=list)
    context: str = ""
    error: str | None = None
    output_tokens: int = 0
    raw_output: str = ""


def plan_query(
    question: str,
    client: ChatModel,
    ontology: Ontology,
    graph: GraphStore,
    model: str = "qwen2.5:7b-instruct",
    retry: bool = True,
) -> QueryPlan:
    """Translate a question into an ontology path using only extracted entities.

    If the path does not type-check from the linked entity, a unique minimal direction
    flip is applied first; otherwise the planner gets one retry with the entity's
    extracted type and the steps that may start from it. In the first run, 2 of 24 plans
    did not type-check and those questions had no graph evidence at all.
    """
    steps = [s for name in ontology.relations for s in (name, f"-{name}")]
    system = (
        "Translate the question into a graph traversal. Relations (subject -> object):\n"
        f"{ontology.describe()}\n"
        "Start from the entity named in the question and move toward the entity that answers it. "
        "Use the relation name to travel from subject to object. Prefix the relation with a "
        "minus sign to travel backward from object to subject. "
        "Examples: worksFor goes from a Person to a Company; -worksFor goes from a Company "
        "to one of its employees.\n"
        "Examples:\n"
        'Which company does Ada work for? -> {"entity":"Ada","path":["worksFor"]}\n'
        'Who founded Acme? -> {"entity":"Acme","path":["-founded"]}\n'
        'Who leads Acme? -> {"entity":"Acme","path":["-leads"]}\n'
        'Which company makes Widget? -> {"entity":"Widget","path":["-makes"]}\n'
        "In which country is the company led by Ada headquartered? -> "
        '{"entity":"Ada","path":["leads","headquarteredIn","locatedIn"]}\n'
        "Which product is made by the company founded by Ada? -> "
        '{"entity":"Ada","path":["founded","makes"]}\n'
        'Return only JSON {"entity":"starting name","path":["relation",...]}. '
        "Use 1 to 3 steps starting from the entity named in the question. "
        "Include only the steps needed to answer the question, and make sure the type at the "
        "end of each step matches the type at the start of the next step."
    )
    schema = {
        "type": "object",
        "properties": {
            "entity": {"type": "string"},
            "path": {
                "type": "array",
                "items": {"type": "string", "enum": steps},
                "minItems": 1,
                "maxItems": 3,
            },
        },
        "required": ["entity", "path"],
        "additionalProperties": False,
    }
    linked = graph.link(question)
    elapsed = 0.0
    user = question
    path: list[str] = []
    attempt = 0
    for attempt in range(2 if retry else 1):
        start_time = time.perf_counter()
        response = client.chat(
            model,
            system,
            user,
            schema=schema,
            num_predict=96,
            cache_namespace="plan" if attempt == 0 else "plan-retry",
        )
        elapsed += response.latency_s if response.cached else time.perf_counter() - start_time
        if response.error:
            return QueryPlan(None, (), elapsed, response.error, attempt + 1)
        try:
            entity, path = _parse_plan(response.content)
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            return QueryPlan(None, (), elapsed, f"Invalid query plan: {exc}", attempt + 1)
        candidates = [name for name in linked if normalize(name) == normalize(entity)]
        if not candidates:
            # If the question names exactly one entity, that mention is a safer anchor
            # than a planner-generated name that may have been misspelled.
            candidates = linked if len(linked) == 1 else []
        for name in candidates:
            fixed = repair_path_direction(ontology, graph.entities[normalize(name)][1], path)
            if fixed is not None:
                return QueryPlan(name, tuple(fixed), elapsed, attempts=attempt + 1)
        if not candidates:
            break  # Nothing to anchor on: the entity is not in the graph, so retrying cannot help.
        anchor = candidates[0]
        kind = graph.entities[normalize(anchor)][1]
        valid = [s for s in steps if ontology.check_path(kind, [s])]
        user = (
            f"{question}\n\nYour previous path {json.dumps(path)} does not fit the ontology: "
            f"{anchor} is a {kind}, and each step must start from the type the previous step "
            f"ends at. Steps that can start from a {kind}: {', '.join(valid)}. "
            "Return a corrected path."
        )
    return QueryPlan(None, tuple(path), elapsed, attempts=attempt + 1)


def _parse_plan(content: str) -> tuple[str, list[str]]:
    """Validate the planner JSON shape; the schema constrains decoding but not cached text."""
    data = json.loads(content)
    if not isinstance(data, dict):
        raise ValueError("Plan is not an object")
    path = data["path"]
    entity = data["entity"]
    if (
        not isinstance(entity, str)
        or not isinstance(path, list)
        or not all(isinstance(step, str) for step in path)
    ):
        raise ValueError("Invalid plan fields")
    return entity, path


def _graph_context(edges: tuple[Edge, ...]) -> str:
    """Render triples in path order with source IDs so graph evidence reads as a chain."""
    return "\n".join(
        f"{e.triple.subject} | {e.triple.predicate} | {e.triple.object} [{','.join(e.doc_ids)}]"
        for e in edges
    )


class Pipelines:
    """Three retrievers sharing the same corpus, answer model and refusal instructions."""

    def __init__(
        self,
        client: ChatModel,
        ontology: Ontology,
        retriever: SentenceRetriever,
        graph: GraphStore,
        model: str = "qwen2.5:7b-instruct",
        top_k: int = 8,
    ) -> None:
        self.client = client
        self.ontology = ontology
        self.retriever = retriever
        self.graph = graph
        self.model = model
        self.top_k = top_k

    def answer(
        self,
        pipeline: PipelineName,
        question: str,
        *,
        query_vector: list[float] | None = None,
        plan: QueryPlan | None = None,
    ) -> Answer:
        """Answer from precomputed query embeddings and, for graph methods, a shared plan.

        Benchmark callers must add recorded embedding and planning latency to this value.
        Gold answers, gold paths and gold document IDs are not inputs.

        Graph answers come straight from the SPARQL result when the planned path is
        complete and ends at exactly one entity: the query already is the answer, and in
        the first run the extra LLM step refused 2 of the 7 questions whose complete
        path was in the graph. Hybrid still hands everything to the LLM, so it can
        fall back to sentences when the graph is incomplete.
        """
        start_time = time.perf_counter()
        parts: list[str] = []
        evidence: list[str] = []

        if pipeline in {"graph", "hybrid"}:
            if plan is None:
                raise ValueError(f"{pipeline} requires a query plan")
            result: PathResult | None = None
            edges: tuple[Edge, ...] = ()
            if plan.start is not None:
                result = self.graph.query_path(plan.start, list(plan.path))
                if pipeline == "hybrid" or result.complete:
                    edges = result.edges
            elif pipeline == "hybrid":
                edges = self.graph.neighborhood(self.graph.link(question))
            for edge in edges:
                evidence.extend(edge.doc_ids)
            if edges:
                parts.append("Graph facts:\n" + _graph_context(edges))
            if result is not None and result.complete and pipeline == "hybrid":
                parts.append(
                    f"Graph query {plan.start} -> {' -> '.join(plan.path)} returned: "
                    + ", ".join(result.endpoints)
                )
            if (
                pipeline == "graph"
                and result is not None
                and result.complete
                and len(result.endpoints) == 1
            ):
                return Answer(
                    answer=result.endpoints[0],
                    latency_s=time.perf_counter() - start_time,
                    evidence_doc_ids=list(dict.fromkeys(evidence)),
                    context="\n\n".join(parts),
                    error=plan.error,
                )

        if pipeline in {"vector", "hybrid"}:
            if query_vector is None:
                raise ValueError(f"{pipeline} requires a query embedding")
            passages = self.retriever.search(question, query_vector, k=self.top_k)
            if passages:
                parts.append("Documents:\n" + "\n".join(f"[{p.doc_id}] {p.text}" for p in passages))
                evidence.extend(p.doc_id for p in passages)

        context = "\n\n".join(parts)
        evidence = list(dict.fromkeys(evidence))
        if not context:
            plan_error = plan.error if pipeline == "graph" and plan is not None else None
            return Answer(
                "" if plan_error else REFUSAL,
                time.perf_counter() - start_time,
                error=plan_error,
            )

        response = self.client.chat(
            self.model,
            ANSWER_PROMPT,
            f"Context:\n{context}\n\nQuestion: {question}",
            num_predict=128,
            cache_namespace=f"answer-v2:{pipeline}",
        )
        elapsed = time.perf_counter() - start_time
        if response.cached:
            # Substitute the original inference time rather than reporting cache speed.
            elapsed += response.latency_s
        error = response.error
        if error is None and plan is not None and pipeline in {"graph", "hybrid"}:
            error = plan.error if pipeline == "graph" else None
        return Answer(
            answer=parse_answer(response.content) if response.error is None else "",
            latency_s=elapsed,
            evidence_doc_ids=evidence,
            context=context,
            error=error,
            output_tokens=response.output_tokens,
            raw_output=response.content,
        )
