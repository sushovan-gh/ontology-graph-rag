"""Loopback-only Ollama client with resumable checkpoints and no fallback service."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ontology_graph_rag.models import write_json


@dataclass(frozen=True)
class ChatResult:
    """Keep model output and original timings, including recorded failures."""

    content: str
    latency_s: float
    prompt_tokens: int = 0
    output_tokens: int = 0
    done_reason: str = ""
    error: str | None = None
    cached: bool = False


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Prevent a local endpoint from redirecting corpus text to another service."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


class OllamaClient:
    """Call local Ollama only, using the standard library to keep the core portable."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        cache_dir: Path | None = None,
        timeout_s: float = 900.0,
        cache_only_prefixes: tuple[str, ...] = (),
    ) -> None:
        parsed = urlparse(base_url)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Only a local loopback Ollama HTTP endpoint is allowed")
        self.base_url = base_url.rstrip("/")
        self.cache_dir = cache_dir
        self.timeout_s = timeout_s
        # Namespaces that must come from cache, e.g. extraction in a QA-only rerun, so a
        # missing file fails fast instead of silently spending 45 CPU minutes re-extracting.
        self.cache_only_prefixes = cache_only_prefixes
        # Ignore proxy environment variables so local prompts never leave the machine.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        self.calls: list[ChatResult] = []

    def _post(self, endpoint: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Send a JSON request; caller decides how to record transport failures."""
        request = urllib.request.Request(
            self.base_url + endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            # Ollama puts the actual reason, such as an unsupported schema, in the body.
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise urllib.error.HTTPError(
                exc.url,
                exc.code,
                f"{exc.reason}: {detail}" if detail else str(exc.reason),
                exc.headers,
                None,
            ) from exc
        if not isinstance(data, dict):
            raise ValueError("Ollama returned a non-object response")
        return data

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
        """Run deterministic chat, resuming successful calls with identical inputs.

        The namespace keeps independently measured pipelines from sharing answer calls.
        """
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {
                "temperature": 0.0,
                "seed": 42,
                "num_predict": num_predict,
                "num_ctx": num_ctx,
            },
        }
        if schema is not None:
            payload["format"] = schema
        key = hashlib.sha256(
            json.dumps([cache_namespace, payload], sort_keys=True).encode("utf-8")
        ).hexdigest()
        path = self.cache_dir / f"{key}.json" if self.cache_dir is not None else None
        if path is not None and path.exists():
            result = replace(
                ChatResult(**json.loads(path.read_text(encoding="utf-8"))), cached=True
            )
            self.calls.append(result)
            return result

        if cache_namespace.startswith(self.cache_only_prefixes) and self.cache_only_prefixes:
            result = ChatResult("", 0.0, done_reason="error", error="Cache miss in cache-only mode")
            self.calls.append(result)
            return result

        start = time.perf_counter()
        try:
            data = self._post("/api/chat", payload)
            content = data["message"]["content"]
            if not isinstance(content, str):
                raise ValueError("Ollama message content is not text")
            result = ChatResult(
                content=content.strip(),
                latency_s=time.perf_counter() - start,
                prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
                output_tokens=int(data.get("eval_count", 0) or 0),
                done_reason=str(data.get("done_reason", "")),
            )
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            result = ChatResult(
                content="",
                latency_s=time.perf_counter() - start,
                done_reason="error",
                error=f"{type(exc).__name__}: {exc}",
            )
        # Failed calls remain retryable on the next invocation.
        if path is not None and result.error is None:
            write_json(path, asdict(result))
        self.calls.append(result)
        return result

    def embed(self, texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
        """Embed in batches to reduce model swaps and HTTP overhead."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), 16):
            batch = texts[start : start + 16]
            data = self._post("/api/embed", {"model": model, "input": batch})
            embeddings = data.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                raise ValueError("Ollama returned an unexpected number of embeddings")
            vectors.extend([[float(v) for v in vector] for vector in embeddings])
        return vectors
