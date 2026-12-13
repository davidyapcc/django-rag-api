"""Rerankers: a second model scores each retrieved Chunk against the question (ADR 0012).

A reranker only orders Chunks that already passed a retrieval gate; it never adds one and never
decides relevance. `FakeReranker` is deterministic and offline, for tests and the eval.
`CloudflareReranker` is the real one. RERANK_PROVIDER picks either; empty means no reranking.
"""

from __future__ import annotations

import http.client
import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Any, Protocol

from django.conf import settings

from .providers import ProviderError, _tokens
from .tracing import llm_call, set_attributes

logger = logging.getLogger(__name__)

# One rerank call sits between retrieval and the answer, so it must not hold a question for long.
TIMEOUT_SECONDS = 10


@dataclass(frozen=True)
class RerankResult:
    # One score per text, in the order the texts were given; higher is more relevant. None means
    # the reranker returned no score for that text.
    scores: list[float | None]
    cost_usd: Decimal = Decimal(0)

    def order(self) -> list[int]:
        """Indexes of the texts, best first. Equal scores keep the order they came in, and texts
        without a score follow the scored ones, also in the order they came in."""

        def key(index: int) -> tuple[bool, float, int]:
            score = self.scores[index]
            return (score is None, -(score or 0.0), index)

        return sorted(range(len(self.scores)), key=key)


class Reranker(Protocol):
    name: str

    def rerank(self, question: str, texts: list[str]) -> RerankResult:
        """Score every text against the question. Raises ProviderError when the call fails or its
        response is unusable; the caller then keeps the order it already had."""
        ...


class FakeReranker:
    """Scores a text by the share of the question's words it contains. Lexical, like
    `FakeProvider`'s embeddings: enough to exercise reranking end to end without a network call."""

    name = "fake"

    def rerank(self, question: str, texts: list[str]) -> RerankResult:
        wanted = set(_tokens(question))
        scores: list[float | None] = [
            len(wanted & set(_tokens(text))) / len(wanted) if wanted else 0.0 for text in texts
        ]
        return RerankResult(scores)


class CloudflareReranker:
    """A cross-encoder on Cloudflare Workers AI, on the account that EMBEDDING_PROVIDER=cloudflare
    already uses (ADR 0010). The model has no OpenAI-compatible endpoint, so this posts to the
    model's own `/ai/run/` address."""

    name = "cloudflare"

    def __init__(self) -> None:
        if not (settings.CLOUDFLARE_ACCOUNT_ID and settings.CLOUDFLARE_API_TOKEN):
            raise ProviderError("CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set", transient=False)
        self.model = settings.CLOUDFLARE_RERANK_MODEL
        self.url = (
            f"https://api.cloudflare.com/client/v4/accounts/{settings.CLOUDFLARE_ACCOUNT_ID}"
            f"/ai/run/{self.model}"
        )
        self.token = settings.CLOUDFLARE_API_TOKEN

    def rerank(self, question: str, texts: list[str]) -> RerankResult:
        # `top_k` is how many results come back: ask for all of them, so every text gets a score.
        body = {"query": question, "contexts": [{"text": text} for text in texts], "top_k": len(texts)}
        # S310 guards against file: and custom schemes; this address is built above and is https.
        request = urllib.request.Request(  # noqa: S310
            self.url,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
            method="POST",
        )
        with llm_call("rerank", self.name, self.model) as span:
            try:
                with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310
                    payload = json.load(response)
            except urllib.error.HTTPError as exc:
                # Never the body or the message: either can echo the question or a Chunk.
                logger.warning("cloudflare rerank failed status=%s", exc.code)
                transient = exc.code in (408, 409) or exc.code >= 500
                raise ProviderError("rerank failed", transient=transient) from exc
            except (OSError, http.client.HTTPException, ValueError) as exc:
                # No connection, a timeout, a reply cut short, or a body that is not JSON.
                logger.warning("cloudflare rerank failed error=%s", type(exc).__name__)
                raise ProviderError("rerank failed") from exc
            scores = _scores(payload, len(texts))
            set_attributes(
                span,
                rerank__candidate_count=len(texts),
                rerank__scored_count=sum(score is not None for score in scores),
            )
        # shortcut: the response carries no usage, so a call counts as USD 0 (free on the daily
        # allocation, like the embeddings); estimate tokens here if a paid Workers plan must count
        # against the Demo budget.
        return RerankResult(scores)


def _scores(payload: Any, count: int) -> list[float | None]:
    """Read Cloudflare's reply, `{"result": {"response": [{"id": <index>, "score": <number>}]}}`,
    into one score per text. A reply that scores nothing, or names a text that was not sent, is
    unusable. A text the reply leaves out gets no score."""
    try:
        rows = payload["result"]["response"]
        scores: list[float | None] = [None] * count
        for row in rows:
            index, score = row["id"], row["score"]
            if type(index) is not int or not 0 <= index < count:
                raise ValueError("id outside the request")
            scores[index] = float(score)
    except (KeyError, TypeError, ValueError) as exc:
        logger.warning("cloudflare rerank unusable error=%s", type(exc).__name__)
        raise ProviderError("rerank response is unusable", transient=False) from exc
    if count and all(score is None for score in scores):
        logger.warning("cloudflare rerank unusable error=no_scores")
        raise ProviderError("rerank response is unusable", transient=False)
    return scores


@lru_cache(maxsize=1)
def _build(name: str) -> Reranker | None:
    if not name:
        return None
    if name == "fake":
        return FakeReranker()
    if name == "cloudflare":
        return CloudflareReranker()
    raise ProviderError(f"unknown RERANK_PROVIDER: {name}", transient=False)


def get_reranker() -> Reranker | None:
    """The configured reranker, or None when RERANK_PROVIDER is empty."""
    try:
        return _build(settings.RERANK_PROVIDER)
    except ProviderError as exc:
        # These messages name a setting; they hold no content.
        logger.error("reranker setup failed: %s", exc)
        raise
