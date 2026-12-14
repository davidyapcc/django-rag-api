"""Retrieval-augmented answering."""

import logging
import time
from dataclasses import dataclass
from decimal import Decimal
from typing import cast

from django.conf import settings
from django.db import connection
from pgvector.django import CosineDistance

from apps.core import budget
from apps.documents.models import Chunk, Document
from rag.pricing import embedding_cost
from rag.providers import LLMProvider, ProviderError, get_provider
from rag.rerank import get_reranker
from rag.tracing import set_attributes, stage
from rag.types import AnswerResult, ContextChunk, EarlierQuery, RewriteResult, Usage

from .models import Query

logger = logging.getLogger(__name__)

NO_ANSWER = "I don't know based on the uploaded documents."

# How many Queries of a Follow-up chain the rewrite sees: the predecessor and up to 2 of its own.
FOLLOW_UP_HISTORY_LENGTH = 3


class PredecessorNotFoundError(Exception):
    """The named predecessor does not exist or belongs to another Owner (indistinguishable on purpose)."""


class DocumentNotReadyError(Exception):
    """At least one named Document of the Owner is not ready yet."""


RRF_K = 60  # the usual reciprocal rank fusion constant; only orders candidates, never gates them

# Full-text gate: the share of the question's lexemes (english stems, stopwords dropped) that a
# Chunk contains. Postgres ranks have no IDF, so a share separates "names the rare term the
# question is about" from "shares one common word" where ts_rank_cd cannot (ADR 0004).
_TEXT_GATE_SQL = """
WITH q AS (
    SELECT lex, (SELECT string_agg(quote_literal(l), ' | ')::tsquery FROM unnest(lex) l) AS any_term
    FROM (SELECT tsvector_to_array(to_tsvector('english', %(question)s)) AS lex) t
    WHERE cardinality(lex) > 0
), matches AS (
    SELECT c.id,
           (SELECT count(*) FROM unnest(q.lex) l WHERE c.search @@ quote_literal(l)::tsquery)::float
               / cardinality(q.lex) AS coverage,
           ts_rank_cd(c.search, q.any_term) AS rank
    FROM documents_chunk c, q
    WHERE c.owner_id = %(owner_id)s
      AND (%(document_ids)s::bigint[] IS NULL OR c.document_id = ANY(%(document_ids)s::bigint[]))
      AND c.search @@ q.any_term
)
SELECT id, coverage FROM matches
WHERE coverage >= %(min_coverage)s
ORDER BY coverage DESC, rank DESC, id
LIMIT %(top_k)s
"""


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float  # reciprocal rank fusion; higher is better
    distance: float | None  # set when the Chunk passed the vector gate
    text_coverage: float | None  # set when the Chunk passed the full-text gate


@dataclass(frozen=True)
class Retrieval:
    """What `search` found: the Chunks in their final order, and what ordering them cost."""

    hits: list[RetrievedChunk]
    reranked: bool = False
    rerank_cost_usd: Decimal = Decimal(0)
    # A reranker was set and could not be used, so `hits` are in the fused order. Neither flag is
    # set when there was nothing to order (fewer than two candidates).
    rerank_failed: bool = False


def _vector_gate(owner, question_vector, top_k, max_distance, document_ids) -> list[tuple[int, float]]:
    qs = Chunk.objects.filter(owner=owner, embedding__isnull=False)
    if document_ids:
        qs = qs.filter(document_id__in=document_ids)
    rows = (
        qs.annotate(distance=CosineDistance("embedding", question_vector))
        .order_by("distance")
        .values_list("id", "distance")[:top_k]
    )
    return [(pk, float(d)) for pk, d in rows if d <= max_distance]


def _text_gate(owner, question, top_k, min_coverage, document_ids) -> list[tuple[int, float]]:
    params = {
        "question": question,
        "owner_id": owner.pk,
        "document_ids": list(document_ids) if document_ids else None,
        "min_coverage": min_coverage,
        "top_k": top_k,
    }
    with connection.cursor() as cursor:
        cursor.execute(_TEXT_GATE_SQL, params)
        return [(pk, float(coverage)) for pk, coverage in cursor.fetchall()]


def retrieve(
    owner,
    question: str,
    question_vector: list[float] | None,
    top_k: int,
    max_distance: float,
    document_ids: list[int] | None = None,
) -> list[RetrievedChunk]:
    """Hybrid retrieval. A Chunk is a candidate if it passes either gate: vector distance within
    the provider's max_distance, or full-text coverage of the question at or above
    RAG_MIN_TEXT_COVERAGE. Both gates scope by Owner in their own SQL. Candidates are ordered by
    reciprocal rank fusion; no candidates means the caller Abstains. Without a question vector
    (the embedding call failed) only the full-text gate runs."""
    vector = (
        _vector_gate(owner, question_vector, top_k, max_distance, document_ids) if question_vector else []
    )
    text = _text_gate(owner, question, top_k, settings.RAG_MIN_TEXT_COVERAGE, document_ids)

    scores: dict[int, float] = {}
    for ranked in (vector, text):
        for rank, (pk, _) in enumerate(ranked, start=1):
            scores[pk] = scores.get(pk, 0.0) + 1.0 / (RRF_K + rank)
    best = sorted(scores, key=lambda pk: (-scores[pk], pk))[:top_k]
    chunks = Chunk.objects.filter(owner=owner).select_related("document").in_bulk(best)
    distances, coverages = dict(vector), dict(text)
    return [
        RetrievedChunk(chunks[pk], scores[pk], distances.get(pk), coverages.get(pk))
        for pk in best
        if pk in chunks
    ]


def search(
    owner,
    question: str,
    question_vector: list[float] | None,
    top_k: int,
    max_distance: float,
    document_ids: list[int] | None = None,
) -> Retrieval:
    """`retrieve`, then the reranker when RERANK_PROVIDER names one (ADR 0012). `/ask` and the
    agent's search both come through here.

    With a reranker, `retrieve` returns up to RERANK_CANDIDATES Chunks instead of `top_k`, the
    reranker scores each against the question, and the best `top_k` by that score are kept. The
    gates still decide what is relevant: a reranker never adds a Chunk, and no candidates still
    means the caller Abstains. If the reranker is misconfigured or its call fails, the fused order
    stands, so reranking can slow a question down but never fail it.

    The caller has already called `budget.ensure_available`; it records `rerank_cost_usd` with the
    rest of what the question cost."""
    try:
        reranker = get_reranker()
    except ProviderError:  # logged where it was raised
        hits = retrieve(owner, question, question_vector, top_k, max_distance, document_ids)
        return Retrieval(hits, rerank_failed=True)
    if reranker is None:
        return Retrieval(retrieve(owner, question, question_vector, top_k, max_distance, document_ids))

    pool_size = max(top_k, settings.RERANK_CANDIDATES)
    pool = retrieve(owner, question, question_vector, pool_size, max_distance, document_ids)
    if len(pool) < 2:
        return Retrieval(pool)  # nothing to order
    with stage("retrieve.rerank", llm__provider=reranker.name, candidate_count=len(pool)) as span:
        try:
            result = reranker.rerank(question, [hit.chunk.text for hit in pool])
            if len(result.scores) != len(pool):
                raise ProviderError("reranker scored a different number of texts", transient=False)
        except ProviderError as exc:
            logger.warning("rerank failed (%s), keeping the fused order", type(exc).__name__)
            set_attributes(span, reranked=False)
            return Retrieval(pool[:top_k], rerank_failed=True)
        set_attributes(span, reranked=True, cost_usd=float(result.cost_usd))
    hits = [pool[i] for i in result.order()[:top_k]]
    return Retrieval(hits, reranked=True, rerank_cost_usd=result.cost_usd)


def ask(
    owner,
    question: str,
    document_ids: list[int] | None = None,
    top_k: int | None = None,
    predecessor_id: int | None = None,
) -> Query:
    """Answer a question from the Owner's Chunks. With `predecessor_id` the Query is a Follow-up:
    it is first rewritten into a standalone question, which retrieval and answering then use."""
    with stage("ask", owner__id=owner.pk) as span:
        query = _ask(owner, question, document_ids, top_k, predecessor_id)
        set_attributes(
            span,
            query__id=query.pk,
            query__is_follow_up=query.predecessor_id is not None,
            query__abstained=not query.retrieved_chunk_ids,
            query__cited_count=query.cited_chunks.count(),
            cost_usd=float(query.cost_usd),
            latency_ms=query.latency_ms,
        )
        return query


def _predecessor(owner, predecessor_id: int | None) -> Query | None:
    if predecessor_id is None:
        return None
    found = (
        Query.objects.filter(owner=owner, pk=predecessor_id)
        .select_related("predecessor__predecessor")
        .first()
    )
    if found is None:
        raise PredecessorNotFoundError
    return found


def _history(predecessor: Query) -> list[EarlierQuery]:
    """The last FOLLOW_UP_HISTORY_LENGTH Queries of the chain, oldest first. An earlier Follow-up
    contributes its standalone question, which already carries its own context."""
    chain = [predecessor]
    while len(chain) < FOLLOW_UP_HISTORY_LENGTH and chain[-1].predecessor_id is not None:
        chain.append(cast(Query, chain[-1].predecessor))
    return [EarlierQuery(q.standalone_question or q.question, q.answer) for q in reversed(chain)]


def _rewrite(provider: LLMProvider, question: str, predecessor: Query) -> RewriteResult:
    history = _history(predecessor)
    with stage("ask.rewrite", llm__provider=provider.name, history_count=len(history)) as span:
        result = provider.rewrite(question, history)
        set_attributes(
            span,
            llm__model=result.model,
            llm__input_tokens=result.usage.input_tokens,
            llm__output_tokens=result.usage.output_tokens,
        )
    return result


def _ask(
    owner, question: str, document_ids: list[int] | None, top_k: int | None, predecessor_id: int | None
) -> Query:
    predecessor = _predecessor(owner, predecessor_id)
    if (
        document_ids
        and Document.objects.filter(owner=owner, pk__in=document_ids)
        .exclude(status=Document.Status.READY)
        .exists()
    ):
        raise DocumentNotReadyError("One or more documents are not ready yet.")
    budget.ensure_available(owner)
    started = time.monotonic()
    provider = get_provider()
    top_k = top_k or settings.RAG_TOP_K

    rewrite = _rewrite(provider, question, predecessor) if predecessor else None
    # Earlier answers stop here: from this point on only the standalone question is used.
    search_question = rewrite.question if rewrite else question

    vector: list[float] | None = None
    embedding_usage = Usage()
    with stage("ask.embed", llm__provider=provider.name) as span:
        try:
            embedded = provider.embed([search_question])
        except ProviderError as exc:
            # Embeddings are down (quota, outage) and may be another vendor than the one that
            # answers (ADR 0010): the full-text gate alone still finds exact words.
            logger.warning("ask: embedding failed (%s), keyword search only", type(exc).__name__)
        else:
            vector, embedding_usage = embedded.vectors[0], embedded.usage
        set_attributes(span, llm__embedding_tokens=embedding_usage.input_tokens)
    with stage("ask.retrieve", top_k=top_k, max_distance=provider.max_distance) as span:
        retrieval = search(owner, search_question, vector, top_k, provider.max_distance, document_ids)
        hits = retrieval.hits
        set_attributes(
            span,
            retrieved_count=len(hits),
            reranked=retrieval.reranked,
            vector_count=sum(h.distance is not None for h in hits),
            text_count=sum(h.text_coverage is not None for h in hits),
            min_distance=min((h.distance for h in hits if h.distance is not None), default=None),
        )

    if hits:
        context = [ContextChunk(h.chunk.pk, h.chunk.document.title, h.chunk.text) for h in hits]
        with stage("ask.answer", llm__provider=provider.name, chunk_count=len(context)) as span:
            result = provider.answer(search_question, context)
            set_attributes(
                span,
                llm__model=result.model,
                llm__input_tokens=result.usage.input_tokens,
                llm__output_tokens=result.usage.output_tokens,
            )
    else:
        # Nothing relevant: skip the chat call entirely (saves cost, avoids guessing).
        result = AnswerResult(NO_ANSWER, [], model="none", usage=Usage())

    # Never trust the model's citations blindly: keep only ids we actually sent.
    retrieved_ids = [h.chunk.pk for h in hits]
    cited = [cid for cid in dict.fromkeys(result.cited_chunk_ids) if cid in retrieved_ids]

    chat_usage = result.usage + rewrite.usage if rewrite else result.usage
    query = Query.objects.create(
        owner=owner,
        predecessor=predecessor,
        question=question,
        standalone_question=rewrite.question if rewrite else None,
        answer=result.answer,
        retrieved_chunk_ids=retrieved_ids,
        provider=provider.name,
        model=result.model,
        input_tokens=chat_usage.input_tokens,
        output_tokens=chat_usage.output_tokens,
        embedding_tokens=embedding_usage.input_tokens,
        cost_usd=result.cost_usd
        + (rewrite.cost_usd if rewrite else 0)
        + embedding_cost(embedding_usage)
        + retrieval.rerank_cost_usd,
        latency_ms=int((time.monotonic() - started) * 1000),
    )
    query.cited_chunks.set(cited)
    query.reranked, query.rerank_failed = retrieval.reranked, retrieval.rerank_failed
    budget.record(owner, query.cost_usd)
    logger.info(
        "ask query=%s retrieved=%d cited=%d cost_usd=%s latency_ms=%d",
        query.pk,
        len(hits),
        len(cited),
        query.cost_usd,
        query.latency_ms,
    )
    return query
