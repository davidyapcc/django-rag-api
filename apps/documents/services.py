"""Document ingestion: accept upload (extract text) -> enqueue task (chunk -> embed -> store).

If embedding fails for good (exhausted quota, bad key), the Chunks are stored without vectors and
the Document is still ready: the full-text gate of hybrid retrieval finds them."""

import hashlib
import logging
import traceback
from dataclasses import dataclass
from urllib.error import HTTPError

from django.conf import settings
from django.db import transaction
from django.db.models import F
from django.tasks import task
from django.tasks.base import TaskResultStatus
from opentelemetry import trace

from apps.accounts.services import is_guest
from apps.core import budget
from apps.core.budget import BudgetExceededError
from rag.chunking import chunk_text
from rag.extraction import ExtractionError, extract_text
from rag.pricing import embedding_cost
from rag.providers import ProviderError, get_provider
from rag.tracing import set_attributes, stage
from rag.types import Usage

from .models import Chunk, Document

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 64


class IngestionError(Exception):
    pass


class DuplicateDocumentError(IngestionError):
    def __init__(self, existing: Document) -> None:
        super().__init__("document already uploaded")
        self.existing = existing


class UploadLimitError(IngestionError):
    pass


@dataclass(frozen=True)
class Upload:
    title: str
    content_type: str
    data: bytes


def check_upload_allowed(owner, size_bytes: int) -> None:
    """Guests are anonymous, so they get a smaller allowance than registered users."""
    limit = settings.GUEST_MAX_UPLOAD_BYTES if is_guest(owner) else settings.MAX_UPLOAD_BYTES
    if size_bytes > limit:
        raise UploadLimitError(f"file too large; max {limit // 1024} KB")
    if is_guest(owner) and Document.objects.filter(owner=owner).count() >= settings.GUEST_MAX_DOCUMENTS:
        raise UploadLimitError(
            f"guests can keep up to {settings.GUEST_MAX_DOCUMENTS} documents; delete one or sign up"
        )


def _log_enqueue_failure(document_id: int, exc: Exception) -> None:
    reply = b""
    if isinstance(exc, HTTPError):
        try:
            reply = exc.read(500)
        except Exception:  # a reply cut off mid-read must not replace the error being reported
            reply = b"<unreadable>"
    # Not logger.exception: an "invalid header" message quotes the queue token.
    logger.error(
        "ingestion enqueue failed document=%s error=%s reason=%s reply=%r\n%s",
        document_id,
        type(exc).__name__,
        getattr(exc, "reason", ""),
        reply,
        "".join(traceback.format_tb(exc.__traceback__)),
    )


def ingest(owner, upload: Upload) -> Document:
    with stage("ingest", owner__id=owner.pk, document__size_bytes=len(upload.data)) as span:
        doc = _accept_upload(owner, upload)
        try:
            result = ingest_document.enqueue(doc.pk)
        except Exception as exc:
            _mark_failed(doc, "ingestion queue unavailable")
            _log_enqueue_failure(doc.pk, exc)
            raise ProviderError("ingestion queue unavailable") from exc
        if result.status == TaskResultStatus.FAILED:
            _mark_failed(doc, "embedding provider unavailable")
            raise ProviderError("embedding provider unavailable")
        doc.refresh_from_db()
        set_attributes(
            span,
            document__id=doc.pk,
            document__status=doc.status,
            document__chunk_count=doc.chunk_count,
        )
        return doc


def _accept_upload(owner, upload: Upload) -> Document:
    check_upload_allowed(owner, len(upload.data))
    sha = hashlib.sha256(upload.data).hexdigest()
    existing = Document.objects.filter(owner=owner, sha256=sha).first()
    if existing:
        if existing.status != Document.Status.FAILED:
            raise DuplicateDocumentError(existing)
        existing.delete()

    budget.ensure_available(owner)
    with stage("ingest.extract", document__content_type=upload.content_type):
        try:
            text = extract_text(upload.data, upload.content_type)
        except ExtractionError as exc:
            raise IngestionError(str(exc)) from exc
    if not text.strip():
        raise IngestionError("document contains no extractable text")

    return Document.objects.create(
        owner=owner,
        title=upload.title,
        content_type=upload.content_type,
        size_bytes=len(upload.data),
        sha256=sha,
        text=text,
        status=Document.Status.PENDING,
    )


def _mark_failed(doc: Document, error: str) -> None:
    doc.status = Document.Status.FAILED
    doc.error = error
    doc.save(update_fields=["status", "error"])
    set_attributes(trace.get_current_span(), document__id=doc.pk, document__status=doc.status)


@task
def ingest_document(document_id: int) -> None:
    parent = trace.get_current_span()
    set_attributes(parent, document__id=document_id)
    doc = Document.objects.select_related("owner").filter(pk=document_id).first()
    if doc is None:
        return
    if doc.status != Document.Status.PENDING:
        set_attributes(parent, document__status=doc.status)
        return

    try:
        budget.ensure_available(doc.owner)
    except BudgetExceededError as exc:
        _mark_failed(doc, str(exc))
        return

    with stage("ingest.chunk") as span:
        pieces = chunk_text(doc.text)
        set_attributes(span, chunk_count=len(pieces))
    if not pieces:
        _mark_failed(doc, "document contains no extractable text")
        return

    vectors: list[list[float]] = []
    tokens = 0
    try:
        provider = get_provider()
        with stage("ingest.embed", llm__provider=provider.name, chunk_count=len(pieces)) as span:
            try:
                for start in range(0, len(pieces), EMBED_BATCH_SIZE):
                    result = provider.embed(pieces[start : start + EMBED_BATCH_SIZE])
                    vectors.extend(result.vectors)
                    tokens += result.usage.input_tokens
            except ProviderError:
                logger.warning("embedding failed for %s", doc.title)
                raise
            finally:
                cost = embedding_cost(Usage(input_tokens=tokens))
                set_attributes(span, llm__embedding_tokens=tokens, cost_usd=float(cost))
                budget.record(doc.owner, cost)
    except ProviderError as exc:
        if exc.transient:
            set_attributes(parent, document__status=doc.status)
            raise
        # Retrying can't fix it, so store the Chunks for keyword search. Never half embedded:
        # vectors from batches that did succeed are dropped (their cost is already recorded).
        logger.warning("document=%s stored without embeddings", doc.pk)
        vectors = []

    embeddings: list[list[float] | None] = [*vectors] or [None] * len(pieces)
    with stage("ingest.store", chunk_count=len(pieces)), transaction.atomic():
        locked = Document.objects.select_for_update().get(pk=doc.pk, owner=doc.owner)
        if locked.status != Document.Status.PENDING:
            return
        Chunk.objects.bulk_create(
            Chunk(document=locked, owner=locked.owner, index=i, text=t, embedding=v)
            for i, (t, v) in enumerate(zip(pieces, embeddings, strict=True))
        )
        locked.status = Document.Status.READY
        locked.error = ""
        locked.chunk_count = len(pieces)
        locked.embedding_tokens = tokens
        locked.save(update_fields=["status", "error", "chunk_count", "embedding_tokens"])
    set_attributes(parent, document__status=Document.Status.READY, document__chunk_count=len(pieces))
    logger.info("ingested document=%s chunks=%d tokens=%d", doc.pk, len(pieces), tokens)


def keyword_only_documents():
    """Ready Documents with at least one Chunk stored without a vector (ADR 0008), any Owner:
    this is for the operator's `reembed` command, not for a request."""
    return (
        Document.objects.filter(status=Document.Status.READY, chunks__embedding__isnull=True)
        .select_related("owner")
        .distinct()
    )


def ready_documents():
    """Every ready Document, any Owner: for the operator's `reembed --all`, not for a request."""
    # Not `text`: it is up to 2 MB a Document, and re-embedding reads the Chunks.
    return Document.objects.filter(status=Document.Status.READY).select_related("owner").defer("text")


def reembed_document(doc: Document, *, all_chunks: bool = False) -> int:
    """Embed the Chunks `doc` was stored without (or every Chunk, with `all_chunks`) and return how
    many. All or nothing: if the provider fails part-way, no Chunk changes (the spend so far is
    still recorded)."""
    queryset = Chunk.objects.filter(document=doc, owner=doc.owner)
    chunks = list(queryset if all_chunks else queryset.filter(embedding__isnull=True))
    budget.ensure_available(doc.owner)
    provider = get_provider()
    vectors: list[list[float]] = []
    tokens = 0
    try:
        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            result = provider.embed([c.text for c in chunks[start : start + EMBED_BATCH_SIZE]])
            vectors.extend(result.vectors)
            tokens += result.usage.input_tokens
    finally:
        budget.record(doc.owner, embedding_cost(Usage(input_tokens=tokens)))
    for chunk, vector in zip(chunks, vectors, strict=True):
        chunk.embedding = vector
    with transaction.atomic():
        Chunk.objects.bulk_update(chunks, ["embedding"])
        Document.objects.filter(pk=doc.pk).update(embedding_tokens=F("embedding_tokens") + tokens)
    logger.info("re-embedded document=%s chunks=%d tokens=%d", doc.pk, len(chunks), tokens)
    return len(chunks)


def fail_document(document_id: int, error: str = "embedding provider unavailable") -> None:
    # One conditional UPDATE, so a final attempt that commits `ready` while this callback runs
    # (QStash gave up on a request that still finished) is never overwritten with `failed`.
    flipped = Document.objects.filter(pk=document_id, status=Document.Status.PENDING).update(
        status=Document.Status.FAILED, error=error
    )
    doc = Document.objects.filter(pk=document_id).only("pk", "title", "status").first()
    if doc is None:
        return
    set_attributes(trace.get_current_span(), document__id=doc.pk, document__status=doc.status)
    if flipped:
        logger.error("embedding failed for %s", doc.title)


def max_upload_bytes() -> int:
    return int(settings.MAX_UPLOAD_BYTES)
