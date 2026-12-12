"""`manage.py reembed`: give keyword-only Documents (ADR 0008) their vectors once embeddings are back."""

from decimal import Decimal

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError
from django.utils import timezone

from apps.core import budget
from apps.core.models import DailySpend
from apps.documents.models import Chunk, Document
from apps.documents.services import Upload, ingest, ready_documents
from apps.qa.services import retrieve
from rag import providers
from rag.providers import ProviderError
from rag.types import EmbeddingResult

pytestmark = pytest.mark.django_db

COFFEE = b"Use water between 90 and 96 degrees Celsius. A French press needs a coarse grind."


def _down(self, texts):
    raise ProviderError("quota", transient=False)


@pytest.fixture
def keyword_only(user, monkeypatch):
    """A ready Document ingested while embeddings were down, with the provider working again."""
    with monkeypatch.context() as m:
        m.setattr(providers.FakeProvider, "embed", _down)
        doc = ingest(user, Upload("coffee.txt", "text/plain", COFFEE))
    assert doc.status == Document.Status.READY
    assert not Chunk.objects.filter(document=doc, embedding__isnull=False).exists()
    return doc


def test_reembed_gives_keyword_only_chunks_their_vectors(user, keyword_only, capsys):
    before = budget.spent_today_by(user)
    call_command("reembed")
    assert not Chunk.objects.filter(document=keyword_only, embedding__isnull=True).exists()
    keyword_only.refresh_from_db()
    assert keyword_only.embedding_tokens > 0
    assert budget.spent_today_by(user) > before  # the spend goes through the ledgers
    assert "1 document" in capsys.readouterr().out

    # The vector gate now sees the Chunk (FakeProvider gives equal text an equal vector).
    vector = providers.get_provider().embed([COFFEE.decode()]).vectors[0]
    hits = retrieve(user, "zzz", vector, top_k=5, max_distance=0.01)
    assert [h.chunk.document_id for h in hits] == [keyword_only.pk]

    call_command("reembed")  # nothing left to do
    assert "0 document" in capsys.readouterr().out


def test_reembed_leaves_embedded_documents_alone(user, keyword_only, monkeypatch):
    embedded = ingest(user, Upload("net.txt", "text/plain", b"Use WPA3 encryption on the router."))
    texts_sent = []
    real = providers.FakeProvider.embed

    def spy(self, texts):
        texts_sent.extend(texts)
        return real(self, texts)

    monkeypatch.setattr(providers.FakeProvider, "embed", spy)
    call_command("reembed")
    assert texts_sent == [Chunk.objects.get(document=keyword_only).text]
    assert embedded.pk != keyword_only.pk


def test_reembed_stops_and_changes_nothing_while_embeddings_are_still_down(keyword_only, monkeypatch):
    monkeypatch.setattr(providers.FakeProvider, "embed", _down)
    with pytest.raises(CommandError):
        call_command("reembed")
    assert not Chunk.objects.filter(document=keyword_only, embedding__isnull=False).exists()


def test_reembed_skips_an_owner_with_no_budget_left(keyword_only, monkeypatch, settings, capsys):
    settings.DEMO_DAILY_BUDGET_USD = 0.01
    monkeypatch.setattr(providers.FakeProvider, "name", "paid-fake")
    DailySpend.objects.create(day=timezone.now().date(), cost_usd=Decimal("5"))
    call_command("reembed")
    assert "skipped 1" in capsys.readouterr().out
    assert not Chunk.objects.filter(document=keyword_only, embedding__isnull=False).exists()


def _vector(chunk):
    return [float(x) for x in chunk.embedding]


def test_reembed_all_replaces_vectors_from_an_earlier_embedding_model(
    user, keyword_only, monkeypatch, capsys
):
    """After a change of embedding model the stored vectors are not comparable with new ones."""
    embedded = ingest(user, Upload("net.txt", "text/plain", b"Use WPA3 encryption on the router."))
    old = _vector(Chunk.objects.get(document=embedded))
    texts_sent = []
    real = providers.FakeProvider.embed

    def new_model(self, texts):
        texts_sent.extend(texts)
        result = real(self, texts)
        return EmbeddingResult(vectors=[v[::-1] for v in result.vectors], usage=result.usage)

    monkeypatch.setattr(providers.FakeProvider, "embed", new_model)
    call_command("reembed", all=True)

    assert sorted(texts_sent) == sorted(c.text for c in Chunk.objects.filter(owner=user))
    assert _vector(Chunk.objects.get(document=embedded)) == old[::-1]
    assert not Chunk.objects.filter(owner=user, embedding__isnull=True).exists()
    assert "2 document" in capsys.readouterr().out


def test_reembed_all_does_not_load_document_text(keyword_only):
    (doc,) = ready_documents()
    assert "text" in doc.get_deferred_fields()  # up to 2 MB a Document, and the command never reads it
