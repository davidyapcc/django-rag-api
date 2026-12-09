import io
from email.message import Message
from urllib.error import HTTPError

import pytest
from django.conf import settings
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import IntegrityError, transaction
from rest_framework.test import APIClient

from apps.documents.models import Chunk, Document
from rag import providers
from rag.providers import ProviderError
from tests.conftest import COFFEE

pytestmark = pytest.mark.django_db


def test_upload_creates_document_and_chunks(uploaded, user):
    assert uploaded["status"] == "ready"
    assert uploaded["chunk_count"] >= 1
    assert uploaded["content_type"] == "text/markdown"
    doc = Document.objects.get(pk=uploaded["id"])
    assert doc.owner == user
    assert Chunk.objects.filter(document=doc, owner=user).count() == uploaded["chunk_count"]


def test_custom_title(auth_api, coffee_file):
    resp = auth_api.post("/api/v1/documents/", {"file": coffee_file, "title": "Brewing"}, format="multipart")
    assert resp.json()["title"] == "Brewing"


def test_duplicate_upload_returns_conflict(auth_api, uploaded):
    resp = auth_api.post(
        "/api/v1/documents/", {"file": SimpleUploadedFile("copy.md", COFFEE)}, format="multipart"
    )
    assert resp.status_code == 409
    assert resp.json()["document"]["id"] == uploaded["id"]


def test_unsupported_extension_rejected(auth_api):
    resp = auth_api.post(
        "/api/v1/documents/", {"file": SimpleUploadedFile("x.exe", b"MZ")}, format="multipart"
    )
    assert resp.status_code == 400


def test_too_large_rejected(auth_api, settings):
    settings.MAX_UPLOAD_BYTES = 10
    resp = auth_api.post(
        "/api/v1/documents/", {"file": SimpleUploadedFile("big.txt", b"x" * 11)}, format="multipart"
    )
    assert resp.status_code == 400


def test_empty_document_is_unprocessable(auth_api):
    resp = auth_api.post(
        "/api/v1/documents/", {"file": SimpleUploadedFile("empty.txt", b"   ")}, format="multipart"
    )
    assert resp.status_code == 422


def test_bad_encoding_is_unprocessable(auth_api):
    resp = auth_api.post(
        "/api/v1/documents/", {"file": SimpleUploadedFile("bad.txt", b"\xff\xfe\xfa")}, format="multipart"
    )
    assert resp.status_code == 422


def test_permanent_embedding_failure_stores_every_chunk_without_a_vector(user, monkeypatch):
    from apps.documents.services import Upload, ingest

    real_embed = providers.FakeProvider.embed
    calls = 0

    def fail_on_second_batch(self, texts):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ProviderError("down", transient=False)
        return real_embed(self, texts)

    monkeypatch.setattr(providers.FakeProvider, "embed", fail_on_second_batch)
    # 70 paragraphs -> > 64 chunks so embedding spans two batches.
    body = "\n\n".join(f"Paragraph {i}: " + ("word " * 120) for i in range(70)).encode()
    doc = ingest(user, Upload("big.txt", "text/plain", body))
    doc.refresh_from_db()
    # Keyword-only, and never half embedded: the first batch's vectors are dropped too.
    assert doc.status == Document.Status.READY
    chunks = Chunk.objects.filter(document=doc)
    assert chunks.count() == doc.chunk_count > 64
    assert not chunks.filter(embedding__isnull=False).exists()


def test_list_retrieve_chunks_delete(auth_api, uploaded):
    assert auth_api.get("/api/v1/documents/").json()["count"] == 1
    assert auth_api.get(f"/api/v1/documents/{uploaded['id']}/").status_code == 200
    chunks = auth_api.get(f"/api/v1/documents/{uploaded['id']}/chunks/").json()
    assert chunks["results"][0]["index"] == 0
    assert auth_api.delete(f"/api/v1/documents/{uploaded['id']}/").status_code == 204
    assert not Chunk.objects.exists()


def test_users_cannot_see_each_others_documents(uploaded, other_user):
    client = APIClient()
    client.force_authenticate(other_user)
    assert client.get("/api/v1/documents/").json()["count"] == 0
    assert client.get(f"/api/v1/documents/{uploaded['id']}/").status_code == 404
    assert client.delete(f"/api/v1/documents/{uploaded['id']}/").status_code == 404


def test_upload_is_throttled(auth_api, monkeypatch):
    from rest_framework.throttling import ScopedRateThrottle

    monkeypatch.setattr(ScopedRateThrottle, "THROTTLE_RATES", {"upload": "1/day"})
    first = auth_api.post(
        "/api/v1/documents/", {"file": SimpleUploadedFile("a.txt", b"one")}, format="multipart"
    )
    second = auth_api.post(
        "/api/v1/documents/", {"file": SimpleUploadedFile("b.txt", b"two")}, format="multipart"
    )
    assert first.status_code == 202
    assert second.status_code == 429


def test_chunk_owner_must_match_its_document_owner(uploaded, other_user):
    doc = Document.objects.get(pk=uploaded["id"])
    with pytest.raises(IntegrityError), transaction.atomic():
        Chunk.objects.create(
            document=doc, owner=other_user, index=999, text="x", embedding=[0.0] * settings.EMBEDDING_DIM
        )


def test_moving_a_document_moves_its_chunks(uploaded, other_user):
    doc = Document.objects.get(pk=uploaded["id"])
    Document.objects.filter(pk=doc.pk).update(owner=other_user)
    assert set(Chunk.objects.filter(document=doc).values_list("owner", flat=True)) == {other_user.pk}


def test_pending_document_lifecycle_and_isolation(auth_api, other_user, coffee_file, dummy_tasks):
    resp = auth_api.post("/api/v1/documents/", {"file": coffee_file}, format="multipart")
    assert resp.status_code == 202
    data = resp.json()
    assert data["status"] == "pending"
    assert data["chunk_count"] == 0
    assert "text" not in data

    doc = Document.objects.get(pk=data["id"])
    assert "French press" in doc.text
    assert not Chunk.objects.filter(document=doc).exists()

    other_client = APIClient()
    other_client.force_authenticate(other_user)
    assert other_client.get("/api/v1/documents/").json()["count"] == 0
    assert other_client.get(f"/api/v1/documents/{doc.pk}/").status_code == 404


def test_ingest_document_is_idempotent(user, dummy_tasks):
    from apps.documents.services import Upload, ingest, ingest_document

    doc = ingest(user, Upload("coffee.md", "text/markdown", COFFEE))
    assert doc.status == Document.Status.PENDING

    ingest_document.call(doc.pk)
    doc.refresh_from_db()
    assert doc.status == Document.Status.READY
    first_count = doc.chunk_count
    assert first_count >= 1
    assert Chunk.objects.filter(document=doc).count() == first_count

    ingest_document.call(doc.pk)
    assert Chunk.objects.filter(document=doc).count() == first_count


def test_failed_publish_marks_document_failed_and_allows_reupload(
    auth_api, coffee_file, settings, monkeypatch
):
    from apps.documents import qstash

    settings.TASKS = {"default": {"BACKEND": "apps.documents.qstash.QStashBackend"}}
    settings.QSTASH_TOKEN = "tok-test"

    def broken_post(url: str, headers: dict[str, str], body: bytes) -> dict:
        raise OSError("qstash down")

    monkeypatch.setattr(qstash, "_post", broken_post)
    resp = auth_api.post("/api/v1/documents/", {"file": coffee_file}, format="multipart")
    assert resp.status_code == 502
    assert resp.json()["detail"] == "ingestion queue unavailable"
    doc = Document.objects.get()
    assert doc.status == Document.Status.FAILED

    # Subsequent upload with working backend succeeds rather than returning 409 duplicate.
    settings.TASKS = {"default": {"BACKEND": "django.tasks.backends.immediate.ImmediateBackend"}}
    coffee_file.seek(0)
    retry_resp = auth_api.post("/api/v1/documents/", {"file": coffee_file}, format="multipart")
    assert retry_resp.status_code == 202
    assert retry_resp.json()["status"] == "ready"


def test_failed_publish_logs_the_queue_reply_but_no_secret_or_title(
    auth_api, coffee_file, settings, monkeypatch, caplog
):
    from apps.documents import qstash

    settings.TASKS = {"default": {"BACKEND": "apps.documents.qstash.QStashBackend"}}
    settings.QSTASH_TOKEN = "tok-secret"

    def rejected_post(url: str, headers: dict[str, str], body: bytes) -> dict:
        reply = io.BytesIO(b'{"error":"invalid token"}')
        raise HTTPError(url, 401, "Unauthorized", Message(), reply)

    def bad_header_post(url: str, headers: dict[str, str], body: bytes) -> dict:
        raise ValueError(f"Invalid header value {headers['Authorization']}")

    for broken_post in (rejected_post, bad_header_post):
        monkeypatch.setattr(qstash, "_post", broken_post)
        coffee_file.seek(0)
        auth_api.post("/api/v1/documents/", {"file": coffee_file}, format="multipart")

    assert "HTTPError" in caplog.text
    assert "Unauthorized" in caplog.text
    assert "invalid token" in caplog.text
    assert "ValueError" in caplog.text
    assert "tok-secret" not in caplog.text
    assert coffee_file.name not in caplog.text


def test_failed_publish_is_still_reported_when_the_queue_reply_cannot_be_read(
    auth_api, coffee_file, settings, monkeypatch, caplog
):
    from apps.documents import qstash

    class Dropped(io.BytesIO):
        def read(self, *args):
            raise ConnectionResetError("connection dropped mid-reply")

    def cut_off_post(url: str, headers: dict[str, str], body: bytes) -> dict:
        raise HTTPError(url, 502, "Bad Gateway", Message(), Dropped())

    settings.TASKS = {"default": {"BACKEND": "apps.documents.qstash.QStashBackend"}}
    settings.QSTASH_TOKEN = "tok-secret"
    monkeypatch.setattr(qstash, "_post", cut_off_post)
    resp = auth_api.post("/api/v1/documents/", {"file": coffee_file}, format="multipart")
    assert resp.status_code == 502  # the friendly error, not a 500 from the logging itself
    assert "ingestion enqueue failed" in caplog.text and "Bad Gateway" in caplog.text
