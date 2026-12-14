from decimal import Decimal

import pytest
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client
from django.utils import timezone
from django.utils.crypto import get_random_string

from apps.accounts.models import Guest
from apps.core.models import DailySpend, OwnerDailySpend
from apps.documents.models import Document
from apps.qa.models import AgentRun, Query
from rag import providers
from rag.providers import ProviderError

pytestmark = pytest.mark.django_db


@pytest.fixture
def guest_client():
    client = Client()
    resp = client.post("/guest/")
    assert resp.status_code == 302 and resp.url == "/app/"
    return client


def test_landing_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Try it as a guest" in resp.content


def test_guest_flow_end_to_end(guest_client):
    page = guest_client.get("/app/")
    assert b"a guest" in page.content

    resp = guest_client.post("/app/documents/samples/")
    assert b"Loaded 3 sample document" in resp.content

    resp = guest_client.post("/app/ask/", {"question": "What grind size does a French press need?"})
    assert b"coarse" in resp.content
    assert b"coffee-brewing.md" in resp.content
    assert resp["HX-Trigger"] == "query-created"

    history = guest_client.get("/app/history/")
    assert b"French press" in history.content


def test_app_requires_login(client):
    resp = client.get("/app/")
    assert resp.status_code == 302 and "/login/" in resp.url


def test_signup_and_login(client):
    resp = client.post(
        "/signup/", {"username": "erin", "password1": "Long-enough-pass1", "password2": "Long-enough-pass1"}
    )
    assert resp.status_code == 302
    assert client.get("/app/").status_code == 200
    client.post("/logout/")
    resp = client.post("/login/", {"username": "erin", "password": "Long-enough-pass1"})
    assert resp.status_code == 302 and resp.url == "/app/"


def test_signup_form_errors_rerender(client):
    resp = client.post("/signup/", {"username": "x", "password1": "a", "password2": "b"})
    assert resp.status_code == 200
    assert client.get("/signup/").status_code == 200


def test_upload_and_delete(guest_client):
    resp = guest_client.post("/app/documents/upload/", {"file": SimpleUploadedFile("t.txt", b"Tea is nice.")})
    assert b"Added t.txt" in resp.content
    doc = Document.objects.get()
    resp = guest_client.post(f"/app/documents/{doc.pk}/delete/")
    assert resp.status_code == 200
    assert not Document.objects.exists()


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({}, b"Choose a file"),
        ({"file": SimpleUploadedFile("x.exe", b"MZ")}, b"Unsupported file type"),
        ({"file": SimpleUploadedFile("e.txt", b"   ")}, b"no extractable text"),
    ],
)
def test_upload_errors(guest_client, data, message):
    assert message in guest_client.post("/app/documents/upload/", data).content


def test_duplicate_upload(guest_client):
    guest_client.post("/app/documents/upload/", {"file": SimpleUploadedFile("t.txt", b"Same.")})
    resp = guest_client.post("/app/documents/upload/", {"file": SimpleUploadedFile("u.txt", b"Same.")})
    assert b"already uploaded" in resp.content


def test_guest_limit_shown(guest_client, settings):
    settings.GUEST_MAX_DOCUMENTS = 1
    guest_client.post("/app/documents/upload/", {"file": SimpleUploadedFile("a.txt", b"One.")})
    resp = guest_client.post("/app/documents/upload/", {"file": SimpleUploadedFile("b.txt", b"Two.")})
    assert b"up to 1 documents" in resp.content


def test_cannot_delete_someone_elses_document(guest_client, user):
    from apps.documents.services import Upload, ingest

    doc = ingest(user, Upload("mine.txt", "text/plain", b"private"))
    assert guest_client.post(f"/app/documents/{doc.pk}/delete/").status_code == 404
    assert Document.objects.filter(pk=doc.pk).exists()


def test_guests_are_isolated(guest_client):
    guest_client.post("/app/documents/samples/")
    other = Client()
    other.post("/guest/")
    page = other.get("/app/")
    assert b"coffee-brewing.md" not in page.content
    resp = other.post("/app/ask/", {"question": "What grind size does a French press need?"})
    assert b"No sources" in resp.content


def test_empty_question(guest_client):
    assert b"Type a question" in guest_client.post("/app/ask/", {"question": ""}).content


def test_provider_errors_are_friendly(guest_client, monkeypatch):
    def boom(self, *a):
        raise ProviderError("down")

    press = SimpleUploadedFile("press.txt", b"A French press needs a coarse grind.")
    guest_client.post("/app/documents/upload/", {"file": press})
    monkeypatch.setattr(providers.FakeProvider, "answer", boom)
    assert b"unavailable" in guest_client.post("/app/ask/", {"question": "French press grind?"}).content
    # Embeddings down: uploads fail, while /ask falls back to keyword search (test_qa.py).
    monkeypatch.setattr(providers.FakeProvider, "embed", boom)
    resp = guest_client.post("/app/documents/upload/", {"file": SimpleUploadedFile("t.txt", b"Hi.")})
    assert b"unavailable" in resp.content
    assert b"unavailable" in guest_client.post("/app/documents/samples/").content


def test_samples_twice(guest_client):
    guest_client.post("/app/documents/samples/")
    assert b"already loaded" in guest_client.post("/app/documents/samples/").content


def test_budget_message(guest_client, settings, monkeypatch):
    settings.DEMO_DAILY_BUDGET_USD = 0.01
    monkeypatch.setattr(providers.FakeProvider, "name", "paid-fake")
    DailySpend.objects.create(day=timezone.now().date(), cost_usd=Decimal("1"))
    assert b"daily budget" in guest_client.post("/app/ask/", {"question": "q"}).content
    assert b"daily budget" in guest_client.post("/app/documents/samples/").content


def test_allowance_message(guest_client, settings, monkeypatch):
    settings.DEMO_DAILY_BUDGET_USD = 10
    settings.GUEST_ALLOWANCE_DAILY_USD = 0.01
    monkeypatch.setattr(providers.FakeProvider, "name", "paid-fake")
    guest = get_user_model().objects.get(pk=guest_client.session["_auth_user_id"])
    OwnerDailySpend.objects.create(owner=guest, day=timezone.now().date(), cost_usd=Decimal("1"))
    assert b"daily allowance" in guest_client.post("/app/ask/", {"question": "q"}).content
    resp = guest_client.post("/app/documents/upload/", {"file": SimpleUploadedFile("a.txt", b"One.")})
    assert b"daily allowance" in resp.content


def test_rate_limits(guest_client, monkeypatch):
    from rest_framework.throttling import ScopedRateThrottle

    monkeypatch.setattr(
        ScopedRateThrottle, "THROTTLE_RATES", {"ask": "1/hour", "upload": "1/day", "guest": "1/hour"}
    )
    guest_client.post("/app/ask/", {"question": "q"})
    assert b"bit fast" in guest_client.post("/app/ask/", {"question": "q"}).content
    guest_client.post("/app/documents/upload/", {"file": SimpleUploadedFile("a.txt", b"One.")})
    resp = guest_client.post("/app/documents/upload/", {"file": SimpleUploadedFile("b.txt", b"Two.")})
    assert b"bit fast" in resp.content

    # Same IP as the fixture's guest, which used up the 1/hour allowance.
    resp = Client().post("/guest/", follow=True)
    assert b"bit fast" in resp.content
    assert Guest.objects.count() == 1


def test_signup_is_rate_limited(client, monkeypatch):
    from rest_framework.throttling import ScopedRateThrottle

    monkeypatch.setattr(ScopedRateThrottle, "THROTTLE_RATES", {"register": "1/hour"})
    password = get_random_string(20)
    form = {"username": "carol", "password1": password, "password2": password}
    assert client.get("/signup/").status_code == 200  # viewing the form isn't counted
    client.post("/signup/", form)
    resp = Client().post("/signup/", {**form, "username": "dave"}, follow=True)
    assert b"bit fast" in resp.content
    assert not get_user_model().objects.filter(username="dave").exists()


def test_history_counts_only_own_queries(guest_client, user):
    Query.objects.create(owner=user, question="secret", answer="a", provider="fake", model="m")
    assert b"secret" not in guest_client.get("/app/history/").content


def test_pending_document_polls_until_ready_or_failed(guest_client, dummy_tasks):
    from apps.documents.services import ingest_document

    resp = guest_client.post(
        "/app/documents/upload/", {"file": SimpleUploadedFile("tea.txt", b"Steep green tea.")}
    )
    assert b"processing" in resp.content.lower()
    doc = Document.objects.get()
    assert f'hx-get="/app/documents/{doc.pk}/"'.encode() in resp.content
    assert b'hx-trigger="every 2s"' in resp.content

    # Polling while pending still schedules another poll.
    poll_pending = guest_client.get(f"/app/documents/{doc.pk}/")
    assert poll_pending.status_code == 200
    assert b'hx-trigger="every 2s"' in poll_pending.content

    # Once ready, polling stops and chunk count is displayed.
    ingest_document.call(doc.pk)
    poll_ready = guest_client.get(f"/app/documents/{doc.pk}/")
    assert poll_ready.status_code == 200
    assert b'hx-trigger="every 2s"' not in poll_ready.content
    assert b"1 chunk" in poll_ready.content

    # Failed documents stop polling and render the error.
    doc.status = Document.Status.FAILED
    doc.error = "daily allowance used"
    doc.save(update_fields=["status", "error"])
    poll_failed = guest_client.get(f"/app/documents/{doc.pk}/")
    assert b'hx-trigger="every 2s"' not in poll_failed.content
    assert b"Failed: daily allowance used" in poll_failed.content


def test_cannot_see_or_poll_another_owners_pending_document(guest_client, user, dummy_tasks):
    from apps.documents.services import Upload, ingest

    other_doc = ingest(user, Upload("secret-pending.txt", "text/plain", b"hidden"))
    assert other_doc.status == Document.Status.PENDING
    assert b"secret-pending.txt" not in guest_client.get("/app/").content
    assert guest_client.get(f"/app/documents/{other_doc.pk}/").status_code == 404


def test_agent_mode_answers_and_shows_its_steps(guest_client):
    page = guest_client.get("/app/")
    assert b'name="agent"' in page.content and b"Agent: " in page.content
    guest_client.post("/app/documents/samples/")
    resp = guest_client.post(
        "/app/ask/",
        {
            "question": "What water temperature should I use for coffee? "
            "And how long does bulk fermentation take?",
            "agent": "on",
        },
    )
    assert b"Agent mode" in resp.content
    assert b"four to six hours" in resp.content and b"90 and 96" in resp.content
    assert b"sourdough.md" in resp.content and b"coffee-brewing.md" in resp.content
    assert b"2 model calls, 2 tool calls" in resp.content
    assert b"search_documents" in resp.content
    assert resp["HX-Trigger"] == "query-created"

    guest_client.post("/app/ask/", {"question": "What grind does a French press need?"})
    history = guest_client.get("/app/history/").content
    assert b"2 questions" in history
    assert b"Agent \xc2\xb7 " in history and b"bulk fermentation" in history
    spent = Query.objects.get().cost_usd + AgentRun.objects.get().cost_usd
    assert f"${spent:.6f} total".encode() in history


def test_agent_mode_marks_a_repeated_tool_call(guest_client, monkeypatch):
    from apps.qa import agent

    from .test_agent import ScriptedModel, call, final, turn

    model = ScriptedModel(
        turn(call("calculate", expression="1 + 1")),
        turn(call("calculate", 1, expression="1 + 1")),
        turn(final("2", [])),
    )
    monkeypatch.setattr(agent, "get_agent_model", lambda: model)
    resp = guest_client.post("/app/ask/", {"question": "q", "agent": "on"})
    assert b"3 model calls, 2 tool calls" in resp.content
    assert resp.content.count(b"repeated, not run again") == 1


def test_agent_mode_errors_are_friendly(guest_client, settings, monkeypatch):
    from apps.qa import agent

    def boom():
        raise ProviderError("down")

    monkeypatch.setattr(agent, "get_agent_model", boom)
    assert b"unavailable" in guest_client.post("/app/ask/", {"question": "q", "agent": "on"}).content

    settings.DEMO_DAILY_BUDGET_USD = 0.01
    settings.AGENT_PROVIDER = "anthropic"  # paid, so the budget applies before the model is built
    DailySpend.objects.create(day=timezone.now().date(), cost_usd=Decimal("1"))
    assert b"daily budget" in guest_client.post("/app/ask/", {"question": "q", "agent": "on"}).content


def test_agent_mode_has_its_own_rate_limit(guest_client, monkeypatch):
    from rest_framework.throttling import ScopedRateThrottle

    monkeypatch.setattr(ScopedRateThrottle, "THROTTLE_RATES", {"ask": "5/hour", "agent": "1/hour"})
    guest_client.post("/app/ask/", {"question": "q", "agent": "on"})
    assert b"bit fast" in guest_client.post("/app/ask/", {"question": "q", "agent": "on"}).content
    assert b"bit fast" not in guest_client.post("/app/ask/", {"question": "q"}).content
