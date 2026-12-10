import json

import pytest
import sentry_sdk
from django.core.files.uploadedfile import SimpleUploadedFile
from sentry_sdk.transport import Transport

import apps.core.errors as errors
from apps.core import budget
from apps.qa import agent as agent_module
from apps.qa.agent import RUNTIMES, run_agent
from apps.qa.models import AgentRun
from rag import providers

SECRET = "zanzibar-glockenspiel"  # stands in for question, chunk and title text


class CapturingTransport(Transport):
    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict] = []

    def capture_envelope(self, envelope) -> None:
        for item in envelope.items:
            if item.type == "event":
                self.events.append(item.payload.json)


@pytest.fixture
def sentry(monkeypatch):
    monkeypatch.setenv("SENTRY_DSN", "https://public@sentry.invalid/1")
    transport = CapturingTransport()
    assert errors.configure(transport) is True
    yield transport
    sentry_sdk.get_client().close()
    monkeypatch.delenv("SENTRY_DSN")  # init() would otherwise read it back from the environment
    sentry_sdk.init()  # back to a disabled client


def test_sentry_is_off_without_a_dsn(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    assert errors.configure() is False


def test_unhandled_error_reaches_sentry_without_content(spans, sentry, auth_api, uploaded, monkeypatch):
    def boom(self, texts):
        raise RuntimeError(f"upstream echoed {texts[0]}")

    monkeypatch.setattr(providers.FakeProvider, "embed", boom)
    with pytest.raises(RuntimeError):
        auth_api.post("/api/v1/ask/?q=" + SECRET, {"question": f"Where is {SECRET}?"}, format="json")
    sentry_sdk.flush()
    (event,) = sentry.events
    (exc,) = event["exception"]["values"]
    assert exc["type"] == "RuntimeError"
    assert exc["value"] == errors.SCRUBBED
    assert exc["stacktrace"]["frames"], "stack trace is kept"
    assert event["transaction"] == "/api/v1/ask/"
    assert len(event["tags"]["otel.trace_id"]) == 32
    assert SECRET not in json.dumps(event)


def test_transient_callback_error_does_not_reach_sentry(
    sentry, client, user, settings, monkeypatch, dummy_tasks
):
    from apps.documents.services import Upload, ingest
    from tests.test_tasks import SIGNING_KEY, _signed_post

    settings.QSTASH_CURRENT_SIGNING_KEY = SIGNING_KEY
    doc = ingest(user, Upload(f"{SECRET}.txt", "text/plain", f"All about {SECRET}.".encode()))

    def fail(self, texts):
        raise providers.ProviderError(f"upstream echoed {texts[0]}", transient=True)

    monkeypatch.setattr(providers.FakeProvider, "embed", fail)
    resp = _signed_post(client, "/api/v1/tasks/ingest/", {"document_id": doc.pk})
    assert resp.status_code == 502
    sentry_sdk.flush()
    assert sentry.events == []


def test_logged_error_keeps_template_not_arguments(sentry, client, user, settings, dummy_tasks):
    from apps.documents.services import Upload, ingest
    from tests.test_tasks import SIGNING_KEY, _signed_post

    settings.QSTASH_CURRENT_SIGNING_KEY = SIGNING_KEY
    doc = ingest(user, Upload(f"{SECRET}.txt", "text/plain", f"All about {SECRET}.".encode()))

    resp = _signed_post(client, "/api/v1/tasks/ingest/failed/", {"document_id": doc.pk})
    assert resp.status_code == 200
    sentry_sdk.flush()
    (event,) = sentry.events
    assert event["logentry"] == {"message": "embedding failed for %s"}
    assert SECRET not in json.dumps(event)


def test_breadcrumbs_drop_arguments(sentry, auth_api):
    auth_api.post(
        "/api/v1/documents/",
        {"file": SimpleUploadedFile(f"{SECRET}.md", f"# {SECRET}\n\nAll about {SECRET}.".encode())},
        format="multipart",
    )
    sentry_sdk.capture_exception(RuntimeError(SECRET))
    sentry_sdk.capture_message(SECRET)
    sentry_sdk.flush()
    exc_event, msg_event = sentry.events
    assert exc_event["breadcrumbs"]["values"], "breadcrumbs are kept"
    assert msg_event["message"] == errors.SCRUBBED
    assert SECRET not in json.dumps(sentry.events)


@pytest.mark.parametrize("runtime", RUNTIMES)
def test_agent_budget_stop_does_not_reach_sentry(sentry, user, monkeypatch, runtime):
    """A budget stop is a handled outcome on both runtimes. Sentry's LangChain integration, which
    turns itself on once LangChain is installed, would report it as an unhandled error."""
    from tests.test_agent import ScriptedModel, final, search, turn

    checks = []

    def ensure(owner):
        checks.append(owner)
        if len(checks) > 1:  # run_agent's own check passes; the search's check finds it spent
            raise budget.BudgetExceededError("spent")

    monkeypatch.setattr(budget, "ensure_available", ensure)
    model = ScriptedModel(turn(search(SECRET)), turn(final("x", [])))
    monkeypatch.setattr(agent_module, "get_agent_model", lambda: model)
    run = run_agent(user, f"Where is {SECRET}?", runtime=runtime)
    assert run.status == AgentRun.Status.BUDGET
    sentry_sdk.flush()
    assert sentry.events == []
