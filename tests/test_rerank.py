"""Reranking (ADR 0012): a reranker reorders the Chunks that passed retrieval's gates. It never
adds a Chunk, never decides relevance, and its failure never fails a question."""

import io
import json
import urllib.error
from decimal import Decimal
from email.message import Message

import pytest

from apps.documents.models import Chunk
from apps.documents.services import Upload, ingest
from apps.qa import services
from apps.qa.models import Query
from apps.qa.services import ask, retrieve, search
from rag import providers, rerank
from rag.providers import ProviderError
from rag.rerank import CloudflareReranker, FakeReranker, RerankResult, get_reranker

from .test_tracing import _all_span_text, _by_name

pytestmark = pytest.mark.django_db

COFFEE = b"Use water between 90 and 96 degrees Celsius. A French press needs a coarse grind."
TEA = b"A tea press steeps loose leaf. Green tea needs water at 80 degrees Celsius."
NETWORK = b"Use WPA3 encryption where devices support it, and WPA2 otherwise. Turn off WPS."
# The coffee Chunk answers this; the tea Chunk only shares a word with it.
PRESS_QUESTION = "What grind does a French press need?"
OFF_TOPIC = "anything unrelated"  # no Chunk contains either word, so the full-text gate finds nothing
FAR_AWAY = 0.0  # a max_distance nothing passes


# --- the result and the offline reranker -------------------------------------------------------


def test_order_is_best_first_ties_keep_their_order_and_unscored_texts_come_last():
    assert RerankResult([0.2, 0.9, 0.2, None, 0.5]).order() == [1, 4, 0, 2, 3]


def test_fake_reranker_scores_the_share_of_question_words_in_each_text():
    result = FakeReranker().rerank(
        "French press grind", ["A French press needs a coarse grind.", "Tea is different.", "French toast."]
    )
    assert result.scores == [1.0, 0.0, pytest.approx(1 / 3)]
    assert result.order() == [0, 2, 1]
    assert result.cost_usd == 0


def test_fake_reranker_scores_zero_for_a_question_of_only_stopwords():
    assert FakeReranker().rerank("What is it?", ["anything"]).scores == [0.0]


# --- the setting -------------------------------------------------------------------------------


def test_reranking_is_off_by_default():
    assert get_reranker() is None


def test_setting_picks_the_reranker(settings):
    settings.RERANK_PROVIDER = "fake"
    assert isinstance(get_reranker(), FakeReranker)


def test_unknown_reranker_is_a_setup_failure(settings, caplog):
    settings.RERANK_PROVIDER = "nope"
    with pytest.raises(ProviderError) as exc:
        get_reranker()
    assert exc.value.transient is False
    assert "reranker setup failed" in caplog.text


# --- Cloudflare --------------------------------------------------------------------------------


@pytest.fixture
def cloudflare(settings):
    settings.CLOUDFLARE_ACCOUNT_ID = "acct-test"
    settings.CLOUDFLARE_API_TOKEN = "cf-test"
    settings.CLOUDFLARE_RERANK_MODEL = "@cf/test/reranker"
    return CloudflareReranker()


def _replies(monkeypatch, payload=None, error=None) -> list:
    """Stub the HTTP call. Returns the list that collects each (request, timeout) sent."""
    sent: list = []

    def urlopen(request, timeout):
        sent.append((request, timeout))
        if error is not None:
            raise error
        return io.BytesIO(payload if isinstance(payload, bytes) else json.dumps(payload).encode())

    monkeypatch.setattr(rerank.urllib.request, "urlopen", urlopen)
    return sent


def _ranked(*rows: tuple[int, float]) -> dict:
    return {"result": {"response": [{"id": i, "score": s} for i, s in rows]}, "success": True}


@pytest.mark.parametrize("missing", ["CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"])
def test_cloudflare_reranker_requires_account_and_token(settings, missing):
    settings.CLOUDFLARE_ACCOUNT_ID = "acct-test"
    settings.CLOUDFLARE_API_TOKEN = "cf-test"
    setattr(settings, missing, "")
    with pytest.raises(ProviderError) as exc:
        CloudflareReranker()
    assert exc.value.transient is False


def test_cloudflare_posts_the_question_and_texts_to_the_models_own_address(cloudflare, monkeypatch):
    sent = _replies(monkeypatch, _ranked((1, 0.9), (0, 0.1)))
    result = cloudflare.rerank("which?", ["first", "second"])
    ((request, timeout),) = sent
    assert request.full_url == (
        "https://api.cloudflare.com/client/v4/accounts/acct-test/ai/run/@cf/test/reranker"
    )
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer cf-test"
    assert json.loads(request.data) == {
        "query": "which?",
        "contexts": [{"text": "first"}, {"text": "second"}],
        "top_k": 2,
    }
    assert timeout == rerank.TIMEOUT_SECONDS
    assert result.scores == [0.1, 0.9]  # in the order the texts were sent, not the reply's
    assert result.order() == [1, 0]
    assert result.cost_usd == 0


def test_cloudflare_text_left_out_of_the_reply_gets_no_score(cloudflare, monkeypatch):
    _replies(monkeypatch, _ranked((2, 3.5)))
    result = cloudflare.rerank("q", ["a", "b", "c"])
    assert result.scores == [None, None, 3.5]
    assert result.order() == [2, 0, 1]


@pytest.mark.parametrize(
    "payload",
    [
        _ranked(),  # scores nothing
        _ranked((5, 0.5)),  # names a text that was not sent
        {"result": {"response": [{"id": True, "score": 0.5}]}},
        {"result": {"response": [{"id": 0, "score": "high"}]}},
        {"result": {"response": [{"id": 0}]}},
        {"result": None, "success": False, "errors": ["secret text"]},
        {"errors": ["secret text"]},
        ["secret text"],
        b"<html>secret text</html>",
    ],
)
def test_cloudflare_unusable_reply_raises_and_logs_no_content(cloudflare, monkeypatch, payload, caplog):
    _replies(monkeypatch, payload)
    with pytest.raises(ProviderError):
        cloudflare.rerank("secret question", ["secret text"])
    assert "cloudflare rerank" in caplog.text
    assert "secret" not in caplog.text


@pytest.mark.parametrize("status", [401, 429, 503])
def test_cloudflare_error_status_raises_and_logs_no_content(cloudflare, monkeypatch, status, caplog):
    error = urllib.error.HTTPError(
        "https://x.invalid", status, "secret text", Message(), io.BytesIO(b"secret")
    )
    _replies(monkeypatch, error=error)
    with pytest.raises(ProviderError):
        cloudflare.rerank("secret question", ["secret text"])
    assert f"status={status}" in caplog.text
    assert "secret" not in caplog.text


@pytest.mark.parametrize("error", [urllib.error.URLError("secret text"), TimeoutError("secret text")])
def test_cloudflare_network_failure_raises_and_logs_no_content(cloudflare, monkeypatch, error, caplog):
    _replies(monkeypatch, error=error)
    with pytest.raises(ProviderError):
        cloudflare.rerank("secret question", ["secret text"])
    assert type(error).__name__ in caplog.text
    assert "secret" not in caplog.text


def test_cloudflare_rerank_is_a_content_free_span(spans, cloudflare, monkeypatch):
    _replies(monkeypatch, _ranked((0, 0.5)))
    cloudflare.rerank("secret question", ["secret text", "more secret text"])
    (span,) = spans.get_finished_spans()
    assert span.name == "rerank @cf/test/reranker"
    assert span.attributes["gen_ai.provider.name"] == "cloudflare"
    assert span.attributes["rerank.candidate_count"] == 2
    assert span.attributes["rerank.scored_count"] == 1
    assert "secret" not in _all_span_text(spans)


# --- search: retrieve, then rerank -------------------------------------------------------------


class _Scripted:
    """A reranker that returns the scores it was given and remembers what it was asked. Without
    scores it prefers later texts, which reverses the order it received."""

    name = "scripted"

    def __init__(self, scores=None, cost=Decimal(0), error=None) -> None:
        self.scores, self.cost, self.error = scores, cost, error
        self.calls: list[tuple[str, list[str]]] = []

    def rerank(self, question, texts):
        self.calls.append((question, texts))
        if self.error is not None:
            raise self.error
        scores = self.scores if self.scores is not None else [float(i) for i in range(len(texts))]
        return RerankResult(scores, self.cost)


@pytest.fixture
def scripted(monkeypatch):
    def install(**kwargs) -> _Scripted:
        reranker = _Scripted(**kwargs)
        monkeypatch.setattr(services, "get_reranker", lambda: reranker)
        return reranker

    return install


@pytest.fixture
def three_chunks(user) -> list[int]:
    """Chunk ids of three one-Chunk Documents, in the order the stubbed vector gate ranks them."""
    uploads = (("coffee.txt", COFFEE), ("tea.txt", TEA), ("net.txt", NETWORK))
    docs = [ingest(user, Upload(title, "text/plain", data)) for title, data in uploads]
    return [Chunk.objects.get(document=doc).pk for doc in docs]


@pytest.fixture
def gate_limits(three_chunks, monkeypatch) -> list[int]:
    """Make the vector gate return the three Chunks in order. Collects the limit of each call."""
    limits: list[int] = []

    def gate(owner, question_vector, top_k, max_distance, document_ids):
        limits.append(top_k)
        return [(pk, 0.1 * rank) for rank, pk in enumerate(three_chunks, start=1)][:top_k]

    monkeypatch.setattr(services, "_vector_gate", gate)
    return limits


def _vector(question):
    return providers.get_provider().embed([question]).vectors[0]


def _ids(hits):
    return [h.chunk.pk for h in hits]


def test_without_a_reranker_search_is_retrieve(user, three_chunks, gate_limits):
    found = search(user, OFF_TOPIC, [0.0], top_k=2, max_distance=1.0)
    assert found.hits == retrieve(user, OFF_TOPIC, [0.0], top_k=2, max_distance=1.0)
    assert _ids(found.hits) == three_chunks[:2]
    assert (found.reranked, found.rerank_failed) == (False, False)
    assert found.rerank_cost_usd == 0


def test_reranker_reorders_the_candidates_and_the_cut_to_top_k_comes_after(
    user, three_chunks, gate_limits, scripted
):
    reranker = scripted(scores=[0.1, 0.9, 0.5], cost=Decimal("0.001"))
    found = search(user, OFF_TOPIC, [0.0], top_k=2, max_distance=1.0)
    assert _ids(found.hits) == [three_chunks[1], three_chunks[2]]
    assert found.hits[0].distance == pytest.approx(0.2)  # what the gates measured is kept
    assert (found.reranked, found.rerank_failed) == (True, False)
    assert found.rerank_cost_usd == Decimal("0.001")
    ((question, texts),) = reranker.calls
    assert question == OFF_TOPIC
    # The wider pool, in fused order: all three Chunks, though top_k is 2.
    assert texts == [Chunk.objects.get(pk=pk).text for pk in three_chunks]


def test_gates_fetch_the_wider_pool_only_when_a_reranker_is_set(user, gate_limits, scripted, settings):
    settings.RERANK_CANDIDATES = 7
    search(user, OFF_TOPIC, [0.0], top_k=2, max_distance=1.0)
    scripted()
    search(user, OFF_TOPIC, [0.0], top_k=2, max_distance=1.0)
    search(user, OFF_TOPIC, [0.0], top_k=9, max_distance=1.0)  # never fewer than top_k
    assert gate_limits == [2, 7, 9]


def test_reranker_cannot_add_candidates_and_is_not_called_without_any(user, scripted):
    ingest(user, Upload("coffee.txt", "text/plain", COFFEE))
    reranker = scripted()
    q = "What was the hottest water temperature ever recorded on the surface of Venus?"
    found = search(user, q, _vector(q), top_k=5, max_distance=FAR_AWAY)
    assert found.hits == []
    assert (found.reranked, found.rerank_failed) == (False, False)  # nothing to order is no failure
    assert reranker.calls == []


def test_one_candidate_is_not_sent_to_the_reranker(user, scripted):
    doc = ingest(user, Upload("net.txt", "text/plain", NETWORK))
    reranker = scripted()
    q = "Should I use WPA3?"
    found = search(user, q, _vector(q), top_k=5, max_distance=FAR_AWAY)
    assert [h.chunk.document_id for h in found.hits] == [doc.pk]
    assert reranker.calls == []


def test_a_failed_rerank_keeps_the_fused_order(user, three_chunks, gate_limits, scripted, caplog):
    scripted(error=ProviderError("upstream echoed: secret text"))
    found = search(user, OFF_TOPIC, [0.0], top_k=2, max_distance=1.0)
    assert _ids(found.hits) == three_chunks[:2]
    assert (found.reranked, found.rerank_failed) == (False, True)
    assert found.rerank_cost_usd == 0
    assert "keeping the fused order" in caplog.text
    assert "secret" not in caplog.text


def test_a_reply_with_the_wrong_number_of_scores_keeps_the_fused_order(
    user, three_chunks, gate_limits, scripted
):
    scripted(scores=[0.9])
    found = search(user, OFF_TOPIC, [0.0], top_k=2, max_distance=1.0)
    assert _ids(found.hits) == three_chunks[:2]
    assert (found.reranked, found.rerank_failed) == (False, True)


def test_a_misconfigured_reranker_keeps_the_fused_order(user, three_chunks, gate_limits, settings, caplog):
    settings.RERANK_PROVIDER = "cloudflare"
    settings.CLOUDFLARE_ACCOUNT_ID = ""
    settings.CLOUDFLARE_API_TOKEN = ""
    found = search(user, OFF_TOPIC, [0.0], top_k=2, max_distance=1.0)
    assert _ids(found.hits) == three_chunks[:2]
    assert (found.reranked, found.rerank_failed) == (False, True)
    assert "reranker setup failed" in caplog.text


def test_search_never_crosses_owners(user, other_user, scripted):
    ingest(other_user, Upload("coffee.txt", "text/plain", COFFEE))
    ingest(other_user, Upload("tea.txt", "text/plain", TEA))
    reranker = scripted()
    found = search(user, PRESS_QUESTION, _vector(PRESS_QUESTION), top_k=5, max_distance=1.0)
    assert found.hits == []
    assert reranker.calls == []


# --- /ask --------------------------------------------------------------------------------------


@pytest.fixture
def coffee_and_tea(user) -> list[int]:
    docs = [
        ingest(user, Upload("coffee.txt", "text/plain", COFFEE)),
        ingest(user, Upload("tea.txt", "text/plain", TEA)),
    ]
    return [Chunk.objects.get(document=doc).pk for doc in docs]


def test_ask_stores_the_reranked_order_and_charges_the_rerank(user, coffee_and_tea, scripted):
    coffee, tea = coffee_and_tea
    before = ask(user, PRESS_QUESTION)
    assert before.retrieved_chunk_ids == [coffee, tea]
    assert (before.reranked, before.rerank_failed) == (False, False)

    scripted(cost=Decimal("0.001"))  # prefers the later text, so the order flips
    after = ask(user, PRESS_QUESTION)
    assert after.retrieved_chunk_ids == [tea, coffee]
    assert (after.reranked, after.rerank_failed) == (True, False)
    assert after.answer == before.answer
    assert after.cost_usd - before.cost_usd == Decimal("0.001")


def test_ask_says_when_the_rerank_failed_without_storing_it(user, coffee_and_tea, scripted):
    scripted(error=ProviderError("rerank failed"))
    query = ask(user, PRESS_QUESTION)
    assert query.retrieved_chunk_ids == coffee_and_tea  # the fused order
    assert (query.reranked, query.rerank_failed) == (False, True)
    assert Query.objects.get(pk=query.pk).rerank_failed is None  # not a column


def test_ask_cites_only_retrieved_chunks_when_reranked_and_traces_no_content(
    spans, auth_api, coffee_and_tea, settings
):
    settings.RERANK_PROVIDER = "fake"
    spans.clear()
    resp = auth_api.post("/api/v1/ask/", {"question": PRESS_QUESTION}, format="json")
    assert resp.status_code == 201, resp.content
    assert "coarse" in resp.json()["answer"]
    assert resp.json()["citations"]

    by_name = _by_name(spans)
    reranked = by_name["retrieve.rerank"]
    assert reranked.parent.span_id == by_name["ask.retrieve"].context.span_id
    assert reranked.attributes["llm.provider"] == "fake"
    assert reranked.attributes["candidate_count"] == 2
    assert reranked.attributes["reranked"] is True
    assert by_name["ask.retrieve"].attributes["reranked"] is True
    assert "coarse" not in _all_span_text(spans)
