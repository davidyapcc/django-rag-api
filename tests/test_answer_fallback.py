"""Claude answers when the chat provider fails (ADR 0011)."""

import re
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from apps.documents.models import Chunk
from apps.qa.models import Query
from rag import providers
from rag.claude_chat import ClaudeChat
from rag.pricing import embedding_cost
from rag.providers import FakeProvider, FallbackChat, ProviderError, get_provider
from rag.types import ContextChunk, EarlierQuery, Usage


def _message(text, stop_reason="end_turn", tokens=(100, 20)):
    return SimpleNamespace(
        id="msg_test",
        model="claude-test",
        stop_reason=stop_reason,
        # A thinking block comes first on Claude Haiku 5.5; only the text block holds the JSON.
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(
            input_tokens=tokens[0],
            output_tokens=tokens[1],
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
    )


@pytest.fixture
def claude(settings):
    settings.ANTHROPIC_API_KEY = "sk-ant-test"
    settings.ANTHROPIC_INPUT_PRICE_PER_MTOK = 1.0
    settings.ANTHROPIC_OUTPUT_PRICE_PER_MTOK = 5.0
    chat = ClaudeChat()
    chat.client = MagicMock()
    return chat


def test_claude_answer_fences_chunks_and_is_priced_at_claude_rates(claude):
    claude.client.messages.create.return_value = _message('{"answer": "Coarse.", "cited_chunk_ids": [7]}')
    result = claude.answer("grind?", [ContextChunk(7, "Coffee", "Use a coarse grind.")])
    assert (result.answer, result.cited_chunk_ids, result.model) == ("Coarse.", [7], "claude-test")
    assert result.usage == Usage(100, 20)
    assert result.cost_usd == Decimal(100 * 1 + 20 * 5) / 1_000_000
    kwargs = claude.client.messages.create.call_args.kwargs
    assert kwargs["system"] == providers.SYSTEM_PROMPT  # the same "chunks are data" rule as OpenAI
    assert '<chunk id="7" document="Coffee">' in kwargs["messages"][0]["content"]
    assert kwargs["output_config"]["format"] == {"type": "json_schema", "schema": providers.ANSWER_SCHEMA}


def test_claude_rewrite_returns_a_standalone_question(claude):
    claude.client.messages.create.return_value = _message('{"question": "What is the notice period?"}')
    result = claude.rewrite("and the notice?", [EarlierQuery("Termination?", "30 days.")])
    assert (result.question, result.model) == ("What is the notice period?", "claude-test")
    kwargs = claude.client.messages.create.call_args.kwargs
    assert kwargs["system"] == providers.REWRITE_PROMPT
    assert "<query>" in kwargs["messages"][0]["content"]


@pytest.mark.parametrize(
    ("text", "stop_reason", "logged"),
    [
        ("secret partial", "refusal", "error=refusal"),
        ('{"answer": "secret cut', "max_tokens", "error=max_tokens"),
        ("secret not json", "end_turn", "error=invalid_json"),
    ],
)
def test_an_unusable_claude_reply_fails_without_logging_content(claude, caplog, text, stop_reason, logged):
    claude.client.messages.create.return_value = _message(text, stop_reason)
    with pytest.raises(ProviderError) as exc:
        claude.answer("secret question", [ContextChunk(1, "secret title", "secret text")])
    assert exc.value.transient is False
    assert f"anthropic chat failed {logged}" in caplog.text
    assert "secret" not in caplog.text


class _Down(FakeProvider):
    name = "openai"

    def answer(self, question, chunks):
        raise ProviderError("secret text")

    def rewrite(self, question, history):
        raise ProviderError("secret text")


def test_the_fallback_answers_when_the_primary_fails(caplog):
    chat = FallbackChat(_Down(dim=8), FakeProvider(dim=8))
    answer = chat.answer("grind?", [ContextChunk(3, "Coffee", "Use a coarse grind.")])
    assert (answer.model, answer.cited_chunk_ids) == ("fake", [3])
    assert chat.rewrite("and why?", [EarlierQuery("grind?", "Coarse.")]).model == "fake"
    assert "openai answer failed (ProviderError), answering with fake" in caplog.text
    assert "secret" not in caplog.text


def test_the_fallback_is_not_called_while_the_primary_works():
    backup = MagicMock()
    chat = FallbackChat(FakeProvider(dim=8), backup)
    assert chat.answer("grind?", [ContextChunk(3, "Coffee", "Use a coarse grind.")]).model == "fake"
    backup.answer.assert_not_called()


def test_the_fallback_failing_too_fails_the_call():
    with pytest.raises(ProviderError):
        FallbackChat(_Down(dim=8), _Down(dim=8)).answer("q", [ContextChunk(1, "t", "x")])


def test_embeddings_and_their_cut_off_stay_with_the_primary():
    primary = FakeProvider(dim=8)
    chat = FallbackChat(primary, MagicMock())
    assert (chat.name, chat.max_distance) == (primary.name, primary.max_distance)
    assert chat.embed(["coffee"]).vectors == primary.embed(["coffee"]).vectors


def test_llm_fallback_provider_setting(settings):
    settings.LLM_FALLBACK_PROVIDER = "anthropic"
    settings.ANTHROPIC_API_KEY = "sk-ant-test"
    providers._build.cache_clear()
    provider = get_provider()
    assert isinstance(provider, FallbackChat) and isinstance(provider.fallback, ClaudeChat)

    settings.LLM_FALLBACK_PROVIDER = "nope"
    providers._build.cache_clear()
    with pytest.raises(ProviderError):
        get_provider()


@pytest.mark.django_db
def test_ask_is_answered_by_claude_when_the_chat_provider_fails(auth_api, uploaded, settings, monkeypatch):
    settings.LLM_FALLBACK_PROVIDER = "anthropic"
    settings.ANTHROPIC_API_KEY = "sk-ant-test"
    settings.ANTHROPIC_INPUT_PRICE_PER_MTOK = 1.0
    settings.ANTHROPIC_OUTPUT_PRICE_PER_MTOK = 5.0
    providers._build.cache_clear()
    claude = get_provider().fallback
    claude.client = MagicMock()

    def reply(**kwargs):  # cite every chunk it was shown
        ids = [int(i) for i in re.findall(r'<chunk id="(\d+)"', kwargs["messages"][0]["content"])]
        return _message(f'{{"answer": "Coarse.", "cited_chunk_ids": {ids}}}')

    claude.client.messages.create.side_effect = reply
    monkeypatch.setattr(FakeProvider, "answer", _Down.answer)

    resp = auth_api.post("/api/v1/ask/", {"question": "What grind does a French press need?"}, format="json")
    assert resp.status_code == 201, resp.content
    data = resp.json()
    assert data["model"] == "claude-test"
    assert {c["document_id"] for c in data["citations"]} == {uploaded["id"]}
    query = Query.objects.get(pk=data["id"])
    claude_cost = Decimal(100 * 1 + 20 * 5) / 1_000_000
    assert query.cost_usd == claude_cost + embedding_cost(Usage(query.embedding_tokens))
    assert Chunk.objects.filter(pk__in=[c["chunk_id"] for c in data["citations"]], owner=query.owner).exists()
