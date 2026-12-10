"""What only the LangGraph runtime has: its graph, LangSmith kept off, and Claude through
langchain-anthropic's ChatAnthropic (a stubbed Anthropic client: no network, no key).

The behaviour both runtimes share (guards, tool isolation, budget, citations, spans) is tested
on both in test_agent.py."""

from decimal import Decimal
from unittest.mock import MagicMock

import anthropic
import httpx2 as httpx
import pytest
from anthropic.types import Message
from langsmith.utils import tracing_is_enabled

from apps.documents.models import Chunk
from apps.documents.services import Upload, ingest
from apps.qa import agent as agent_module
from apps.qa import langgraph_agent
from apps.qa.agent import SYSTEM_PROMPT, TOOLS, run_agent
from apps.qa.models import AgentRun
from rag.agent_models import AgentTurn, AnthropicAgentModel, ToolCall
from rag.langchain_models import SessionChatModel
from rag.providers import ProviderError
from rag.types import Usage

from .conftest import COFFEE
from .test_tracing import _all_span_text, _by_name

pytestmark = pytest.mark.django_db


@pytest.fixture
def coffee_doc(user):
    return ingest(user, Upload("coffee.md", "text/markdown", COFFEE))


def _message(content: list[dict], stop_reason: str = "tool_use", **usage) -> Message:
    return Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 20, **usage},
        }
    )


@pytest.fixture
def claude(settings, monkeypatch):
    """Claude on a stubbed client. Queue responses with `claude.reply(...)`; read the requests
    ChatAnthropic sent from `claude.requests`."""
    settings.ANTHROPIC_API_KEY = "sk-ant-test"
    model = AnthropicAgentModel()
    model.client = MagicMock()
    queue: list = []
    requests: list[dict] = []

    def create(**payload):
        requests.append(payload)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        raw = MagicMock()
        raw.parse.return_value = item
        return raw

    model.client.messages.with_raw_response.create.side_effect = create
    model.reply = queue.append
    model.requests = requests
    monkeypatch.setattr(agent_module, "get_agent_model", lambda: model)
    return model


# --- the graph ------------------------------------------------------------------------------


def test_graph_shape():
    g = langgraph_agent.graph().get_graph()
    assert set(g.nodes) == {"__start__", "agent", "tools", "remind", "reject_answer", "__end__"}
    edges = {(e.source, e.target) for e in g.edges}
    assert ("agent", "tools") in edges and ("tools", "agent") in edges
    assert ("agent", "__end__") in edges and ("__start__", "agent") in edges
    assert {("remind", "agent"), ("reject_answer", "agent")} <= edges


def test_graph_is_compiled_once_and_shared_between_runs(user, coffee_doc):
    assert langgraph_agent.graph() is langgraph_agent.graph()
    run_agent(user, "grind?", runtime="langgraph")
    run_agent(user, "temperature?", runtime="langgraph")
    assert langgraph_agent.graph.cache_info().currsize == 1


def test_langsmith_stays_off_even_when_the_environment_turns_it_on(user, monkeypatch):
    """LangSmith would ship prompts and Chunks to a third party: telemetry carries no content."""
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    seen = {}

    class Spy:
        name, model, input_price_per_mtok, output_price_per_mtok = "spy", "spy-1", 1.0, 1.0

        def start(self, system, question, tools):
            return self

        def step(self):
            seen["tracing"] = tracing_is_enabled()
            return AgentTurn(
                "", [ToolCall("f", "final_answer", {"answer": "x", "cited_chunk_ids": []})], "spy-1"
            )

    monkeypatch.setattr(agent_module, "get_agent_model", Spy)
    assert run_agent(user, "q", runtime="langgraph").status == AgentRun.Status.ANSWERED
    assert seen["tracing"] is False


def test_session_chat_model_hands_over_results_and_reminders_in_order():
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    class Recorder:
        def __init__(self):
            self.log = []

        def step(self):
            self.log.append("step")
            return AgentTurn("", [], "m", Usage(3, 4), "end_turn")

        def add_tool_results(self, results):
            self.log.append(("results", [(r.call_id, r.content, r.is_error) for r in results]))

        def add_reminder(self, text):
            self.log.append(("reminder", text))

    session = Recorder()
    chat = SessionChatModel(session=session)
    history = [SystemMessage("s"), HumanMessage("question")]
    reply = chat.invoke(history)
    assert reply.usage_metadata["total_tokens"] == 7
    history += [
        reply,
        ToolMessage([{"type": "text", "text": "a"}, {"type": "image"}], tool_call_id="1"),
        ToolMessage("b", tool_call_id="2", status="error"),
        HumanMessage("answer now"),
    ]
    chat.invoke(history)
    history += [AIMessage(""), HumanMessage("again")]
    chat.invoke(history)
    assert session.log == [
        "step",
        ("results", [("1", "a", False), ("2", "b", True)]),
        ("reminder", "answer now"),
        "step",
        ("reminder", "again"),
        "step",
    ]
    assert chat.bind_tools([]) is chat


# --- Claude through ChatAnthropic ------------------------------------------------------------


def test_claude_requests_match_the_hand_written_loop(user, coffee_doc, claude, settings):
    chunk = Chunk.objects.filter(document=coffee_doc).first()
    claude.reply(
        _message(
            [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {
                    "type": "tool_use",
                    "id": "tu_1",
                    "name": "search_documents",
                    "input": {"query": "French press grind", "document_ids": None, "top_k": None},
                },
            ],
            cache_read_input_tokens=40,
            cache_creation_input_tokens=10,
        )
    )
    claude.reply(
        _message(
            [
                {
                    "type": "tool_use",
                    "id": "tu_2",
                    "name": "final_answer",
                    "input": {"answer": "Coarse.", "cited_chunk_ids": [chunk.pk]},
                }
            ]
        )
    )
    run = run_agent(user, "What grind does a French press need?", runtime="langgraph")

    assert (run.status, run.answer, run.runtime) == (AgentRun.Status.ANSWERED, "Coarse.", "langgraph")
    assert run.provider == "anthropic" and run.model_calls == 2
    assert list(run.cited_chunks.values_list("pk", flat=True)) == [chunk.pk]
    assert run.input_tokens == 150 + 100  # cache reads and writes count as input
    assert run.cost_usd > 0

    first, second = claude.requests
    assert first["model"] == settings.ANTHROPIC_MODEL
    assert first["max_tokens"] == settings.AGENT_MAX_OUTPUT_TOKENS
    assert first["output_config"] == {"effort": settings.ANTHROPIC_EFFORT}
    assert first["tool_choice"] == {"type": "auto"}  # never forced (ADR 0007)
    assert "thinking" not in first
    assert first["system"] in (SYSTEM_PROMPT, [{"type": "text", "text": SYSTEM_PROMPT}])
    # The very same strict schemas the loop sends.
    sent = {t["name"]: t for t in first["tools"]}
    assert set(sent) == {t.name for t in TOOLS}
    for spec in TOOLS:
        assert sent[spec.name]["input_schema"] == spec.parameters
        assert sent[spec.name]["strict"] is True
    # The thinking block goes back unchanged, followed by the tool result.
    assistant = second["messages"][1]
    assert assistant["role"] == "assistant" and assistant["content"][0]["type"] == "thinking"
    assert assistant["content"][0]["signature"] == "sig"
    result = second["messages"][2]["content"][0]
    assert result["type"] == "tool_result" and result["tool_use_id"] == "tu_1"
    assert "coarse grind" in str(result["content"])


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_claude_unusable_response_is_charged_then_fails_the_run(user, claude, stop_reason):
    claude.reply(_message([{"type": "text", "text": "No."}], stop_reason=stop_reason, output_tokens=16000))
    with pytest.raises(ProviderError) as exc:
        run_agent(user, "q", runtime="langgraph")
    assert exc.value.transient is False
    saved = AgentRun.objects.get(owner=user)
    assert saved.status == AgentRun.Status.FAILED
    assert saved.cost_usd == Decimal("0.00801000")  # 100 in + 16000 out at Haiku 5.5 prices


def _status_error(status_code: int) -> anthropic.APIStatusError:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status_code, request=request)
    return anthropic.APIStatusError("boom", response=response, body=None)


@pytest.mark.parametrize(("status_code", "transient"), [(529, True), (429, True), (400, False)])
def test_claude_errors_become_provider_errors(user, claude, status_code, transient):
    claude.reply(_status_error(status_code))
    with pytest.raises(ProviderError) as exc:
        run_agent(user, "q", runtime="langgraph")
    assert exc.value.transient is transient
    assert AgentRun.objects.get(owner=user).status == AgentRun.Status.FAILED


def test_claude_connection_error_is_transient(user, claude):
    claude.reply(anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com")))
    with pytest.raises(ProviderError) as exc:
        run_agent(user, "q", runtime="langgraph")
    assert exc.value.transient is True


def test_claude_spans_carry_no_content(spans, user, coffee_doc, claude):
    claude.reply(
        _message(
            [
                {
                    "type": "tool_use",
                    "id": "f",
                    "name": "final_answer",
                    "input": {"answer": "Coarse grind.", "cited_chunk_ids": []},
                }
            ]
        )
    )
    spans.clear()
    run_agent(user, "What grind does a French press need?", runtime="langgraph")
    by_name = _by_name(spans)
    llm = by_name["chat claude-haiku-5-5"]
    assert llm.attributes["gen_ai.provider.name"] == "anthropic"
    assert llm.attributes["gen_ai.usage.output_tokens"] == 20
    assert llm.attributes["gen_ai.response.finish_reasons"] == ("tool_use",)
    assert by_name["invoke_agent document-research"].attributes["agent.runtime"] == "langgraph"
    text = _all_span_text(spans).lower()
    for content in ("french press", "coarse", "coffee.md"):
        assert content not in text
