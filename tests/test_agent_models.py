"""Vendor adapters for the agent, against stubbed clients (no network, no key)."""

from unittest.mock import MagicMock

import anthropic
import httpx2 as httpx
import pytest
from anthropic.types import Message

from rag import agent_models
from rag.agent_models import (
    AnthropicAgentModel,
    FakeAgentModel,
    ToolResult,
    ToolSpec,
    get_agent_model,
)
from rag.providers import ProviderError
from rag.types import Usage

TOOLS = [
    ToolSpec(
        "calculate",
        "Arithmetic.",
        {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
            "additionalProperties": False,
        },
    )
]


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
def claude(settings):
    settings.ANTHROPIC_API_KEY = "sk-ant-test"
    model = AnthropicAgentModel()
    model.client = MagicMock()
    return model


def test_claude_requires_a_key(settings):
    settings.ANTHROPIC_API_KEY = ""
    with pytest.raises(ProviderError) as exc:
        AnthropicAgentModel()
    assert exc.value.transient is False


def test_claude_sdk_tracing_is_pinned_to_metadata_only(settings):
    settings.ANTHROPIC_API_KEY = "sk-ant-test"
    assert AnthropicAgentModel().client.open_telemetry["traces"]["content_mode"] == "metadata_only"


def test_claude_turn_request_and_transcript(claude, settings):
    settings.ANTHROPIC_MODEL = "claude-haiku-5-5"
    claude.model = settings.ANTHROPIC_MODEL
    claude.client.messages.create.return_value = _message(
        [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "Let me check."},
            {"type": "tool_use", "id": "tu_1", "name": "calculate", "input": {"expression": "30 * 16"}},
        ],
        cache_read_input_tokens=40,
        cache_creation_input_tokens=10,
    )
    session = claude.start("system prompt", "question?", TOOLS)
    turn = session.step()

    kwargs = claude.client.messages.create.call_args.kwargs
    assert kwargs["model"] == "claude-haiku-5-5"
    assert kwargs["system"] == "system prompt"
    assert kwargs["tool_choice"] == {
        "type": "auto"
    }  # never forced: some models reject it, and it skips thinking
    assert kwargs["output_config"] == {"effort": settings.ANTHROPIC_EFFORT}
    assert kwargs["tools"][0]["strict"] is True
    assert kwargs["tools"][0]["input_schema"]["additionalProperties"] is False
    assert "thinking" not in kwargs  # adaptive by default; effort is the only control

    assert turn.text == "Let me check."
    assert [(c.id, c.name, c.arguments) for c in turn.tool_calls] == [
        ("tu_1", "calculate", {"expression": "30 * 16"})
    ]
    assert turn.usage == Usage(150, 20)  # cache reads and writes count as input
    assert turn.model == "claude-haiku-5-5"

    session.add_tool_results([ToolResult("tu_1", "480"), ToolResult("tu_2", "bad", is_error=True)])
    assistant, results = session.messages[1], session.messages[2]
    # The assistant turn goes back whole, thinking block included.
    assert assistant["role"] == "assistant" and assistant["content"][0].type == "thinking"
    assert results == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": "480", "is_error": False},
            {"type": "tool_result", "tool_use_id": "tu_2", "content": "bad", "is_error": True},
        ],
    }
    session.add_reminder("call final_answer")
    assert session.messages[-1] == {"role": "user", "content": "call final_answer"}


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_claude_unusable_stops_keep_their_usage(claude, stop_reason):
    """A refused or cut-off response is billed, so the turn comes back (to be charged) marked
    unusable, and a tool call cut off mid-arguments is never handed to the loop."""
    claude.client.messages.create.return_value = _message(
        [{"type": "tool_use", "id": "tu_1", "name": "calculate", "input": {}}], stop_reason
    )
    turn = claude.start("s", "q", TOOLS).step()
    assert turn.unusable
    assert turn.tool_calls == []
    assert turn.usage == Usage(100, 20)


def test_claude_usable_turn_is_not_marked(claude):
    claude.client.messages.create.return_value = _message([{"type": "text", "text": "hi"}], "end_turn")
    assert claude.start("s", "q", TOOLS).step().unusable == ""


@pytest.mark.parametrize(("status_code", "transient"), [(400, False), (401, False), (429, True), (529, True)])
def test_claude_status_errors(claude, status_code, transient, caplog):
    response = httpx.Response(status_code, request=httpx.Request("POST", "https://api.anthropic.com"))
    claude.client.messages.create.side_effect = anthropic.APIStatusError(
        "secret text", response=response, body=None
    )
    with pytest.raises(ProviderError) as exc:
        claude.start("s", "secret text", TOOLS).step()
    assert exc.value.transient is transient
    assert f"claude call failed status={status_code} error=APIStatusError" in caplog.text
    assert "secret text" not in caplog.text


def test_claude_connection_error_is_transient(claude, caplog):
    claude.client.messages.create.side_effect = anthropic.APIConnectionError(
        request=httpx.Request("POST", "https://api.anthropic.com")
    )
    with pytest.raises(ProviderError) as exc:
        claude.start("s", "q", TOOLS).step()
    assert exc.value.transient is True
    assert "claude call failed error=APIConnectionError" in caplog.text


# --- selection -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "cls"),
    [("fake", FakeAgentModel), ("anthropic", AnthropicAgentModel)],
)
def test_agent_provider_setting_selects_the_model(settings, name, cls):
    settings.AGENT_PROVIDER = name
    settings.ANTHROPIC_API_KEY = "k"
    agent_models._build.cache_clear()
    assert isinstance(get_agent_model(), cls)


def test_unknown_agent_provider(settings, caplog):
    settings.AGENT_PROVIDER = "nope"
    agent_models._build.cache_clear()
    with pytest.raises(ProviderError):
        get_agent_model()
    assert "agent model setup failed: unknown AGENT_PROVIDER: nope" in caplog.text
