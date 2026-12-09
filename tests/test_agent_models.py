"""Vendor adapters for the agent, against stubbed clients (no network, no key)."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import anthropic
import httpx2 as httpx
import openai
import pytest
from anthropic.types import Message

from rag import agent_models
from rag.agent_models import (
    AnthropicAgentModel,
    FakeAgentModel,
    OpenAIAgentModel,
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
    assert kwargs["tool_choice"] == {"type": "auto"}  # forced tool use is a 400 on current models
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
def test_claude_unusable_stops_raise(claude, stop_reason):
    claude.client.messages.create.return_value = _message([{"type": "text", "text": "..."}], stop_reason)
    with pytest.raises(ProviderError) as exc:
        claude.start("s", "q", TOOLS).step()
    assert exc.value.transient is False


@pytest.mark.parametrize(("status_code", "transient"), [(400, False), (401, False), (429, True), (529, True)])
def test_claude_status_errors(claude, status_code, transient):
    response = httpx.Response(status_code, request=httpx.Request("POST", "https://api.anthropic.com"))
    claude.client.messages.create.side_effect = anthropic.APIStatusError(
        "error", response=response, body=None
    )
    with pytest.raises(ProviderError) as exc:
        claude.start("s", "q", TOOLS).step()
    assert exc.value.transient is transient


def test_claude_connection_error_is_transient(claude):
    claude.client.messages.create.side_effect = anthropic.APIConnectionError(
        request=httpx.Request("POST", "https://api.anthropic.com")
    )
    with pytest.raises(ProviderError) as exc:
        claude.start("s", "q", TOOLS).step()
    assert exc.value.transient is True


# --- OpenAI ----------------------------------------------------------------------------------


@pytest.fixture
def gpt(settings):
    settings.OPENAI_API_KEY = "sk-test"
    model = OpenAIAgentModel()
    model.client = MagicMock()
    return model


def _completion(content=None, tool_calls=None, finish="tool_calls", refusal=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls, refusal=refusal)
    return SimpleNamespace(
        id="chatcmpl-1",
        model="gpt-test",
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=90, completion_tokens=12),
    )


def _tool_call(id_, name, arguments):
    return SimpleNamespace(id=id_, type="function", function=SimpleNamespace(name=name, arguments=arguments))


def test_openai_requires_a_key(settings):
    settings.OPENAI_API_KEY = ""
    with pytest.raises(ProviderError):
        OpenAIAgentModel()


def test_openai_turn_request_and_transcript(gpt):
    gpt.client.chat.completions.create.return_value = _completion(
        tool_calls=[
            _tool_call("c1", "calculate", json.dumps({"expression": "1 + 1"})),
            _tool_call("c2", "calculate", "{not json"),
        ]
    )
    session = gpt.start("system prompt", "question?", TOOLS)
    turn = session.step()

    kwargs = gpt.client.chat.completions.create.call_args.kwargs
    assert kwargs["messages"][0] == {"role": "system", "content": "system prompt"}
    assert kwargs["tools"][0]["function"]["strict"] is True
    assert [c.arguments for c in turn.tool_calls] == [{"expression": "1 + 1"}, {"__invalid_json__": True}]
    assert turn.usage == Usage(90, 12)

    session.add_tool_results([ToolResult("c1", "2"), ToolResult("c2", "invalid arguments", is_error=True)])
    assert session.messages[2]["tool_calls"][0]["id"] == "c1"
    assert session.messages[3] == {"role": "tool", "tool_call_id": "c1", "content": "2"}
    assert session.messages[4]["content"] == "Error: invalid arguments"


def test_openai_text_only_turn(gpt):
    gpt.client.chat.completions.create.return_value = _completion(content="Done.", finish="stop")
    session = gpt.start("s", "q", TOOLS)
    turn = session.step()
    assert turn.text == "Done." and turn.tool_calls == []
    assert "tool_calls" not in session.messages[-1]
    session.add_reminder("call final_answer")
    assert session.messages[-1]["role"] == "user"


@pytest.mark.parametrize(
    "completion", [_completion(refusal="no", finish="stop"), _completion(content="x", finish="length")]
)
def test_openai_unusable_turns_raise(gpt, completion):
    gpt.client.chat.completions.create.return_value = completion
    with pytest.raises(ProviderError):
        gpt.start("s", "q", TOOLS).step()


def test_openai_errors(gpt):
    response = httpx.Response(503, request=httpx.Request("POST", "https://api.openai.com"))
    gpt.client.chat.completions.create.side_effect = openai.APIStatusError(
        "down", response=response, body=None
    )
    with pytest.raises(ProviderError) as exc:
        gpt.start("s", "q", TOOLS).step()
    assert exc.value.transient is True
    gpt.client.chat.completions.create.side_effect = openai.APIConnectionError(
        request=httpx.Request("POST", "https://api.openai.com")
    )
    with pytest.raises(ProviderError):
        gpt.start("s", "q", TOOLS).step()


# --- selection -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "cls"),
    [("fake", FakeAgentModel), ("anthropic", AnthropicAgentModel), ("openai", OpenAIAgentModel)],
)
def test_agent_provider_setting_selects_the_model(settings, name, cls):
    settings.AGENT_PROVIDER = name
    settings.ANTHROPIC_API_KEY = "k"
    settings.OPENAI_API_KEY = "k"
    agent_models._build.cache_clear()
    assert isinstance(get_agent_model(), cls)


def test_unknown_agent_provider(settings):
    settings.AGENT_PROVIDER = "nope"
    agent_models._build.cache_clear()
    with pytest.raises(ProviderError):
        get_agent_model()
