"""Tool-calling chat models for the agent: one vendor-neutral interface, three implementations.

The agent loop (`apps/qa/agent.py`) never sees a vendor's message format. It opens an
`AgentSession`, asks it for the next `AgentTurn` (text plus `ToolCall`s), runs the tools itself
and hands back `ToolResult`s. Each session keeps its own transcript in its vendor's shape, which
matters for Claude: its thinking blocks must go back to the API unchanged.

`FakeAgentModel` is deterministic and offline (tests, CI and the agent eval).
`AnthropicAgentModel` uses the Claude Messages API, `OpenAIAgentModel` Chat Completions.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Protocol, cast

from django.conf import settings

from .providers import FakeProvider, ProviderError
from .tracing import llm_call, set_attributes
from .types import ContextChunk, Usage

if TYPE_CHECKING:
    from anthropic.types import MessageParam, ToolParam
    from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

FINAL_ANSWER = "final_answer"
SEARCH = "search_documents"


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call. `parameters` is a JSON schema that is valid under both vendors'
    strict modes: every property required, `additionalProperties: false`, optional values as
    `anyOf [..., null]`, and no numeric or length constraints (the tool validates those)."""

    name: str
    description: str
    parameters: dict


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class AgentTurn:
    """One model response: any text it wrote and the tools it wants run."""

    text: str
    tool_calls: list[ToolCall]
    model: str
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = ""


class AgentSession(Protocol):
    def step(self) -> AgentTurn:
        """Call the model once on the transcript so far."""
        ...

    def add_tool_results(self, results: list[ToolResult]) -> None:
        """Answer every tool call of the last turn, in one message."""
        ...

    def add_reminder(self, text: str) -> None:
        """Append an operator note, e.g. when the model stopped without calling final_answer."""
        ...


class AgentModel(Protocol):
    name: str
    model: str
    input_price_per_mtok: float
    output_price_per_mtok: float

    def start(self, system: str, question: str, tools: list[ToolSpec]) -> AgentSession: ...


# ---------------------------------------------------------------------------------------------
# Fake: a scripted policy that exercises the loop end to end, offline.

_CHUNK_RE = re.compile(r'<chunk id="(\d+)" document_id="\d+" document="[^"]*">\n(.*?)\n</chunk>', re.S)
# "What X? And what Y?" / "X; Y" / "X, and Y" -> sub-questions, at most 3.
_SPLIT_RE = re.compile(r"\?\s*(?:and\s+)?|;\s*|,\s+and\s+", re.I)


def _sub_questions(question: str) -> list[str]:
    parts = [p.strip(" ,.") for p in _SPLIT_RE.split(question)]
    return [p for p in parts if p][:3] or [question]


class _FakeSession:
    def __init__(self, question: str, tools: list[ToolSpec]) -> None:
        self.question = question
        self.subs = _sub_questions(question)
        self.tool_names = {t.name for t in tools}
        self.results: list[ToolResult] = []
        self.calls: list[ToolCall] = []
        self.turns = 0

    def step(self) -> AgentTurn:
        self.turns += 1
        if self.turns == 1:
            self.calls = [
                ToolCall(f"fake-{i}", SEARCH, {"query": sub, "document_ids": None, "top_k": 3})
                for i, sub in enumerate(self.subs)
            ]
            return self._turn("", self.calls, "tool_use")
        return self._turn("", [self._final_answer()], "tool_use")

    def _final_answer(self) -> ToolCall:
        by_call = {r.call_id: r for r in self.results}
        answers: list[str] = []
        cited: list[int] = []
        extractor = FakeProvider(dim=8)  # only its extractive answer is used, never embeddings
        for call, sub in zip(self.calls, self.subs, strict=False):
            result = by_call.get(call.id)
            if result is None or result.is_error:
                continue
            chunks = [ContextChunk(int(cid), "", text) for cid, text in _CHUNK_RE.findall(result.content)]
            if not chunks:
                continue
            answer = extractor.answer(sub, chunks)
            answers.append(answer.answer)
            cited.extend(answer.cited_chunk_ids)
        text = " ".join(answers) if answers else "I don't know based on the uploaded documents."
        return ToolCall("fake-final", FINAL_ANSWER, {"answer": text, "cited_chunk_ids": cited})

    def _turn(self, text: str, calls: list[ToolCall], finish: str) -> AgentTurn:
        seen = " ".join(r.content for r in self.results)
        return AgentTurn(
            text=text,
            tool_calls=calls,
            model="fake",
            usage=Usage(input_tokens=len((self.question + seen).split()), output_tokens=10 * len(calls)),
            finish_reason=finish,
        )

    def add_tool_results(self, results: list[ToolResult]) -> None:
        self.results.extend(results)

    def add_reminder(self, text: str) -> None:
        pass


class FakeAgentModel:
    """Searches once per sub-question, then answers each from its best chunk."""

    name = "fake"
    model = "fake"

    def __init__(self) -> None:
        self.input_price_per_mtok = settings.CHAT_INPUT_PRICE_PER_MTOK
        self.output_price_per_mtok = settings.CHAT_OUTPUT_PRICE_PER_MTOK

    def start(self, system: str, question: str, tools: list[ToolSpec]) -> AgentSession:
        return _FakeSession(question, tools)


# ---------------------------------------------------------------------------------------------
# Claude (Messages API, manual tool loop)


def _transient(status_code: int) -> bool:
    return status_code in (408, 409, 429) or status_code >= 500


class _AnthropicSession:
    def __init__(self, model: AnthropicAgentModel, system: str, question: str, tools: list[ToolSpec]) -> None:
        self.m = model
        self.system = system
        self.tools: list[ToolParam] = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters, "strict": True}
            for t in tools
        ]
        self.messages: list[MessageParam] = [{"role": "user", "content": question}]

    def step(self) -> AgentTurn:
        anthropic = self.m.sdk
        with llm_call("chat", self.m.name, self.m.model) as span:
            try:
                resp = self.m.client.messages.create(
                    model=self.m.model,
                    max_tokens=settings.AGENT_MAX_OUTPUT_TOKENS,
                    system=self.system,
                    tools=self.tools,
                    tool_choice={"type": "auto"},
                    output_config={"effort": cast(Any, self.m.effort)},
                    messages=self.messages,
                )
            except anthropic.APIStatusError as exc:
                raise ProviderError(
                    f"claude call failed: {exc.status_code}", transient=_transient(exc.status_code)
                ) from exc
            except anthropic.APIError as exc:  # connection errors and timeouts
                raise ProviderError("claude call failed", transient=True) from exc
            usage = resp.usage
            # input_tokens excludes cache reads and writes; count them so cost is never understated.
            input_tokens = (
                usage.input_tokens
                + (usage.cache_read_input_tokens or 0)
                + (usage.cache_creation_input_tokens or 0)
            )
            set_attributes(
                span,
                gen_ai__response__id=resp.id,
                gen_ai__response__model=resp.model,
                gen_ai__response__finish_reasons=[resp.stop_reason] if resp.stop_reason else None,
                gen_ai__usage__input_tokens=input_tokens,
                gen_ai__usage__output_tokens=usage.output_tokens,
            )

        if resp.stop_reason == "refusal":
            raise ProviderError("model declined the request", transient=False)
        if resp.stop_reason == "max_tokens":
            # A tool call cut off mid-arguments can't be run safely.
            raise ProviderError("model hit the output limit", transient=False)
        # Append the whole content, thinking blocks included: the API needs them back unchanged.
        self.messages.append({"role": "assistant", "content": resp.content})
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        text = "".join(b.text for b in resp.content if b.type == "text")
        return AgentTurn(
            text=text,
            tool_calls=calls,
            model=resp.model,
            usage=Usage(input_tokens, usage.output_tokens),
            finish_reason=resp.stop_reason or "",
        )

    def add_tool_results(self, results: list[ToolResult]) -> None:
        self.messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": r.call_id,
                        "content": r.content,
                        "is_error": r.is_error,
                    }
                    for r in results
                ],
            }
        )

    def add_reminder(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


class AnthropicAgentModel:
    name = "anthropic"

    def __init__(self) -> None:
        import anthropic

        if not settings.ANTHROPIC_API_KEY:
            raise ProviderError("ANTHROPIC_API_KEY is not set", transient=False)
        self.sdk = anthropic
        self.client = anthropic.Anthropic(
            api_key=settings.ANTHROPIC_API_KEY,
            timeout=60,
            max_retries=2,
            # The SDK's own spans nest under ours. Pin metadata-only so an environment variable
            # can never switch on prompt and completion capture (telemetry carries no content).
            open_telemetry={"traces": {"content_mode": "metadata_only"}},
        )
        self.model = settings.ANTHROPIC_MODEL
        self.effort = settings.ANTHROPIC_EFFORT
        self.input_price_per_mtok = settings.ANTHROPIC_INPUT_PRICE_PER_MTOK
        self.output_price_per_mtok = settings.ANTHROPIC_OUTPUT_PRICE_PER_MTOK

    def start(self, system: str, question: str, tools: list[ToolSpec]) -> AgentSession:
        return _AnthropicSession(self, system, question, tools)


# ---------------------------------------------------------------------------------------------
# OpenAI (Chat Completions with function tools)


class _OpenAISession:
    def __init__(self, model: OpenAIAgentModel, system: str, question: str, tools: list[ToolSpec]) -> None:
        self.m = model
        self.tools: list[ChatCompletionToolParam] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                    "strict": True,
                },
            }
            for t in tools
        ]
        self.messages: list[ChatCompletionMessageParam] = [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]

    def step(self) -> AgentTurn:
        openai = self.m.sdk
        with llm_call("chat", self.m.name, self.m.model) as span:
            try:
                resp = self.m.client.chat.completions.create(
                    model=self.m.model, messages=self.messages, tools=self.tools
                )
            except openai.APIStatusError as exc:
                raise ProviderError(
                    f"chat completion failed: {exc.status_code}", transient=_transient(exc.status_code)
                ) from exc
            except openai.OpenAIError as exc:
                raise ProviderError("chat completion failed", transient=True) from exc
            choice = resp.choices[0]
            set_attributes(
                span,
                gen_ai__response__id=resp.id,
                gen_ai__response__model=resp.model,
                gen_ai__response__finish_reasons=[choice.finish_reason] if choice.finish_reason else None,
                gen_ai__usage__input_tokens=resp.usage.prompt_tokens if resp.usage else None,
                gen_ai__usage__output_tokens=resp.usage.completion_tokens if resp.usage else None,
            )
        message = choice.message
        if getattr(message, "refusal", None):
            raise ProviderError("model declined the request", transient=False)
        if choice.finish_reason == "length":
            raise ProviderError("model hit the output limit", transient=False)
        function_calls = [tc for tc in message.tool_calls or [] if tc.type == "function"]
        calls: list[ToolCall] = []
        for tc in function_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"__invalid_json__": True}  # reported back to the model as a tool error
            calls.append(ToolCall(tc.id, tc.function.name, args if isinstance(args, dict) else {}))
        self.messages.append(
            {  # type: ignore[arg-type,misc]
                "role": "assistant",
                "content": message.content,
                **(
                    {
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                            }
                            for tc in function_calls
                        ]
                    }
                    if function_calls
                    else {}
                ),
            }
        )
        return AgentTurn(
            text=message.content or "",
            tool_calls=calls,
            model=resp.model,
            usage=Usage(
                resp.usage.prompt_tokens if resp.usage else 0,
                resp.usage.completion_tokens if resp.usage else 0,
            ),
            finish_reason=choice.finish_reason or "",
        )

    def add_tool_results(self, results: list[ToolResult]) -> None:
        for r in results:
            content = f"Error: {r.content}" if r.is_error else r.content
            self.messages.append({"role": "tool", "tool_call_id": r.call_id, "content": content})

    def add_reminder(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


class OpenAIAgentModel:
    name = "openai"

    def __init__(self) -> None:
        import openai

        if not settings.OPENAI_API_KEY:
            raise ProviderError("OPENAI_API_KEY is not set", transient=False)
        self.sdk = openai
        self.client = openai.OpenAI(api_key=settings.OPENAI_API_KEY, timeout=60, max_retries=2)
        self.model = settings.OPENAI_CHAT_MODEL
        self.input_price_per_mtok = settings.CHAT_INPUT_PRICE_PER_MTOK
        self.output_price_per_mtok = settings.CHAT_OUTPUT_PRICE_PER_MTOK

    def start(self, system: str, question: str, tools: list[ToolSpec]) -> AgentSession:
        return _OpenAISession(self, system, question, tools)


@lru_cache(maxsize=1)
def _build(name: str) -> AgentModel:
    if name == "fake":
        return FakeAgentModel()
    if name == "anthropic":
        return AnthropicAgentModel()
    if name == "openai":
        return OpenAIAgentModel()
    raise ProviderError(f"unknown AGENT_PROVIDER: {name}", transient=False)


def get_agent_model() -> AgentModel:
    return _build(settings.AGENT_PROVIDER)
