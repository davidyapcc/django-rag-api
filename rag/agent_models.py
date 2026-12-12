"""Tool-calling chat models for the agent: one vendor-neutral interface, two implementations.

The agent loop (`apps/qa/agent.py`) never sees a vendor's message format. It opens an
`AgentSession`, asks it for the next `AgentTurn` (text plus `ToolCall`s), runs the tools itself
and hands back `ToolResult`s. Each session keeps its own transcript in its vendor's shape, which
matters for Claude: its thinking blocks must go back to the API unchanged.

`FakeAgentModel` is deterministic and offline (tests, CI and the agent eval).
`AnthropicAgentModel` uses the Claude Messages API.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Protocol, cast

from django.conf import settings

from .providers import FakeProvider, ProviderError
from .tracing import llm_call, set_attributes
from .types import ContextChunk, Usage

if TYPE_CHECKING:
    import anthropic
    from anthropic.types import MessageParam, ToolParam

logger = logging.getLogger(__name__)

FINAL_ANSWER = "final_answer"
SEARCH = "search_documents"


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call. `parameters` is a JSON schema that is valid under strict
    tool use: every property required, `additionalProperties: false`, optional values as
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
    # Set when the response was paid for but can't be used (refused, or cut off at the output
    # limit). The loop charges the turn first, then fails the run with this message.
    unusable: str = ""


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


# Stop reasons of a response that was billed but can't be acted on.
_UNUSABLE_STOPS = {"refusal": "model declined the request", "max_tokens": "model hit the output limit"}


def anthropic_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    """The tool definitions Claude gets on both runtimes. `strict` is set in each dict:
    ChatAnthropic's `bind_tools(strict=True)` passes tools already in Anthropic's format through
    unchanged, so the flag would be silently dropped."""
    return [
        {"name": t.name, "description": t.description, "input_schema": t.parameters, "strict": True}
        for t in tools
    ]


def anthropic_client() -> anthropic.Anthropic:
    """The Claude client for the agent and for the answer fallback (ADR 0011)."""
    import anthropic

    if not settings.ANTHROPIC_API_KEY:
        raise ProviderError("ANTHROPIC_API_KEY is not set", transient=False)
    return anthropic.Anthropic(
        api_key=settings.ANTHROPIC_API_KEY,
        timeout=60,
        max_retries=2,
        # The SDK's own spans nest under ours. Pin metadata-only so an environment variable
        # can never switch on prompt and completion capture (telemetry carries no content).
        open_telemetry={"traces": {"content_mode": "metadata_only"}},
    )


def billed_usage(usage: anthropic.types.Usage) -> Usage:
    """Claude's usage as billed: `input_tokens` excludes cache reads and writes, so add them, and
    cost is never understated."""
    input_tokens = (
        usage.input_tokens + (usage.cache_read_input_tokens or 0) + (usage.cache_creation_input_tokens or 0)
    )
    return Usage(input_tokens, usage.output_tokens)


@contextmanager
def claude_errors() -> Iterator[None]:
    """Anthropic SDK errors as ProviderErrors, so a Claude call fails the same way on both runtimes."""
    import anthropic

    try:
        yield
    except anthropic.APIStatusError as exc:
        # Never the message: it can echo the input.
        logger.warning("claude call failed status=%s error=%s", exc.status_code, type(exc).__name__)
        raise ProviderError(
            f"claude call failed: {exc.status_code}", transient=_transient(exc.status_code)
        ) from exc
    except anthropic.APIError as exc:  # connection errors and timeouts
        logger.warning("claude call failed error=%s", type(exc).__name__)
        raise ProviderError("claude call failed", transient=True) from exc


class _AnthropicSession:
    def __init__(self, model: AnthropicAgentModel, system: str, question: str, tools: list[ToolSpec]) -> None:
        self.m = model
        self.system = system
        self.tools = cast("list[ToolParam]", anthropic_tools(tools))
        self.messages: list[MessageParam] = [{"role": "user", "content": question}]

    def step(self) -> AgentTurn:
        with llm_call("chat", self.m.name, self.m.model) as span:
            with claude_errors():
                resp = self.m.client.messages.create(
                    model=self.m.model,
                    max_tokens=settings.AGENT_MAX_OUTPUT_TOKENS,
                    system=self.system,
                    tools=self.tools,
                    tool_choice={"type": "auto"},
                    output_config={"effort": cast(Any, self.m.effort)},
                    messages=self.messages,
                )
            usage = billed_usage(resp.usage)
            set_attributes(
                span,
                gen_ai__response__id=resp.id,
                gen_ai__response__model=resp.model,
                gen_ai__response__finish_reasons=[resp.stop_reason] if resp.stop_reason else None,
                gen_ai__usage__input_tokens=usage.input_tokens,
                gen_ai__usage__output_tokens=usage.output_tokens,
            )

        # A tool call cut off mid-arguments can't be run safely, so a cut-off turn is unusable too.
        unusable = _UNUSABLE_STOPS.get(resp.stop_reason or "", "")
        # Append the whole content, thinking blocks included: the API needs them back unchanged.
        self.messages.append({"role": "assistant", "content": resp.content})
        calls = [ToolCall(b.id, b.name, dict(b.input)) for b in resp.content if b.type == "tool_use"]
        text = "".join(b.text for b in resp.content if b.type == "text")
        return AgentTurn(
            text=text,
            tool_calls=[] if unusable else calls,
            model=resp.model,
            usage=usage,
            finish_reason=resp.stop_reason or "",
            unusable=unusable,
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
        self.client = anthropic_client()
        self.model = settings.ANTHROPIC_MODEL
        self.effort = settings.ANTHROPIC_EFFORT
        self.input_price_per_mtok = settings.ANTHROPIC_INPUT_PRICE_PER_MTOK
        self.output_price_per_mtok = settings.ANTHROPIC_OUTPUT_PRICE_PER_MTOK

    def start(self, system: str, question: str, tools: list[ToolSpec]) -> AgentSession:
        return _AnthropicSession(self, system, question, tools)


@lru_cache(maxsize=1)
def _build(name: str) -> AgentModel:
    if name == "fake":
        return FakeAgentModel()
    if name == "anthropic":
        return AnthropicAgentModel()
    raise ProviderError(f"unknown AGENT_PROVIDER: {name}", transient=False)


def get_agent_model() -> AgentModel:
    try:
        return _build(settings.AGENT_PROVIDER)
    except ProviderError as exc:
        # As in rag.providers.get_provider: the message names a setting and holds no content.
        logger.error("agent model setup failed: %s", exc)
        raise
