"""LangChain chat models for the LangGraph agent runtime (apps/qa/langgraph_agent.py).

Claude runs through `langchain_anthropic.ChatAnthropic`, built on the same Anthropic client as
`AnthropicAgentModel` (60 s timeout, 2 retries, SDK spans pinned to metadata-only) and bound to the
same strict tool schemas. Every other `AgentModel` (the offline fake, and the scripted models in
the tests) is wrapped in `SessionChatModel`, so the LangGraph runtime is exercised by exactly the
same scripts as the hand-written loop.
"""

from __future__ import annotations

from typing import Any

from django.conf import settings
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import ConfigDict

from .agent_models import AgentModel, AgentSession, AnthropicAgentModel, ToolResult, ToolSpec


def _text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")


class SessionChatModel(BaseChatModel):
    """Presents an `AgentSession` as a LangChain chat model. Each call hands the session what the
    graph added since the last call (tool results, then any reminder) and returns its next turn as
    an `AIMessage`. One instance serves one Agent run."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    session: Any
    handed_over: int = 0  # messages the session has already seen

    @property
    def _llm_type(self) -> str:
        return "agent-session"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Runnable[LanguageModelInput, AIMessage]:
        return self  # the session got its tools when it started

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        session: AgentSession = self.session
        results: list[ToolResult] = []
        for message in messages[self.handed_over :]:
            if isinstance(message, ToolMessage):
                results.append(ToolResult(message.tool_call_id, _text(message), message.status == "error"))
            elif isinstance(message, HumanMessage) and self.handed_over:  # a reminder, not the question
                if results:
                    session.add_tool_results(results)
                    results = []
                session.add_reminder(_text(message))
        if results:
            session.add_tool_results(results)
        self.handed_over = len(messages) + 1  # + the AIMessage returned below

        turn = session.step()
        message = AIMessage(
            content=turn.text,
            tool_calls=[
                {"name": c.name, "args": c.arguments, "id": c.id, "type": "tool_call"}
                for c in turn.tool_calls
            ],
            usage_metadata={
                "input_tokens": turn.usage.input_tokens,
                "output_tokens": turn.usage.output_tokens,
                "total_tokens": turn.usage.input_tokens + turn.usage.output_tokens,
            },
            response_metadata={
                "model_name": turn.model,
                "stop_reason": turn.finish_reason,
                "unusable": turn.unusable,
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])


def anthropic_tools(tools: list[ToolSpec]) -> list[dict]:
    """The tool definitions exactly as the hand-written loop sends them. `strict` is set here:
    `bind_tools(strict=True)` passes tools already in Anthropic's format through unchanged, so
    the flag would be silently dropped."""
    return [
        {"name": t.name, "description": t.description, "input_schema": t.parameters, "strict": True}
        for t in tools
    ]


def chat_model(
    model: AgentModel, system: str, question: str, tools: list[ToolSpec]
) -> tuple[Runnable[LanguageModelInput, AIMessage], bool]:
    """A chat model for one Agent run, with the tools bound; and whether it is a vendor model
    (Claude) rather than a session wrapper."""
    if isinstance(model, AnthropicAgentModel):
        from langchain_anthropic import ChatAnthropic

        params: dict[str, Any] = {  # a dict: mypy can't see ChatAnthropic's pydantic aliases
            "model": model.model,
            "max_tokens": settings.AGENT_MAX_OUTPUT_TOKENS,
            "effort": model.effort,
            "client": model.client,  # same timeout, retries and metadata-only SDK spans as the loop
            "api_key": settings.ANTHROPIC_API_KEY,
        }
        claude = ChatAnthropic(**params)
        # tool_choice stays auto: Claude doesn't allow forced tool use alongside thinking (ADR 0007).
        return claude.bind_tools(anthropic_tools(tools), tool_choice="auto"), True
    return SessionChatModel(session=model.start(system, question, tools)), False
