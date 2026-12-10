"""The research agent as a LangGraph state graph: the second runtime (ADR 0009).

It runs the same system prompt, the same strict tool schemas and the same Owner-bound tool
functions as the hand-written loop in `agent.py`, and keeps every guarantee that loop makes
(budget before and after every call, Citations only of Chunks a tool showed, step, tool-call and
time limits, no content in telemetry). What changes is who owns the control flow: here it is a
graph of four nodes, with routing in conditional edges.

    START -> agent -> tools -> agent -> ... -> END
                   -> remind -> agent        (stopped without final_answer: remind once)
                   -> reject_answer -> agent (final_answer with invalid arguments)

Tool calls run one after another in the calling thread. LangGraph's prebuilt `ToolNode` (and so
`langchain.agents.create_agent`) fans parallel tool calls out to a thread pool; a Django ORM
connection belongs to one thread, so tools there would read outside the request's transaction.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any, NotRequired, TypedDict, cast

from django.conf import settings
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context
from pydantic import ValidationError

from apps.core import budget
from rag.agent_models import _UNUSABLE_STOPS, FINAL_ANSWER, AgentModel, _transient
from rag.langchain_models import chat_model
from rag.pricing import token_cost
from rag.providers import ProviderError
from rag.tracing import llm_call, set_attributes, stage
from rag.types import Usage

from . import agent
from .agent import (
    BUDGET_ANSWER,
    INVALID_FINAL,
    LAST_STEP,
    REMINDER,
    STEP_LIMIT_ANSWER,
    SYSTEM_PROMPT,
    TOOL_LIMIT,
    TOOLS,
    ToolError,
    _FinalArgs,
    _Run,
    _Stop,
    finish,
    tool_span,
)
from .models import AgentRun


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    answer: NotRequired[str]  # set when the run is answered; the graph then ends
    cited: NotRequired[list[int]]
    reminded: NotRequired[bool]


def _last_turn(state: AgentState) -> AIMessage:
    return cast(AIMessage, state["messages"][-1])


@dataclass
class Context:
    """Everything one Agent run brings to the shared, compiled graph."""

    run: _Run
    model: AgentModel
    chat: Runnable[LanguageModelInput, AIMessage]
    is_vendor: bool  # Claude, not a session wrapper: gets an LLM client span
    tools: dict[str, BaseTool]
    started: float


# --- tools ------------------------------------------------------------------------------------


def _tool(run: _Run, name: str, description: str, parameters: dict) -> BaseTool:
    """A LangChain tool bound to this run's Owner. The model sees `parameters` (the strict schema);
    the arguments are checked by the same pydantic models as in the hand-written loop."""

    def call(**arguments: Any) -> tuple[str, int]:
        try:
            return agent.run_tool(run, name, arguments)
        except ToolError as exc:
            raise ToolException(str(exc)) from exc

    return StructuredTool.from_function(
        call,
        name=name,
        description=description,
        args_schema=parameters,
        response_format="content_and_artifact",  # artifact: how many items the tool found
        handle_tool_error=True,  # a ToolException goes back to the model as an error ToolMessage
    )


def _tools(run: _Run) -> dict[str, BaseTool]:
    return {t.name: _tool(run, t.name, t.description, t.parameters) for t in TOOLS if t.name != FINAL_ANSWER}


# --- nodes ------------------------------------------------------------------------------------


def _usage(reply: AIMessage) -> Usage:
    """LangChain's usage already counts cache reads and writes as input, as the loop does."""
    usage = reply.usage_metadata
    return Usage(usage["input_tokens"], usage["output_tokens"]) if usage else Usage()


def _invoke(ctx: Context, messages: list[AnyMessage]) -> AIMessage:
    if not ctx.is_vendor:
        return ctx.chat.invoke(messages)
    import anthropic

    with llm_call("chat", ctx.model.name, ctx.model.model) as span:
        try:
            reply = ctx.chat.invoke(messages)
        except anthropic.APIStatusError as exc:
            raise ProviderError(
                f"claude call failed: {exc.status_code}", transient=_transient(exc.status_code)
            ) from exc
        except anthropic.APIError as exc:  # connection errors and timeouts
            raise ProviderError("claude call failed", transient=True) from exc
        meta, usage = reply.response_metadata, _usage(reply)
        stop_reason = meta.get("stop_reason")
        set_attributes(
            span,
            gen_ai__response__id=meta.get("id"),
            gen_ai__response__model=meta.get("model_name"),
            gen_ai__response__finish_reasons=[stop_reason] if stop_reason else None,
            gen_ai__usage__input_tokens=usage.input_tokens,
            gen_ai__usage__output_tokens=usage.output_tokens,
        )
        return reply


def call_model(state: AgentState, runtime: Runtime[Context]) -> dict:
    """One model call, checked against the budget before and charged after."""
    ctx = runtime.context
    run = ctx.run
    if run.model_calls:  # the first check is in run_agent, where it may raise
        try:
            budget.ensure_available(run.owner)
        except budget.BudgetExceededError as exc:
            raise _Stop(AgentRun.Status.BUDGET) from exc
    run.model_calls += 1
    with stage("agent.step", step=run.model_calls) as step_span:
        reply = _invoke(ctx, [SystemMessage(SYSTEM_PROMPT), *state["messages"]])
        turn_usage = _usage(reply)
        run.usage += turn_usage
        run.charge(token_cost(turn_usage, ctx.model.input_price_per_mtok, ctx.model.output_price_per_mtok))
        stop_reason = reply.response_metadata.get("stop_reason") or ""
        set_attributes(step_span, tool_call_count=len(reply.tool_calls), finish_reason=stop_reason)
    # Refused or cut off: already charged above, so the spend is kept.
    unusable = reply.response_metadata.get("unusable") or _UNUSABLE_STOPS.get(stop_reason, "")
    if unusable:
        raise ProviderError(unusable, transient=False)

    update: dict[str, Any] = {"messages": [reply]}
    final = next((c for c in reply.tool_calls if c["name"] == FINAL_ANSWER), None)
    if final is not None:
        try:
            args = _FinalArgs.model_validate(final["args"])
        except ValidationError:
            return update  # routed to reject_answer
        return update | {"answer": args.answer, "cited": args.cited_chunk_ids}
    if not reply.tool_calls and state.get("reminded"):
        # Stopped twice without final_answer: keep its text, but it cited nothing.
        return update | {"answer": reply.text.strip() or agent.NO_ANSWER, "cited": []}
    return update


def run_tools(state: AgentState, runtime: Runtime[Context]) -> dict:
    """Run the last turn's tool calls in order, up to the tool-call limit."""
    ctx = runtime.context
    run = ctx.run
    last = _last_turn(state)
    budget_left = settings.AGENT_MAX_TOOL_CALLS - len(run.steps)
    results: list[AnyMessage] = []
    for i, call in enumerate(last.tool_calls):
        call_id = call["id"] or ""
        if i >= budget_left:
            results.append(ToolMessage(TOOL_LIMIT, tool_call_id=call_id, name=call["name"], status="error"))
            continue
        with tool_span(run, call["name"], call_id, call["args"], run.model_calls) as outcome:
            tool = ctx.tools.get(call["name"])
            if tool is None:
                message = ToolMessage(
                    f"unknown tool {call['name']!r}", tool_call_id=call_id, name=call["name"], status="error"
                )
            else:
                message = tool.invoke(call)
            outcome.is_error = message.status == "error"
            outcome.count = 0 if outcome.is_error else int(message.artifact or 0)
        results.append(message)
    if run.model_calls == settings.AGENT_MAX_STEPS - 1:
        results.append(HumanMessage(LAST_STEP))
    return {"messages": results}


def remind(state: AgentState) -> dict:
    return {"messages": [HumanMessage(REMINDER)], "reminded": True}


def reject_answer(state: AgentState) -> dict:
    last = _last_turn(state)
    return {
        "messages": [
            ToolMessage(INVALID_FINAL, tool_call_id=c["id"] or "", name=c["name"], status="error")
            for c in last.tool_calls
        ]
    }


# --- edges ------------------------------------------------------------------------------------


def can_call_model(state: AgentState, runtime: Runtime[Context]) -> str:
    """The step and time limits, checked before every model call."""
    ctx = runtime.context
    within_steps = ctx.run.model_calls < settings.AGENT_MAX_STEPS
    within_time = time.monotonic() - ctx.started < settings.AGENT_MAX_SECONDS
    return "agent" if within_steps and within_time else END


def after_model(state: AgentState, runtime: Runtime[Context]) -> str:
    if "answer" in state:
        return END
    last = _last_turn(state)
    if any(c["name"] == FINAL_ANSWER for c in last.tool_calls):
        return "reject_answer"
    if not last.tool_calls:
        return "remind"
    if runtime.context.run.model_calls >= settings.AGENT_MAX_STEPS:
        return END  # no model call is left to read the results, so don't run the tools
    return "tools"


@lru_cache(maxsize=1)
def graph() -> CompiledStateGraph[AgentState, Context, AgentState, AgentState]:
    """The compiled graph. It holds no per-run state (that is the Context), so runs share it."""
    builder = StateGraph(AgentState, context_schema=Context)
    builder.add_node("agent", call_model)
    builder.add_node("tools", run_tools)
    builder.add_node("remind", remind)
    builder.add_node("reject_answer", reject_answer)
    builder.add_conditional_edges(START, can_call_model, ["agent", END])
    builder.add_conditional_edges("agent", after_model, ["tools", "remind", "reject_answer", END])
    for node in ("tools", "remind", "reject_answer"):
        builder.add_conditional_edges(node, can_call_model, ["agent", END])
    return builder.compile(name=agent.AGENT_NAME)


# --- the run ----------------------------------------------------------------------------------


def run_graph(owner, question: str, document_ids: list[int] | None, model: AgentModel) -> AgentRun:
    started = time.monotonic()
    run = _Run(owner=owner, document_ids=document_ids or None)
    chat, is_vendor = chat_model(model, SYSTEM_PROMPT, question, TOOLS)
    ctx = Context(run=run, model=model, chat=chat, is_vendor=is_vendor, tools=_tools(run), started=started)
    status: str = AgentRun.Status.STEP_LIMIT
    answer, cited = STEP_LIMIT_ANSWER, []
    error: ProviderError | None = None
    try:
        # LangSmith would send prompts and Chunks to a third party: off, whatever the environment says.
        with tracing_context(enabled=False):
            final = graph().invoke(
                {"messages": [HumanMessage(question)]},
                context=ctx,
                # A backstop only: the step limit ends the run long before this many supersteps.
                config={"recursion_limit": 3 * settings.AGENT_MAX_STEPS + 5},
            )
        if "answer" in final:
            status, answer, cited = AgentRun.Status.ANSWERED, final["answer"], final["cited"]
    except _Stop as stop:
        status, answer, cited = stop.status, BUDGET_ANSWER, []
    except ProviderError as exc:
        status, answer, cited, error = AgentRun.Status.FAILED, "", [], exc
    return finish(owner, question, run, model, "langgraph", status, answer, cited, started, error)
