---
status: accepted
---

# A LangGraph runtime beside the hand-written loop, behind the same tools and evals

ADR 0007 chose a hand-written tool loop over an agent framework, so that the service's guarantees stay visible in code. That choice stands, and the loop is still the default. We added a second implementation of the same research agent on LangGraph and LangChain (`apps/qa/langgraph_agent.py`). It shows how those guarantees map onto a framework, and it measures what the framework costs, on the same eval.

The comparison is only fair if nothing else changes, so the two runtimes share everything except orchestration: the system prompt, the strict tool schemas, the Owner-bound tool functions and their pydantic argument checks, the Step records and `execute_tool` spans, the Demo budget and Allowance checks, citation filtering and how the AgentRun is saved. `AGENT_RUNTIME` (`loop` or `langgraph`) picks the default, and an API request can pick either with `runtime`. Each AgentRun records which runtime answered it. Every behaviour test in `tests/test_agent.py` runs on both runtimes, and CI runs the agent eval on both (`run_agent_eval --runtime both`).

The LangGraph version is a `StateGraph` with four nodes (`agent`, `tools`, `remind`, `reject_answer`). Conditional edges hold the step and time limits and the routing. Claude runs through `langchain_anthropic.ChatAnthropic`, built on the same Anthropic client as the loop. The offline fake and the tests' scripted models are wrapped in `SessionChatModel`, so both runtimes run the very same scripts.

Four framework defaults had to be worked around:

- **The prebuilt agent runs parallel tool calls on a thread pool.** `langchain.agents.create_agent` and LangGraph's `ToolNode` send each tool call to its own task, and LangGraph runs several tasks in a superstep on worker threads. A Django database connection belongs to one thread, so those tools would read outside the caller's transaction. The eval's rolled-back transaction and the tests would see no Documents, and production would open a connection per worker thread. So the graph is built by hand, and its `tools` node runs the calls one after another in the calling thread.
- **Structured output forces tool use.** `ToolStrategy` binds the answer schema with `tool_choice="any"`, which Claude Opus 5.5 and Sonnet 5.5 reject, and which turns thinking off on Haiku 5.5 (ADR 0007). So `final_answer` stays a plain tool, sent with the others, and the `agent` node ends the run when it sees a valid call.
- **`bind_tools(strict=True)` drops `strict` for tools already in Anthropic's format.** It passes such dicts through unchanged, so the schemas carry `"strict": true` themselves. A test checks the request ChatAnthropic actually sends.
- **LangSmith tracing turns on from environment variables** and would send prompts and Chunks to a third party. Runs are wrapped in `tracing_context(enabled=False)`, which wins over the environment; a test sets the variables and checks that tracing stays off.

## Consequences

- 21 more packages (LangGraph, langchain-core, langchain-anthropic, LangSmith and their dependencies, including a second HTTP client, `httpx`, beside the Anthropic SDK's `httpx2`). LangChain is imported only when a `langgraph` run happens. Sentry's auto-enabling integrations are off for that reason: its LangChain integration would import LangChain in every worker, and it reports handled stops (a budget stop, a Claude outage) as unhandled errors.
- The graph is compiled once and shared. Everything that belongs to one run (the ledger with its Owner, and the chat model) travels in the graph's runtime context, so concurrent requests on gunicorn's threads never share state.
- The orchestration logic is about 3 times longer (about 180 lines against the loop's 65, counting code only), plus an 80-line model adapter. Offline, the graph adds about 15 ms a run, which is small next to a Claude call.
- What LangGraph would buy if the agent grows: checkpoints to pause and resume a run, human approval between steps, streaming each node's updates, sub-graphs for several agents, and a drawable graph. None is needed today, which is why the loop stays the default.
