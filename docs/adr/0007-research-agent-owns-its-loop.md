---
status: accepted
---

# The research agent is a hand-written tool loop behind a vendor-neutral model interface

Single-shot `/ask` answers one question from one retrieval. Questions with several parts ("water temperature for coffee, and how long does bulk fermentation take?") need several searches, and a question that needs arithmetic needs a tool the model can't fake. So there is a second front door, the Agent run (`apps/qa/agent.py`), where the model decides which tools to call: `search_documents` (the same hybrid retrieval), `read_chunks`, `list_documents`, `calculate` and `final_answer`.

We wrote the loop ourselves instead of using an agent framework (LangGraph, the OpenAI Agents SDK) or a hosted agent (Claude Managed Agents). The guarantees this service makes live in the loop: every tool is bound to the Owner in code, so the model can't name another Owner's data; every model call and embedding is checked against the Demo budget and the Allowance before it runs and recorded after; only Chunks a tool showed the model can be Citations; the run stops at `AGENT_MAX_STEPS` model calls, `AGENT_MAX_TOOL_CALLS` tool calls or `AGENT_MAX_SECONDS`; and spans carry no content. A framework would hide those checks behind callbacks, and a hosted agent would run tools outside the tenant boundary and bill session time on top of tokens. The loop itself is under 100 lines.

The loop is vendor-neutral. `rag/agent_models.py` defines `AgentModel` and `AgentSession`; each session keeps its transcript in its vendor's own shape and hands the loop `AgentTurn`s. This matters for Claude, whose thinking blocks must be sent back unchanged. Claude (`AnthropicAgentModel`, default `claude-haiku-5-5`) uses strict tool schemas; `FakeAgentModel` is a deterministic script that searches once per sub-question and answers extractively, so CI and the agent eval run offline. There is no OpenAI agent adapter yet: nothing deploys one, and another vendor is one `AgentModel` plus session when it is needed.

`final_answer` is a tool rather than free text so the answer and its cited chunk ids arrive as validated arguments. The loop never forces that tool call: some current Claude models (Opus 5.5, Sonnet 5.5) reject forced tool use, and on Haiku 5.5, which accepts it, a forced call skips thinking. So `tool_choice` stays `auto`, the prompt asks for `final_answer`, and a model that stops without it is reminded once; after that its text is kept with no Citations. Before its last allowed model call the model is told to answer now, and tool calls made on that last call are not run, since nothing could read their results.

## Consequences

- Embeddings still come from `LLM_PROVIDER`. Claude has no embeddings endpoint, so `AGENT_PROVIDER=anthropic` with `LLM_PROVIDER=fake` works with only a Claude key (lexical retrieval), and production pairs Claude with OpenAI embeddings.
- The Demo budget applies when either provider is paid.
- A run that hits the step or time limit, runs out of budget or loses its provider mid-run is still saved with its status and spend, so the cost ledger and the run history agree. A model call that was refused or cut off at the output limit is billed, so it is charged before the run fails.
- A run makes several model calls, so it can outlast gunicorn's `--timeout`. The workers are threaded (`--threads 4`): a long run is not killed at the timeout and does not hold a whole worker while other requests wait.
- Tool arguments are stored on the AgentRun (they can quote the question, which is the Owner's own data) but never put on spans.
- The Anthropic SDK emits its own spans under ours; it is pinned to metadata-only so no environment variable can turn on prompt capture.
- `calculate` is a whitelist AST evaluator with capped exponents, never `eval`.
