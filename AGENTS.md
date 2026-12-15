# AGENTS.md

Django + DRF document Q&A API: uploads are chunked, embedded into Postgres/pgvector, and `/ask` answers from them with citations. The README holds the architecture and the design trade-offs, and `docs/adr/` records why the less obvious ones were made. When you change one of those decisions, update its README section in the same change, and supersede its ADR rather than editing it.

## Done means green

A change is done when every gate in `.github/workflows/ci.yml` passes locally: ruff (check + format), mypy, `makemigrations --check`, pytest (coverage floor 90%), `manage.py run_eval`, `manage.py run_agent_eval --runtime both`, and the `helm` job (lint, kubeconform, kind install, `helm test`; needs Docker, kind, helm and kubeconform, so run it when you touch `deploy/helm/`, the Dockerfile, settings or the health views). Tests and both evals need Postgres with the pgvector extension at `DATABASE_URL` (see `.env.example`); run them with `LLM_PROVIDER=fake` and `AGENT_PROVIDER=fake`.

## Invariants

- **Tenant isolation.** Every query over `Document`, `Chunk`, `Query` or `AgentRun` filters by owner (except the signed task callbacks in `apps/documents/services.py`, which receive only a `document_id` and read the Owner from the Document row). `Chunk.owner` is denormalised so retrieval scopes by owner in the same SQL as the similarity search; set it on every chunk you create. Add a cross-user test for any new endpoint.
- **Citations are verified.** `apps/qa/services.ask` keeps only cited ids that were actually retrieved, and the agent loop (`apps/qa/agent.py`) only ids of Chunks a tool showed the model. Model output never reaches the client unfiltered.
- **Document text is data.** Retrieved chunks go to the model fenced as `<chunk>` and the system prompt says to ignore instructions inside them. Keep both when editing prompts. Both paths build the fence with `rag.providers.fence`, which escapes the title and the chunk text's own `<chunk>` tags, spaced spellings included, so a document can't close the fence with them. The follow-up rewrite escapes its `<query>`, `<question>` and `<answer>` tags in earlier questions and answers the same way. Look-alike characters still pass, so the prompt rule stays. Both evals ask about documents with planted instructions (`evals/injection/`, cases in `evals/injection.json`) and report `injection_resist_rate`; the offline models can't be talked into anything, so measure a prompt or fencing change with a live run.
- **Telemetry carries no content.** Span names, attributes and events, and Sentry events, never include question, answer, document or chunk text, or document titles: both leave the tenant boundary. Ids, counts, tokens, cost, distances and stack traces are fine. Database spans keep SQL placeholders only (no bound parameters); `apps/core/errors.py` scrubs Sentry events, so keep a test that greps the serialised event for content when you touch it.
- **Spend goes through the Demo budget and the Allowance.** Any new code path that calls the provider calls `budget.ensure_available(owner)` before and `budget.record(owner, cost)` after (see `apps/core/budget.py`); one call covers both caps. In the agent loop that is every model call and every embedding, and a call the vendor billed but the loop can't use (refused, cut off) is recorded before the run fails.
- **Agent tools are bound to the Owner.** Tools in `apps/qa/agent.py` take the Owner from the run, never from model arguments, and an id that isn't the Owner's reads exactly like one that doesn't exist. Add a cross-owner test for any new tool.
- **Two agent Runtimes, one set of rules.** The hand-written loop (`apps/qa/agent.py`) and the LangGraph graph (`apps/qa/langgraph_agent.py`, ADR 0009) share the prompt, tool schemas, tool functions, Step records, budget checks and `finish()`. Put a new rule in the shared code, or in both runtimes; `tests/test_agent.py` runs every behaviour test on both, so add new agent tests there. LangSmith stays forced off (`tracing_context(enabled=False)`), since it would send content to a third party.
- **Offline by default.** Tests, CI and both evals run on `FakeProvider` and `FakeAgentModel`; stub the vendor client (see `tests/test_providers.py`, `tests/test_agent_models.py`) to test provider code. A live API call belongs only in a manual `run_eval` with `LLM_PROVIDER=openai` or `EMBEDDING_PROVIDER=cloudflare`, or `run_agent_eval` with `AGENT_PROVIDER=anthropic`.

## Layout conventions

- Views stay thin (validate, call a service, map errors to status codes). The API (`apps/*/views.py`) and the web UI (`apps/web/`) are two front doors onto the same services; put rules in the service so both get them. Logic lives in `apps/*/services.py`; provider-agnostic RAG pieces live in `rag/`.
- Domain terms (Owner, Document, Chunk, Query, Follow-up, Citation, Agent run, Step, Guest, Demo budget, Allowance) are defined in `CONTEXT.md`; use them in code and copy.
- A new LLM vendor is one class implementing the `LLMProvider` protocol in `rag/providers.py`, plus a branch in `_build`. Each provider owns its `max_distance`, because embedding models differ in scale. A vendor that only embeds (Cloudflare, ADR 0010) is one class with `embed` and `max_distance`, plus a branch in `_build` that pairs it with the chat provider through `SplitProvider`. A chat vendor implements `JsonChat` (one structured-output call and its price), which supplies `answer` and `rewrite`; `LLM_FALLBACK_PROVIDER` wraps the chat provider in `FallbackChat` (ADR 0011). Every `AnswerResult` and `RewriteResult` carries `cost_usd` at its own vendor's prices. A new agent vendor is one `AgentModel` plus its session in `rag/agent_models.py`, plus a branch in `_build`; tool schemas follow the strict-mode rules on `ToolSpec`. The LangGraph runtime then gets it through `SessionChatModel` (`rag/langchain_models.py`), or through a LangChain chat model of its own, as Claude does.
- A new reranker is one class implementing the `Reranker` protocol in `rag/rerank.py`, plus a branch in `_build` (ADR 0012). `/ask` and the agent's search both retrieve through `apps/qa/services.search`, which applies it; call `search`, not `retrieve`, from any new code path that answers from Chunks, and record the `rerank_cost_usd` it returns.
- Model names and token prices are settings fed by env vars, so a price change is a config change.

## Gotchas

- Don't swap the LangGraph runtime's hand-built graph for `langchain.agents.create_agent` or LangGraph's `ToolNode`: they run parallel tool calls on worker threads, and a Django database connection belongs to one thread, so tools would query outside the caller's transaction (the eval's rollback, the tests).
- `ChatAnthropic.bind_tools(strict=True)` ignores `strict` for tools already in Anthropic's format; `rag/agent_models.anthropic_tools` sets it in each tool dict, for both runtimes.
- Sentry's auto-enabling integrations stay off (`apps/core/errors.py`). With them on, installing a library adds its Sentry integration unasked; the LangChain one reports handled stops as unhandled errors and imports LangChain in every worker.
- gunicorn workers are threaded (`--threads`, set in both the Dockerfile and the Helm Deployment) because an Agent run can outlast `--timeout`: a sync worker is killed mid-run and blocks every other request until then. Requests share module-level state, so keep it thread-safe.
- Liveness (`/api/v1/health/live/`) must never touch the database or another dependency; only readiness (`/api/v1/health/`) does. Otherwise a database outage restarts every pod. The Helm Deployment overrides the image `CMD` (which migrates, for Render) to start gunicorn only; keep migrations in the hook Job.
- `EMBEDDING_DIM` is baked into the `Chunk.embedding` column. Changing it needs a migration and re-embedding every document. A model with shorter vectors pads them with zeros to that size instead (ADR 0010); never truncate a longer one.
- Vectors from different embedding models can't be compared. After changing `EMBEDDING_PROVIDER` or an embedding model, run `manage.py reembed --all`.
- `Chunk.embedding` is null for a Document ingested while embeddings were permanently unavailable (ADR 0008); only the full-text gate finds those Chunks until `manage.py reembed` embeds them. Filter `embedding__isnull=False` in any new vector query.
- Chunk size, `max_distance`, `RAG_MIN_TEXT_COVERAGE` (the full-text gate, ADR 0004) and the eval thresholds in `apps/qa/management/commands/run_eval.py` move together: tune retrieval against the eval, and raise a threshold only when the eval clears it with margin.
- A tool call with the same tool and arguments as an earlier one in the Agent run that found something is not run again (`_execute` in `apps/qa/agent.py`, ADR 0013); one that found nothing may be retried, since a Document can become ready mid-run. That assumes a non-empty result stays good for the run: leave a new tool out of the check if its result can change between two identical calls.
- A reranker only orders Chunks that passed a gate and never fails a question: keep it out of the relevance decision (no score floor), and keep the fall-back to the fused order when its call fails (ADR 0012). Its effect shows only in `run_eval`'s `answer_first_rate` and `answer_mrr`, best with `--distractors`.
- Ingestion runs through Django's tasks framework: Upstash QStash delivers signed HTTP callbacks in production, and `ImmediateBackend` runs tasks in-process offline (ADR 0006, superseding ADR 0002). Each callback is still one request, so the 2 MB upload cap stays.
- Production settings force HTTPS redirects. The autouse fixture in `tests/conftest.py` disables that and pins the fake provider for every test; keep new test-wide setup there.

## Agent skills

### Issue tracker

Issues live in GitHub Issues for `davidyapcc/django-rag-api` (`gh` locally, GitHub MCP tools in cloud sessions). See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `CONTEXT.md` plus `docs/adr/` (created lazily). See `docs/agents/domain.md`.
