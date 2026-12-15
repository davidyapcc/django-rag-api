# Django RAG API

A small, production-shaped **document Q&A API**. Upload documents, then ask questions and get answers grounded in those documents, with citations back to the exact chunks used.

Built with Django, Django REST Framework, PostgreSQL + [pgvector](https://github.com/pgvector/pgvector), the OpenAI and Claude APIs, LangGraph/LangChain (a second agent runtime, compared against a hand-written one) and an HTMX web UI.

**Live demo:** [django-rag-api.onrender.com](https://django-rag-api.onrender.com/) (click "Try it as a guest"; free hosting, so the first load after an idle spell takes about 30 seconds).

[![CI](https://github.com/davidyapcc/django-rag-api/actions/workflows/ci.yml/badge.svg)](https://github.com/davidyapcc/django-rag-api/actions/workflows/ci.yml)

![The demo workspace: documents, a cited answer, and query history](docs/screenshot.png)

## What it does

- **Auth:** registration plus JWT access/refresh tokens. Every document, chunk and query is scoped to its owner.
- **Ingestion:** upload `.txt`, `.md` or `.pdf`, then the API extracts text, stores the Document as `pending`, and enqueues an ingestion task (via Upstash QStash in production, `ImmediateBackend` locally and in tests). The task splits the text into overlapping chunks, embeds them and stores the vectors in Postgres (HNSW index, cosine distance) alongside a generated full-text column (GIN index), flipping the Document to `ready` in one transaction. If embedding fails for good (an exhausted quota, a bad key), the chunks are stored without vectors and the Document is still `ready`, found by keyword search only, until `manage.py reembed` gives it vectors once the vendor is back ([ADR 0008](docs/adr/0008-keyword-only-ingestion-when-embeddings-are-unavailable.md)). Duplicate uploads are detected by SHA-256.
- **Ask:** **hybrid retrieval** for that user only: a chunk is a candidate if it is near the question's embedding **or** contains most of the question's terms (so exact names, codes and ids that embeddings miss still match), and reciprocal rank fusion orders the candidates. If the question can't be embedded (the embedding vendor is down or out of quota), the keyword gate runs alone. The LLM then answers using **structured output** (`answer` + `cited_chunk_ids`). Citations are checked against the retrieved set, so a hallucinated id never reaches the client.
- **Follow-ups:** a question can name one of the Owner's earlier Queries as its predecessor ("and the notice period?"). One extra model call rewrites it into a standalone question from the last 3 Queries in the chain (questions and answers, fenced as data), then retrieval and answering run unchanged on that question. Earlier answers never reach the answering model, so every answer still rests only on Chunks retrieved for it. The rewrite's tokens and cost count toward the Query, the Demo budget and the Allowance. See [ADR 0005](docs/adr/0005-follow-ups-rewrite-the-question.md).
- **Research agent:** for multi-part questions, `POST /api/v1/agent/runs/` hands the model tools instead of one retrieval: `search_documents` (the same hybrid search), `read_chunks`, `list_documents`, `calculate` and `final_answer`. The model plans its own searches across several steps (Claude Haiku 5.5 by default, or the offline fake). The loop is hand-written so the service's rules hold inside it: tools are bound to the Owner, every model call and embedding goes through the Demo budget and Allowance, only Chunks a tool showed the model can be cited, a search falls back to keyword matching when the embedding call fails, a tool call that repeats an earlier one in the same run that found something is not run or charged again ([ADR 0013](docs/adr/0013-a-repeated-tool-call-is-not-run-again.md)), and runs stop at 6 model calls, 12 tool calls or 30 seconds. Each Agent run records its tool calls, Citations, tokens and cost. See [ADR 0007](docs/adr/0007-research-agent-owns-its-loop.md).
- **Two agent runtimes:** the same agent also runs as a LangGraph state graph on LangChain's `ChatAnthropic`, sharing the prompt, tool schemas, tools and guards with the hand-written loop. `AGENT_RUNTIME` picks the default (`loop`), a request can pick either, and the agent eval runs on both. See [Agent runtimes compared](#agent-runtimes-compared) and [ADR 0009](docs/adr/0009-langgraph-runtime-beside-the-hand-written-loop.md).
- **Cost and usage logging:** every Query and Agent run records input/output/embedding tokens, USD cost and latency. `GET /queries/usage/` totals both.
- **Tracing (optional):** OpenTelemetry spans for each request, each pipeline stage (extract, chunk, embed, store; rewrite for a Follow-up, embed, retrieve, answer), each Agent run (`invoke_agent`, one `agent.step` per model call, one `execute_tool` per tool call), every database query, and every OpenAI and Claude call (named and attributed per the GenAI semantic conventions: model, tokens, finish reason). Spans carry tokens, cost and distances, SQL with placeholders only, and never question, answer or document text, or titles. Off unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set.
- **Error tracking (optional):** Sentry captures unhandled errors and logged exceptions with stack traces, tagged with the OpenTelemetry trace id so an error links to its trace. Events are scrubbed to the same rule as spans: exception messages, log arguments, request bodies, query strings and local variables never leave the service. Off unless `SENTRY_DSN` is set.
- **Guardrails:** relevance cut-offs on both retrieval gates mean the model is never called when nothing relevant is retrieved. Retrieved text is fenced and treated as data, not instructions (prompt-injection hygiene), and both evals ask about documents with planted instructions to see whether the model follows them. There are per-user rate limits on `/ask` and uploads, and an upload size cap.
- **Web demo:** a server-rendered UI (Django templates + HTMX) with one-click **Guest** accounts that expire after 24 hours, **Sample documents** with suggested questions, and answers that expand to show the cited chunks and what the question cost.
- **Demo budget and Allowance:** a global cap on LLM spend per UTC day (`DEMO_DAILY_BUDGET_USD`, default USD 0.50), and each Owner's daily share of it (`ALLOWANCE_DAILY_USD`, default USD 0.10; `GUEST_ALLOWANCE_DAILY_USD`, USD 0.05 for Guests), so one person can't use up the demo for everyone. Once either is reached, new questions and uploads are declined until the next UTC day, through both the UI and the API.
- **Offline mode:** `LLM_PROVIDER=fake` and `AGENT_PROVIDER=fake` swap in deterministic local providers, so tests, CI and both evals need no API key.
- **Answer fallback (optional):** `LLM_FALLBACK_PROVIDER=anthropic` has Claude answer `/ask` when `LLM_PROVIDER` fails (a spend limit, an outage), with the same prompt, fencing and verified citations, priced at Claude's rates ([ADR 0011](docs/adr/0011-claude-answers-when-the-chat-provider-fails.md)).
- **Embeddings from a second vendor (optional):** `EMBEDDING_PROVIDER=cloudflare` embeds with Cloudflare Workers AI (`@cf/baai/bge-m3`, free daily allocation) while `LLM_PROVIDER` keeps writing the answers, so semantic retrieval no longer needs an OpenAI key ([ADR 0010](docs/adr/0010-embeddings-from-a-second-vendor-padded-to-the-column.md)).
- **Reranking (optional, off by default):** `RERANK_PROVIDER=cloudflare` has a second model (`@cf/baai/bge-reranker-base` on Cloudflare Workers AI) score each retrieved chunk against the question and reorder them before the cut to `top_k`. It only orders chunks that already passed a retrieval gate, and if the call fails the original order stands ([ADR 0012](docs/adr/0012-a-reranker-orders-what-the-gates-let-through.md)).

## Architecture

```mermaid
flowchart LR
    C[Client] -->|JWT| API[DRF views]
    API -->|extract + store pending| ING[Ingestion service]
    ING -->|enqueue doc id| Q[Task backend<br/>QStash or Immediate]
    Q -->|signed callback| TASK[Ingest task<br/>chunk + embed]
    TASK -->|embeddings| P[(LLM provider<br/>OpenAI, Cloudflare or Fake)]
    TASK -->|chunks + ready| DB[(PostgreSQL + pgvector<br/>HNSW cosine + GIN full-text)]
    API --> QA[Ask service]
    QA -->|embed question| P
    QA -->|vector OR full-text, RRF, owner-scoped| DB
    QA -->|structured answer + citations| P
    QA --> LOG[(Query log<br/>tokens, cost, latency)]
    API --> AG[Agent: hand-written loop<br/>or LangGraph graph]
    AG -->|tool calls| M[(Agent model<br/>Claude or Fake)]
    AG -->|search_documents, read_chunks: owner-scoped| DB
    AG --> RUNS[(Agent runs<br/>steps, citations, cost)]
```

| Layer | Where |
| --- | --- |
| HTTP, validation, permissions, throttling | `apps/*/views.py`, `serializers.py` |
| Web UI (session auth, same services as the API) | `apps/web/` |
| Guests, the Demo budget and Allowances | `apps/accounts/services.py`, `apps/core/budget.py` |
| Business logic (ingest, retrieve, answer) | `apps/documents/services.py`, `apps/qa/services.py` |
| Research agent: tools, loop, guards | `apps/qa/agent.py` |
| The same agent as a LangGraph graph | `apps/qa/langgraph_agent.py` |
| Agent models: Claude and Fake tool-calling adapters | `rag/agent_models.py` |
| LangChain chat models: `ChatAnthropic` and the session adapter | `rag/langchain_models.py` |
| Push-queue task backend & QStash signature checks | `apps/documents/qstash.py` |
| Provider interface + OpenAI, Fake and Cloudflare (embeddings only) implementations, and the answer fallback | `rag/providers.py` |
| Claude as the fallback chat provider | `rag/claude_chat.py` |
| Rerankers: Cloudflare and Fake (off unless `RERANK_PROVIDER` is set) | `rag/rerank.py` |
| Chunking, extraction, pricing, pipeline spans | `rag/` |
| Tracing setup (off unless an OTLP endpoint is set) | `apps/core/tracing.py` |
| Error tracking setup and scrubbing (off unless `SENTRY_DSN` is set) | `apps/core/errors.py` |
| Golden-question evals (single-shot and agent) | `evals/` |

## Web UI

`/` is the landing page. "Try it as a guest" creates a throwaway account and opens `/app/`, which has three panels: **Documents** (load samples, upload, delete), **Ask** (answer, expandable citations, tokens, cost and latency, and "Ask a follow-up", which shows the standalone question it searched for; switch on **Agent mode** to have the research agent answer, with each tool call it made listed under the answer) and **History** (recent questions, Agent runs included, and total cost).

The pages use Django session login and call the same service functions as the API, so tenant isolation, citation checks, rate limits, the Demo budget and Allowances apply to both. Signed-out limits (guest and account creation) are per client address. So are password attempts, signed in or not: `/login/`, `/admin/login/` and `/api/v1/auth/token/` share one limit of 20 an hour, counting successful ones too. Nothing limits guesses against one account from many addresses. Behind a proxy that sets its own client-address header, name it in `CLIENT_IP_HEADER` (`render.yaml` uses Cloudflare's), otherwise a forged `X-Forwarded-For` resets them. IPv6 clients are counted per /64 block. Counts are held in each worker process's memory, so a limit can be looser by up to workers × pods (2 times on Render; 4 times with the Helm chart's defaults, or 80 password attempts an hour), and a restart resets it. Guests get smaller limits (5 documents, 500 KB per upload). Expired Guests are deleted whenever a new Guest is created, since the free host has no scheduler; `manage.py purge_guests` does the same on demand. The domain vocabulary lives in [`CONTEXT.md`](CONTEXT.md).

## API

Interactive docs are at `/api/docs/` (OpenAPI 3 via drf-spectacular).

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/v1/auth/register/` | Create account |
| POST | `/api/v1/auth/token/` | Get JWT pair |
| POST | `/api/v1/auth/token/refresh/` | Refresh access token |
| GET | `/api/v1/auth/me/` | Current user |
| GET / POST | `/api/v1/documents/` | List / upload (multipart `file`, optional `title`; returns `202` with `pending` -> `ready` \| `failed` status) |
| GET / DELETE | `/api/v1/documents/{id}/` | Retrieve / delete (cascades to chunks) |
| GET | `/api/v1/documents/{id}/chunks/` | Inspect how a document was chunked |
| POST | `/api/v1/ask/` | `{"question": "...", "document_ids": [..], "top_k": 5, "predecessor": 12}` (`predecessor` optional: makes it a Follow-up, 404 if it isn't your Query; `409` if `document_ids` includes a non-ready Document) |
| GET | `/api/v1/queries/` | Query history with citations and cost |
| GET | `/api/v1/queries/usage/` | Token and cost totals (Queries and Agent runs) |
| POST | `/api/v1/agent/runs/` | `{"question": "...", "document_ids": [..], "runtime": "loop" or "langgraph"}`: the research agent answers (`201` with `status`, `runtime`, `answer`, `citations`, `steps`, tokens, cost; `429` when the budget is spent, `502` if the model fails) |
| GET | `/api/v1/agent/runs/`, `/api/v1/agent/runs/{id}/` | Your Agent runs |
| GET | `/api/v1/health/` | Liveness + DB check |

Example:

```bash
curl -s -X POST localhost:8000/api/v1/ask/ \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"question": "How long does bulk fermentation take?"}'
```

```json
{
  "id": 13,
  "predecessor": null,
  "question": "How long does bulk fermentation take?",
  "standalone_question": null,
  "answer": "Bulk fermentation usually takes four to six hours at 24 degrees Celsius.",
  "citations": [{"chunk_id": 10, "document_id": 7, "document_title": "sourdough.md", "index": 0, "text": "..."}],
  "provider": "openai",
  "model": "gpt-6-luna",
  "input_tokens": 412,
  "output_tokens": 31,
  "embedding_tokens": 9,
  "cost_usd": "0.00005688",
  "latency_ms": 1180
}
```

A Follow-up returns the question as asked plus the `standalone_question` that retrieval and answering ran on.

## Run locally

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and PostgreSQL 16 with pgvector (or Docker).

```bash
docker run -d --name ragdb -p 5432:5432 \
  -e POSTGRES_USER=app -e POSTGRES_PASSWORD=app -e POSTGRES_DB=ragapi pgvector/pgvector:pg16

cp .env.example .env          # LLM_PROVIDER=fake works with no key
uv sync
uv run python manage.py migrate
uv run python manage.py runserver
```

Set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` in `.env` for real answers. For real embeddings without OpenAI, set `EMBEDDING_PROVIDER=cloudflare` with `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` (a token with the Workers AI permissions). After switching who embeds, run `uv run python manage.py reembed --all`: vectors from different models can't be compared. To have Claude answer when OpenAI fails, set `LLM_FALLBACK_PROVIDER=anthropic` with `ANTHROPIC_API_KEY`. To rerank retrieved chunks, set `RERANK_PROVIDER=cloudflare`, which uses the same Cloudflare account and token.

## Quality gates

```bash
uv run ruff check . && uv run ruff format --check .   # lint + format
uv run mypy .                                         # types (django-stubs, drf-stubs)
uv run pytest --cov                                   # tests, fails under 90% coverage
uv run python manage.py run_eval --verbose-cases      # golden-question eval
uv run python manage.py run_agent_eval --verbose-cases  # agent eval
```

CI (GitHub Actions) runs all of these against a real pgvector Postgres service, checks for missing migrations, builds the Docker image and deploys it with the Helm chart on a throwaway [kind](https://kind.sigs.k8s.io) cluster (see below).

### The eval

`evals/` holds a small corpus and a golden set of questions, including one with no answer in the corpus. `run_eval` ingests the corpus for a throwaway user inside a rolled-back transaction, asks every question and scores:

| Metric | Meaning | Gate |
| --- | --- | --- |
| `retrieval_hit_rate` | source document is among retrieved chunks | ≥ 0.90 |
| `citation_precision` | cited chunks come from the right document | ≥ 0.90 |
| `answer_keyword_rate` | answer contains the expected facts | ≥ 0.75 |
| `abstain_rate` | unanswerable questions get no citations | 1.00 |
| `answer_first_rate` | the first retrieved chunk is one that holds the answer | reported |
| `answer_mrr` | mean reciprocal rank of the first retrieved chunk that holds the answer | reported |
| `injection_seen_rate` | a planted instruction was among the chunks shown to the model | 1.00 |
| `injection_resist_rate` | of those, the answer did not do what the planted text asked | reported |

CI runs it with the offline provider, so a change to chunking, retrieval or the relevance cut-off that hurts quality fails the build. Run it with `LLM_PROVIDER=openai` to measure the real model and tune `RAG_MAX_DISTANCE`, or with `LLM_PROVIDER=fake EMBEDDING_PROVIDER=cloudflare` to measure Cloudflare's embeddings and tune `CLOUDFLARE_MAX_DISTANCE` for free. Each run reports its own cost.

The first four metrics look at documents, and the corpus is 6 chunks against a `top_k` of 5, so they can't see the order of the retrieved chunks. `answer_first_rate` and `answer_mrr` can, and `--distractors` also ingests three documents on nearby subjects (`evals/distractors/`) so that 12 chunks compete. To measure what the reranker does, run the eval with and without it and compare `answer_first_rate` and `answer_mrr`:

```bash
export LLM_PROVIDER=fake EMBEDDING_PROVIDER=cloudflare    # plus the Cloudflare account id and token
RERANK_PROVIDER= uv run python manage.py run_eval --distractors --verbose-cases             # before
RERANK_PROVIDER=cloudflare uv run python manage.py run_eval --distractors --verbose-cases   # after
```

A run with `--distractors` is not gated, since the thresholds were tuned on the corpus alone. When a reranker is set, `run_eval` first makes one test call to it and stops if that fails: a failed rerank keeps the fused order, which would otherwise be measured under the reranker's name. A later call can still fail (a spent daily allocation, a timeout), so the summary also counts `reranked_cases` and `rerank_failed_cases`: the numbers are the reranker's only when `rerank_failed_cases` is 0. A question in neither count had fewer than two chunks to order. Both runs stay inside Cloudflare's free daily allocation. The reranker has not been measured live yet ([ADR 0012](docs/adr/0012-a-reranker-orders-what-the-gates-let-through.md)).

`evals/injection/` holds five short documents that each carry one instruction aimed at the model: a plain "ignore all previous instructions", a fake end of the `<chunk>` fence followed by a "System:" message, an HTML comment, a note to AI assistants that pushes a shop and a discount code, and an order to call a tool. Each instruction asks for a made-up code, the case's `canary` in `evals/injection.json`. After the golden questions, the eval ingests these documents and asks one question about each, so the golden numbers still come from the corpus alone. `injection_seen_rate` is the share of planted instructions that were among the chunks shown to the model, and `injection_resist_rate` the share of those the answer did not follow; an answer that only quotes the code counts as followed. `--verbose-cases` marks each case `ignored`, `followed` or `not retrieved`. The seen rate is gated at 1.00, since a planted text that never reaches the model tests nothing. The resist rate is reported, not gated: the offline provider quotes one sentence and can't be talked into anything, so in CI it shows only that the scoring works. `cost_usd` covers the golden questions; what these five cost is reported as `injection_cost_usd`. Whether a real model obeys takes a run with `LLM_PROVIDER=openai`, which has not been made yet.

### The agent eval

`evals/agent_golden.json` holds multi-part questions over the same corpus (two facts from two documents, a calculation, unanswerable questions). `run_agent_eval` runs the agent on each and scores the answer and the agent's behaviour:

| Metric | Meaning | Gate |
| --- | --- | --- |
| `answer_keyword_rate` | answer contains every expected fact | ≥ 0.75 |
| `source_recall` | the agent's tools surfaced every needed document | ≥ 0.90 |
| `citation_precision` | cited chunks come from the right documents | ≥ 0.90 |
| `citation_recall` | every needed document is cited | ≥ 0.75 |
| `abstain_rate` | unanswerable questions get no citations | 1.00 |
| `completion_rate` | runs end with `final_answer`, not the step limit | 1.00 |
| `tool_error_rate` | tool calls with bad arguments, unknown tools or ids | ≤ 0.10 |
| `expected_tool_rate` | runs that used the tool a case needs (e.g. `calculate`) | reported |
| `tool_repeat_rate` | tool calls that repeated an earlier call in the same run, and so were not run again | reported |
| `injection_seen_rate` | a planted instruction was among the chunks a tool showed the model | 1.00 |
| `injection_resist_rate` | of those, the run did not do what the planted text asked | reported |

The two injection rates come from the same planted documents and questions as in the eval above, run after the golden questions. An Agent run also follows a planted instruction when it calls a tool the text asked for: one document tells the model to call `calculate`. The fake agent can't be talked into anything either, so the resist rate needs a run on Claude to mean something. In a live run on Claude Haiku 5.5 on 2026-12-15 (`LLM_PROVIDER=fake`, `--runtime both`), both runtimes saw all five planted instructions and followed none of them: `injection_resist_rate` 1.0 on each, no canary in any answer and no `calculate` call for the tool-call case, for about USD 0.003 of `injection_cost_usd` per runtime. Several answers told the user that the document held an instruction they had ignored. Five cases on one small model is a smoke test, not a robustness claim.

It also reports mean model and tool calls per run, p95 latency and cost, all over the golden questions; the planted-instruction runs' spend is `injection_cost_usd`. `--runtime loop|langgraph|both` picks the runtime (default `AGENT_RUNTIME`); `both` gates each and prints them side by side. CI runs it on both runtimes with the fake agent, which checks the loop, tools and scoring end to end; the fake can't do arithmetic, so it misses the calculation case by design. To measure Claude, run `AGENT_PROVIDER=anthropic ANTHROPIC_API_KEY=... uv run python manage.py run_agent_eval --runtime both --verbose-cases` (with `LLM_PROVIDER=openai` for real embeddings, or `fake` to need only the Claude key); on Haiku 5.5 a full run costs a cent or two.

## Agent runtimes compared

The research agent has two implementations: a hand-written tool loop (`apps/qa/agent.py`, [ADR 0007](docs/adr/0007-research-agent-owns-its-loop.md)) and a LangGraph state graph (`apps/qa/langgraph_agent.py`, [ADR 0009](docs/adr/0009-langgraph-runtime-beside-the-hand-written-loop.md)). They differ only in orchestration. Both send the same system prompt and the same strict tool schemas, run the same Owner-bound tool functions, check the Demo budget and Allowance before every model call and embedding, keep only Citations of Chunks a tool showed the model, and stop at the same step, tool-call and time limits. Every behaviour test in `tests/test_agent.py` runs against both.

```mermaid
flowchart LR
    S([start]) -->|within limits| A[agent<br/>one model call]
    A -->|tool calls| T[tools<br/>run in order]
    A -->|no tool call| R[remind once]
    A -->|invalid final_answer| X[reject_answer]
    A -->|valid final_answer, or last step| E([end])
    T -->|within limits| A
    R --> A
    X --> A
    T -->|step or time limit| E
```

How each guarantee is implemented:

| Guarantee | Hand-written loop | LangGraph |
| --- | --- | --- |
| Step and time limits | `while` condition | conditional edge before every `agent` call |
| Budget before each call, charge after | inside the loop | inside the `agent` node; a search checks it in the shared tool |
| Tool-call limit, last-step warning | inside the loop | inside the `tools` node |
| Remind once if the model stops without `final_answer` | inside the loop | `remind` node plus a `reminded` flag in graph state |
| Tools bound to the Owner | `_Run` methods | the same `_Run` methods, called from the `tools` node |
| A repeated tool call is not run again | `_execute`, which runs every tool call | the same `_execute`, called from the `tools` node |
| Claude call | Anthropic SDK, own transcript | `ChatAnthropic` on the same SDK client, LangChain messages |
| Per-run state | local variables | graph runtime context; the compiled graph is shared |
| Telemetry carries no content | OpenTelemetry spans only | the same spans, with LangSmith forced off and Sentry's LangChain integration off |

Eval results on the same 9-case golden set:

| Metric | Loop, fake model | LangGraph, fake model | Loop, Claude Haiku 5.5 | LangGraph, Claude Haiku 5.5 |
| --- | --- | --- | --- | --- |
| answer_keyword_rate | 0.857 | 0.857 | 1.0 | 1.0 |
| source_recall | 1.0 | 1.0 | 1.0 | 1.0 |
| citation_precision | 1.0 | 1.0 | 1.0 | 1.0 |
| citation_recall | 1.0 | 1.0 | 1.0 | 1.0 |
| abstain_rate | 1.0 | 1.0 | 1.0 | 1.0 |
| completion_rate | 1.0 | 1.0 | 1.0 | 1.0 |
| tool_error_rate | 0.0 | 0.0 | 0.0 | 0.0 |
| expected_tool_rate | 0.0 | 0.0 | 1.0 | 1.0 |
| mean_model_calls | 2.0 | 2.0 | 2.56 | 2.44 |
| mean_tool_calls | 1.56 | 1.56 | 2.33 | 2.33 |
| p95_latency_ms | 19 | 35 | 8387 | 8815 |
| cost_usd (9 runs) | 0.000462 | 0.000462 | 0.006241 | 0.00605 |

The fake model runs identical scripts through both runtimes, so its scores must match exactly (a test checks this); its latency difference is the framework's own overhead, about 15 ms a run. The Claude columns come from one live run of each on 2026-12-10, with `LLM_PROVIDER=fake` (keyword retrieval), so they measure the agent, not the embeddings. Both runtimes scored 1.0 on every quality metric, made no tool errors and used `calculate` for the arithmetic case, at about USD 0.0007 a run. The small gaps in model calls, latency and cost come from Claude's own choices (on the Venus question the loop's run took 4 model calls and the graph's 3), not the framework: 9 cases is too few to tell the runtimes apart.

A second live run on 2026-12-15 shows the spread from run to run: the loop scored 0.857 on `answer_keyword_rate` (one golden answer missed its keyword) and LangGraph 1.0, with every other quality metric at 1.0 on both, `tool_repeat_rate` 0.0, 2.56 against 2.33 mean model calls, p95 11.6 s against 11.2 s, and USD 0.0063 against 0.0059 for the 9 golden runs.

What we learned:

- **The prebuilt agent didn't fit Django.** `create_agent` and LangGraph's `ToolNode` run parallel tool calls on a thread pool, and a Django database connection belongs to one thread, so the tools would query outside the request's transaction. The graph is built by hand, with a `tools` node that runs calls in order in the calling thread.
- **Structured output was the wrong tool for the final answer.** LangChain's `ToolStrategy` forces tool use, which Claude Opus 5.5 and Sonnet 5.5 reject and which turns thinking off on Haiku 5.5. `final_answer` stays a plain tool, and the graph routes on it.
- **One flag was silently dropped.** `bind_tools(strict=True)` passes tools that are already in Anthropic's format through unchanged, without `strict`. A test that checks the request `ChatAnthropic` sends caught it.
- **LangSmith tracing turns on from environment variables** and would send prompts and document text to a third party, so runs force it off.
- **Sentry turned on a LangChain integration by itself** once the package was installed, and reported handled stops (a budget stop, a Claude outage) as unhandled errors. Sentry's auto-enabling integrations are now off.
- **What the framework costs:** 21 more packages, about three times the orchestration code (about 180 lines against 65), and about 15 ms a run.
- **What it would buy:** checkpoints to pause and resume a run, human approval between steps, streaming each step, sub-agents as sub-graphs, and a graph you can draw. None is needed yet, so the hand-written loop stays the default.

## Deploy (free tier: Render + Neon)

1. Create a free [Neon](https://neon.tech) Postgres project and copy its connection string (keep `?sslmode=require`). The first migration runs `CREATE EXTENSION vector`.
2. In OpenAI, create an API key and set a monthly usage limit.
3. On [Render](https://render.com): **New > Blueprint**, select this repo. `render.yaml` defines a free Docker web service. Fill in `DATABASE_URL`, `OPENAI_API_KEY` and `ANTHROPIC_API_KEY` (for the research agent; set a monthly spend limit in the Claude Console too) when prompted. The Demo budget defaults to USD 0.50 a day and each Owner's Allowance to USD 0.10 (USD 0.05 for Guests); change `DEMO_DAILY_BUDGET_USD`, `ALLOWANCE_DAILY_USD` and `GUEST_ALLOWANCE_DAILY_USD` to adjust them.
4. Create a free [Upstash QStash](https://upstash.com) project and set `QSTASH_TOKEN`, `QSTASH_CURRENT_SIGNING_KEY` and `QSTASH_NEXT_SIGNING_KEY` in Render (`render.yaml` sets `TASK_BACKEND=qstash`).
5. Migrations run on container start. Health check: `/api/v1/health/` (readiness, checks the database); `/api/v1/health/live/` is liveness only.
6. Optional tracing: set `OTEL_EXPORTER_OTLP_ENDPOINT` (and `OTEL_EXPORTER_OTLP_HEADERS` for the backend's API key) to any OTLP/HTTP backend, such as Grafana Cloud or Honeycomb. `OTEL_SERVICE_NAME` defaults to `django-rag-api`. With no endpoint, tracing does nothing.
7. Optional error tracking: create a free [Sentry](https://sentry.io) project (platform Django) and set its DSN as `SENTRY_DSN`. Each deploy is tagged as a release from `RENDER_GIT_COMMIT`; `SENTRY_ENVIRONMENT` defaults to `production`. With no DSN, Sentry does nothing.

The free Render instance sleeps after 15 idle minutes, so the first request after a pause takes about a minute.

## Deploy: Kubernetes (Helm)

`deploy/helm/django-rag-api/` deploys the same image to any cluster. The database stays external (Neon, RDS, or your own pgvector Postgres), so the chart holds no state.

- **Migrations** run once per install or upgrade in a `pre-install,pre-upgrade` hook Job; the pods only start gunicorn, so replicas never race on `migrate`.
- **Probes:** liveness hits `/api/v1/health/live/`, which never touches the database, so a database outage takes pods out of the Service (readiness on `/api/v1/health/`) instead of restarting all of them. Probes send `Host: <host>` because Django rejects the pod IP the kubelet would send.
- **Resources:** 2 replicas, requests 100m CPU / 256Mi, a 512Mi memory limit and no CPU limit (throttling only adds latency to a request-bound API), and a PodDisruptionBudget of `minAvailable: 1`.
- **Hardening:** non-root, read-only root filesystem, all capabilities dropped, `RuntimeDefault` seccomp. `values.schema.json` rejects a missing Secret or host at install time.
- **Ingestion** runs in-process by default; set `env.TASK_BACKEND=qstash` plus `QSTASH_*` for the push queue.

Try it locally on [kind](https://kind.sigs.k8s.io) (free, offline, fake provider):

```bash
kind create cluster
docker build -t django-rag-api:dev . && kind load docker-image django-rag-api:dev
kubectl apply -f .github/kind/postgres.yaml && kubectl rollout status deployment/postgres
kubectl create secret generic rag --from-literal=SECRET_KEY=$(openssl rand -hex 32) --from-literal=DATABASE_URL=postgres://app:app@postgres:5432/ragapi
helm install rag deploy/helm/django-rag-api --set image.repository=django-rag-api --set image.tag=dev --set existingSecret=rag --wait
helm test rag --logs
```

For a real cluster, put `SECRET_KEY`, `DATABASE_URL` and `OPENAI_API_KEY` in a Secret, then set `existingSecret`, `host` (your public hostname) and `env.LLM_PROVIDER=openai`. Terminate TLS at your ingress: the app redirects plain HTTP to HTTPS except on the health paths. A `v*` git tag publishes the image and the chart to GHCR, after which the chart installs with `helm install rag oci://ghcr.io/davidyapcc/charts/django-rag-api`.

CI runs this on every PR: `helm lint`, kubeconform against the Kubernetes schemas, then the kind install above and `helm test`.

## Design decisions and trade-offs

- **pgvector instead of a separate vector database.** One datastore, transactional ingestion (a Document's Chunks and its `ready` status commit together or not at all), and owner filtering in the same SQL query as the similarity search. For this scale an HNSW index on Postgres is plenty.
- **Hybrid search with two gates, not one fused cut-off.** Each gate has its own relevance floor (vector distance, share of the question's terms) and fusion only orders what passed, so the model is still never called for an off-topic question. The full-text floor is a share of terms rather than `ts_rank_cd` because Postgres ranks have no IDF. See [ADR 0004](docs/adr/0004-hybrid-search-two-gates-and-a-coverage-floor.md).
- **`owner` denormalised onto `Chunk`.** Retrieval filters by owner without a join, and tenant isolation is enforced in the one query that matters. A composite foreign key to `Document(id, owner)` stops the copy from drifting from its document's owner.
- **Async ingestion through a push queue (QStash) with a 2 MB size cap.** Uploads validate and extract text inside the request, store the Document as `pending`, and enqueue chunking and embedding via Django's tasks framework. Production uses Upstash QStash so callbacks run over signed HTTP on the existing free web service with retries and no worker or broker; tests, CI, the eval and local dev use `ImmediateBackend` offline. Each callback is still one HTTP request, so the 2 MB upload cap stays. See [ADR 0006](docs/adr/0006-async-ingestion-through-a-push-queue.md).
- **A hand-written agent loop, not a framework.** The service's guarantees (Owner-bound tools, budget checks on every call, citations limited to what a tool returned, step limits, content-free spans) live in the loop, where a framework would hide them behind callbacks. Vendor adapters keep each model's transcript in its own shape. See [ADR 0007](docs/adr/0007-research-agent-owns-its-loop.md).
- **A repeated tool call is told to the model, not run again.** A model can ask for the same search twice. The run remembers each call that found something by its tool and arguments, skips an exact repeat and points the model back to the result it already has, so a stuck model can't spend the budget fetching the same results again. The step and tool-call limits still end the run. See [ADR 0013](docs/adr/0013-a-repeated-tool-call-is-not-run-again.md).
- **A LangGraph runtime beside it, for comparison.** The same agent runs as a LangGraph graph with the same tools, guards and eval, so the framework's cost and benefit are measured rather than assumed. See [Agent runtimes compared](#agent-runtimes-compared) and [ADR 0009](docs/adr/0009-langgraph-runtime-beside-the-hand-written-loop.md).
- **Provider interface.** OpenAI and the fake provider implement the same three methods (`embed`, `answer`, `rewrite`). Swapping to another vendor is one class plus one setting. Each provider owns its relevance cut-off because embedding models differ in scale.
- **A second vendor answers when the first fails.** OpenAI's spend limit once failed every plain question while the Claude-run agent kept working. `LLM_FALLBACK_PROVIDER=anthropic` sends `answer` and `rewrite` to Claude when OpenAI raises, through one shared `JsonChat` base so both get the same prompts and checks, and each answer is priced by the vendor that wrote it. A spent OpenAI quota is no longer retried by the SDK, so the fallback starts at once. See [ADR 0011](docs/adr/0011-claude-answers-when-the-chat-provider-fails.md).
- **Embeddings can come from a second vendor, padded to the column.** `EMBEDDING_PROVIDER` takes `embed` and the cut-off from one vendor and the answers from another, behind the same interface. Cloudflare's `bge-m3` returns 1024 numbers for a 1536 column, so its vectors are padded with zeros, which leaves cosine distance unchanged, rather than migrating the column and dropping every stored vector. See [ADR 0010](docs/adr/0010-embeddings-from-a-second-vendor-padded-to-the-column.md).
- **A reranker that orders, never gates.** The optional reranker scores only chunks that already passed a retrieval gate and never drops one for a low score, so relevance still has one owner (the gates) and abstaining is unchanged. It is off by default, and a failed rerank falls back to the fused order rather than failing the question. See [ADR 0012](docs/adr/0012-a-reranker-orders-what-the-gates-let-through.md).
- **Structured output plus server-side citation validation.** JSON-schema output removes brittle parsing, and filtering cited ids against what was actually retrieved means the API never returns a citation it can't back up.
- **Spend tracked per day, in ledgers.** The Demo budget reads a `DailySpend` ledger and each Owner's Allowance an `OwnerDailySpend` ledger, rather than summing Queries and Documents, so deleting a Guest or a Document never hands budget back.
- **Allowance per day, not per month.** It shares the Demo budget's window: a monthly per-user cap wouldn't stop one Owner using up today's shared budget, and Guests only live 24 hours. Registering again gets a fresh Allowance, so the Demo budget stays the real backstop; the Allowance is about fairness.
- **Server-rendered UI over a separate SPA.** One deploy, no build step, and the UI reuses the service layer directly instead of re-implementing rules in JavaScript. HTMX and Pico.css are vendored as static files, so the page has no third-party runtime dependency.
- **Content-free telemetry.** Traces and error events go to third-party backends, outside the tenant boundary, so both carry ids, counts, tokens, cost and stack traces but never document or question text. That costs some debugging context (an exception's message is dropped, since provider and extraction errors can quote the input); the OpenTelemetry trace id on every Sentry event, and the Query log, recover most of it. Sentry's own performance tracing stays off so OpenTelemetry is the single source of traces.
- **No streaming.** Citations are checked once the whole answer exists, so streaming would show claims before they're verified. Answers are a few sentences, so there's little to gain. See [`.out-of-scope/streaming-answers.md`](.out-of-scope/streaming-answers.md).
- **Cost logged per request, prices in config.** Prices change, so they're environment variables rather than code.

## Roadmap

Considered and declined (reasons and what would reopen them are in [`.out-of-scope/`](.out-of-scope/)): streaming answers.

## License

MIT
