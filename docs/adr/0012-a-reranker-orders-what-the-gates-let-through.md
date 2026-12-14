---
status: accepted
---

# A reranker orders what the gates let through, behind a setting that is off by default

Hybrid retrieval (ADR 0004) decides which Chunks are relevant with two gates, then orders them by reciprocal rank fusion. Fusion only knows each Chunk's position in two lists. It never reads the question against the Chunk, so a Chunk that shares the question's words can sit above the one that answers it, and when more Chunks pass the gates than `top_k` keeps, the answer can be cut. A reranker is a second model that scores each candidate against the question directly.

`RERANK_PROVIDER` now says who reranks. Empty, the default, nobody does and retrieval is exactly as before. Set to `cloudflare`, `apps/qa/services.search` (which `/ask` and the agent's search both call) asks `retrieve` for up to `RERANK_CANDIDATES` Chunks (default 20) instead of `top_k`, sends the question and those Chunks' text to `@cf/baai/bge-reranker-base` on Cloudflare Workers AI, and keeps the best `top_k` by the reranker's score. `fake` is an offline reranker for tests and the eval.

The reranker orders and cuts. It does not decide relevance: a Chunk reaches it only by passing a gate, and no candidates still means the Query Abstains without a model call. Whether a gate finds anything does not depend on how many Chunks it may return, so turning the reranker on never changes which questions Abstain.

We chose Cloudflare's model because `EMBEDDING_PROVIDER=cloudflare` (ADR 0010) already put an account and a token for Workers AI in the environment, its model page lists zero data retention, and it is priced at USD 0.00311 per million input tokens (December 2026) inside the same free daily allocation the embeddings use.

We rejected:

- **Cohere or Voyage rerankers.** Each is a new vendor, a new key and a new place Chunk text goes. ADR 0010 already turned Voyage down over its training terms.
- **Claude as the reranker.** It would work, but it spends the Demo budget on every question and adds a full model call of latency before the answer.
- **A cross-encoder inside the web worker.** Every gunicorn worker would load its own copy on a free host with little memory to spare (the same reason as in ADR 0010). We did not measure it.
- **A score floor that drops low-scoring Chunks.** That would make the reranker a third relevance gate, with a cut-off to tune per model. The gates own relevance (ADR 0003, ADR 0004).
- **Reranking by default.** It is one more network call on every question, and its effect on this corpus has not been measured live yet.

## Consequences

- A reranker failure never fails a question. If `RERANK_PROVIDER` is misconfigured, the call errors or times out (10 seconds), or the reply is unusable, the fused order stands and a warning is logged without content. A 429 (the daily allocation is spent, ADR 0010) is not retried: each question would wait on a call that can't succeed.
- With a reranker set, each gate fetches up to `RERANK_CANDIDATES` rows instead of `top_k`, and one extra call sits between retrieval and the answer. Fewer than two candidates are not sent.
- The question and the text of up to `RERANK_CANDIDATES` Chunks now go to Cloudflare on every question, as they already do for embedding when `EMBEDDING_PROVIDER=cloudflare`.
- The reply carries no `usage`, so a rerank counts as USD 0, like Cloudflare's embeddings. That is right on the free allocation and undercounts on a paid Workers plan. The cost still has a path: `search` returns it, `/ask` adds it to the Query and the agent charges it to the run, and a reranker that is not `fake` makes the Demo budget and the Allowance apply.
- The model has no OpenAI-compatible endpoint, so `CloudflareReranker` posts to the model's own `/ai/run/` address with the standard library, rather than through the `openai` SDK the embeddings reuse.
- A reranked Chunk keeps the distance and text coverage its gates measured; the reranker's score only orders and is not kept. The `retrieve.rerank` span records the candidate count, whether the order was used and the cost, and never text.
- The eval's four gated metrics look at Documents, and its corpus is 6 Chunks against a `top_k` of 5, so they could not show a reranker's effect. `run_eval` now also reports `answer_first_rate` and `answer_mrr` (where the Chunk that holds the answer sits in the retrieved order), and `--distractors` ingests three more Documents on nearby subjects so 12 Chunks compete. Neither is gated: the thresholds were tuned on the corpus alone. With a reranker set, the summary also counts the questions it ordered (`reranked_cases`) and those whose rerank failed and kept the fused order (`rerank_failed_cases`), so a run is the reranker's only when the second is 0.
- The adapter is tested against a stubbed HTTP call, written from Cloudflare's published request and response schema. It has not been run live. Before turning it on anywhere, run `LLM_PROVIDER=fake EMBEDDING_PROVIDER=cloudflare manage.py run_eval --distractors` with `RERANK_PROVIDER` empty and then `cloudflare`, and compare the two rank metrics.
- `render.yaml` does not set `RERANK_PROVIDER`, so the deployed demo is unchanged until someone sets it.
