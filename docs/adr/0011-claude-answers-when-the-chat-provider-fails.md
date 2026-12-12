---
status: accepted
---

# Claude answers when the chat provider fails

On 2026-12-12 the OpenAI project reached its spend limit. OpenAI then refused every chat call with `429 insufficient_quota`, so every plain `/ask` returned "The language model is unavailable" while the research agent, which runs on Claude, kept working. The OpenAI SDK also retried each refusal twice, about 2 seconds per question, although no retry can cure a spent limit.

`LLM_FALLBACK_PROVIDER=anthropic` now wraps the chat provider in a `FallbackChat`: `answer` and `rewrite` go to `LLM_PROVIDER` first and, when it raises a `ProviderError` (spend limit, outage, timeout, refusal, unusable output), to `ClaudeChat`. Unset, nothing changes. `ClaudeChat` uses Claude's structured outputs with the same system prompts, `<chunk>` and `<query>` fencing and JSON schemas as OpenAI: both implement one `JsonChat` base, so a prompt or a check changes for both at once. Citations are still filtered against the retrieved Chunks in `apps/qa/services.ask`.

Separately, the OpenAI client marks a `429` whose body names `insufficient_quota` with `x-should-retry: false`, the header its SDK obeys, so a spent limit fails at once and the fallback starts without the 2-second wait. Other `429`s (rate limits) are still retried.

We rejected:

- **Claude as the only chat provider.** A bigger switch than the outage called for, and the eval thresholds were tuned on OpenAI's answers.
- **Returning the best retrieved passage with no model.** Free and small, but it quotes the document instead of answering.
- **Falling back for embeddings too.** Claude has no embeddings, and vectors from another model can't be compared with stored ones (ADR 0010). Embeddings and their cut-off stay with the primary; `/ask` already falls back to keyword search when the question can't be embedded.

## Consequences

- Each `AnswerResult` and `RewriteResult` carries `cost_usd`, priced by the provider that produced it. A Query answered by Claude is charged at `ANTHROPIC_*_PRICE_PER_MTOK`, not at OpenAI's prices, against the same Demo budget and Allowance.
- The Query's `provider` stays the configured chat provider (`openai+cloudflare`); its `model` shows who answered (`claude-haiku-5-5`). Logs say `openai answer failed (ProviderError), answering with anthropic` after the primary's own cause.
- A question the primary fails on and Claude also fails on costs two calls' worth of latency before the error.
- A primary failure the vendor billed (a refusal, unusable JSON) is still not recorded, as before.
- `ClaudeChat` shares the agent's model, effort and client settings (`ANTHROPIC_MODEL`, `ANTHROPIC_EFFORT`, `AGENT_MAX_OUTPUT_TOKENS`).
- Question and document text now go to Anthropic when the fallback answers, as they already did for Agent runs.
- Tested against a stubbed client and a stub HTTP transport; not yet run live.
