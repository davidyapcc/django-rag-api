---
status: accepted
---

# Embeddings can come from a second vendor, padded to the column size

Embeddings came from `LLM_PROVIDER` (a consequence of ADR 0007), so semantic retrieval needed an OpenAI key even when Claude wrote the answers. When the OpenAI project reached its spend limit, every upload fell back to keyword-only (ADR 0008). Cloudflare Workers AI serves open embedding models with a free daily allocation (10,000 Neurons, about 9 million tokens of `@cf/baai/bge-m3` a day at December 2026 prices), states that it neither trains on nor retains inputs, and has an OpenAI-compatible endpoint.

`EMBEDDING_PROVIDER` now says who embeds. Unset, `LLM_PROVIDER` does, as before. Set to `cloudflare`, `get_provider()` returns a `SplitProvider`: `embed` and `max_distance` come from `CloudflareEmbeddings`, `answer` and `rewrite` from the `LLM_PROVIDER` provider. Call sites still receive one `LLMProvider`, so ingestion, `/ask`, the agent's search and `reembed` did not change. `CloudflareEmbeddings` reuses the `openai` SDK with another base URL, and shares the call, error mapping and span with `OpenAIProvider.embed`.

`bge-m3` returns 1024 numbers and the `Chunk.embedding` column holds 1536. The provider pads each vector with zeros to the column size. Trailing zeros change neither a dot product nor a norm, so cosine distance, the only distance retrieval uses, is exactly what it would be at 1024.

We rejected:

- **A migration to a 1024 column.** It would drop every stored vector on the next deploy (the Render image migrates on start), and going back to OpenAI at its full size would need another one.
- **A column without a fixed size.** The HNSW index needs one.
- **Voyage AI's free tokens.** Voyage trains on inputs unless the account opts out, opting out needs a payment method and may void the free tokens, and an account without a payment method gets 3 requests a minute.
- **An open model inside the web worker.** Every gunicorn worker would load its own copy on a free host with little memory to spare. We did not measure it.
- **Cloudflare for answers too.** Its chat models spend the same daily allocation far faster, and we have not evaluated them.

## Consequences

- Vectors from different embedding models can't be compared. After changing `EMBEDDING_PROVIDER` or an embedding model, run `manage.py reembed --all`, which embeds every Chunk again (plain `reembed` still touches only Chunks without a vector, ADR 0008). Until then the vector gate is unreliable for older Documents and the full-text gate carries them.
- The model has its own cut-off, `CLOUDFLARE_MAX_DISTANCE` (ADR 0003), default 0.6. On the eval corpus on 2026-12-12 the right Document's nearest Chunk was 0.27 to 0.51 away for every answerable question, and the nearest Chunk to the two unanswerable ones 0.67 and 0.72, so 0.6 sits between them. That is 16 questions over 6 Chunks: re-measure with `LLM_PROVIDER=fake EMBEDDING_PROVIDER=cloudflare` and `run_eval`, which costs nothing, when the corpus or the model changes.
- The provider's name becomes `<chat>+cloudflare` (`openai+cloudflare`, `fake+cloudflare`) on Queries and spans, and the Demo budget and Allowance apply even with the fake chat provider. `EMBEDDING_PRICE_PER_MTOK` is one setting for whoever embeds. Leave it at OpenAI's price: Cloudflare calls count as 0 tokens (below) whatever it is, and it is still right after a switch back.
- The endpoint returns no `usage`, so every call counts as 0 embedding tokens. That is right on the free allocation and undercounts on a paid Workers plan.
- Once the daily allocation is spent Cloudflare refuses calls until 00:00 UTC with a 429 (code 3036, per its errors page; not yet seen live). `CloudflareEmbeddings` treats every 429 as permanent, so uploads are stored keyword-only (ADR 0008) instead of being retried and failed. Its rate limit, the other 429, is 3000 requests a minute, far more than this app sends. A 5xx is still retried. Nothing caps one Owner's share of the allocation: calls count as 0 tokens, so the Allowance never trips.
- The embedder can now be down while the chat vendor is up, so `/ask` no longer fails when the question can't be embedded: it runs the full-text gate alone, as the agent's search already did. This replaces ADR 0008's "plain `/ask` still needs the vendor for the question's embedding".
- A response with the wrong number of vectors, or vectors wider than the column, is a permanent failure (keyword-only), never truncated.
- Each Chunk stores 512 unused numbers, about 2 KB.
- Document and question text now goes to Cloudflare for embedding, as it went to OpenAI.
- The adapter is tested against a stubbed client. One live `run_eval` (2026-12-12, `LLM_PROVIDER=fake`) passed every threshold and confirmed 1024-number vectors.
