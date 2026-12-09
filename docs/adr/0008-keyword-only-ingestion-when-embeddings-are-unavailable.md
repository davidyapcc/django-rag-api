---
status: accepted
---

# A Document is ingested keyword-only when embeddings are permanently unavailable

Ingestion used to mark a Document `failed` when the embedding call failed for good. With the embedding vendor out of quota, that made every upload fail, so a new Guest could not load a single document, even though hybrid retrieval (ADR 0004) has a full-text gate that needs no vectors and the research agent already searches by keywords when embedding a query fails.

Now a permanent embedding failure (a non-transient `ProviderError`: an exhausted quota, a bad or missing key, a rejected request) stores the Chunks with a null `embedding` and marks the Document `ready`. A transient failure (rate limit, timeout, 5xx) is unchanged: the task raises, QStash retries, and the Document fails only when the retries run out. An exhausted quota arrives as a 429 like a rate limit, so `OpenAIProvider.embed` classifies `insufficient_quota` as permanent.

We considered falling back on every failure, including transient ones. We rejected it because a short blip would leave a Document without vectors for good, when a retry seconds later would have embedded it.

## Consequences

- `Chunk.embedding` is nullable. The vector gate skips null rows; any new vector query must do the same.
- A Document is never half embedded: if one batch fails for good, vectors from the batches that succeeded are dropped (their cost stays recorded).
- A keyword-only Document stays that way until an operator runs `manage.py reembed` once the vendor is back. Nothing does it automatically: the free host has no scheduler. The command embeds only Chunks without a vector, goes through the Demo budget and each Owner's Allowance, and can be run again.
- Semantic matches are lost for those Documents: a question that shares no words with the text finds nothing. Plain `/ask` still needs the vendor for the question's embedding and the answer; the agent's search falls back to keywords.
