---
status: accepted
---

# A repeated tool call is not run again

The research agent (ADR 0007) lets the model choose its tool calls, and a model can ask for the same call twice: the same search with the same query, or the same chunks read again. Until now nothing noticed. The call ran again, a search was embedded and charged again, and the model got the same text back. Only the limits ended it (`AGENT_MAX_STEPS`, `AGENT_MAX_TOOL_CALLS`, `AGENT_MAX_SECONDS`), so a model stuck on one call spent the whole run, and its budget, to end at the step limit with nothing new.

`_execute`, which both Runtimes run their tools through (ADR 0009), now remembers each call that found something in the Agent run, by its tool and its validated arguments. A call that matches one is not run. The model gets a short result that names the Step holding the earlier result and tells it to use that, change the arguments or call `final_answer`. The Step records the call with `repeated: true`.

A call that found nothing is not remembered. Ingestion is asynchronous (ADR 0006), so a Document can become ready while a run reads it: an empty search or `list_documents` may find something a moment later, and is run again. A call that did find something is not, so a Document that becomes ready in between does not show up in an identical call.

We rejected:

- **Ending the run at the first repeat.** One repeat is often a slip the model recovers from once it is told. A model that keeps repeating still reaches the step or tool-call limit, without paying again for results it already has.
- **Returning the earlier result again.** It doubles those Chunks in the transcript, so every later model call pays for them twice, and it tells the model nothing.
- **Calling it a tool error.** `is_error` and `tool_error_rate` mean a call the model got wrong (unknown tool, bad arguments, an id that isn't the Owner's). A repeat is a valid call, so it has its own flag and its own metric.
- **Matching searches that are only similar.** Deciding that two different queries mean the same thing is a relevance judgement and would need a threshold to tune. Only the same tool with the same arguments counts.
- **A line in the system prompt instead.** A prompt asks; it does not stop the call or the charge.

## Consequences

- A repeated call costs no embedding, no rerank and no database query, and it is told to the model, never hidden.
- A repeat still counts toward `AGENT_MAX_TOOL_CALLS`, so the limits bound a run exactly as before.
- Only a call that found something is remembered. One that failed (bad arguments, an unknown id) or found nothing may be tried again, and a repeated empty search is embedded and charged again.
- Arguments are compared after validation, so leaving out an optional argument and sending it as null are the same call. `top_k: null` and `top_k: 5` are not, though they search the same: the check compares arguments, not what they resolve to.
- A search that fell back to keywords because the embedding call failed, and still found something, is remembered too. The same query is not retried within that run, even if embeddings come back; the model is told to search with other words.
- A new tool whose result can change between two calls with the same arguments (a clock, anything outside the run) must be left out of the check.
- Each entry in `AgentRun.steps` and each step in the API gains `repeated`. Runs saved earlier have no such key and read as not repeated. The web UI shows a repeated call as "repeated, not run again", and the `execute_tool` span records `tool.repeated`.
- `run_agent_eval` reports `tool_repeat_rate`, the share of tool calls that were repeats. It is not gated: the offline model never repeats a call, so CI can only show 0, and a ceiling should come from a live run.
