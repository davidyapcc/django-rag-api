from django.conf import settings
from django.db import models


class Query(models.Model):
    """One /ask call: what was asked, what came back, and what it cost. A Query with a
    predecessor is a Follow-up: retrieval and answering ran on its standalone question."""

    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="queries")
    predecessor = models.ForeignKey(
        "self", null=True, blank=True, on_delete=models.SET_NULL, related_name="follow_ups"
    )
    question = models.TextField()  # as asked
    # Set only on a Follow-up: what retrieval and answering actually ran on.
    standalone_question = models.TextField(null=True, blank=True)  # noqa: DJ001
    answer = models.TextField()
    cited_chunks = models.ManyToManyField("documents.Chunk", blank=True, related_name="+")
    retrieved_chunk_ids = models.JSONField(default=list)
    provider = models.CharField(max_length=32)
    model = models.CharField(max_length=100)
    input_tokens = models.PositiveIntegerField(default=0)
    output_tokens = models.PositiveIntegerField(default=0)
    embedding_tokens = models.PositiveIntegerField(default=0)
    cost_usd = models.DecimalField(max_digits=12, decimal_places=8, default=0)
    latency_ms = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    # Not columns: how reranking went (ADR 0012). `ask` sets them on the Query it returns, so the
    # eval can count them; they stay None on a Query loaded from the database.
    reranked: bool | None = None
    rerank_failed: bool | None = None

    class Meta:
        ordering = ["-created_at"]
        verbose_name_plural = "queries"

    def __str__(self) -> str:
        return self.question[:60]


class AgentRun(models.Model):
    """One agent answer: the question, the tool calls the model made to research it, the answer,
    its Citations and what it all cost. Like a Query it stands alone; unlike a Query the model
    chooses its own searches, over several Steps."""

    class Status(models.TextChoices):
        ANSWERED = "answered"  # the model called final_answer (an Abstention included)
        STEP_LIMIT = "step_limit"  # AGENT_MAX_STEPS, _TOOL_CALLS or _SECONDS ran out first
        BUDGET = "budget"  # the Demo budget or the Allowance ran out mid-run
        FAILED = "failed"  # the provider failed mid-run; the spend so far is still recorded

    class Runtime(models.TextChoices):
        LOOP = "loop"  # the hand-written tool loop (apps/qa/agent.py)
        LANGGRAPH = "langgraph"  # the same tools and guards as a LangGraph graph (ADR 0009)

    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="agent_runs")
    question = models.TextField()
    answer = models.TextField(blank=True)
    status = models.CharField(max_length=16, choices=Status.choices)
    runtime = models.CharField(max_length=16, choices=Runtime.choices, default=Runtime.LOOP)
    cited_chunks = models.ManyToManyField("documents.Chunk", blank=True, related_name="+")
    # Every Chunk a tool showed the model; only these can be cited.
    seen_chunk_ids = models.JSONField(default=list)
    # One entry per tool call: {"step", "tool", "arguments", "is_error", "repeated", "result_count",
    # "latency_ms"}. Runs saved before ADR 0013 have no "repeated".
    steps = models.JSONField(default=list)
    provider = models.CharField(max_length=32)
    model = models.CharField(max_length=100)
    model_calls = models.PositiveIntegerField(default=0)
    input_tokens = models.PositiveIntegerField(default=0)
    output_tokens = models.PositiveIntegerField(default=0)
    embedding_tokens = models.PositiveIntegerField(default=0)
    cost_usd = models.DecimalField(max_digits=12, decimal_places=8, default=0)
    latency_ms = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return self.question[:60]

    @property
    def tool_call_count(self) -> int:
        return len(self.steps)
