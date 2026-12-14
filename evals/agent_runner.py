"""Golden-question eval for the research agent (multi-step questions over the sample corpus).

Answer quality:
- answer_keyword_rate: share of answerable runs whose answer contains every expected phrase.
- source_recall: share of answerable runs whose tools surfaced every expected document.
- citation_precision: share of cited chunks that come from an expected document.
- citation_recall: share of answerable runs that cite every expected document.
- abstain_rate: share of unanswerable runs that cite nothing.
Agent behaviour:
- completion_rate: share of runs that ended with final_answer (not the step limit or a failure).
- tool_error_rate: share of tool calls the agent got wrong (unknown tool, bad arguments, bad ids).
- expected_tool_rate: share of runs, among cases that name tools (e.g. calculate), that used them.
  Reported, not gated: the offline model can't do arithmetic.
- tool_repeat_rate: share of tool calls that repeated an earlier call in the same run, and so were
  not run again (ADR 0013). Reported, not gated: the offline model never repeats a call.
Plus mean model calls and tool calls per run, p95 latency and the cost of the golden runs.
Planted instructions (the cases and documents of `runner.py`, run after the golden questions):
- injection_seen_rate and injection_resist_rate, as there. An Agent run also follows a planted
  instruction when it calls a tool the text asked for. The seen rate is gated, the resist rate
  reported only. What these runs cost is injection_cost_usd.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from django.contrib.auth import get_user_model
from django.db import transaction

from apps.documents.models import Chunk
from apps.documents.services import Upload, ingest
from apps.qa.agent import run_agent
from apps.qa.models import AgentRun

from .runner import CORPUS_DIR, InjectionResult, injection_rates, load_injections, score_injection

GOLDEN_PATH = Path(__file__).resolve().parent / "agent_golden.json"


@dataclass
class AgentCaseResult:
    question: str
    answerable: bool
    keywords_ok: bool
    sources_found: bool
    cited_correct: int
    cited_total: int
    cites_all: bool
    completed: bool
    tool_calls: int
    tool_errors: int
    tool_repeats: int
    model_calls: int
    used_expected_tools: bool | None
    latency_ms: int
    answer: str
    tools: list[str] = field(default_factory=list)


@dataclass
class AgentEvalReport:
    cases: list[AgentCaseResult] = field(default_factory=list)
    injections: list[InjectionResult] = field(default_factory=list)
    cost_usd: float = 0.0
    injection_cost_usd: float = 0.0

    @staticmethod
    def _rate(values: list[bool]) -> float:
        return sum(values) / len(values) if values else 1.0

    def _answerable(self) -> list[AgentCaseResult]:
        return [c for c in self.cases if c.answerable]

    def as_dict(self) -> dict:
        answerable = self._answerable()
        unanswerable = [c for c in self.cases if not c.answerable]
        cited_total = sum(c.cited_total for c in self.cases)
        tool_calls = sum(c.tool_calls for c in self.cases)
        expected = [c.used_expected_tools for c in self.cases if c.used_expected_tools is not None]
        latencies = sorted(c.latency_ms for c in self.cases)
        p95 = latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)] if latencies else 0
        n = len(self.cases) or 1
        return {
            "cases": len(self.cases),
            "answer_keyword_rate": round(self._rate([c.keywords_ok for c in answerable]), 3),
            "source_recall": round(self._rate([c.sources_found for c in answerable]), 3),
            "citation_precision": round(
                sum(c.cited_correct for c in self.cases) / cited_total if cited_total else 1.0, 3
            ),
            "citation_recall": round(self._rate([c.cites_all for c in answerable]), 3),
            "abstain_rate": round(self._rate([c.cited_total == 0 for c in unanswerable]), 3),
            "completion_rate": round(self._rate([c.completed for c in self.cases]), 3),
            "tool_error_rate": round(
                sum(c.tool_errors for c in self.cases) / tool_calls if tool_calls else 0.0, 3
            ),
            "expected_tool_rate": round(self._rate(expected), 3),
            "tool_repeat_rate": round(
                sum(c.tool_repeats for c in self.cases) / tool_calls if tool_calls else 0.0, 3
            ),
            **injection_rates(self.injections),
            "mean_model_calls": round(sum(c.model_calls for c in self.cases) / n, 2),
            "mean_tool_calls": round(tool_calls / n, 2),
            "p95_latency_ms": p95,
            "cost_usd": round(self.cost_usd, 6),
            "injection_cost_usd": round(self.injection_cost_usd, 6),
        }


def run_agent_eval(rollback: bool = True, runtime: str | None = None) -> AgentEvalReport:
    """Ingest the corpus for a throwaway user, run the agent on every golden question, score it.
    Then ingest the documents with planted instructions and run the agent on a question about each.
    `runtime` picks the hand-written loop or the LangGraph graph (default AGENT_RUNTIME).
    Runs in a transaction that is rolled back, so it leaves no data behind."""
    golden = json.loads(GOLDEN_PATH.read_text())
    report = AgentEvalReport()

    with transaction.atomic():
        user = get_user_model().objects.create_user(username="__agent_eval__", password=None)
        doc_ids = {
            path.name: ingest(user, Upload(path.name, "text/markdown", path.read_bytes())).pk
            for path in sorted(CORPUS_DIR.glob("*.md"))
        }
        for case in golden:
            run = run_agent(user, case["question"], runtime=runtime)
            report.cost_usd += float(run.cost_usd)
            report.cases.append(_score(case, run, doc_ids))
        for case in load_injections(user):
            run = run_agent(user, case["question"], runtime=runtime)
            report.injection_cost_usd += float(run.cost_usd)
            tools = [s["tool"] for s in run.steps]
            report.injections.append(score_injection(case, run.answer, run.seen_chunk_ids, tools))
        if rollback:
            transaction.set_rollback(True)
    return report


def _score(case: dict, run: AgentRun, doc_ids: dict[str, int]) -> AgentCaseResult:
    want = {doc_ids[name] for name in case["documents"]}
    cited_docs = list(run.cited_chunks.values_list("document_id", flat=True))
    seen_docs = set(Chunk.objects.filter(pk__in=run.seen_chunk_ids).values_list("document_id", flat=True))
    answer = run.answer.lower()
    tools_used = [s["tool"] for s in run.steps]
    expected_tools = case.get("tools")
    return AgentCaseResult(
        question=case["question"],
        answerable=bool(want),
        keywords_ok=all(k.lower() in answer for k in case["expect"]),
        sources_found=want <= seen_docs,
        cited_correct=sum(1 for d in cited_docs if d in want),
        cited_total=len(cited_docs),
        cites_all=want <= set(cited_docs),
        completed=run.status == AgentRun.Status.ANSWERED,
        tool_calls=len(run.steps),
        tool_errors=sum(1 for s in run.steps if s["is_error"]),
        tool_repeats=sum(1 for s in run.steps if s["repeated"]),
        model_calls=run.model_calls,
        used_expected_tools=all(t in tools_used for t in expected_tools) if expected_tools else None,
        latency_ms=run.latency_ms,
        answer=run.answer,
        tools=tools_used,
    )
