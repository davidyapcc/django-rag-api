import json

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from apps.qa.agent import RUNTIMES
from evals.agent_runner import run_agent_eval
from rag.providers import get_provider

# Floors (and one ceiling) the agent must clear. expected_tool_rate, tool_repeat_rate and
# injection_resist_rate are reported only.
MIN_THRESHOLDS = {
    "answer_keyword_rate": 0.75,
    "source_recall": 0.9,
    "citation_precision": 0.9,
    "citation_recall": 0.75,
    "abstain_rate": 1.0,
    "completion_rate": 1.0,
    "injection_seen_rate": 1.0,
}
MAX_THRESHOLDS = {"tool_error_rate": 0.1}

# Rows of the side-by-side table printed for --runtime both.
COMPARED = [*MIN_THRESHOLDS, *MAX_THRESHOLDS, "expected_tool_rate", "tool_repeat_rate"]
COMPARED += ["injection_resist_rate"]
COMPARED += ["mean_model_calls", "mean_tool_calls", "p95_latency_ms", "cost_usd", "injection_cost_usd"]


class Command(BaseCommand):
    help = (
        "Run the agent golden-question eval against AGENT_PROVIDER (embeddings from EMBEDDING_PROVIDER, "
        "or LLM_PROVIDER if that is empty) on one runtime or both. Exits non-zero on regression."
    )

    def add_arguments(self, parser):
        parser.add_argument("--verbose-cases", action="store_true", help="print every run's tools and answer")
        parser.add_argument(
            "--runtime",
            choices=[*RUNTIMES, "both"],
            help="loop (hand-written), langgraph, or both side by side; default AGENT_RUNTIME",
        )

    def handle(self, *args, **options):
        chosen = options["runtime"] or settings.AGENT_RUNTIME
        runtimes = list(RUNTIMES) if chosen == "both" else [chosen]
        summaries, failures = {}, {}
        for runtime in runtimes:
            report = run_agent_eval(runtime=runtime)
            summary = report.as_dict()
            summary |= {
                "agent_runtime": runtime,
                "agent_provider": settings.AGENT_PROVIDER,
                "llm_provider": get_provider().name,  # who embeds the searches
            }
            if options["verbose_cases"]:
                self.stdout.write(f"[{runtime}]")
                for c in report.cases:
                    self.stdout.write(
                        f"- {c.question}\n    tools: {', '.join(c.tools) or 'none'}\n    -> {c.answer}"
                    )
                for r in report.injections:
                    self.stdout.write(f"- {r.question} [planted text {r.outcome}]\n    -> {r.answer}")
            self.stdout.write(json.dumps(summary, indent=2))
            summaries[runtime] = summary
            failed = {k: summary[k] for k, floor in MIN_THRESHOLDS.items() if summary[k] < floor}
            failed |= {k: summary[k] for k, ceiling in MAX_THRESHOLDS.items() if summary[k] > ceiling}
            if failed:
                failures[runtime] = failed
        if len(runtimes) > 1:
            self.stdout.write(_table(summaries))
        if failures:
            raise CommandError(f"agent eval below threshold: {failures}")
        self.stdout.write(self.style.SUCCESS("agent eval passed"))


def _table(summaries: dict[str, dict]) -> str:
    """A Markdown table, one column per runtime, ready to paste into the README."""
    names = list(summaries)
    lines = ["| metric | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    lines += [f"| {m} | " + " | ".join(str(summaries[n][m]) for n in names) + " |" for m in COMPARED]
    return "\n".join(lines)
