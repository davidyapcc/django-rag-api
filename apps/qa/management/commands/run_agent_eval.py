import json

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from evals.agent_runner import run_agent_eval

# Floors (and one ceiling) the agent must clear. expected_tool_rate is reported only.
MIN_THRESHOLDS = {
    "answer_keyword_rate": 0.75,
    "source_recall": 0.9,
    "citation_precision": 0.9,
    "citation_recall": 0.75,
    "abstain_rate": 1.0,
    "completion_rate": 1.0,
}
MAX_THRESHOLDS = {"tool_error_rate": 0.1}


class Command(BaseCommand):
    help = (
        "Run the agent golden-question eval against AGENT_PROVIDER (embeddings from LLM_PROVIDER). "
        "Exits non-zero on regression."
    )

    def add_arguments(self, parser):
        parser.add_argument("--verbose-cases", action="store_true", help="print every run's tools and answer")

    def handle(self, *args, **options):
        report = run_agent_eval()
        summary = report.as_dict()
        summary["agent_provider"] = settings.AGENT_PROVIDER
        summary["llm_provider"] = settings.LLM_PROVIDER
        if options["verbose_cases"]:
            for c in report.cases:
                self.stdout.write(
                    f"- {c.question}\n    tools: {', '.join(c.tools) or 'none'}\n    -> {c.answer}"
                )
        self.stdout.write(json.dumps(summary, indent=2))
        failed = {k: summary[k] for k, floor in MIN_THRESHOLDS.items() if summary[k] < floor}
        failed |= {k: summary[k] for k, ceiling in MAX_THRESHOLDS.items() if summary[k] > ceiling}
        if failed:
            raise CommandError(f"agent eval below threshold: {failed}")
        self.stdout.write(self.style.SUCCESS("agent eval passed"))
