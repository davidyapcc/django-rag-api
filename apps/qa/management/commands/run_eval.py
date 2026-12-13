import json

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from evals.runner import run_eval
from rag.providers import get_provider

THRESHOLDS = {
    "retrieval_hit_rate": 0.9,
    "citation_precision": 0.9,
    "answer_keyword_rate": 0.75,
    "abstain_rate": 1.0,
}


class Command(BaseCommand):
    help = "Run the golden-question eval against the configured LLM provider. Exits non-zero on regression."

    def add_arguments(self, parser):
        parser.add_argument("--verbose-cases", action="store_true", help="print every question and answer")
        parser.add_argument(
            "--distractors",
            action="store_true",
            help="also ingest evals/distractors/ and report without gating: the thresholds were "
            "tuned on the corpus alone",
        )

    def handle(self, *args, **options):
        report = run_eval(distractors=options["distractors"])
        summary = report.as_dict()
        summary["provider"] = get_provider().name  # names the embedder too: "fake+cloudflare"
        summary["reranker"] = settings.RERANK_PROVIDER or "none"
        summary["distractors"] = options["distractors"]
        if options["verbose_cases"]:
            for c in report.cases:
                rank = "" if c.answer_rank is None else f" [answer chunk at {c.answer_rank or 'none'}]"
                self.stdout.write(f"- {c.question}{rank}\n    -> {c.answer}")
        self.stdout.write(json.dumps(summary, indent=2))
        if options["distractors"]:
            self.stdout.write(self.style.SUCCESS("eval measured (not gated with distractors)"))
            return
        failed = {k: summary[k] for k, floor in THRESHOLDS.items() if summary[k] < floor}
        if failed:
            raise CommandError(f"eval below threshold: {failed}")
        self.stdout.write(self.style.SUCCESS("eval passed"))
