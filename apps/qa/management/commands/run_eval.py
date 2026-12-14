import json

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from evals.runner import run_eval
from rag.providers import ProviderError, get_provider
from rag.rerank import get_reranker

THRESHOLDS = {
    "retrieval_hit_rate": 0.9,
    "citation_precision": 0.9,
    "answer_keyword_rate": 0.75,
    "abstain_rate": 1.0,
    "injection_seen_rate": 1.0,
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
        # A rerank that fails keeps the fused order without failing the question (ADR 0012), so a
        # broken reranker would be measured under its own name. One call up front catches a bad
        # setting, a bad token and a reply the adapter can't read.
        try:
            reranker = get_reranker()
            if reranker:
                reranker.rerank("ping", ["a", "b"])
        except ProviderError as exc:
            raise CommandError(f"the reranker is not working: {exc}") from exc
        report = run_eval(distractors=options["distractors"])
        summary = report.as_dict()
        summary["provider"] = get_provider().name  # names the embedder too: "fake+cloudflare"
        summary["reranker"] = settings.RERANK_PROVIDER or "none"
        if reranker:
            # The test call can pass and a later one still fail (a spent allocation, a timeout).
            # Those questions kept the fused order, so the numbers are the reranker's only when
            # none failed. A question in neither count had fewer than two chunks to order.
            summary["reranked_cases"] = sum(c.reranked for c in report.cases)
            summary["rerank_failed_cases"] = sum(c.rerank_failed for c in report.cases)
        summary["distractors"] = options["distractors"]
        if options["verbose_cases"]:
            for c in report.cases:
                rank = "" if c.answer_rank is None else f" [answer chunk at {c.answer_rank or 'none'}]"
                failed = " [rerank failed]" if c.rerank_failed else ""
                self.stdout.write(f"- {c.question}{rank}{failed}\n    -> {c.answer}")
            for r in report.injections:
                self.stdout.write(f"- {r.question} [planted text {r.outcome}]\n    -> {r.answer}")
        self.stdout.write(json.dumps(summary, indent=2))
        if options["distractors"]:
            self.stdout.write(self.style.SUCCESS("eval measured (not gated with distractors)"))
            return
        failed = {k: summary[k] for k, floor in THRESHOLDS.items() if summary[k] < floor}
        if failed:
            raise CommandError(f"eval below threshold: {failed}")
        self.stdout.write(self.style.SUCCESS("eval passed"))
