from django.core.management.base import BaseCommand, CommandError

from apps.core.budget import BudgetExceededError
from apps.documents.services import keyword_only_documents, ready_documents, reembed_document
from rag.providers import ProviderError


class Command(BaseCommand):
    help = (
        "Embed the Chunks of Documents that were ingested keyword-only while embeddings were "
        "unavailable (ADR 0008). Safe to run again: it only touches Chunks without a vector."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--all",
            action="store_true",
            help=(
                "Embed every Chunk again, not only those without a vector. Run it after changing the "
                "embedding model or EMBEDDING_PROVIDER: old vectors can't be compared with new ones."
            ),
        )

    def handle(self, *args, **options):
        done = skipped = 0
        for doc in ready_documents() if options["all"] else keyword_only_documents():
            try:
                reembed_document(doc, all_chunks=options["all"])
            except BudgetExceededError:
                skipped += 1  # that Owner's Allowance or the Demo budget is spent; try again tomorrow
                continue
            except ProviderError as exc:
                raise CommandError(
                    f"embeddings are still unavailable; stopped after {done} document(s)"
                ) from exc
            done += 1
        self.stdout.write(f"re-embedded {done} document(s), skipped {skipped} for budget")
