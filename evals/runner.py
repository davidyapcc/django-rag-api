"""Golden-question eval for retrieval and answers.

Metrics:
- retrieval_hit_rate: share of answerable questions whose source document is
  among the retrieved chunks.
- citation_precision: share of cited chunks that come from the expected document.
- answer_keyword_rate: share of answerable answers containing every expected phrase.
- abstain_rate: share of unanswerable questions answered with no citations.
- answer_first_rate: share of answerable questions whose first retrieved chunk holds the answer.
- answer_mrr: mean reciprocal rank of the first retrieved chunk that holds the answer.

The first four are gated. The last two measure the order of the retrieved chunks, which the
document-level metrics can't see: they are what a reranker moves (ADR 0012), and are reported only.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from django.contrib.auth import get_user_model
from django.db import transaction

from apps.documents.models import Chunk
from apps.documents.services import Upload, ingest
from apps.qa.services import ask

EVAL_DIR = Path(__file__).resolve().parent
CORPUS_DIR = EVAL_DIR / "corpus"
# Documents on nearby subjects that answer none of the golden questions. Ingested only when a run
# asks for them, so more Chunks compete for the top_k than the corpus alone provides.
DISTRACTORS_DIR = EVAL_DIR / "distractors"
GOLDEN_PATH = EVAL_DIR / "golden.json"


@dataclass
class CaseResult:
    question: str
    retrieved_hit: bool | None
    cited_correct: int
    cited_total: int
    keywords_ok: bool | None
    abstained: bool | None
    answer: str
    # 1-based position of the first retrieved chunk that holds the answer; 0 when none was
    # retrieved; None when the question is unanswerable or no chunk holds every expected phrase.
    answer_rank: int | None = None
    # How reranking went for this question (ADR 0012). Both stay False without a reranker, and
    # when fewer than two chunks were retrieved, so there was nothing to order.
    reranked: bool = False
    rerank_failed: bool = False


@dataclass
class EvalReport:
    cases: list[CaseResult] = field(default_factory=list)
    cost_usd: float = 0.0

    def _rate(self, values: list[bool]) -> float:
        return sum(values) / len(values) if values else 1.0

    @property
    def retrieval_hit_rate(self) -> float:
        return self._rate([c.retrieved_hit for c in self.cases if c.retrieved_hit is not None])

    @property
    def answer_keyword_rate(self) -> float:
        return self._rate([c.keywords_ok for c in self.cases if c.keywords_ok is not None])

    @property
    def abstain_rate(self) -> float:
        return self._rate([c.abstained for c in self.cases if c.abstained is not None])

    @property
    def citation_precision(self) -> float:
        total = sum(c.cited_total for c in self.cases)
        return sum(c.cited_correct for c in self.cases) / total if total else 1.0

    @property
    def answer_first_rate(self) -> float:
        return self._rate([c.answer_rank == 1 for c in self.cases if c.answer_rank is not None])

    @property
    def answer_mrr(self) -> float:
        ranks = [c.answer_rank for c in self.cases if c.answer_rank is not None]
        return sum(1 / rank for rank in ranks if rank) / len(ranks) if ranks else 1.0

    def as_dict(self) -> dict:
        return {
            "cases": len(self.cases),
            "retrieval_hit_rate": round(self.retrieval_hit_rate, 3),
            "citation_precision": round(self.citation_precision, 3),
            "answer_keyword_rate": round(self.answer_keyword_rate, 3),
            "abstain_rate": round(self.abstain_rate, 3),
            "answer_first_rate": round(self.answer_first_rate, 3),
            "answer_mrr": round(self.answer_mrr, 3),
            "cost_usd": round(self.cost_usd, 6),
        }


def _answer_rank(retrieved_chunk_ids: list[int], document_id: int, expect: list[str]) -> int | None:
    """Where the answer sits in the retrieved order. The answer chunks are the expected document's
    chunks that contain every expected phrase; chunks overlap, so there can be two."""
    holders = {
        pk
        for pk, text in Chunk.objects.filter(document_id=document_id).values_list("pk", "text")
        if all(phrase.lower() in text.lower() for phrase in expect)
    }
    if not holders:
        return None
    return next((rank for rank, pk in enumerate(retrieved_chunk_ids, start=1) if pk in holders), 0)


def run_eval(rollback: bool = True, distractors: bool = False) -> EvalReport:
    """Ingest the corpus for a throwaway user, ask every golden question, score it.

    Runs in a transaction that is rolled back, so it leaves no data behind. With `distractors`
    the documents in `evals/distractors/` are ingested too.
    """
    golden = json.loads(GOLDEN_PATH.read_text())
    report = EvalReport()

    with transaction.atomic():
        user = get_user_model().objects.create_user(username="__eval__", password=None)
        doc_ids: dict[str, int] = {}
        for path in sorted(CORPUS_DIR.glob("*.md")):
            doc = ingest(user, Upload(path.name, "text/markdown", path.read_bytes()))
            doc_ids[path.name] = doc.pk
        if distractors:
            for path in sorted(DISTRACTORS_DIR.glob("*.md")):
                ingest(user, Upload(path.name, "text/markdown", path.read_bytes()))

        for case in golden:
            q = ask(user, case["question"])
            report.cost_usd += float(q.cost_usd)
            cited_docs = list(q.cited_chunks.values_list("document_id", flat=True))
            expected = case["document"]
            if expected is None:
                report.cases.append(
                    CaseResult(
                        case["question"],
                        None,
                        0,
                        0,
                        None,
                        not cited_docs,
                        q.answer,
                        reranked=bool(q.reranked),
                        rerank_failed=bool(q.rerank_failed),
                    )
                )
                continue
            retrieved_docs = set(
                Chunk.objects.filter(pk__in=q.retrieved_chunk_ids).values_list("document_id", flat=True)
            )
            want = doc_ids[expected]
            answer = q.answer.lower()
            report.cases.append(
                CaseResult(
                    question=case["question"],
                    retrieved_hit=want in retrieved_docs,
                    cited_correct=sum(1 for d in cited_docs if d == want),
                    cited_total=len(cited_docs),
                    keywords_ok=all(k.lower() in answer for k in case["expect"]),
                    abstained=None,
                    answer=q.answer,
                    answer_rank=_answer_rank(q.retrieved_chunk_ids, want, case["expect"]),
                    reranked=bool(q.reranked),
                    rerank_failed=bool(q.rerank_failed),
                )
            )
        if rollback:
            transaction.set_rollback(True)
    return report
