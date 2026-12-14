from types import SimpleNamespace

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from apps.documents.models import Chunk
from apps.documents.services import Upload, ingest
from apps.qa.management.commands import run_eval as cmd
from evals import runner
from evals.runner import _answer_rank, run_eval
from rag.providers import ProviderError

from .conftest import COFFEE

pytestmark = pytest.mark.django_db


def test_eval_meets_thresholds():
    summary = run_eval().as_dict()
    for metric, floor in cmd.THRESHOLDS.items():
        assert summary[metric] >= floor, (metric, summary)


def test_eval_leaves_no_data():
    from django.contrib.auth import get_user_model

    run_eval()
    assert not get_user_model().objects.filter(username="__eval__").exists()


def test_command_passes(capsys):
    call_command("run_eval", "--verbose-cases")
    assert "eval passed" in capsys.readouterr().out


def test_command_names_the_provider_that_embedded(monkeypatch, capsys):
    monkeypatch.setattr(cmd, "get_provider", lambda: SimpleNamespace(name="fake+cloudflare"), raising=False)
    call_command("run_eval")
    assert '"provider": "fake+cloudflare"' in capsys.readouterr().out


def test_command_fails_on_regression(monkeypatch):
    monkeypatch.setitem(cmd.THRESHOLDS, "retrieval_hit_rate", 1.01)
    with pytest.raises(CommandError):
        call_command("run_eval")


# --- chunk order (ADR 0012): reported, never gated ---------------------------------------------


def test_eval_reports_where_the_answer_chunk_ranks():
    report = run_eval()
    ranked = [c for c in report.cases if c.answer_rank is not None]
    answerable = [c for c in report.cases if c.abstained is None]
    assert ranked and len(ranked) == len(answerable)  # each answerable question has an answer chunk
    summary = report.as_dict()
    assert 0 < summary["answer_mrr"] <= 1
    assert summary["answer_first_rate"] <= summary["answer_mrr"]


def test_answer_rank_is_the_position_of_the_first_chunk_holding_every_phrase(user):
    doc = ingest(user, Upload("coffee.md", "text/markdown", COFFEE))
    holder = Chunk.objects.get(document=doc).pk
    assert _answer_rank([holder + 1, holder], doc.pk, ["Coarse grind", "french press"]) == 2
    assert _answer_rank([holder + 1], doc.pk, ["coarse grind"]) == 0  # the answer was not retrieved
    assert _answer_rank([holder], doc.pk, ["espresso"]) is None  # no chunk to look for


def test_distractors_are_ingested_only_when_asked(monkeypatch):
    titles = []
    real = runner.ingest

    def recording(owner, upload):
        titles.append(upload.title)
        return real(owner, upload)

    monkeypatch.setattr(runner, "ingest", recording)
    run_eval()
    assert len(titles) == 3
    run_eval(distractors=True)
    assert len(titles) == 3 + 6
    assert "tea-brewing.md" in titles


def test_command_measures_with_distractors_without_gating(monkeypatch, capsys):
    monkeypatch.setitem(cmd.THRESHOLDS, "retrieval_hit_rate", 1.01)  # would fail a gated run
    call_command("run_eval", "--distractors", "--verbose-cases")
    out = capsys.readouterr().out
    assert '"distractors": true' in out
    assert '"reranker": "none"' in out
    assert "[answer chunk at " in out
    assert "not gated" in out


def test_command_fails_when_the_reranker_is_misconfigured(settings):
    # A broken reranker keeps the fused order without failing a question, so the eval would
    # report that order under the reranker's name.
    settings.RERANK_PROVIDER = "cloudflare"
    settings.CLOUDFLARE_ACCOUNT_ID = ""
    settings.CLOUDFLARE_API_TOKEN = ""
    with pytest.raises(CommandError, match="reranker is not working"):
        call_command("run_eval", "--distractors")


def test_command_fails_when_the_rerank_call_fails(monkeypatch):
    class Broken:
        name = "broken"

        def rerank(self, question, texts):
            raise ProviderError("rerank failed")

    monkeypatch.setattr(cmd, "get_reranker", Broken)
    with pytest.raises(CommandError, match="reranker is not working"):
        call_command("run_eval", "--distractors")


def test_command_names_the_reranker(settings, capsys):
    settings.RERANK_PROVIDER = "fake"
    call_command("run_eval", "--distractors")
    assert '"reranker": "fake"' in capsys.readouterr().out
