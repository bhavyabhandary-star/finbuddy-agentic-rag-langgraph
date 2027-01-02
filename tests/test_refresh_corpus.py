"""The document refresh pipeline (ingestion/refresh_corpus.py). No model, network or real PDF."""
from __future__ import annotations

import json
from datetime import date

import pytest

from ingestion import refresh_corpus as rf

TODAY = date(2027, 1, 2)
CLEAN = ["Reserve Bank of India Directions. " * 80, "Consent may be withdrawn by the borrower. " * 20]


def registry(*statuses, checked_on="2027-01-02"):
    return {"checked_on": checked_on, "sources": [{"file": f"doc{i}.pdf", "status": s} for i, s in enumerate(statuses)]}


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    paths = rf.Paths(tmp_path)
    paths.inbox.mkdir(parents=True)
    paths.registry.parent.mkdir()
    paths.index.mkdir()
    (paths.index / "marker").write_text("old index")
    (paths.pdfs / "old.pdf").write_bytes(b"old")
    (paths.pdfs / "kept.pdf").write_bytes(b"kept")
    (paths.inbox / "new.pdf").write_bytes(b"new")
    paths.registry.write_text(json.dumps({"checked_on": "2027-01-02", "sources": [
        {"file": "old.pdf", "status": "withdrawn"}, {"file": "kept.pdf", "status": "unverified"}]}))
    monkeypatch.setattr(rf, "read_pages", lambda pdf: CLEAN)
    return paths


def fake_indexer(pdf_dir, index_dir):
    index_dir.mkdir()
    (index_dir / "marker").write_text("new index")
    return {p.name: 1 for p in pdf_dir.glob("*.pdf")}


def test_status_reports_withdrawn_and_overdue_checks():
    assert rf.problems(registry("unverified", "in_force"), TODAY) == []
    assert rf.problems(registry("withdrawn"), TODAY) == ["doc0.pdf: withdrawn"]
    assert "36 days ago" in rf.problems(registry("in_force", checked_on="2026-11-27"), TODAY)[0]


def test_a_stamped_or_empty_file_is_refused_and_a_clean_one_passes():
    assert rf.verdict(CLEAN) == []  # the ordinary word "withdrawn" is not the stamp
    assert "Withdrawn" in rf.verdict(["Withdrawn " + "text " * 400] * 3)[0]
    assert "text" in rf.verdict(["", ""])[0]


def test_build_stages_without_touching_the_live_corpus(corpus):
    assert rf.build(corpus, ["new.pdf"], ["old.pdf"], indexer=fake_indexer) == {"kept.pdf": 1, "new.pdf": 1}
    assert (corpus.index / "marker").read_text() == "old index"
    assert (corpus.pdfs / "old.pdf").exists() and not (corpus.pdfs / "new.pdf").exists()


def test_build_refuses_a_withdrawn_file(corpus, monkeypatch):
    monkeypatch.setattr(rf, "read_pages", lambda pdf: ["Withdrawn " + "text " * 400])
    with pytest.raises(SystemExit, match="refused"):
        rf.build(corpus, ["new.pdf"], [], indexer=fake_indexer)
    assert not corpus.staging.exists()


def test_promote_needs_a_name_and_a_build(corpus):
    with pytest.raises(SystemExit, match="signed-off-by"):
        rf.promote(corpus, " ", TODAY)
    with pytest.raises(SystemExit, match="run build first"):
        rf.promote(corpus, "A Person", TODAY)


def test_promote_swaps_in_the_new_version_and_archives_the_old(corpus):
    rf.build(corpus, ["new.pdf"], ["old.pdf"], indexer=fake_indexer)
    keep = rf.promote(corpus, "A Person", TODAY)
    assert (corpus.index / "marker").read_text() == "new index"
    assert (keep / "index" / "marker").read_text() == "old index"
    assert (keep / "old.pdf").read_bytes() == b"old" and not (corpus.pdfs / "old.pdf").exists()
    sources = {s["file"]: s for s in rf.load(corpus)["sources"]}
    assert set(sources) == {"kept.pdf", "new.pdf"}
    assert sources["new.pdf"]["status"] == "in_force" and "A Person" in sources["new.pdf"]["note"]
