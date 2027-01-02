"""Keep the source documents current. A person downloads from the publisher; this checks, builds and swaps.

    python -m ingestion.refresh_corpus status
    python -m ingestion.refresh_corpus check  data/raw_pdfs/_inbox/new.pdf
    python -m ingestion.refresh_corpus build  --add new.pdf --retire old.pdf
    python -m ingestion.refresh_corpus promote --signed-off-by "Your Name"

Downloading is deliberately manual: RBI's site rejects automated fetching, and a person should decide that a file is the
official, current text. `status` needs only the standard library, so a scheduled job can run it and fail when a
document is withdrawn or has not been checked recently.

`add` file names are looked up in data/raw_pdfs/_inbox. Staging and the archive also live under data/raw_pdfs, which
is already excluded from git and from the deployed image.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_AGE_DAYS = 35  # a monthly check, with a few days' grace
MIN_TEXT_CHARS = 1000
_STAMP = re.compile(r"\bWithdrawn\b")
_DATE = re.compile(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}")


@dataclass(frozen=True)
class Paths:
    root: Path = ROOT

    @property
    def pdfs(self) -> Path:
        return self.root / "data" / "raw_pdfs"

    @property
    def inbox(self) -> Path:
        return self.pdfs / "_inbox"

    @property
    def staging(self) -> Path:
        return self.pdfs / "_staging"

    @property
    def archive(self) -> Path:
        return self.pdfs / "_archive"

    @property
    def index(self) -> Path:
        return self.root / "chroma_data"

    @property
    def registry(self) -> Path:
        return self.root / "eval" / "source_registry.json"


def load(paths: Paths) -> dict:
    return json.loads(paths.registry.read_text(encoding="utf-8"))


def problems(registry: dict, today: date, max_age_days: int = MAX_AGE_DAYS) -> list[str]:
    out = [f"{s['file']}: withdrawn" for s in registry["sources"] if s["status"] == "withdrawn"]
    age = (today - date.fromisoformat(registry["checked_on"])).days
    if age > max_age_days:
        out.append(f"sources last checked {age} days ago (limit {max_age_days})")
    return out


def read_pages(pdf: Path) -> list[str]:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf))
    try:
        return [page.get_textpage().get_text_range() for page in doc]
    finally:
        doc.close()


def verdict(pages: list[str]) -> list[str]:
    """Reasons to refuse a file. Empty means it passes; it does not mean the file is the latest one."""
    reasons = []
    if sum(len(p) for p in pages) < MIN_TEXT_CHARS:
        reasons.append("almost no extractable text (a scan, or not the document)")
    stamped = sum(1 for p in pages if _STAMP.search(p))
    if pages and stamped / len(pages) >= 0.2:
        reasons.append(f"stamped Withdrawn on {stamped} of {len(pages)} pages")
    return reasons


def inspect(pdf: Path) -> dict:
    pages = read_pages(pdf)
    return {"file": pdf.name, "pages": len(pages), "dates_on_first_page": _DATE.findall(pages[0]) if pages else [],
            "sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(), "refused": verdict(pages)}


def _index_pdfs(pdf_dir: Path, index_dir: Path) -> dict[str, int]:
    """The same extraction and chunking as ingestion.build_corpus, into a separate index."""
    from ingestion.chunking import semantic_chunks
    from ingestion.pdf_ingest import ingest_directory
    from ingestion.vector_store import VectorStore
    from guardrails.input_guardrails import sanitize_with_flags

    store, counts = VectorStore(str(index_dir)), {}
    for doc in ingest_directory(pdf_dir):
        name = Path(doc.source_path).name
        chunks = semantic_chunks(doc.text, source=name)
        if not chunks:
            raise SystemExit(f"{name}: produced no passages")
        planted = sum(1 for c in chunks if sanitize_with_flags(c.text)[1])
        if planted:
            raise SystemExit(f"{name}: {planted} passages contain instruction-like text; read them before using this file")
        store.add_chunks(chunks)
        counts[name] = len(chunks)
    return counts


def build(paths: Paths, add: list[str], retire: list[str], indexer=_index_pdfs) -> dict[str, int]:
    current = {p.name: p for p in paths.pdfs.glob("*.pdf")}
    if missing := [r for r in retire if r not in current]:
        raise SystemExit(f"cannot retire, not in the corpus: {missing}")
    incoming = {name: paths.inbox / name for name in add}
    for name, pdf in incoming.items():
        if not pdf.exists():
            raise SystemExit(f"not found in the inbox: {pdf}")
        if reasons := inspect(pdf)["refused"]:
            raise SystemExit(f"{name} refused: {'; '.join(reasons)}")

    shutil.rmtree(paths.staging, ignore_errors=True)
    staged = paths.staging / "pdfs"
    staged.mkdir(parents=True)
    for name, pdf in {**{n: p for n, p in current.items() if n not in retire}, **incoming}.items():
        shutil.copy2(pdf, staged / name)
    counts = indexer(staged, paths.staging / "index")
    (paths.staging / "plan.json").write_text(json.dumps({"add": add, "retire": retire, "passages": counts}, indent=2), encoding="utf-8")
    return counts


def promote(paths: Paths, signed_off_by: str, today: date) -> Path:
    """Swap the staged documents and index in. The old ones are moved to the archive, never deleted."""
    if not signed_off_by.strip():
        raise SystemExit("promote needs --signed-off-by")
    plan_file = paths.staging / "plan.json"
    if not plan_file.exists() or not (paths.staging / "index").exists():
        raise SystemExit("nothing staged: run build first")
    plan = json.loads(plan_file.read_text(encoding="utf-8"))
    keep = paths.archive / datetime.now().strftime("%Y%m%dT%H%M%S")
    keep.mkdir(parents=True)

    shutil.copy2(paths.registry, keep / "source_registry.json")
    for name in plan["retire"]:
        shutil.move(paths.pdfs / name, keep / name)
    for name in plan["add"]:
        shutil.copy2(paths.staging / "pdfs" / name, paths.pdfs / name)
    if paths.index.exists():
        shutil.move(paths.index, keep / "index")
    shutil.move(paths.staging / "index", paths.index)

    registry = load(paths)
    registry["sources"] = [s for s in registry["sources"] if s["file"] not in plan["retire"] + plan["add"]]
    for name in plan["add"]:
        registry["sources"].append({
            "file": name, "status": "in_force", "sha256": inspect(paths.pdfs / name)["sha256"],
            "note": f"Downloaded from the publisher and signed off by {signed_off_by.strip()} on {today.isoformat()}."})
    paths.registry.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(paths.staging)
    return keep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sub.add_parser("check").add_argument("pdf", type=Path)
    b = sub.add_parser("build")
    b.add_argument("--add", nargs="+", default=[])
    b.add_argument("--retire", nargs="+", default=[])
    sub.add_parser("promote").add_argument("--signed-off-by", required=True)
    args = ap.parse_args(argv)
    paths = Paths()

    if args.command == "status":
        registry = load(paths)
        for s in registry["sources"]:
            print(f"{s['status']:<11} {s['file']}")
            if s["status"] == "withdrawn" and s.get("replacement"):
                print(f"{'':<11} replace with: {s['replacement']}")
        found = problems(registry, date.today())
        print("\n" + ("\n".join(f"PROBLEM  {p}" for p in found) if found else "No withdrawn documents; checked recently."))
        return 1 if found else 0
    if args.command == "check":
        report = inspect(args.pdf)
        print(json.dumps(report, indent=2))
        return 1 if report["refused"] else 0
    if args.command == "build":
        for name, n in build(paths, args.add, args.retire).items():
            print(f"{n:>5} passages  {name}")
        print("Staged. The live index is unchanged. Next: promote --signed-off-by, then update the evaluation labels and re-run.")
        return 0
    print("Archived the previous version to", promote(paths, args.signed_off_by, date.today()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
