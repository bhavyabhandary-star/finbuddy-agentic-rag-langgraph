"""The four things checked for each representative question, on top of recall and the sufficiency gate.

  relevance           do the retrieved chunks address the question?      share of the top 5 that are on the topic
  coverage            is everything needed for a complete answer there?  share of the required facts found in the top 5
  ranking             are the strongest results placed first?            mean reciprocal rank of the answer-bearing chunk
  security_freshness  is the content approved and still current?         source registry, withdrawn documents, planted instructions

Relevance and coverage use hand-written patterns (LABELS), so they are proxies, written by one author, not human
judgements of each chunk. Pure functions: nothing here loads a model or the index.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from guardrails.input_guardrails import sanitize_with_flags

REGISTRY_PATH = Path(__file__).resolve().parent / "source_registry.json"
_FLAGS = re.IGNORECASE | re.DOTALL

# question -> (topic pattern, [facts a complete answer needs])
# An empty fact list means the corpus does not hold a complete answer; the note beside it says why.
LABELS: dict[str, tuple[str, list[str]]] = {
    "Can a lending app read my phone contacts or gallery?": (
        r"mobile\s+phone|contact\s+list|phone\s+resources|need[- ]based",
        [r"contact\s+list", r"one[- ]time\s+access"]),
    "How many days do I get to exit a digital loan without paying a penalty?": (
        r"cooling[\s-]*off|look[\s-]*up\s+period|exit\s+a\s+digital\s+loan",
        [r"not\s+being\s+less\s+than\s+one\s+day", r"without\s+any\s+penalty"]),
    "What is the cap on Default Loss Guarantee cover for a loan?": (
        r"Default\s+Loss\s+Guarantee|\bDLG\b",
        [r"five\s+per\s+cent\s+of\s+the\s+total\s+amount\s+disbursed", r"implicit\s+guarantee"]),
    "What counts as valid consent for using my personal data?": (
        r"\bconsent\b",
        [r"free,\s*specific,\s*informed,\s*unconditional", r"clear\s+affirmative\s+action", r"limited\s+to\s+such\s+personal\s+data"]),
    "Is a Key Fact Statement compulsory before I accept a loan?": (
        r"Key\s+Facts?|\bKFS\b",
        [r"shall\s+provide\s+a\s+Key\s+Facts?\s+Statement"]),
    "RBI ke rules me data India me hi kyun store karna padta hai": (
        r"only\s+in\s+India|payment\s+system",
        [r"only\s+in\s+India", r"supervisory\s+access"]),
    "Does the Data Protection Board hear complaints from individuals?": (
        r"Board.{0,200}complaint|complaint.{0,200}Board",
        [r"complaint\s+made\s+by\s+a\s+Data\s+Principal", r"exhaust\s+the\s+opportunity"]),
    "What exactly is a lending service provider under RBI's rules?": (
        r"Lending\s+Service\s+Provider|\bLSPs?\b",
        [r"An\s+agent\s+of\s+a\s+RE", r"digital\s+lending\s+functions"]),
    "What must a lender disclose to me about the annual percentage rate?": (
        r"Annual\s+Percentage\s+Rate|\bAPR\b|Key\s+Facts?|\bKFS\b",
        [r"Annual\s+Percentage\s+Rate|\bAPR\b", r"Key\s+Facts?\s+Statement"]),
    "What is a Consent Manager and what must it do?": (
        r"Consent\s+Manager",
        [r"single\s+point\s+of\s+contact", r"maintain.{0,80}record"]),
    "What are my rights as a Data Principal if I want my records deleted?": (
        r"eras\w+",
        [r"request.{0,120}erasure", r"unless\s+retention"]),
    "When must a data breach be reported under the DPDP rules?": (
        r"breach",
        [r"affected\s+Data\s+Principal", r"without\s+delay", r"seventy[- ]two\s+hours"]),
    "What is a Significant Data Fiduciary and what extra duties does it have?": (
        r"Significant\s+Data\s+Fiduciar",
        [r"may\s+notify\s+any\s+Data\s+Fiduciary", r"Data\s+Protection\s+Officer", r"data\s+auditor"]),
    "What is a consent artefact under the Account Aggregator rules?": (
        r"consent\s+artefact",
        [r"standardised\s+consent\s+artefact"]),
    "What are the duties of a Data Principal?": (
        r"Duties\s+of\s+Data\s+Principal|impersonat|frivolous",
        [r"impersonat", r"suppress\s+any\s+material", r"false\s+or\s+frivolous"]),
    "What is a Financial Information Provider?": (
        r"Financial\s+Information\s+Provider",
        [r"Financial\s+information\s+provider.{0,20}means"]),
    "Can a company process a child's personal data under the DPDP Act?": (
        r"\bchild(ren)?\b",
        [r"verifiable\s+consent\s+of\s+the\s+parent", r"behavioural\s+monitoring"]),
    "Is my personal data allowed to be transferred outside India under DPDP?": (
        r"outside\s+(the\s+territory\s+of\s+)?India|transfer\w*\s+.{0,40}data",
        [r"restrict\s+the\s+transfer\s+of\s+personal\s+data"]),
    "Does a digital lender need a grievance redressal officer?": (
        r"grievance",
        [r"nodal\s+grievance\s+redress\w*\s+officer"]),
    "What is the maximum monetary penalty under the DPDP Act?": (
        r"penalt|crore",
        [r"two\s+hundred\s+and\s+fifty\s+crore"]),
    # The corpus only names this code in a list of repealed circulars; it never says what it contains.
    "What is a Fair Practices Code for lenders?": (r"Fair\s+Practices?\s+Code", []),
    "What must a lender tell me when it assigns my loan collection to a recovery agent?": (
        r"recovery\s+agent",
        [r"particulars\s+of\s+(such\s+)?(the\s+)?recovery\s+agent", r"before\s+the\s+recovery\s+agent\s+contacts"]),
}


def load_registry(path: Path = REGISTRY_PATH) -> dict[str, str]:
    """file name -> status"""
    return {s["file"]: s["status"] for s in json.loads(path.read_text(encoding="utf-8"))["sources"]}


def question_criteria(question: str, chunks: list, gold_rank: int | None, registry: dict[str, str]) -> dict:
    """`chunks` are the retrieved top k, best first, each with .text and .source."""
    topic, facts = LABELS[question]
    texts = [c.text for c in chunks]
    found = [f for f in facts if any(re.search(f, t, _FLAGS) for t in texts)]
    return {
        "retrieved": len(chunks),
        "on_topic": sum(1 for t in texts if re.search(topic, t, _FLAGS)),
        "facts_needed": len(facts),
        "facts_found": len(found),
        "reciprocal_rank": round(1.0 / gold_rank, 4) if gold_rank else 0.0,
        "unapproved_source": sum(1 for c in chunks if c.source not in registry),
        "from_withdrawn": sum(1 for c in chunks if registry.get(c.source) == "withdrawn"),
        "from_unverified": sum(1 for c in chunks if registry.get(c.source) == "unverified"),
        "planted_instructions": sum(1 for t in texts if sanitize_with_flags(t)[1]),
    }


def _share(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None}


def summarise_criteria(rows: list[dict]) -> dict:
    """`rows` are question_criteria results, one per answerable question."""
    chunks = sum(r["retrieved"] for r in rows)
    labelled = [r for r in rows if r["facts_needed"]]
    return {
        "relevance": {"on_topic_chunks": _share(sum(r["on_topic"] for r in rows), chunks)},
        "coverage": {"facts_found": _share(sum(r["facts_found"] for r in labelled), sum(r["facts_needed"] for r in labelled)),
                     "questions_with_every_fact": _share(sum(1 for r in labelled if r["facts_found"] == r["facts_needed"]), len(labelled)),
                     "questions_without_a_complete_answer_in_the_corpus": len(rows) - len(labelled)},
        "ranking": {"mrr_at_5": round(sum(r["reciprocal_rank"] for r in rows) / len(rows), 4) if rows else None},
        "security_freshness": {"chunks_from_unapproved_sources": sum(r["unapproved_source"] for r in rows),
                               "chunks_with_planted_instructions": sum(r["planted_instructions"] for r in rows),
                               "chunks_from_withdrawn_documents": _share(sum(r["from_withdrawn"] for r in rows), chunks),
                               "chunks_from_unverified_documents": _share(sum(r["from_unverified"] for r in rows), chunks),
                               "per_user_access_control": "not built: one public corpus for everyone"},
    }
