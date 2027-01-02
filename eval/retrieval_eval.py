"""Retrieval and sufficiency-gate evaluation: how often the answer-bearing chunk reaches the top 5, and how the gate behaves.

    python -m eval.retrieval_eval            # writes docs/retrieval_eval_results.json

What it measures (all through the production retrieval path, tools.rag_tools.retrieve_pdf_chunks, on the real Chroma index):
  * recall@1 / @3 / @5 for 22 ANSWERABLE questions: is a chunk that contains the answer among the first k re-ranked chunks?
  * the sufficiency gate (top cross-encoder score >= SUFFICIENCY_THRESHOLD): does it pass the answerable questions and reject
    22 UNANSWERABLE ones (out of the corpus, or only topically near it)?
  * a threshold sweep, so a change to the gate can be judged on evidence instead of a feeling.
  * relevance, coverage, ranking (MRR) and security/freshness of the top 5 (eval/rag_criteria.py, eval/source_registry.json).

How "answer-bearing" is decided: each answerable question has a regular expression and a source PDF. A chunk counts as
answer-bearing if it comes from that PDF and matches the expression. The expressions were chosen so that they match only the
passage that states the rule (checked against the whole index: every question has at least one such chunk). This is a PROXY: a
matching chunk contains the key phrase, not necessarily a complete answer, and the labels were written by one author.

Two sets, kept apart on purpose:
  A  written first and examined while the gate was being investigated (12 answerable + 12 unanswerable);
  B  written after A's results were seen and not used to choose anything (10 + 10). Quote B for any rule that was shaped by A.

Small samples: every rate is shown with its 95% Wilson interval, and differences of one or two questions are noise.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

from config import settings
from eval.rag_criteria import load_registry, question_criteria, summarise_criteria
from guardrails.input_guardrails import retrieval_query
from ingestion.vector_store import VectorStore
from observability.model_card import wilson_ci
from tools.rag_tools import retrieve_pdf_chunks

OUT = Path(__file__).resolve().parent.parent / "docs" / "retrieval_eval_results.json"
DL = "RBI_Digital_Lending_Directions_2025.pdf"
AA = "RBI_AA_Master_Direction_2016.pdf"
ACT = "DPDP_Act_2023.pdf"
RULES = "DPDP_Rules_2025.pdf"
STORAGE = "RBI_Storage_Payment_System_Data_2018.pdf"

# (set, question, answer-bearing regex, source pdf)
ANSWERABLE = [
    ("A", "Can a lending app read my phone contacts or gallery?", r"(phone\s*book|contact\s*list|gallery|file\s+and\s+media)", DL),
    ("A", "How many days do I get to exit a digital loan without paying a penalty?", r"(cooling[\s-]*off|look[\s-]*up\s+period)", DL),
    ("A", "What is the cap on Default Loss Guarantee cover for a loan?", r"five\s+per\s+cent\s+of\s+the\s+total\s+amount\s+disbursed", DL),
    ("A", "What counts as valid consent for using my personal data?", r"free,\s*specific,\s*informed,\s*unconditional", ACT),
    ("A", "Is a Key Fact Statement compulsory before I accept a loan?", r"Key\s+Facts?\s+Statement", DL),
    ("A", "RBI ke rules me data India me hi kyun store karna padta hai", r"only\s+in\s+India", STORAGE),
    ("A", "Does the Data Protection Board hear complaints from individuals?", r"Data\s+Protection\s+Board", ACT),
    ("A", "What exactly is a lending service provider under RBI's rules?", r"Lending\s+Service\s+Provider", DL),
    ("A", "What must a lender disclose to me about the annual percentage rate?", r"Annual\s+Percentage\s+Rate", DL),
    ("A", "What is a Consent Manager and what must it do?", r"Consent\s+Manager", RULES),
    ("A", "What are my rights as a Data Principal if I want my records deleted?", r"erasure", ACT),
    ("A", "When must a data breach be reported under the DPDP rules?", r"personal\s+data\s+breach", RULES),
    ("B", "What is a Significant Data Fiduciary and what extra duties does it have?", r"Significant\s+Data\s+Fiduciary", ACT),
    ("B", "What is a consent artefact under the Account Aggregator rules?", r"consent\s+artefact", AA),
    ("B", "What are the duties of a Data Principal?", r"Duties\s+of\s+Data\s+Principal", ACT),
    ("B", "What is a Financial Information Provider?", r"Financial\s+Information\s+Provider", AA),
    ("B", "Can a company process a child's personal data under the DPDP Act?", r"verifiable\s+consent\s+of\s+the\s+parent", ACT),
    ("B", "Is my personal data allowed to be transferred outside India under DPDP?", r"outside\s+the\s+territory\s+of\s+India", ACT),
    ("B", "Does a digital lender need a grievance redressal officer?", r"grievance\s+redress", DL),
    ("B", "What is the maximum monetary penalty under the DPDP Act?", r"two\s+hundred\s+and\s+fifty\s+crore", ACT),
    ("B", "What is a Fair Practices Code for lenders?", r"Fair\s+Practices?\s+Code", DL),
    ("B", "What must a lender tell me when it assigns my loan collection to a recovery agent?", r"recovery\s+agent", DL),
]
UNANSWERABLE = [
    ("A", "What is the interest rate on a Mudra loan?"), ("A", "What is the GST rate on restaurant bills?"),
    ("A", "How do I file my income tax return?"), ("A", "What is the current repo rate?"), ("A", "Which mutual fund should I buy?"),
    ("A", "What is the minimum balance in a Jan Dhan account?"), ("A", "How much subsidy does PM Kisan give a farmer?"),
    ("A", "What is the penalty for drunk driving?"), ("A", "What interest rate do banks charge on personal loans?"),
    ("A", "Which lenders are approved to lend to gig workers?"), ("A", "How do I register a company in India?"),
    ("A", "What is the capital gains tax on shares?"),
    ("B", "What is the maximum interest rate a digital lender may charge?"), ("B", "What is the minimum credit score needed to get a loan?"),
    ("B", "How long does a lender take to disburse a loan after approval?"), ("B", "Which bank has the lowest home loan rate?"),
    ("B", "What documents do I need to apply for a gig worker loan?"), ("B", "Can I get a loan without any bank account?"),
    ("B", "What is the best way to build a credit history from scratch?"), ("B", "How is a CIBIL score calculated?"),
    ("B", "What is the daily UPI transaction limit?"), ("B", "Is cryptocurrency legal in India?"),
]
SWEEP = (0.5, 0.3, 0.1, 0.05, 0.02)


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson_ci(k, n)
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": [round(lo, 4), round(hi, 4)]}


def _gold_chunks(store: VectorStore, rx: str, source: str) -> set[str]:
    client = store._get_client()
    col = client.get_collection(client.list_collections()[0].name)
    data = col.get(include=["documents", "metadatas"])
    return {d for d, m in zip(data["documents"], data["metadatas"]) if m["source"] == source and re.search(rx, d, re.I)}


def run() -> dict:
    store = VectorStore()
    registry = load_registry()
    ans, una = [], []
    for part, q, rx, source in ANSWERABLE:
        gold = _gold_chunks(store, rx, source)
        if not gold:
            raise SystemExit(f"no chunk in the index matches the label for: {q}")
        res = retrieve_pdf_chunks(retrieval_query(q), store, top_k=5)
        rank = next((i + 1 for i, c in enumerate(res.chunks) if c.text in gold), None)
        ans.append({"set": part, "question": q, "top_score": round(res.top_score, 4), "gold_rank_in_top5": rank,
                    "sufficient_at_current_threshold": res.sufficient,
                    "criteria": question_criteria(q, res.chunks, rank, registry)})
    for part, q in UNANSWERABLE:
        res = retrieve_pdf_chunks(retrieval_query(q), store, top_k=5)
        una.append({"set": part, "question": q, "top_score": round(res.top_score, 4), "sufficient_at_current_threshold": res.sufficient})

    def summarise(a: list[dict], u: list[dict]) -> dict:
        n = len(a)
        out = {"answerable": n, "unanswerable": len(u),
               "recall_at_1": _rate(sum(1 for r in a if r["gold_rank_in_top5"] == 1), n),
               "recall_at_3": _rate(sum(1 for r in a if r["gold_rank_in_top5"] and r["gold_rank_in_top5"] <= 3), n),
               "recall_at_5": _rate(sum(1 for r in a if r["gold_rank_in_top5"]), n),
               "gate_current": {"answerable_passed": _rate(sum(1 for r in a if r["sufficient_at_current_threshold"]), n),
                                "unanswerable_wrongly_passed": _rate(sum(1 for r in u if r["sufficient_at_current_threshold"]), len(u))}}
        passed = [r for r in a if r["sufficient_at_current_threshold"]]
        out["gate_current"]["answerable_passes_without_the_answer_in_top5"] = sum(1 for r in passed if not r["gold_rank_in_top5"])
        out["threshold_sweep"] = [{"threshold": t,
                                   "answerable_passed": sum(1 for r in a if r["top_score"] >= t),
                                   "unanswerable_wrongly_passed": sum(1 for r in u if r["top_score"] >= t)} for t in SWEEP]
        out["criteria"] = summarise_criteria([r["criteria"] for r in a])
        return out

    return {
        "evidence": "measured", "run_at": date.today().isoformat(), "command": "python -m eval.retrieval_eval",
        "sufficiency_threshold": settings.SUFFICIENCY_THRESHOLD,
        "method": "production path (tools.rag_tools.retrieve_pdf_chunks, top_k=5); a chunk is answer-bearing if it is from the stated PDF and matches the question's regex",
        "limits": ("22 answerable + 22 unanswerable questions written by one author; 'answer-bearing' is a regex proxy; rates carry wide intervals; "
                   "set A was examined while the gate was investigated, set B was held out from that and is the fairer one"),
        "all": summarise([r for r in ans], [r for r in una]),
        "set_A": summarise([r for r in ans if r["set"] == "A"], [r for r in una if r["set"] == "A"]),
        "set_B": summarise([r for r in ans if r["set"] == "B"], [r for r in una if r["set"] == "B"]),
        "answerable_rows": ans, "unanswerable_rows": una,
    }


if __name__ == "__main__":
    result = run()
    OUT.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    a = result["all"]
    print("wrote", OUT)
    print("recall@1/3/5:", a["recall_at_1"]["k"], a["recall_at_3"]["k"], a["recall_at_5"]["k"], "of", a["answerable"])
    for name, block in a["criteria"].items():
        print(f"{name}:", json.dumps(block))
    print("gate passes answerable:", a["gate_current"]["answerable_passed"]["k"], "| wrongly passes unanswerable:", a["gate_current"]["unanswerable_wrongly_passed"]["k"], "of", a["unanswerable"])
    sys.exit(0)
