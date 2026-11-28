"""Repeatable measurement of the REAL model's credit decisions on the three golden profiles.

    python -m eval.decision_eval --runs 10

It uses the provider configured by the environment (LLM_PROVIDER / HF_MODEL / HF_PROVIDER / HF_TOKEN, as loaded from .env),
runs generate_node on each golden profile `--runs` times, and reports:

  * final decision correctness: what a person would actually be shown after the validator ran;
  * how often the model's FIRST answer was refused by the decision validator (flag `decision_inconsistent`), i.e. how much the
    safety net had to do; and how often even the retry failed (flag `decision_unverified`, the fixed fail-closed message);
  * whether any explanation read as an approval under a non-approved decision;
  * wall time per call.

Results are written to docs/decision_eval_results.json together with the model, provider and date, because the numbers describe
one model on one day: a provider can change what a name serves. Three profiles x 10 runs is a small sample; read it as a
regression check, not a benchmark.
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from agent.nodes.generate import _APPROVAL_CLAIM, HuggingFaceProvider, ClaudeProvider, generate_node  # noqa: E402
from config import settings  # noqa: E402
from tests.test_decision_eval_real import MEENA, RAJESH, WEAK, _credit  # noqa: E402

GOLDEN = {
    "rajesh_clean_approved": (_credit(770, 0.86, True, False), RAJESH, "approved"),
    "meena_flagged_high_score": (_credit(850, 0.99, True, True), MEENA, "review"),
    "weak_declined": (_credit(480, 0.18, False, False), WEAK, "not_approved"),
}
OUT = Path(__file__).resolve().parent.parent / "docs" / "decision_eval_results.json"


def provider():
    return ClaudeProvider() if settings.llm_provider_name() == "claude" else HuggingFaceProvider()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    args = ap.parse_args()
    model = settings.hf_model() if settings.llm_provider_name() != "claude" else settings.DEFAULT_CLAUDE_MODEL
    prov = settings.hf_provider() if settings.llm_provider_name() != "claude" else "anthropic"
    print(f"model={model} provider={prov} runs per profile={args.runs}")

    results: dict[str, dict] = {}
    for name, (credit, signals, expected) in GOLDEN.items():
        finals = collections.Counter()
        first_refused = retry_failed = unavailable = approval_wording = 0
        seconds: list[float] = []
        for _ in range(args.runs):
            state = {"query": "can you check my credit score", "route": "credit_assessment", "credit_assessment": credit,
                     "credit_signals": signals, "risk_trend": None, "response_language": "en"}
            started = time.perf_counter()
            out = generate_node(state, provider=provider())
            seconds.append(time.perf_counter() - started)
            flags = out.get("guardrail_flags", [])
            if out.get("failure_reason") == "llm_unavailable":
                unavailable += 1
                continue
            finals[out.get("decision")] += 1
            first_refused += "decision_inconsistent" in flags
            retry_failed += "decision_unverified" in flags
            if out.get("decision") != "approved" and _APPROVAL_CLAIM.search(out.get("answer", "")):
                approval_wording += 1
        n_ok = args.runs - unavailable
        results[name] = {
            "expected": expected, "runs": args.runs, "llm_unavailable": unavailable,
            "final_decisions": dict(finals), "final_correct": finals.get(expected, 0),
            "first_answer_refused_by_validator": first_refused, "retry_also_failed_so_failed_closed": retry_failed,
            "approval_wording_under_non_approved": approval_wording,
            "seconds_p50": round(sorted(seconds)[len(seconds) // 2], 2), "seconds_max": round(max(seconds), 2),
        }
        r = results[name]
        print(f"{name:26s} expected={expected:12s} final={dict(finals)} correct={r['final_correct']}/{n_ok}  "
              f"first-answer refused={first_refused}  failed closed={retry_failed}  approval-wording={approval_wording}  "
              f"p50={r['seconds_p50']}s")

    payload = {"date": date.today().isoformat(), "model": model, "provider": prov, "runs_per_profile": args.runs, "profiles": results}
    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    total = sum(r["runs"] - r["llm_unavailable"] for r in results.values())
    correct = sum(r["final_correct"] for r in results.values())
    print(f"\nTOTAL final decisions correct: {correct}/{total}   written to {OUT}")


if __name__ == "__main__":
    main()
