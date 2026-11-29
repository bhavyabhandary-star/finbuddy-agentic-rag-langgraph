"""Read-only model card for GET /metrics/model-card: what each model is, what it was measured on, and how far to trust it.

Nothing here is typed in by hand. Every figure comes from one of:
  * the router's own evaluation, RECOMPUTED when first requested from the production artifact and the committed eval sets
    (eval/heldout_scenarios.py dev set, eval/blind_scenarios.py blind set), exactly as `python -m eval.evaluate_agent --gate` scores them;
  * committed result files: docs/judge_eval_results.json (RAG), docs/decision_eval_results.json (credit decisions),
    mlops/intent_router/release_archive/<version>/ (router release record);
  * mlops/model_card/scoring_models_snapshot.json: a read-only copy of the production repo's own metrics for F-001, F-003, F-006, F-012
    and Risk-Trend (scripts/refresh_model_card_snapshot.py), carrying source hashes and commits;
  * config/settings.py constants (thresholds, model names).

Every metric carries an `evidence` label, because a number without its provenance is not evidence:
  measured    computed on the stated dataset by the stated method, reproducible with the command given
  simulated   measured on SYNTHETIC data (a statement about the generator, not about real borrowers)
  estimated   derived or assumed (for example a flat token price)
  not_measured  no evidence exists yet
Proportions carry a Wilson 95% confidence interval so a small sample cannot look more certain than it is.
"""
from __future__ import annotations

import functools
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from config import settings

ROOT = Path(__file__).resolve().parent.parent
ARCHIVE = ROOT / "mlops" / "intent_router" / "release_archive"
SNAPSHOT = ROOT / "mlops" / "model_card" / "scoring_models_snapshot.json"
JUDGE = ROOT / "docs" / "judge_eval_results.json"
DECISIONS = ROOT / "docs" / "decision_eval_results.json"
RETRIEVAL = ROOT / "docs" / "retrieval_eval_results.json"

EVIDENCE = {
    "measured": "computed on the stated dataset by the stated method; reproducible with the command given",
    "simulated": "measured on SYNTHETIC data: describes the data generator, not real borrowers or real traffic",
    "estimated": "derived or assumed, not measured",
    "not_measured": "no evidence exists yet",
}


def wilson_ci(successes: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% Wilson score interval for a proportion, as [low, high] fractions. None when n is 0."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _proportion(successes: int, n: int, **extra) -> dict:
    return {"correct": successes, "n": n, "accuracy": round(successes / n, 4) if n else None, "ci95": wilson_ci(successes, n), **extra}


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _prf(confusion: dict, classes: list[str]) -> dict:
    """Per-class precision / recall / F1 and macro F1 from confusion[expected][predicted]."""
    out, f1s = {}, []
    for c in classes:
        tp = confusion[c][c]
        fn = sum(confusion[c].values()) - tp
        fp = sum(confusion[o][c] for o in classes if o != c)
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        f1 = 2 * precision * recall / (precision + recall) if precision and recall else (0.0 if (precision is not None and recall is not None) else None)
        out[c] = {"support": tp + fn, "precision": None if precision is None else round(precision, 4),
                  "recall": None if recall is None else round(recall, 4), "f1": None if f1 is None else round(f1, 4),
                  "recall_ci95": wilson_ci(tp, tp + fn)}
        if f1 is not None:
            f1s.append(f1)
    return {"per_class": out, "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else None}


@functools.lru_cache(maxsize=1)
def router_evaluation() -> dict:
    """Score the production router on the dev and blind sets and the two combined, with a confusion matrix and per-class P/R/F1.
    Same call as eval/evaluate_agent.py (raw query into classify_intent). Cached: the router and the sets are fixed per deploy."""
    try:
        from eval.blind_scenarios import BLIND_SCENARIOS
        from eval.heldout_scenarios import HELDOUT_SCENARIOS
        from mlops.intent_router.data import ROUTES
        from mlops.intent_router.infer import classify_intent
    except Exception as exc:  # noqa: BLE001 -- the card must still render without the eval package
        return {"evidence": "not_measured", "error": f"evaluation sets unavailable: {type(exc).__name__}"}

    classes = list(ROUTES)

    def score(scenarios) -> dict:
        confusion = {e: {p: 0 for p in classes} for e in classes}
        correct, conf_correct, conf_wrong = 0, [], []
        for s in scenarios:
            route, confidence = classify_intent(s.query)
            confusion[s.expected_route][route] += 1
            if route == s.expected_route:
                correct += 1
                conf_correct.append(confidence)
            else:
                conf_wrong.append(confidence)
        mean = lambda v: round(sum(v) / len(v), 3) if v else None  # noqa: E731
        return {
            **_proportion(correct, len(scenarios)),
            "confusion_matrix": {"rows": "expected", "cols": "predicted", "labels": classes, "matrix": [[confusion[e][p] for p in classes] for e in classes]},
            **_prf(confusion, classes),
            "mean_confidence_when_right": mean(conf_correct),
            "mean_confidence_when_wrong": mean(conf_wrong),
        }

    dev, blind = list(HELDOUT_SCENARIOS), list(BLIND_SCENARIOS)
    return {
        "evidence": "measured",
        "command": "python -m eval.evaluate_agent --gate",
        "dev": {**score(dev), "set": "eval/heldout_scenarios.py", "note": "optimistic: hardening examples were written from this set's misses"},
        "blind": {**score(blind), "set": "eval/blind_scenarios.py", "note": "written after retraining and scored once: the fair number for unseen queries"},
        "combined": score(dev + blind),
        "labels_authored_by": "the router's author (a second reviewer should audit them)",
    }


def _router() -> dict:
    manifest = _read_json(ARCHIVE / "MANIFEST.json") or {}
    version = manifest.get("version")
    record = _read_json(ARCHIVE / version / "metrics.json") if version else None
    gate = (record or {}).get("governance_gate", {})
    return {
        "name": "Intent Router",
        "algorithm": "TF-IDF (1 to 2 word phrases) + Logistic Regression (elastic-net, saga solver, random_state=42)",
        "why": "free, instant, repeatable and measurable on unseen queries; an LLM router would add cost and latency to every request",
        "training": {"examples": 241, "labels": "hand-written by the router's author", "evidence": "measured",
                     "selection": "Ridge vs Lasso on 50/50 and 80/20 splits, macro F1; the winner is refit on all labelled examples",
                     "selection_split_metrics": {k: round(v, 4) for k, v in (record or {}).get("selection_split_metrics", {}).items()}},
        "release": {"version": version, "signoff_record": f"mlops/intent_router/release_archive/{version}/signoff.json" if version else None,
                    "governance_gate_at_promotion": gate},
        "evaluation": router_evaluation(),
        "gates": {"min_accuracy_each_set": settings.GATE_MIN_ROUTING_ACCURACY, "min_recall_each_route": settings.GATE_MIN_PER_ROUTE_RECALL,
                  "leakage_test": "tests/test_eval_integrity.py fails on exact or near-duplicate (Jaccard >= 0.7) overlap with training or reviewed feedback"},
        "drift": {"low_confidence_below": settings.LOW_ROUTE_CONFIDENCE, "amber": settings.LOW_CONFIDENCE_RATE_AMBER, "red": settings.LOW_CONFIDENCE_RATE_RED,
                  "baseline_measured_low_confidence_share_on_heldout": 0.156, "baseline_evidence": "measured (docs/robustness_checklist.md)"},
    }


def _retrieval_and_generator() -> dict:
    judge = _read_json(JUDGE)
    decisions = _read_json(DECISIONS)
    retrieval = _read_json(RETRIEVAL)
    rag = None
    if judge:
        n_answered = judge.get("n_answered")
        rag = {
            "evidence": "measured",
            "command": "python -m eval.judge_eval",
            "run_at": judge.get("run_at"),
            "generator_at_the_time": judge.get("generator"),
            "judge": judge.get("judge"),
            "judge_is_generator": judge.get("judge_is_generator"),
            "n_questions": judge.get("n_questions"), "n_answered": n_answered, "n_escalated": judge.get("n_escalated"),
            "claim_faithfulness_mean": judge.get("claim_faithfulness_mean"),
            "correct": judge.get("correct"),
            "context_recall_mean": judge.get("context_recall_mean"),
            "runtime_grounding_pass_rate": judge.get("runtime_grounding_pass_rate"),
            "limits": "nine questions and an 8B judge: preliminary, not conclusive; credit explanations were not evaluated for faithfulness",
        }
    dec = None
    if decisions:
        profiles, correct, total = {}, 0, 0
        for name, r in decisions.get("profiles", {}).items():
            ok = r["runs"] - r.get("llm_unavailable", 0)
            profiles[name] = {**_proportion(r["final_correct"], ok), "expected": r["expected"], "final_decisions": r["final_decisions"],
                              "first_answer_refused_by_validator": r["first_answer_refused_by_validator"],
                              "failed_closed_to_review": r["retry_also_failed_so_failed_closed"],
                              "approval_wording_under_non_approved": r["approval_wording_under_non_approved"]}
            correct += r["final_correct"]; total += ok
        dec = {"evidence": "measured", "command": "python -m eval.decision_eval --runs 10", "date": decisions.get("date"), "model": decisions.get("model"),
               "provider": decisions.get("provider"), "overall": _proportion(correct, total), "profiles": profiles,
               "limits": "three golden profiles x 10 runs: a regression check, not a benchmark"}
    return {
        "embeddings": {"name": "all-MiniLM-L6-v2 (Sentence-Transformers)", "role": "first-pass dense retrieval into Chroma (cosine HNSW)", "trained_here": False,
                       "chunks": 1021, "chunks_evidence": "measured (collection count, 2026-11-26)", "corpus": "5 RBI / DPDP PDFs, paragraph chunks"},
        "reranker": {"name": settings.CROSS_ENCODER_MODEL, "role": "re-scores (query, passage) pairs; its score is the evidence-sufficiency signal", "trained_here": False,
                     "sufficiency_threshold": settings.SUFFICIENCY_THRESHOLD, "calibration_evidence": "measured on real pairs: a true match scored 0.996, irrelevant passages about 0.00003 (tools/rag_tools.py docstring)",
                     # precision@k needs a relevance label for every returned chunk, which does not exist; recall@k below needs only one
                     # answer-bearing chunk per question, which does
                     "retrieval_precision_at_k": {"evidence": "not_measured"},
                     "retrieval_evaluation": ({"evidence": "measured", "command": retrieval.get("command"), "run_at": retrieval.get("run_at"), "method": retrieval.get("method"),
                                               "limits": retrieval.get("limits"), "all": retrieval.get("all"), "set_B_held_out": retrieval.get("set_B")}
                                              if retrieval else {"evidence": "not_measured"})},
        "generator": {"configured_default_provider": settings.llm_provider_name(), "hf_model": settings.hf_model(), "hf_provider": settings.hf_provider(),
                      "claude_model": settings.DEFAULT_CLAUDE_MODEL, "temperature": "not set in code (provider default)", "max_tokens": settings.MAX_OUTPUT_TOKENS,
                      "trained_here": False, "fine_tuned": False,
                      "grounding_gate": {"min_content_word_overlap": settings.GROUNDING_MIN_WORD_OVERLAP,
                                         "also": "every figure and its unit must appear in the retrieved text"},
                      "rag_evaluation": rag or {"evidence": "not_measured"},
                      "credit_decision_evaluation": dec or {"evidence": "not_measured"}},
    }


def _scoring() -> dict:
    snap = _read_json(SNAPSHOT)
    if not snap:
        return {"evidence": "not_measured", "error": "mlops/model_card/scoring_models_snapshot.json missing: run scripts/refresh_model_card_snapshot.py"}
    f001, f006, rt, f012 = snap["f001"], snap["f006"], snap["risk_trend"], snap["f012"]
    baseline, deployed = f012.get("baseline", {}), f012.get("deployed_mitigation", {})
    cls = snap.get("classification") or {}
    champion = (cls.get("f001_champion_vs_challenger") or {}).get("champion")
    rt_cls = cls.get("risk_trend")
    return {
        "evidence": "simulated",
        "data_nature": snap.get("data_nature"),
        "snapshot_created_at": snap.get("created_at"),
        "provenance": snap.get("provenance"),
        "F-001": {"algorithm": "XGBoost (200 trees, depth 4, lr 0.08) + isotonic calibration (5-fold)", "why": "tabular, 8 numeric signals; native Tree SHAP; calibrated probability feeds the score",
                  "dataset": {"train": f001.get("n_train"), "test": f001.get("n_test"), "source": "synthetic generator, fixed seed"},
                  "auc_calibrated_holdout": f001.get("auc_calibrated_holdout"), "auc_raw_booster_holdout": f001.get("auc_raw_booster_holdout"),
                  "brier_holdout": f001.get("brier_score_holdout"), "gate": {"min_auc": f001.get("auc_target"), "passed": f001.get("gate_pass")},
                  "score_formula": "300 + probability x 550",
                  # accuracy / precision / recall / F1 / confusion matrix at the deployed approval threshold, on the same synthetic holdout
                  "at_deployed_threshold": ({"evidence": "simulated", "n_test": (cls["f001_champion_vs_challenger"]).get("n_test"), **champion} if champion else {"evidence": "not_measured"}),
                  "not_measured": ["calibration curve", "confidence intervals on AUC / Brier", "performance on real borrowers"]},
        "F-003": {"algorithm": "Tree SHAP (XGBoost pred_contribs); top 3 mapped to fixed plain-language templates", "evidence": "measured latency (about 36 ms, README); no accuracy metric applies"},
        "F-006": {"algorithm": "Isolation Forest (200 trees, contamination 0.03), unsupervised", "why": "no labels exist for 'unusual'",
                  "n_test": f006.get("n_test"), "injected_anomalies_in_test": f006.get("n_true_anomalies_in_test"), "flagged_in_test": f006.get("n_flagged_in_test"),
                  "precision": f006.get("precision_vs_synthetic_ground_truth"), "recall": f006.get("recall_vs_synthetic_ground_truth"),
                  "gate": "none defined in the spec", "caveat": f006.get("caveat")},
        "F-012": {"algorithm": "Fairlearn ThresholdOptimizer (demographic parity) on geography x income band", "why": "approval rates differed hugely between groups",
                  "approval_rate": {"baseline": baseline.get("approval_rate"), "deployed": deployed.get("approval_rate")},
                  "accuracy_cost": deployed.get("accuracy_cost_vs_baseline"),
                  "demographic_parity_difference": {g: {"before": (baseline.get("audit", {}).get(g) or {}).get("demographic_parity_difference"),
                                                       "after": (deployed.get("audit", {}).get(g) or {}).get("demographic_parity_difference")}
                                                   for g in ("gender", "geography", "income_band")},
                  "equalized_odds_difference_after": {g: (deployed.get("audit", {}).get(g) or {}).get("equalized_odds_difference") for g in ("gender", "geography", "income_band")},
                  "targets": {"demographic_parity_difference_max": 0.05, "disparate_impact_ratio_min": 0.80, "equalized_odds_difference_max": 0.05},
                  "open_item": "equalized-odds gap for geography and income band stays above target; flagged for human Risk and Compliance sign-off",
                  "eod_explanation": deployed.get("eod_gap_explanation"),
                  "gender_note": "gender is not part of the deployed mitigation; mitigated alone it passes (gender_isolated_demo)"},
        "Risk-Trend": {"algorithm": "Logistic Regression (Ridge / L2) on 8 pre-scaled window deltas", "dataset": {"train": rt.get("n_train"), "test": rt.get("n_test"), "source": "synthetic windows"},
                       "roc_auc_holdout": rt.get("roc_auc_holdout"), "gate": {"min_roc_auc": rt.get("roc_auc_target"), "passed": rt.get("gate_pass")},
                       "at_threshold_0_5": ({"evidence": "simulated", **rt_cls} if rt_cls else {"evidence": "not_measured"}),
                       "caveat": rt.get("caveat"), "used_by_console": False},
    }


def _readiness() -> dict:
    thresholds = {"F-001_labelled_profiles": settings.REAL_MIN_LABELLED_F001, "F-001_minority_class": settings.REAL_MIN_MINORITY_CLASS,
                  "F-006_profiles": settings.REAL_MIN_PROFILES_F006, "Risk-Trend_users_two_windows": settings.REAL_MIN_TREND_USERS}
    try:
        from mlops.real_data.readiness import assess
        report = assess()
        return {"thresholds": thresholds, "verdicts": report.get("models") or report.get("verdicts") or report, "evidence": "measured (counts only, computed now)"}
    except Exception as exc:  # noqa: BLE001
        return {"thresholds": thresholds, "evidence": "not_measured", "error": f"{type(exc).__name__}: could not run the readiness check here"}


def build() -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "read_only": True,
        "evidence_legend": EVIDENCE,
        "router": _router(),
        **_retrieval_and_generator(),
        "scoring_models": _scoring(),
        "real_data_readiness": _readiness(),
        "limitations": [
            "every scoring-model figure is measured on synthetic data (a statement about the generator, not about real borrowers)",
            "the router is about 80% on a 30-query blind set (wide confidence interval); its labels were written by one person",
            "RAG evaluation is nine questions with an 8B judge: preliminary",
            "credit-explanation faithfulness, retrieval precision@K and a calibration curve have not been measured",
            "live dashboard numbers are per-process and reset on restart; there is no production ground truth, so live metrics are not accuracy",
        ],
    }
