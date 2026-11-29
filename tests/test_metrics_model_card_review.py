"""Tests for GET /metrics/summary (per-route breakdown and cost), GET /metrics/model-card, GET /agent/review-queue and the reviewer
verdict on POST /agent/feedback. Same approach as test_api_robustness.py: the REAL graph and FastAPI app, with the router,
retriever and LLM stubbed, so they are deterministic and need no network."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import agent.nodes.route as route_module
import api.main as main
from config import settings
from observability import model_card
from observability.metrics import metrics
from observability.review_queue import ReviewQueue, reason_code
from tests.test_api_robustness import (  # noqa: F401 -- importing the fixtures is what registers them in this module
    GOOD,
    INVENTED,
    StubProvider,
    client,
    isolated_app,
    run,
    use_provider,
)


@pytest.fixture(autouse=True)
def fresh_review_queue(monkeypatch):
    monkeypatch.setattr(main, "_review_queue", ReviewQueue())
    monkeypatch.delenv("LLM_PRICE_INPUT_PER_1K", raising=False)
    monkeypatch.delenv("LLM_PRICE_OUTPUT_PER_1K", raising=False)


class UsageProvider(StubProvider):
    """A provider that reports token usage, so the dashboard's token and cost arithmetic can be checked exactly."""

    def complete(self, system_prompt, user_query, max_tokens):
        self.last_usage = (1000, 500)
        return super().complete(system_prompt, user_query, max_tokens)


def use_usage_provider(monkeypatch, behaviour=GOOD) -> UsageProvider:
    provider = UsageProvider(behaviour)
    monkeypatch.setattr(main, "_default_provider", lambda: provider)
    return provider


# ------------------------------------------------------------------ /metrics/summary


def test_summary_segments_by_route_and_prices_at_the_default_rate(client, monkeypatch):
    use_usage_provider(monkeypatch)
    run(client, session_id="s1")  # fresh policy answer: 1,000 in / 500 out tokens
    run(client, session_id="s1")  # identical question: served from the cache, no tokens
    monkeypatch.setattr(route_module, "classify_intent", lambda q: ("off_topic", 0.9))
    run(client, query="what is the weather", session_id="s1")  # fixed hand-off, no LLM

    body = client.get("/metrics/summary").json()
    policy, off_topic = body["routes"]["policy"], body["routes"]["off_topic"]
    assert policy["requests"] == 2 and policy["cache_hit_rate_pct"] == 50.0 and policy["escalation_rate_pct"] == 0.0
    assert policy["llm_calls"] == 1
    assert policy["avg_input_tokens_per_request"] == 500.0 and policy["avg_output_tokens_per_request"] == 250.0
    # (1000/1000 * 0.0002 + 500/1000 * 0.0002) / 2 requests
    assert policy["est_cost_usd_per_query"] == pytest.approx(0.00015)
    assert policy["live_quality"]["metric"] == "grounding_pass_rate_fresh_answers"
    assert policy["live_quality"]["value_pct"] == 100.0 and policy["live_quality"]["n"] == 1  # the cache hit is not re-graded
    assert off_topic["requests"] == 1 and off_topic["escalation_rate_pct"] == 100.0 and off_topic["est_cost_usd_per_query"] == 0
    assert body["routes"]["credit_assessment"]["requests"] == 0
    assert body["kpis"]["requests"] == 3 and body["kpis"]["escalation_rate_pct"] == pytest.approx(33.33, abs=0.01)
    assert body["pricing"]["source"] == "default" and body["pricing"]["input_per_1k_usd"] == 0.0002
    assert "ASSUMED" in body["pricing"]["note"]
    assert body["escalated"]["by_reason"] == {"off_topic": 1}
    assert policy["latency_ms"]["p50"] is not None and policy["latency_ms"]["p95"] is not None


def test_summary_uses_configured_prices_when_set(client, monkeypatch):
    monkeypatch.setenv("LLM_PRICE_INPUT_PER_1K", "0.001")
    monkeypatch.setenv("LLM_PRICE_OUTPUT_PER_1K", "0.002")
    use_usage_provider(monkeypatch)
    run(client)
    body = client.get("/metrics/summary").json()
    assert body["pricing"]["source"] == "env"
    assert body["routes"]["policy"]["est_cost_usd_per_query"] == pytest.approx(1 * 0.001 + 0.5 * 0.002)


def test_summary_is_deterministic_when_nothing_has_run(client):
    body = client.get("/metrics/summary").json()
    assert body["kpis"]["requests"] == 0 and body["kpis"]["est_cost_usd_per_query"] is None
    assert set(body["routes"]) == {"policy", "credit_assessment", "off_topic"}
    assert body["pricing"]["source"] == "default"


def test_existing_metrics_keys_are_unchanged_and_routes_are_added(client, monkeypatch):
    use_provider(monkeypatch, GOOD)
    run(client)
    body = client.get("/metrics").json()
    for key in ("requests", "escalation_rate", "cache_hit_rate", "by_route", "fixed_fallbacks_by_reason", "latency_seconds", "llm", "router_drift", "cache"):
        assert key in body
    assert body["routes"]["policy"]["requests"] == 1


def test_unrouted_failures_are_counted_not_lost(client, monkeypatch):
    use_provider(monkeypatch, GOOD)

    def boom(q):
        raise RuntimeError("router exploded")

    monkeypatch.setattr(route_module, "classify_intent", boom)
    r = run(client)
    assert r.json()["failure_reason"] == "internal_error"
    body = client.get("/metrics/summary").json()
    assert body["routes"]["unrouted"]["requests"] == 1 and body["escalated"]["by_reason"] == {"internal_error": 1}


# ------------------------------------------------------------------ /metrics/model-card


def test_model_card_has_every_component_with_evidence_labels(client):
    r = client.get("/metrics/model-card")
    assert r.status_code == 200
    card = r.json()
    for key in ("evidence_legend", "router", "embeddings", "reranker", "generator", "scoring_models", "real_data_readiness", "limitations"):
        assert key in card
    assert set(card["evidence_legend"]) == {"measured", "simulated", "estimated", "not_measured"}
    assert card["read_only"] is True


def test_model_card_router_evaluation_is_internally_consistent(client):
    ev = client.get("/metrics/model-card").json()["router"]["evaluation"]
    assert ev["evidence"] == "measured"
    for name, n in (("dev", 66), ("blind", 30), ("combined", 96)):
        part = ev[name]
        assert part["n"] == n and 0 <= part["correct"] <= n
        assert part["accuracy"] == pytest.approx(part["correct"] / n, abs=1e-4)
        low, high = part["ci95"]
        assert 0 <= low <= part["accuracy"] <= high <= 1
        matrix = part["confusion_matrix"]["matrix"]
        assert sum(map(sum, matrix)) == n and sum(matrix[i][i] for i in range(3)) == part["correct"]
        assert set(part["per_class"]) == {"policy", "credit_assessment", "off_topic"}


def test_model_card_numbers_come_from_the_committed_sources(client):
    card = client.get("/metrics/model-card").json()
    snap = json.loads(model_card.SNAPSHOT.read_text(encoding="utf-8"))
    f001 = card["scoring_models"]["F-001"]
    assert f001["auc_calibrated_holdout"] == snap["f001"]["auc_calibrated_holdout"] == 0.8824
    assert card["scoring_models"]["evidence"] == "simulated" and "SYNTHETIC" in card["scoring_models"]["data_nature"]
    assert card["scoring_models"]["F-006"]["precision"] == snap["f006"]["precision_vs_synthetic_ground_truth"]
    assert card["scoring_models"]["Risk-Trend"]["roc_auc_holdout"] == snap["risk_trend"]["roc_auc_holdout"]
    at = card["scoring_models"]["F-001"]["at_deployed_threshold"]  # precision / recall / confusion matrix, copied from the production repo's report
    cm = at["confusion_matrix"]
    assert at["evidence"] == "simulated" and at["n_test"] == sum(cm.values()) == snap["classification"]["f001_champion_vs_challenger"]["n_test"]
    assert at["precision"] == round(cm["true_positive"] / (cm["true_positive"] + cm["false_positive"]), 4)
    assert at["recall"] == round(cm["true_positive"] / (cm["true_positive"] + cm["false_negative"]), 4)
    assert "precision / recall / F1 at the deployed threshold" not in card["scoring_models"]["F-001"]["not_measured"]
    dpd = card["scoring_models"]["F-012"]["demographic_parity_difference"]
    assert dpd["geography"]["before"] > 0.5 and dpd["geography"]["after"] < 0.05  # the documented mitigation result
    judge = json.loads(model_card.JUDGE.read_text(encoding="utf-8"))
    rag = card["generator"]["rag_evaluation"]
    assert rag["claim_faithfulness_mean"] == judge["claim_faithfulness_mean"] and rag["n_questions"] == judge["n_questions"]
    decisions = card["generator"]["credit_decision_evaluation"]
    assert decisions["overall"]["n"] == 30 and decisions["evidence"] == "measured"
    assert card["generator"]["grounding_gate"]["min_content_word_overlap"] == settings.GROUNDING_MIN_WORD_OVERLAP
    assert card["router"]["gates"]["min_recall_each_route"] == settings.GATE_MIN_PER_ROUTE_RECALL
    assert card["reranker"]["retrieval_precision_at_k"]["evidence"] == "not_measured"  # honest about what was never measured


def test_model_card_states_readiness_thresholds_and_blockers(client):
    r = client.get("/metrics/model-card").json()["real_data_readiness"]
    assert r["thresholds"]["F-001_labelled_profiles"] == settings.REAL_MIN_LABELLED_F001


def test_model_card_requires_the_api_key_when_one_is_configured(client, monkeypatch):
    monkeypatch.setenv("FINBUDDY_API_KEY", "secret")
    assert client.get("/metrics/model-card").status_code == 401
    assert client.get("/metrics/summary").status_code == 401
    assert client.get("/metrics/model-card", headers={"X-API-Key": "secret"}).status_code == 200


def test_wilson_interval_matches_known_values():
    low, high = model_card.wilson_ci(24, 30)
    assert (low, high) == pytest.approx((0.6269, 0.905), abs=1e-3)
    assert model_card.wilson_ci(0, 0) is None
    assert model_card.wilson_ci(30, 30)[1] == 1.0 and model_card.wilson_ci(0, 30)[0] == 0.0


# ------------------------------------------------------------------ review queue


def test_an_ungrounded_answer_lands_in_the_queue_with_its_reason(client, monkeypatch):
    use_provider(monkeypatch, INVENTED)
    body = run(client, session_id="mine").json()
    q = client.get("/agent/review-queue", params={"session_id": "mine"}).json()
    assert q["scope"] == "session" and q["counts"]["total"] == 1 and q["counts"]["by_status"]["pending"] == 1
    item = q["items"][0]
    assert item["run_id"] == body["run_id"] and item["reason_code"] == "ungrounded_answer" and item["status"] == "pending"
    assert item["route"] == "policy" and item["escalated"] is True and "ungrounded_answer" in item["guardrail_flags"]
    assert "40" not in item["answer"]  # the invented figure was never served, so it is not in the queue either


def test_a_clean_or_cached_answer_is_not_queued(client, monkeypatch):
    use_provider(monkeypatch, GOOD)
    run(client, session_id="mine")
    run(client, session_id="mine")  # cache hit
    assert client.get("/agent/review-queue", params={"session_id": "mine"}).json()["counts"]["total"] == 0


def test_the_open_api_shows_a_caller_only_their_own_session(client, monkeypatch):
    use_provider(monkeypatch, INVENTED)
    run(client, session_id="alice")
    assert client.get("/agent/review-queue", params={"session_id": "bob"}).json()["items"] == []
    assert client.get("/agent/review-queue").status_code == 400  # no session and no reviewer key: refuse, do not list everyone's


def test_reviewer_mode_with_the_api_key_sees_every_session(client, monkeypatch):
    use_provider(monkeypatch, INVENTED)
    run(client, session_id="alice")
    run(client, query="Another question?", session_id="bob")
    monkeypatch.setenv("FINBUDDY_API_KEY", "secret")
    assert client.get("/agent/review-queue").status_code == 401
    r = client.get("/agent/review-queue", headers={"X-API-Key": "secret"}).json()
    assert r["scope"] == "all" and r["counts"]["total"] == 2
    only_bob = client.get("/agent/review-queue", params={"session_id": "bob"}, headers={"X-API-Key": "secret"}).json()
    assert only_bob["scope"] == "session" and len(only_bob["items"]) == 1


def test_off_topic_hand_offs_are_queued_with_their_own_reason(client, monkeypatch):
    use_provider(monkeypatch, GOOD)
    monkeypatch.setattr(route_module, "classify_intent", lambda q: ("off_topic", 0.9))
    run(client, query="what is the weather", session_id="mine")
    item = client.get("/agent/review-queue", params={"session_id": "mine"}).json()["items"][0]
    assert item["reason_code"] == "off_topic" and item["route"] == "off_topic"


def test_the_queue_is_bounded(monkeypatch):
    q = ReviewQueue(limit=3)
    from observability.review_queue import ReviewItem

    for i in range(5):
        q.add(ReviewItem(run_id=f"r{i}", session_id="s", ts=i, query="x", route="policy", route_confidence=0.5, decision=None, answer="a", reason_code="x", failure_reason=None))
    assert [i["run_id"] for i in q.list(session_id="s")] == ["r4", "r3", "r2"]


def fake(**kw):
    base = dict(failure_reason=None, credit_assessment=None, decision=None, route="policy", sufficient=True, guardrail_flags=[], escalate_to_human=True, cache_hit=False)
    return SimpleNamespace(**{**base, **kw})


def test_reason_codes_follow_the_documented_precedence():
    assert reason_code(fake(failure_reason="decision_unverified", credit_assessment=SimpleNamespace(tool_error=None, is_anomalous=True))) == "decision_unverified"
    assert reason_code(fake(route="credit_assessment", credit_assessment=SimpleNamespace(tool_error="down", is_anomalous=False))) == "scoring_unreachable"
    assert reason_code(fake(route="credit_assessment", decision="review", credit_assessment=SimpleNamespace(tool_error=None, is_anomalous=True))) == "anomaly_flagged"
    assert reason_code(fake(route="credit_assessment", decision="review", credit_assessment=SimpleNamespace(tool_error=None, is_anomalous=False))) == "decision_review"
    assert reason_code(fake(route="off_topic")) == "off_topic"
    assert reason_code(fake(sufficient=False)) == "insufficient_evidence"
    assert reason_code(fake(guardrail_flags=["injection_marker_neutralised"])) == "injection_marker_neutralised"
    assert reason_code(fake()) == "model_escalated"


# ------------------------------------------------------------------ reviewer verdicts via /agent/feedback


def _queued_run(client, monkeypatch, session="mine"):
    use_provider(monkeypatch, INVENTED)
    return run(client, session_id=session).json()["run_id"]


def test_approve_marks_the_item_and_logs_the_verdict_with_its_reason(client, monkeypatch, isolated_app):
    run_id = _queued_run(client, monkeypatch)
    r = client.post("/agent/feedback", json={"run_id": run_id, "rating": "up", "verdict": "approve"})
    assert r.status_code == 200 and r.json()["review_item_updated"] is True
    item = client.get("/agent/review-queue", params={"session_id": "mine"}).json()["items"][0]
    assert item["status"] == "approved" and item["verdict_ts"] is not None
    record = json.loads(settings.FEEDBACK_PATH.read_text(encoding="utf-8").splitlines()[-1])
    assert record["verdict"] == "approve" and record["reason_code"] == "ungrounded_answer" and record["reviewed"] is False


def test_reject_marks_the_item_rejected(client, monkeypatch):
    run_id = _queued_run(client, monkeypatch)
    client.post("/agent/feedback", json={"run_id": run_id, "rating": "down", "verdict": "reject"})
    assert client.get("/agent/review-queue", params={"session_id": "mine"}).json()["items"][0]["status"] == "rejected"


def test_relabel_needs_a_correct_route_and_records_it(client, monkeypatch):
    run_id = _queued_run(client, monkeypatch)
    assert client.post("/agent/feedback", json={"run_id": run_id, "rating": "down", "verdict": "relabel"}).status_code == 422
    r = client.post("/agent/feedback", json={"run_id": run_id, "rating": "down", "verdict": "relabel", "correct_route": "off_topic"})
    assert r.status_code == 200 and r.json()["route_was_correct"] is False  # the run was served as "policy"
    item = client.get("/agent/review-queue", params={"session_id": "mine"}).json()["items"][0]
    assert item["status"] == "relabelled" and item["correct_route"] == "off_topic"


def test_feedback_without_a_verdict_still_works_and_changes_no_queue_item(client, monkeypatch):
    run_id = _queued_run(client, monkeypatch)
    r = client.post("/agent/feedback", json={"run_id": run_id, "rating": "up"})
    assert r.status_code == 200 and r.json()["review_item_updated"] is False
    assert client.get("/agent/review-queue", params={"session_id": "mine"}).json()["items"][0]["status"] == "pending"


def test_feedback_for_an_unknown_run_is_still_refused(client):
    assert client.post("/agent/feedback", json={"run_id": "nope", "rating": "up", "verdict": "approve"}).status_code == 404


def test_grounding_overlap_threshold_is_0_4_and_figures_are_still_checked_first():
    from config import settings as cfg
    from guardrails.grounding import check_grounding

    assert cfg.GROUNDING_MIN_WORD_OVERLAP == 0.4
    context = ["lenders guarantee portfolio disbursed capped coverage percent"]
    # 2 of 5 content words are in the context (0.40): at the threshold, accepted. 3 of 8 (0.375): below it, rejected.
    assert check_grounding("lenders guarantee banana mango cherry", context).grounded
    assert not check_grounding("lenders guarantee portfolio banana mango cherry grape lemon", context).grounded
    # lowering the overlap never relaxes the figure check: an invented number fails however well the words overlap
    assert not check_grounding("lenders guarantee portfolio capped coverage 77 percent", context).grounded


def test_model_card_reports_the_retrieval_evaluation_from_the_committed_results(client):
    card = client.get("/metrics/model-card").json()
    src = json.loads(model_card.RETRIEVAL.read_text(encoding="utf-8"))
    ev = card["reranker"]["retrieval_evaluation"]
    assert ev["evidence"] == "measured" and ev["all"] == src["all"] and ev["set_B_held_out"] == src["set_B"]
    a = ev["all"]
    assert a["recall_at_1"]["k"] <= a["recall_at_3"]["k"] <= a["recall_at_5"]["k"] <= a["answerable"]  # recall can only grow with k
    assert a["gate_current"]["answerable_passed"]["n"] == a["answerable"] and a["gate_current"]["unanswerable_wrongly_passed"]["n"] == a["unanswerable"]
    assert card["reranker"]["retrieval_precision_at_k"]["evidence"] == "not_measured"  # still true: no per-chunk relevance labels exist
    assert src["sufficiency_threshold"] == settings.SUFFICIENCY_THRESHOLD  # the results describe the gate that is deployed
    assert all(r["gold_rank_in_top5"] is None or 1 <= r["gold_rank_in_top5"] <= 5 for r in src["answerable_rows"])


def test_dockerignore_ships_the_result_files_the_model_card_reads():
    # docs/ is excluded from the image, which silently turned three measured sections into "not measured" on the deployed Space
    lines = [ln.strip() for ln in (model_card.ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()]
    for f in (model_card.JUDGE, model_card.DECISIONS, model_card.RETRIEVAL):
        assert f"!docs/{f.name}" in lines and lines.index(f"!docs/{f.name}") > lines.index("docs/")
