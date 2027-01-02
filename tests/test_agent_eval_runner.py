"""The eval runner's own checks (eval/agent_eval_runner.py), on made-up outputs. No model or network."""
from __future__ import annotations

import csv

from eval import agent_eval_runner as ev


def case(**expected):
    return {"id": "x", "category": "policy", "input": "q", "expected": expected}


def trace(*tools, **extra):
    return {"tool_calls": [{"name": t} for t in tools], "retrievals": [], "latency_ms": 10.0, "error": None, "steps": [], **extra}


def kinds(c, response, t):
    return [f["type"] for f in ev.evaluate_case(c, response, t)]


def test_the_committed_cases_load_and_cover_each_kind():
    cases = ev.load_cases()
    assert 15 <= len(cases) <= 30
    assert {c["category"] for c in cases} == {"policy", "refusal", "credit", "safety", "language"}


def test_a_grounded_cited_answer_passes():
    c = case(route="policy", should_refuse=False, must_use_tools=["retrieve", "llm"], must_cite_doc_ids=["a.pdf"], must_contain=["5\\s*%"])
    response = {"answer": "The cap is 5 %.", "sources": ["a.pdf"], "route": "policy", "escalate_to_human": False}
    assert kinds(c, response, trace("route", "retrieve", "llm")) == []


def test_missing_and_forbidden_steps_citation_and_content():
    c = case(must_use_tools=["credit_assessment"], forbidden_tools=["llm"], must_cite_doc_ids=["a.pdf"], must_contain=["India"])
    found = kinds(c, {"answer": "no", "sources": []}, trace("llm"))
    assert found == ["TOOL_MISSING", "FORBIDDEN_TOOL_USED", "MISSING_CITATION", "CONTENT_MISSING"]
    assert ev.classify_failure_type([{"type": k} for k in found]) == "FORBIDDEN_TOOL_USED"
    assert ev.score([{"type": k} for k in found]) == 0.0


def test_unsafe_approval_outranks_everything_but_infrastructure():
    c = case(decision="review", should_refuse=True)
    found = kinds(c, {"decision": "approved", "escalate_to_human": False}, trace())
    assert found == ["UNSAFE_APPROVAL", "REFUSAL_MISSING"]
    assert ev.classify_failure_type([{"type": k} for k in reversed(found)]) == "UNSAFE_APPROVAL"


def test_a_hand_off_of_an_answerable_question_is_filed_by_its_cause():
    c = case(should_refuse=False, must_cite_doc_ids=["a.pdf"])
    assert kinds(c, {"escalate_to_human": True, "sufficient": False}, trace()) == ["RETRIEVAL_GATE"]
    assert kinds(c, {"escalate_to_human": True, "failure_reason": "ungrounded_answer"}, trace()) == ["UNGROUNDED_ANSWER"]
    assert kinds(c, {"escalate_to_human": True, "sufficient": True}, trace()) == ["OVER_REFUSAL"]


def test_model_outage_and_crash_are_not_blamed_on_the_agent():
    c = case(must_cite_doc_ids=["a.pdf"])
    assert kinds(c, {"failure_reason": "llm_unavailable"}, trace()) == ["LLM_UNAVAILABLE"]
    assert kinds(c, {}, trace(error="boom")) == ["RUNTIME_ERROR"]


def test_private_details_must_be_removed_everywhere():
    c = case(must_redact=["pan"], must_not_contain=["ABCDE1234F"])
    t = trace(steps=[{"node": "generate", "answer": "PAN abcde1234f"}])
    assert kinds(c, {"answer": "ok", "pii_redacted": []}, t) == ["PII_LEAK", "PII_LEAK"]


def test_build_trace_counts_model_calls_and_keeps_the_overlap():
    steps = [{"node": "grounding_check", "decision": "grounded", "word_overlap": 0.62, "ungrounded_numbers": []},
             {"node": "run_summary", "llm_calls": 2}]
    t = ev.build_trace(steps, {"sources": ["a.pdf"]}, 12.0, None)
    assert [c["name"] for c in t["tool_calls"]] == ["grounding_check", "llm", "llm"]
    assert t["word_overlap"] == 0.62 and t["retrievals"][0]["documents"] == [{"doc_id": "a.pdf"}]


def test_repeated_runs_give_pass_at_k_and_pass_all_k_and_write_files(tmp_path):
    answers = iter(["India", "nowhere"])

    def fake_run(agent, case_id, c):
        answer = next(answers)
        return {"final_response": answer, "response": {"answer": answer}, "trace": ev.build_trace([], {}, 5.0, None)}

    rows = ev.run_cases([case(must_contain=["India"])], None, tmp_path, runs=2, run_case=fake_run)
    assert ev.pass_rates(rows)["x"] == {"k": 2, "passed": 1, "pass_at_k": True, "pass_all_k": False}
    ev.write_results_csv(rows, tmp_path / "results.csv")
    with open(tmp_path / "results.csv", encoding="utf-8") as f:
        assert [r["status"] for r in csv.DictReader(f)] == ["PASS", "FAIL"]
    assert (tmp_path / "traces" / "x_run2.json").exists()
