"""Credit-assessment node: calls the two credit-assessment tools.

Both tools are read-only consumers of production FinBuddy's models — see
build_prompt.md. This node does not call the Generate/LLM node's provider at all;
it only invokes the two tools and lets Generate turn the result into a plain-English
answer afterward.
"""
from __future__ import annotations

from agent.state import AgentState
from observability.tracing import RunTracer
from tools.credit_tools import assess_credit_profile, assess_risk_trend
from tools.schemas import CreditAssessmentResult

# tool_error value meaning "the caller sent no profile numbers", as opposed to "the scoring service could not be reached".
# The two used to share one message ("unable to reach the scoring system"), which was the wrong explanation here.
NO_PROFILE_SIGNALS = "no_profile_signals"


def _no_signals_result() -> CreditAssessmentResult:
    return CreditAssessmentResult(
        credit_score=0,
        calibrated_probability_of_repayment=0.0,
        approved=False,
        fairness_mitigation_applied=False,
        income_band="unknown",
        is_anomalous=False,
        anomaly_note=None,
        top_3_factors=[],
        latency_ms=0.0,
        tool_error=NO_PROFILE_SIGNALS,
    )


def credit_assessment_node(
    state: AgentState, signals: dict, delta_features: dict | None = None, tracer: RunTracer | None = None
) -> AgentState:
    if not signals:
        # Nothing to score. Calling the scoring API with an empty body can only fail (and can wake a sleeping Space for
        # nothing), so skip the call and let the escalate node say what is actually missing.
        if tracer:
            tracer.log_step("credit_assessment", decision="no profile signals supplied; scoring call skipped", tool_error=NO_PROFILE_SIGNALS)
        return {**state, "credit_assessment": _no_signals_result(), "risk_trend": None, "sufficient": True}

    credit_result = assess_credit_profile(signals)
    risk_trend_result = assess_risk_trend(delta_features) if delta_features else None

    if tracer:
        tracer.log_step(
            "credit_assessment",
            decision="called assess_credit_profile" + (" + assess_risk_trend" if delta_features else ""),
            tool_error=credit_result.tool_error,
        )

    return {
        **state,
        "credit_assessment": credit_result,
        "risk_trend": risk_trend_result,
        "sufficient": True,  # no retrieval loop on this path
    }
