"""The LangGraph state machine — wires route/retrieve/credit_assessment/generate
into the agentic loop from kickoff_prompt.md.

    Query -> Router -> [credit_assessment -(tool succeeded)-> Generate
                                           -(tool_error)-----> escalate]
                     -> [Retrieve -> Sufficiency-Check -(insufficient)-> Retrieve]
                                                        -(sufficient)--> Generate
                     -> [off_topic -> escalate, no LLM call]
"""
from __future__ import annotations

from langgraph.graph import END, StateGraph

from agent.nodes.aa import aa_consent_node, aa_fetch_node, aa_pending_node, error_message as aa_error_message
from agent.nodes.credit_assessment import NO_PROFILE_SIGNALS, credit_assessment_node
from agent.nodes.generate import LLMProvider, generate_node
from agent.nodes.retrieve import retrieve_node
from agent.nodes.route import route_node
from agent.state import MAX_LOOP_ITERATIONS, AgentState
from observability.tracing import RunTracer


_DEFAULT_ESCALATION_MESSAGE = {
    "en": "I don't have a confident, verified answer to that. Let me connect you with a human coach.",
    "hi": "मेरे पास इसका भरोसेमंद, सत्यापित जवाब नहीं है। मैं आपको एक इंसान कोच से जोड़ती हूं।",
    "kn": "ಇದಕ್ಕೆ ನನ್ನ ಬಳಿ ಖಚಿತ, ಪರಿಶೀಲಿತ ಉತ್ತರ ಇಲ್ಲ. ನಾನು ನಿಮ್ಮನ್ನು ಮಾನವ ಕೋಚ್‌ಗೆ ಸಂಪರ್ಕಿಸುತ್ತೇನೆ.",
}
_TOOL_ERROR_ESCALATION_MESSAGE = {
    "en": (
        "I'm unable to reach FinBuddy's scoring system right now, so I can't give you a "
        "verified assessment. Please try again shortly, or a human coach can help directly."
    ),
    "hi": (
        "मैं अभी FinBuddy के स्कोरिंग सिस्टम से जुड़ नहीं पा रही, इसलिए एक सत्यापित मूल्यांकन नहीं दे सकती। "
        "कृपया थोड़ी देर बाद फिर कोशिश करें, या सीधे एक इंसान कोच से मदद लें।"
    ),
    "kn": (
        "ಈಗ ನಾನು FinBuddy ಸ್ಕೋರಿಂಗ್ ವ್ಯವಸ್ಥೆಯನ್ನು ತಲುಪಲು ಸಾಧ್ಯವಾಗುತ್ತಿಲ್ಲ, ಆದ್ದರಿಂದ ಪರಿಶೀಲಿತ ಮೌಲ್ಯಮಾಪನ ನೀಡಲಾಗುವುದಿಲ್ಲ. "
        "ದಯವಿಟ್ಟು ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ, ಅಥವಾ ನೇರವಾಗಿ ಮಾನವ ಕೋಚ್ ಸಹಾಯ ಪಡೆಯಿರಿ."
    ),
}


# A credit question that arrives with no profile numbers (for example typed into the chat box, where the console sends none).
# Fixed text, never LLM-generated. The hi wording has not been reviewed by a native speaker; kn falls back to English,
# as elsewhere in this project.
_NEEDS_PROFILE_MESSAGE = {
    "en": (
        "To check your credit profile I need your numbers: monthly income, how regular it is, how many payments you make, "
        "and a few more. Please pick a profile or fill in the form, then ask again. A human coach can also help directly."
    ),
    "hi": (
        "आपकी क्रेडिट प्रोफ़ाइल जाँचने के लिए मुझे आपके आंकड़े चाहिए: मासिक आय, वह कितनी नियमित है, कितने भुगतान आप करते हैं, "
        "और कुछ और। कृपया कोई प्रोफ़ाइल चुनें या फ़ॉर्म भरें, फिर दोबारा पूछें। कोई इंसान कोच भी सीधे मदद कर सकता है।"
    ),
}


def _escalate_node(state: AgentState, tracer: RunTracer | None = None) -> AgentState:
    """No LLM call at all on this path — cheaper and faster, exactly as
    kickoff_prompt.md's production-FinBuddy example demonstrates (2s vs 9s), and
    it means a failed tool call is never narrated by an LLM as if it were data.
    """
    language = state.get("response_language") or "en"
    credit_assessment = state.get("credit_assessment")
    failure_reason = state.get("failure_reason")  # only the missing-profile case sets one here; other causes keep today's value
    if state.get("aa_error"):
        message = aa_error_message(language)
        reason = f"account aggregator path failed: {state['aa_error']}"
    elif credit_assessment is not None and credit_assessment.tool_error == NO_PROFILE_SIGNALS:
        message = _NEEDS_PROFILE_MESSAGE.get(language, _NEEDS_PROFILE_MESSAGE["en"])
        reason = "credit question without profile signals"
        failure_reason = "missing_profile_signals"
    elif credit_assessment is not None and credit_assessment.tool_error:
        message = _TOOL_ERROR_ESCALATION_MESSAGE.get(language, _TOOL_ERROR_ESCALATION_MESSAGE["en"])
        reason = f"credit-assessment tool failed: {credit_assessment.tool_error}"
    else:
        message = _DEFAULT_ESCALATION_MESSAGE.get(language, _DEFAULT_ESCALATION_MESSAGE["en"])
        reason = "off-topic or insufficiently-grounded query"

    if tracer:
        tracer.log_step("escalate", decision=reason, routed_to_human_without_llm_call=True)

    return {
        **state,
        "answer": message,
        "sources": [],
        "confidence": 0.0,
        "escalate_to_human": True,
        "failure_reason": failure_reason,
    }


def _route_decision(state: AgentState) -> str:
    if state["route"] == "credit_assessment" and state.get("aa_mode"):
        return "aa_consent"  # live Account Aggregator data: consent first, never a score from data we did not get
    return {"policy": "retrieve", "credit_assessment": "credit_assessment", "off_topic": "escalate"}[
        state["route"]
    ]


def _after_consent(state: AgentState) -> str:
    status = state.get("consent_status")
    if status == "ACTIVE":
        return "aa_fetch"
    if status == "PENDING":
        return "aa_pending"
    return "escalate"  # rejected, revoked, expired, not configured, gateway error


def _after_fetch(state: AgentState) -> str:
    return "escalate" if state.get("aa_error") else "credit_assessment"


def _should_continue_retrieval(state: AgentState) -> str:
    if state.get("sufficient"):
        return "generate"
    if state.get("loop_count", 0) >= MAX_LOOP_ITERATIONS:
        # Cap hit without sufficiency — escalate rather than loop forever or
        # generate ungrounded (per kickoff_prompt.md's guardrail table).
        return "escalate"
    return "retrieve"


def _should_generate_from_credit_assessment(state: AgentState) -> str:
    """Bug found via Session 18's "wrong information" / decision-support-not-
    autonomous-decision-maker guardrail theme: without this check, a failed
    assess_credit_profile call still had credit_assessment_node mark the state
    "sufficient" and flow straight to Generate — which would then explain the
    tool's fallback zero-data (credit_score=0, approved=False) as if it were a
    real assessment. A tool failure must escalate, not be narrated as a result.
    """
    credit_assessment = state.get("credit_assessment")
    if credit_assessment is not None and credit_assessment.tool_error:
        return "escalate"
    return "generate"


def build_graph(tracer: RunTracer | None = None, provider: LLMProvider | None = None, aa_client=None, consent_store=None):
    """provider is injectable (defaults to Claude inside generate_node when
    None) so callers can substitute HuggingFaceProvider/OllamaProvider without
    monkeypatching — needed for real end-to-end verification while Claude API
    billing is unresolved, and matches kickoff_prompt.md's LLM-agnostic design.
    """
    graph = StateGraph(AgentState)

    graph.add_node("route", lambda s: route_node(s, tracer))
    graph.add_node("retrieve", lambda s: retrieve_node(s, tracer))
    graph.add_node(
        "credit_assessment",
        lambda s: credit_assessment_node(
            s, signals=s.get("credit_signals", {}), delta_features=s.get("risk_trend_delta_features"), tracer=tracer
        ),
    )
    graph.add_node("generate", lambda s: generate_node(s, provider=provider, tracer=tracer))
    graph.add_node("escalate", lambda s: _escalate_node(s, tracer))
    graph.add_node("aa_consent", lambda s: aa_consent_node(s, client=aa_client, store=consent_store, tracer=tracer))
    graph.add_node("aa_fetch", lambda s: aa_fetch_node(s, client=aa_client, tracer=tracer))
    graph.add_node("aa_pending", lambda s: aa_pending_node(s, tracer))

    graph.set_entry_point("route")
    graph.add_conditional_edges(
        "route",
        _route_decision,
        {"retrieve": "retrieve", "credit_assessment": "credit_assessment", "escalate": "escalate", "aa_consent": "aa_consent"},
    )
    graph.add_conditional_edges(
        "aa_consent", _after_consent, {"aa_fetch": "aa_fetch", "aa_pending": "aa_pending", "escalate": "escalate"}
    )
    graph.add_conditional_edges("aa_fetch", _after_fetch, {"credit_assessment": "credit_assessment", "escalate": "escalate"})
    graph.add_conditional_edges(
        "retrieve", _should_continue_retrieval, {"retrieve": "retrieve", "generate": "generate", "escalate": "escalate"}
    )
    graph.add_conditional_edges(
        "credit_assessment", _should_generate_from_credit_assessment, {"generate": "generate", "escalate": "escalate"}
    )
    graph.add_edge("generate", END)
    graph.add_edge("escalate", END)
    graph.add_edge("aa_pending", END)

    return graph.compile()
