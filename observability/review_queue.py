"""Review queue and audit view: every run that ended in "review" or a hand-off to a person.

Why it exists: the agent fails closed (a flagged credit profile, an ungrounded answer, a tool outage, an off-topic question all end
in a hand-off), but until now nothing showed a human WHICH runs those were or why. This keeps the most recent REVIEW_QUEUE_LIMIT of
them, with a reason code, so a reviewer can look at the original output and record a verdict. The verdict goes through the existing
POST /agent/feedback path (api/feedback.py): it is stored with `reviewed: false` and never trains anything until a human flips
that flag, exactly as for any other feedback.

Scope, said plainly:
* In memory and per process: empties on restart, like RecentRuns and the metrics.
* Privacy: items hold the PII-redacted query and the (redacted) answer, never raw input. Even so, other people's questions are not
  something an open demo API should list, so api/main.py shows a caller only the items of their OWN session unless the API key
  is configured and sent (reviewer mode).
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from typing import Any

from config import settings
from guardrails.input_guardrails import redact_pii

VERDICT_STATUS = {"approve": "approved", "reject": "rejected", "relabel": "relabelled"}
_ANSWER_MAX_CHARS = 600


def reason_code(response: Any) -> str:
    """The single most specific reason a run ended in review or a hand-off. Takes an AgentRunResponse (or anything with the
    same attributes). Order matters: a named failure beats a flag, a flag beats a generic cause."""
    if getattr(response, "failure_reason", None):
        return response.failure_reason
    credit = getattr(response, "credit_assessment", None)
    if credit is not None and getattr(credit, "tool_error", None):
        return "scoring_unreachable"
    if credit is not None and getattr(credit, "is_anomalous", False):
        return "anomaly_flagged"
    if getattr(response, "decision", None) == "review":
        return "decision_review"
    if getattr(response, "route", None) == "off_topic":
        return "off_topic"
    if getattr(response, "route", None) == "policy" and getattr(response, "sufficient", None) is False:
        return "insufficient_evidence"
    flags = getattr(response, "guardrail_flags", None) or []
    if flags:
        return flags[0]
    return "model_escalated"


@dataclass
class ReviewItem:
    run_id: str
    session_id: str
    ts: float
    query: str  # already PII-redacted
    route: str | None
    route_confidence: float | None
    decision: str | None
    answer: str  # what the person was shown (redacted); for a fixed fallback this is the fixed message
    reason_code: str
    failure_reason: str | None
    guardrail_flags: list[str] = field(default_factory=list)
    escalated: bool = True
    top_score: float | None = None
    grounding: str | None = None
    anomaly_flagged: bool = False
    credit_score: int | None = None
    status: str = "pending"  # pending | approved | rejected | relabelled
    verdict_ts: float | None = None
    correct_route: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def wants_review(response: Any) -> bool:
    return bool(getattr(response, "escalate_to_human", False) or getattr(response, "decision", None) == "review")


def item_from_response(response: Any, *, session_id: str, query: str) -> ReviewItem | None:
    """None when the run needs no review. A served-from-cache answer is never reviewable (it was a clean policy answer)."""
    if getattr(response, "cache_hit", False) or not wants_review(response):
        return None
    credit = getattr(response, "credit_assessment", None)
    answer = redact_pii(getattr(response, "answer", "") or "")[0]
    if len(answer) > _ANSWER_MAX_CHARS:
        answer = answer[:_ANSWER_MAX_CHARS].rsplit(" ", 1)[0] + " ..."
    return ReviewItem(
        run_id=response.run_id or "",
        session_id=session_id,
        ts=time.time(),
        query=query,
        route=getattr(response, "route", None),
        route_confidence=getattr(response, "route_confidence", None),
        decision=getattr(response, "decision", None),
        answer=answer,
        reason_code=reason_code(response),
        failure_reason=getattr(response, "failure_reason", None),
        guardrail_flags=list(getattr(response, "guardrail_flags", None) or []),
        escalated=bool(getattr(response, "escalate_to_human", False)),
        top_score=getattr(response, "top_score", None),
        grounding=getattr(response, "grounding", None),
        anomaly_flagged=bool(credit is not None and getattr(credit, "is_anomalous", False)),
        credit_score=getattr(credit, "credit_score", None) if credit is not None and not getattr(credit, "tool_error", None) else None,
    )


class ReviewQueue:
    def __init__(self, limit: int | None = None):
        self._items: OrderedDict[str, ReviewItem] = OrderedDict()
        self._limit = limit if limit is not None else settings.REVIEW_QUEUE_LIMIT
        self._lock = threading.Lock()

    def add(self, item: ReviewItem) -> None:
        if not item.run_id:
            return
        with self._lock:
            self._items[item.run_id] = item
            while len(self._items) > self._limit:
                self._items.popitem(last=False)

    def get(self, run_id: str) -> ReviewItem | None:
        with self._lock:
            return self._items.get(run_id)

    def list(self, *, session_id: str | None = None, status: str | None = None, limit: int = 100) -> list[dict]:
        with self._lock:
            items = list(self._items.values())
        out = [i for i in reversed(items) if (session_id is None or i.session_id == session_id) and (status is None or i.status == status)]
        return [i.to_dict() for i in out[: max(1, limit)]]

    def counts(self, *, session_id: str | None = None) -> dict:
        with self._lock:
            items = [i for i in self._items.values() if session_id is None or i.session_id == session_id]
        by_status = {s: 0 for s in ("pending", "approved", "rejected", "relabelled")}
        by_reason: dict[str, int] = {}
        for i in items:
            by_status[i.status] = by_status.get(i.status, 0) + 1
            by_reason[i.reason_code] = by_reason.get(i.reason_code, 0) + 1
        return {"total": len(items), "by_status": by_status, "by_reason": by_reason}

    def mark(self, run_id: str, verdict: str, correct_route: str | None = None) -> bool:
        """Record a human verdict on an item. Returns False if the run is not in the queue (it need not be: feedback on an
        ordinary run is still accepted by /agent/feedback)."""
        status = VERDICT_STATUS.get(verdict)
        if status is None:
            return False
        with self._lock:
            item = self._items.get(run_id)
            if item is None:
                return False
            item.status = status
            item.verdict_ts = time.time()
            if verdict == "relabel":
                item.correct_route = correct_route
            return True
