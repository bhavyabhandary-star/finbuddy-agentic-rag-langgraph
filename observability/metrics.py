"""Live service metrics, exposed at GET /metrics and (segmented by route) GET /metrics/summary.

In-memory and per-process: they reset on restart and are not aggregated across workers --
the honest scope of an MVP with no metrics backend. They exist so that "is it healthy, and
is the router still seeing the kind of traffic it was trained for" is answerable from the
running service instead of by reading trace files by hand.

What it watches:
* volume, escalation rate, and the breakdown of WHY answers were fixed fallbacks
  (llm_unavailable / invalid_structured_output / ungrounded_answer / internal_error)
* latency p50 / p95 over the last LATENCY_WINDOW requests, cache hit rate
* LLM calls, tokens and (when a price is configured) cost
* router health: confidence distribution drift, plus the misroute rate fed by user feedback
* per route (policy / credit_assessment / off_topic): requests, escalation and cache rates, latency, tokens, a cost per query
  at a flat or configured price, and a LIVE quality signal (grounding pass rate for policy, verified-decision rate for credit)

What a live number is NOT: there is no ground truth in production, so none of this is accuracy. Accuracy figures come from the
held-out and blind evaluation sets and are reported separately by observability/model_card.py.
"""
from __future__ import annotations

import threading
from collections import Counter, deque
from dataclasses import dataclass, field

from config import settings
from mlops.intent_router import drift_monitor

ROUTES = ("policy", "credit_assessment", "off_topic")
UNROUTED = "unrouted"  # a run that failed before the router labelled it (for example an internal error)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return round(ordered[index], 3)


def _pct(numerator: float, denominator: float) -> float | None:
    return round(100.0 * numerator / denominator, 2) if denominator else None


@dataclass
class _RouteStats:
    requests: int = 0
    escalations: int = 0
    cache_hits: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_token_requests: int = 0  # requests whose token counts were an estimate, not provider-reported
    latencies: deque = field(default_factory=lambda: deque(maxlen=settings.LATENCY_WINDOW))
    failures: Counter = field(default_factory=Counter)
    grounding: Counter = field(default_factory=Counter)  # fresh (non-cached) policy answers: passed / rejected
    decisions: Counter = field(default_factory=Counter)  # credit: approved / not_approved / review


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.requests = 0
            self.escalations = 0
            self.cache_hits = 0
            self.pii_redacted_requests = 0
            self.by_route: Counter[str] = Counter()
            self.failures: Counter[str] = Counter()
            self.llm_calls = 0
            self.input_tokens = 0
            self.output_tokens = 0
            self.cost_usd = 0.0
            self.cost_known = True
            self.latencies: deque[float] = deque(maxlen=settings.LATENCY_WINDOW)
            self.route_stats: dict[str, _RouteStats] = {}
            self.escalated_by_reason: Counter[str] = Counter()

    def record_request(
        self,
        *,
        route: str | None,
        route_confidence: float | None,
        escalated: bool,
        failure_reason: str | None,
        cache_hit: bool,
        latency_seconds: float,
        pii_redacted: bool,
        cost_summary: dict | None = None,
        grounding: str | None = None,
        decision: str | None = None,
        reason_code: str | None = None,
    ) -> None:
        with self._lock:
            self.requests += 1
            self.escalations += int(escalated)
            self.cache_hits += int(cache_hit)
            self.pii_redacted_requests += int(pii_redacted)
            if route:
                self.by_route[route] += 1
            if failure_reason:
                self.failures[failure_reason] += 1
            self.latencies.append(latency_seconds)
            if cost_summary:
                self.llm_calls += cost_summary.get("llm_calls", 0)
                self.input_tokens += cost_summary.get("input_tokens", 0)
                self.output_tokens += cost_summary.get("output_tokens", 0)
                if cost_summary.get("estimated_cost_usd") is None:
                    self.cost_known = False if cost_summary.get("llm_calls") else self.cost_known
                else:
                    self.cost_usd += cost_summary["estimated_cost_usd"]

            rs = self.route_stats.setdefault(route or UNROUTED, _RouteStats())
            rs.requests += 1
            rs.escalations += int(escalated)
            rs.cache_hits += int(cache_hit)
            rs.latencies.append(latency_seconds)
            if failure_reason:
                rs.failures[failure_reason] += 1
            if cost_summary:
                rs.llm_calls += cost_summary.get("llm_calls", 0)
                rs.input_tokens += cost_summary.get("input_tokens", 0)
                rs.output_tokens += cost_summary.get("output_tokens", 0)
                rs.estimated_token_requests += int(bool(cost_summary.get("tokens_estimated")))
            if grounding and not cache_hit:
                rs.grounding[grounding] += 1
            if decision:
                rs.decisions[decision] += 1
            if escalated:
                self.escalated_by_reason[reason_code or failure_reason or "unspecified"] += 1
        if route_confidence is not None and not cache_hit:
            drift_monitor.record_route_confidence(route_confidence)

    def snapshot(self) -> dict:
        with self._lock:
            n = self.requests
            latencies = list(self.latencies)
            snap = {
                "requests": n,
                "escalation_rate": round(self.escalations / n, 4) if n else None,
                "cache_hit_rate": round(self.cache_hits / n, 4) if n else None,
                "pii_redacted_requests": self.pii_redacted_requests,
                "by_route": dict(self.by_route),
                "fixed_fallbacks_by_reason": dict(self.failures),
                "latency_seconds": {"p50": _percentile(latencies, 50), "p95": _percentile(latencies, 95), "window": len(latencies)},
                "llm": {
                    "calls": self.llm_calls,
                    "input_tokens": self.input_tokens,
                    "output_tokens": self.output_tokens,
                    "estimated_cost_usd": round(self.cost_usd, 6) if self.cost_known and self.llm_calls else None,
                    "note": "cost is null unless LLM_PRICE_INPUT_PER_1K / LLM_PRICE_OUTPUT_PER_1K are set",
                },
            }
        snap["router_drift"] = drift_monitor.drift_summary()
        return snap

    def route_summary(self) -> dict:
        """Per-route breakdown for the dashboard. Cost per query uses settings.llm_price_for_summary(): the configured
        price if both LLM_PRICE_* variables are set, else a flat assumed rate; `pricing.source` says which."""
        price_in, price_out, price_source = settings.llm_price_for_summary()

        def cost_per_query(stats_requests: int, in_tokens: int, out_tokens: int) -> float | None:
            if not stats_requests:
                return None
            return round((in_tokens / 1000 * price_in + out_tokens / 1000 * price_out) / stats_requests, 8)

        with self._lock:
            routes: dict[str, dict] = {}
            for name in (*ROUTES, UNROUTED):
                rs = self.route_stats.get(name)
                if rs is None:
                    if name == UNROUTED:
                        continue
                    rs = _RouteStats()
                lat_ms = [v * 1000 for v in rs.latencies]
                graded = rs.grounding.get("passed", 0) + rs.grounding.get("rejected", 0)
                decided = sum(rs.decisions.values())
                if name == "policy":
                    quality = {"metric": "grounding_pass_rate_fresh_answers", "value_pct": _pct(rs.grounding.get("passed", 0), graded), "n": graded}
                elif name == "credit_assessment":
                    verified = decided - rs.failures.get("decision_unverified", 0) - rs.failures.get("llm_unavailable", 0)
                    quality = {"metric": "decision_verified_rate", "value_pct": _pct(verified, decided), "n": decided,
                               "decisions": dict(rs.decisions)}
                else:
                    quality = {"metric": None, "value_pct": None, "n": 0}
                routes[name] = {
                    "requests": rs.requests,
                    "escalations": rs.escalations,
                    "escalation_rate_pct": _pct(rs.escalations, rs.requests),
                    "cache_hit_rate_pct": _pct(rs.cache_hits, rs.requests),
                    "latency_ms": {"p50": _percentile(lat_ms, 50), "p95": _percentile(lat_ms, 95), "window": len(lat_ms)},
                    "llm_calls": rs.llm_calls,
                    "avg_input_tokens_per_request": round(rs.input_tokens / rs.requests, 1) if rs.requests else None,
                    "avg_output_tokens_per_request": round(rs.output_tokens / rs.requests, 1) if rs.requests else None,
                    "tokens_estimated_requests": rs.estimated_token_requests,
                    "est_cost_usd_per_query": cost_per_query(rs.requests, rs.input_tokens, rs.output_tokens),
                    "live_quality": quality,
                    "fallbacks_by_reason": dict(rs.failures),
                }
            n = self.requests
            total_cost = (self.input_tokens / 1000 * price_in + self.output_tokens / 1000 * price_out)
            lat_all = [v * 1000 for v in self.latencies]
            kpis = {
                "requests": n,
                "escalation_rate_pct": _pct(self.escalations, n),
                "cache_hit_rate_pct": _pct(self.cache_hits, n),
                "latency_ms": {"p50": _percentile(lat_all, 50), "p95": _percentile(lat_all, 95), "window": len(lat_all)},
                "llm_calls": self.llm_calls,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "est_total_cost_usd": round(total_cost, 6),
                "est_cost_usd_per_query": round(total_cost / n, 8) if n else None,
                "pii_redacted_requests": self.pii_redacted_requests,
            }
            escalated = {
                "count": self.escalations,
                "rate_pct": _pct(self.escalations, n),
                "by_reason": dict(self.escalated_by_reason),
            }
        return {
            "kpis": kpis,
            "routes": routes,
            "escalated": escalated,
            "pricing": {
                "input_per_1k_usd": price_in,
                "output_per_1k_usd": price_out,
                "source": price_source,
                "note": ("flat ASSUMED rate, not a provider price; set LLM_PRICE_INPUT_PER_1K and LLM_PRICE_OUTPUT_PER_1K to replace it"
                         if price_source == "default" else "from LLM_PRICE_INPUT_PER_1K / LLM_PRICE_OUTPUT_PER_1K"),
            },
            "scope": "in-memory, this process only, since the last restart; latency window = last "
                     f"{settings.LATENCY_WINDOW} requests; not accuracy (see /metrics/model-card)",
        }


metrics = Metrics()
