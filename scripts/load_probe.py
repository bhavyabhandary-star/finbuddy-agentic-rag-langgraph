"""A light, honest concurrency probe for the agent API (standard library only).

    python scripts/load_probe.py --base https://bhavyabhandary-finbuddy-langgraph-agent.hf.space --n 24 --concurrency 8

What it measures: latency and errors of the HTTP layer, the router and the response cache under concurrent callers.
The request mix is chosen so that NO request calls the language model:
  * half are one policy question that is cached after a warm-up request (served from the TTL cache), and
  * half are distinct off-topic questions (router only, then a fixed hand-off with no LLM call).

What it deliberately does NOT measure: the retrieval + LLM path. A single client is limited to 30 requests a minute by
api/security.py, and every fresh policy or credit answer spends language-model quota, so that path is not load-tested here
and the result must never be described as a throughput or capacity figure for it.

--n is capped at 28 so one run stays inside the per-client rate limit (30 per minute) with the warm-up request.
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

CACHED_POLICY_QUERY = "What is the cap on Default Loss Guarantee cover for a loan?"
OFF_TOPIC = [
    "What is the weather today?", "Who won the cricket match yesterday?", "Tell me a joke.", "What is the capital of France?",
    "Recommend a good movie.", "How do I bake a cake?", "What is the price of petrol?", "Translate hello into Spanish.",
    "How tall is Mount Everest?", "Suggest a name for my dog.", "What time is it in Tokyo?", "Explain how a bicycle works.",
    "Which planet is the largest?", "Write me a poem about rain.", "How do I learn the guitar?", "What is a good workout?",
]


def post(base: str, query: str, session: str, timeout: float = 120.0) -> tuple[int, float, dict | None]:
    body = json.dumps({"query": query, "session_id": session, "response_language": "en"}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/agent/run", data=body, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
            return resp.status, time.perf_counter() - started, data
    except urllib.error.HTTPError as exc:
        return exc.code, time.perf_counter() - started, None
    except Exception:  # noqa: BLE001 -- a timeout or connection error is a result, not a crash
        return 0, time.perf_counter() - started, None


def pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(round(p / 100 * (len(ordered) - 1)))))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    n = min(args.n, 28)

    warm_status, warm_s, warm = post(args.base, CACHED_POLICY_QUERY, "probe-warm")
    print(f"warm-up (not counted): status {warm_status}, {warm_s:.2f}s, cache_hit={warm and warm.get('cache_hit')}")

    jobs = []
    for i in range(n):
        if i % 2 == 0:
            jobs.append(("cached_policy", CACHED_POLICY_QUERY))
        else:
            jobs.append(("off_topic", OFF_TOPIC[(i // 2) % len(OFF_TOPIC)]))

    results: list[tuple[str, int, float, dict | None]] = []
    lock = threading.Lock()

    def run(job: tuple[str, str], idx: int) -> None:
        kind, query = job
        status, seconds, data = post(args.base, query, f"probe-{idx}")
        with lock:
            results.append((kind, status, seconds, data))

    wall_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for idx, job in enumerate(jobs):
            pool.submit(run, job, idx)
    wall = time.perf_counter() - wall_start

    ok = [r for r in results if r[1] == 200]
    errors = [r for r in results if r[1] != 200]
    lat = [r[2] for r in ok]
    print(f"\nrequests: {len(results)}  concurrency: {args.concurrency}  wall: {wall:.2f}s  throughput: {len(results)/wall:.1f} req/s")
    print(f"ok: {len(ok)}  errors: {len(errors)}  (statuses: {sorted({r[1] for r in errors}) or 'none'})")
    if lat:
        print(f"latency all   p50 {pct(lat,50)*1000:.0f} ms  p95 {pct(lat,95)*1000:.0f} ms  max {max(lat)*1000:.0f} ms  mean {statistics.mean(lat)*1000:.0f} ms")
    for kind in ("cached_policy", "off_topic"):
        k = [r[2] for r in ok if r[0] == kind]
        if k:
            hits = sum(1 for r in ok if r[0] == kind and r[3] and r[3].get("cache_hit"))
            print(f"  {kind:14s} n={len(k):2d}  p50 {pct(k,50)*1000:.0f} ms  p95 {pct(k,95)*1000:.0f} ms  max {max(k)*1000:.0f} ms  cache_hits={hits}")
    routes = {}
    for r in ok:
        if r[3]:
            routes[r[3].get("route")] = routes.get(r[3].get("route"), 0) + 1
    print("routes seen:", routes)


if __name__ == "__main__":
    main()
