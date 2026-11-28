# Load probe results

Tool: `scripts/load_probe.py` (standard library only). Read its docstring first: it is a light probe sized to stay inside the
per-client rate limit (30 requests a minute), and it avoids the language-model path on purpose. It is **not** a capacity test.

## Run of 2026-11-28 against the live Space (snapshot `c953000`, Qwen2.5-72B-Instruct via provider `auto`): valid

Setup: 1 warm-up request, then 24 requests, 8 at a time (12 of one policy question that is in the cache after the warm-up, 12
distinct off-topic questions). No request called the language model.

| What | Result |
|---|---|
| Requests / HTTP errors | 24 / 0 |
| Wall time, throughput | 7.9 s, 3.1 requests per second |
| All requests | p50 731 ms, p95 6,304 ms, max 6,435 ms |
| Cached policy question (12) | 12 of 12 cache hits, p50 711 ms, p95 758 ms |
| Off-topic questions (12) | p50 756 ms, p95 6,304 ms |
| Routes seen | policy 14, off_topic 9, credit_assessment 1 |

Reading it: the HTTP layer, the router and the cache hold up at 8 concurrent callers on the free tier, and a cache hit costs about 0.7 s
end to end (network included). The p95 comes from the 3 of 12 off-topic questions the router sent elsewhere (2 to the policy route,
1 to credit), which then ran retrieval or a credit hand-off instead of the instant off-topic path; this matches the documented router
accuracy (about 80% on unseen queries).

What this does NOT show: capacity of the retrieval + LLM path (not exercised, to protect the model quota and stay under the
30 requests a minute per-client limit), behaviour with many different clients, or behaviour when many identical uncached questions
arrive at once (there is no request coalescing in `ResponseCache`, so they would each call the model).

## Earlier run on 2026-11-27: NOT a valid measurement, kept for the findings it exposed

Setup: 1 warm-up request, then 24 requests, 8 at a time (12 of one policy question that should have been served from the cache,
12 distinct off-topic questions).

| What | Result |
|---|---|
| Warm-up request (Space asleep) | 83 s (cold start), status 200 |
| Requests / errors | 24 / 0 HTTP errors |
| Off-topic questions, p50 | 870 ms (router only, no LLM) |
| Policy question "served from cache" | **0 cache hits**, p50 13.5 s |

Why the run is not a valid cache or latency measurement: **the language-model provider was failing during it.** Every policy
request came back as `failure_reason: llm_unavailable`, and failures are deliberately never cached (`api/main.py`), so no request could
hit the cache. Hugging Face now answers "Model Qwen/Qwen2.5-7B-Instruct is not supported by provider featherless-ai" (checked directly
the same day), so the configured model has no serving provider. The probe did not cause this.

Findings that are valid regardless:
1. **Cold start is long.** The first request after idle took 83 s. Keep the Space warm before any demo (`demo_calls.py warm`, and
   `.github/workflows/keep-warm.yml`).
2. **The router sent 3 of 12 off-topic questions elsewhere** (2 to the policy route, 1 to credit). That is consistent with the documented
   router accuracy (about 80% on unseen queries), and shows why the fail-safe design matters: the two policy misroutes ended in
   a hand-off, not a wrong answer. The misrouted ones also made the off-topic p95 (16 s) and max (27 s) slow, because they went through
   retrieval and the failing LLM, or an empty-body scoring call, instead of the instant off-topic path.
3. **Untested, and worth testing once the LLM works:** whether many concurrent identical policy questions all miss the cache until the
   first one finishes (there is no request coalescing in `ResponseCache`).

Re-run after the LLM provider is fixed:

```bash
python scripts/load_probe.py --base https://bhavyabhandary-finbuddy-langgraph-agent.hf.space --n 24 --concurrency 8
```

Record the new p50 / p95 here, with the date and the provider and model in use.
, kept for the findings it exposed

Setup: 1 warm-up request, then 24 requests, 8 at a time (12 of one policy question that should have been served from the cache,
12 distinct off-topic questions).

| What | Result |
|---|---|
| Warm-up request (Space asleep) | 83 s (cold start), status 200 |
| Requests / errors | 24 / 0 HTTP errors |
| Off-topic questions, p50 | 870 ms (router only, no LLM) |
| Policy question "served from cache" | **0 cache hits**, p50 13.5 s |

Why the run is not a valid cache or latency measurement: **the language-model provider was failing during it.** Every policy
request came back as `failure_reason: llm_unavailable`, and failures are deliberately never cached (`api/main.py`), so no request could
hit the cache. Hugging Face now answers "Model Qwen/Qwen2.5-7B-Instruct is not supported by provider featherless-ai" (checked directly
the same day), so the configured model has no serving provider. The probe did not cause this.

Findings that are valid regardless:
1. **Cold start is long.** The first request after idle took 83 s. Keep the Space warm before any demo (`demo_calls.py warm`, and
   `.github/workflows/keep-warm.yml`).
2. **The router sent 3 of 12 off-topic questions elsewhere** (2 to the policy route, 1 to credit). That is consistent with the documented
   router accuracy (about 80% on unseen queries), and shows why the fail-safe design matters: the two policy misroutes ended in
   a hand-off, not a wrong answer. The misrouted ones also made the off-topic p95 (16 s) and max (27 s) slow, because they went through
   retrieval and the failing LLM, or an empty-body scoring call, instead of the instant off-topic path.
3. **Untested, and worth testing once the LLM works:** whether many concurrent identical policy questions all miss the cache until the
   first one finishes (there is no request coalescing in `ResponseCache`).

Re-run after the LLM provider is fixed:

```bash
python scripts/load_probe.py --base https://bhavyabhandary-finbuddy-langgraph-agent.hf.space --n 24 --concurrency 8
```

Record the new p50 / p95 here, with the date and the provider and model in use.
