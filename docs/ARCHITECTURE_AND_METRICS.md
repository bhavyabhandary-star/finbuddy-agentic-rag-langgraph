# FinBuddy: architecture, capabilities and metrics

Everything here is taken from files in this repository or from the committed artifacts of the production scoring repo
(`finbuddy-project`, read-only). No number is estimated unless it is labelled so. The same figures are served live by
`GET /metrics/model-card` (algorithms, datasets, metrics, gates, evidence labels) and `GET /metrics/summary` (live operational telemetry).

## Evidence labels

| Label | Meaning |
|---|---|
| **measured** | Computed on the stated dataset by the stated method; the command to reproduce it is given |
| **simulated** | Measured, but on **synthetic** data: describes the data generator, not real borrowers or real traffic |
| **estimated** | Derived or assumed, not measured |
| **not measured** | No evidence exists yet; no number is given |

Confidence intervals are 95% Wilson intervals. A figure without a label should not be quoted.

## What FinBuddy is, in one paragraph

An orchestrated LangGraph state machine (8 nodes, fixed edges, conditional branches decided by code) with **exactly one LLM call**
per request. It answers RBI / DPDP policy questions from five PDFs with cited sources, and assesses credit for gig workers from eight
bank-derived signals with a score, plain-language reasons and a hand-off to a person when unsure. It is not multi-agent: the LLM
never chooses tools, plans or routes. Classical ML and code do those parts, so they can be tested and measured.
Positioning: **production-architected, not production-validated** (section 4).

---

## 1. Capability matrix

| Capability | What it does | Where (agent repo unless stated) | Test or evidence |
|---|---|---|---|
| State machine | Routes a request through route, retrieve, credit_assessment, generate, escalate, and the three Account Aggregator nodes | `agent/graph.py`, `agent/state.py`, `docs/langgraph_state_machine.md` | `tests/test_agent_graph.py` |
| Intent routing | TF-IDF + Logistic Regression picks policy / credit_assessment / off_topic; off-topic ends with no LLM call | `agent/nodes/route.py`, `mlops/intent_router/` | `eval/evaluate_agent.py --gate` |
| Corpus ingestion | PDFs to markdown, paragraph chunks, embeddings, Chroma index | `ingestion/pdf_ingest.py`, `chunking.py`, `build_corpus.py`, `vector_store.py` | collection count 1,021 |
| Hybrid retrieval + re-rank | Dense + BM25 blend, cross-encoder re-score, sufficiency threshold 0.5, loop capped at 3 | `agent/nodes/retrieve.py`, `tools/rag_tools.py` | `tests/test_agent_graph.py`, `tests/test_tools.py`, `eval/retrieval_eval.py` |
| Credit scoring tool | Calls the production scoring API: score, probability, anomaly flag, top-3 factors, fairness-adjusted approve rule | `agent/nodes/credit_assessment.py`, `tools/credit_tools.py`; production repo `scoring_service/` | `tests/test_tools.py` |
| Generation | One LLM call, versioned prompt, structured JSON, one retry per failure class | `agent/nodes/generate.py`, `prompts/generate_system/v2.txt`, `prompts/generate_retry_*/` | `tests/test_generate_*.py`, `tests/test_prompts.py` |
| Decision validation | The model proposes approved / not_approved / review; code refuses an approval on a flagged or not-approved profile; one retry, then fail closed to review | `agent/nodes/generate.py::_decision_problem` | `tests/test_review_decision.py`, `eval/decision_eval.py` |
| Grounding check | Every figure and unit must be in the retrieved text; at least 40% content-word overlap (English policy answers; lowered from 50% on 2026-11-29) | `guardrails/grounding.py` | `tests/test_guardrails.py`, `eval/judge_eval.py` |
| PII redaction | Removes PAN, mobile and similar from the question before anything else sees it, and from traces | `guardrails/input_guardrails.py`, `observability/tracing.py` | `tests/test_guardrails.py`, `tests/test_robustness_units.py` |
| Prompt-injection cleanup | Neutralises instruction-like markers in retrieved text | `guardrails/input_guardrails.py::sanitize_with_flags` | `tests/test_guardrails.py` |
| Output script / JSON validation | JSON shape; correct script for Hindi / Kannada; Kannada is an unconditional fixed fallback | `guardrails/output_guardrails.py`, `agent/nodes/generate.py` | `tests/test_generate_node_unit.py` |
| Account Aggregator flow | Consent, fetch, normalise to 8 signals, discard raw payload; handle stored as a hash | `agent/nodes/aa.py`, `ingestion/setu_feed.py` | `tests/test_aa_flow.py`, `tests/test_setu_feed.py` |
| API | Validation, rate limit (30/min/client), optional `X-API-Key`, response cache (6 h; failures never cached), CORS `*` | `api/main.py`, `config/settings.py` | `tests/test_api_robustness.py` |
| Tracing | One JSON-lines file per run, one line per step, PII-redacted | `observability/tracing.py` | `tests/test_robustness_units.py` |
| Per-route telemetry and cost | Requests, escalation rate, cache-hit rate, p50 / p95, tokens, cost per query (configurable price) | `observability/metrics.py`; `GET /metrics`, `GET /metrics/summary` | `tests/test_metrics_model_card_review.py` |
| Model card | Algorithm, dataset, metrics, CIs, gates and evidence label per model; router evaluation recomputed from the committed sets; read-only | `observability/model_card.py`; `GET /metrics/model-card`; `mlops/model_card/scoring_models_snapshot.json` (refresh: `scripts/refresh_model_card_snapshot.py`) | `tests/test_metrics_model_card_review.py` |
| Review queue and audit | Runs that ended in review or a hand-off, with a reason code, for a person to approve / reject / re-label | `observability/review_queue.py`; `GET /agent/review-queue`; `POST /agent/feedback` (`api/feedback.py`) | `tests/test_metrics_model_card_review.py` |
| Feedback loop | Human verdicts written to `feedback/feedback.jsonl`; nothing trains on them until a human sets `reviewed` | `api/feedback.py` | `tests/test_eval_integrity.py` (leakage) |
| Console | Assistant tab, AI Metrics & Cost tab, Review Queue & Audit tab | `ui/finbuddy_console.html` | browser check (no automated test) |
| Router MLOps | MLflow tracking; staging / production / archived registry with mandatory `signed_off_by`; release archive with hashes | `mlops/intent_router/train.py`, `registry.py`, `train_and_promote.py`, `release_archive/` | `tests/test_release_archive.py` |
| Drift monitoring | Router low-confidence share and misroute rate, amber and red tiers | `mlops/intent_router/drift_monitor.py` | `tests/test_robustness_units.py` |
| CI gate | Tests, then retrain-and-promote, then the evaluation gate (dev and blind at least 75%, per-route recall at least 60%) | `.github/workflows/ci.yml`, `eval/evaluate_agent.py` | CI on every push |
| Leakage test | Fails on exact or near-duplicate (Jaccard 0.7 or higher) overlap of evaluation queries with training data or reviewed feedback | `tests/test_eval_integrity.py` | CI |
| Real-data readiness gate | Refuses retraining and export until real, consented, outcome-labelled data meets the thresholds | `mlops/real_data/readiness.py`, `export.py`, `docs/real_data_readiness.md` | `tests/test_real_data.py` |
| Deployment | Docker on a Hugging Face Space (agent), a second Space (scoring), console on GitHub Pages, keep-warm workflow | `Dockerfile`, `scripts/prepare_hf_space_deploy.sh`, `.github/workflows/deploy-pages.yml`, `keep-warm.yml` | live `/health` |

Not implemented: multi-agent LLM collaboration, LLM tool selection or planning, token streaming, caller authentication on the open demo, persistent metrics and alerting, long-term memory, automated agent deploy, live Setu on the deployed Space, data versioning.

---

## 2. Scorecard: the nine ML / retrieval components, plus the LLM

"Gate" is the threshold a component must meet before it ships. A dash means none is defined; it is not an omission to hide.

| # | Component | Algorithm | Dataset | Metrics | Gate | Evidence |
|---|---|---|---|---|---|---|
| 1 | Intent Router | TF-IDF (1 to 2 grams) + Logistic Regression, elastic-net, saga, `random_state=42` | 241 hand-written labelled queries (one author). Dev set 66, blind set 30 | Blind **80.0%** (24 of 30, CI 62.7 to 90.5%), macro F1 0.800. Dev 97.0% (64 of 66, CI 89.6 to 99.2%), optimistic. Per-class recall on blind: policy 0.90, credit 0.80, off_topic 0.70 | Accuracy at least 75% on each set; recall at least 60% per route; Jaccard below 0.7 leakage test; human sign-off | measured |
| 2 | Dense embeddings | `all-MiniLM-L6-v2`, Chroma cosine HNSW | 5 RBI / DPDP PDFs, 1,021 paragraph chunks | recall@5 **18/22 (82%)**, recall@1 9/22 (41%) for the full retrieval path, see section 4 | none | measured (22 questions, regex-labelled); precision@k not measured |
| 3 | BM25 | BM25 scoring over the dense top 15 only, blended 0.7 dense + 0.3 BM25 to order the pool; the cross-encoder then re-sorts all 15, so the blend cannot change the returned chunks (`tools/rag_tools.py`) | same corpus | None needed: no effect on the result by construction | none | by construction |
| 4 | Cross-encoder | `cross-encoder/ms-marco-MiniLM-L-6-v2`, sigmoid; the top score is the evidence-sufficiency signal | pairs from the same corpus | Spot check: a true match scored 0.996, irrelevant passages about 0.00003 (`tools/rag_tools.py`); then measured on 44 questions (section 4): conservative, answer-bearing chunks scored 0.0001 to 1.0 | sufficiency at least 0.5 at runtime | measured (small set) |
| 5 | F-001 credit score | XGBoost (200 trees, depth 4, lr 0.08) + isotonic calibration (5-fold); score = 300 + p x 550 | Synthetic, fixed seed; 8,000 train / 2,000 test | AUC **0.8824** (raw 0.8800), Brier **0.1395**. At threshold 0.3288: accuracy 0.7655, precision **0.7046**, recall **0.9151**, F1 0.7962; TN 615, FP 384, FN 85, TP 916 | AUC at least 0.82 (passed) | simulated |
| 6 | F-003 explainability | Tree SHAP (`pred_contribs`); top 3 mapped to fixed templates (`FACTOR_TEMPLATES`) | n/a (explains F-001) | latency about 36 ms; no accuracy metric applies | none | measured (latency only) |
| 7 | F-006 anomaly | Isolation Forest, 200 trees, contamination 0.03 (unsupervised) | Synthetic; 2,000 test rows with 55 injected anomalies | 58 flagged; precision **0.8448**, recall **0.8909** against the injected anomalies | none defined in the spec | simulated |
| 8 | F-012 fairness | Fairlearn ThresholdOptimizer, demographic parity on geography x income band | Synthetic, same split | Parity gap geography 0.6053 to **0.0053**; income band 0.4834 to **0.0225**; gender 0.0822 to **0.1168** (not in the deployed rule). Approval rate 65.0% to 50.8%, accuracy cost about 5%. Equalized-odds gap after: geography 0.2887, income band 0.2693 (open) | Demographic-parity gap at most 0.05; disparate-impact ratio at least 0.8; equalized-odds gap at most 0.05 (**not met**; flagged for human sign-off) | simulated |
| 9 | Risk-Trend | Logistic Regression, L2, 8 window deltas | Synthetic windows; 8,000 / 2,000 | ROC-AUC **0.9813**; at 0.5: precision 0.9821, recall 0.9831, F1 0.9826 (TN 975, FP 18, FN 17, TP 990). Not used by the console | ROC-AUC at least 0.96 (passed) | simulated |
| - | Generator (LLM) | `Qwen/Qwen2.5-72B-Instruct` via Hugging Face provider `auto` (Space variables); code default `claude-sonnet-5`; not fine-tuned; temperature not set; max 512 tokens, 45 s timeout | n/a | Credit decisions **29 of 30** = 96.7% (CI 83.3 to 99.4%): Rajesh 10/10, Meena 10/10, weak profile 9/10 (the miss failed closed to review). RAG faithfulness **0.969** (n = 9, judge Llama-3.1-8B, run 2026-10-25 on the earlier Qwen2.5-7B generator) | validator rules at runtime; no numeric gate | measured |

Sources: router and generator figures are recomputed or read from `eval/`, `docs/decision_eval_results.json`,
`docs/judge_eval_results.json`; the scoring figures are a read-only snapshot of the production repo's artifacts with SHA-256 and commit
(`mlops/model_card/scoring_models_snapshot.json`: f001, f006 and risk_trend at commit 3206336, f012 at 6c8e4a6, classification report at d938370).
Reproduce: `python -m eval.evaluate_agent --gate`, `python -m eval.decision_eval --runs 10`, `python -m eval.judge_eval`, `python -m eval.retrieval_eval`,
`python -m scoring_service.models.evaluate_classification` (production repo).

### What the numbers mean and do not mean
- **Router.** 30 blind questions give a wide interval (about 63 to 91%). The router's top probability is **not** a reliable correctness signal: mean 0.496 when right, 0.432 when wrong on the blind set. Labels were written by one author.
- **Scoring models.** Every figure describes the synthetic generator. AUC is a ranking measure, not accuracy; it says nothing about real borrowers because the labels come from the same generator that made the features. The F-001 operating point at 0.3288 is lenient: about 30% of approvals (384 of 1,300) go to synthetic borrowers who would not repay.
- **Fairness.** The mitigation closes the geography and income-band parity gaps but widens the gender gap (0.082 to 0.117, gender is outside the deployed rule) and leaves equalized odds open; the base repayment rates differ between groups, so demographic parity and equalized odds cannot both be met (Kleinberg et al. 2016; Chouldechova 2017).
- **Decision test.** Three hand-built profiles x 10 runs: a regression check that the validator rules hold, not a lending benchmark. Before a wording fix to the validator it was 28 of 30.
- **Judge evaluation.** Nine questions and an 8B judge: preliminary. Credit explanations were not evaluated for faithfulness. Not re-run on the live 72B model.

### Not measured
Retrieval precision@k (recall@k is measured on 22 questions, see section 4); faithfulness on the live model or at larger n; calibration curve for F-001; confidence intervals for the synthetic-model metrics; any performance on real borrowers; fresh-answer (retrieval + LLM) latency under concurrent load; real LLM cost per query (the dashboard uses a labelled flat assumption of $0.0002 per 1K tokens unless `LLM_PRICE_INPUT_PER_1K` / `LLM_PRICE_OUTPUT_PER_1K` are set); multilingual accuracy (Hindi is rough, Kannada a fixed message, Tamil and Telugu out of scope); reviewer agreement (the queue exists, no reviewer data yet).

### Operational measurements
| Measurement | Result | Label |
|---|---|---|
| Scoring API call (Rajesh), server-side | 55.6 ms (2026-11-28, one call) | measured |
| Load probe 2026-11-28, 24 requests, 8 concurrent, no LLM path | 0 HTTP errors; 3.1 req/s; cached policy answer p50 711 ms, p95 758 ms (12 of 12 hits); off-topic p50 756 ms, p95 6,304 ms | measured; **not a capacity test** (`docs/load_test_results.md`) |
| Cold start after idle | 83 s (2026-11-27) | measured |
| Cost per query | $0.0002 per 1K tokens assumed | **estimated** |

---

## 3. End-to-end trace and audit schema

### The path of one request
```mermaid
flowchart TD
  A["POST /agent/run<br/>query, session_id, optional credit_signals or aa_handle"] --> B["validate, rate limit, PII redact"]
  B -->|"cache hit (policy only, 6 h)"| Z["response"]
  B --> C["route: TF-IDF + LogReg"]
  C -->|"policy"| D["retrieve: dense top 15, BM25 re-weight, cross-encoder"]
  C -->|"credit_assessment"| E["credit_assessment: POST /api/v1/score"]
  C -->|"credit + aa_handle"| F["aa_consent, aa_fetch (or aa_pending)"]
  C -->|"off_topic"| X["escalate (fixed text, no LLM)"]
  F --> E
  D -->|"top score at least 0.5"| G["generate: the one LLM call"]
  D -->|"below 0.5, loop under 3"| D
  D -->|"below 0.5 at loop 3"| X
  E -->|"ok"| G
  E -->|"tool error or no profile"| X
  G --> H["checks: JSON, script, decision validator, grounding"]
  H -->|"pass"| Z
  H -->|"fail after one retry"| X
  X --> Z
```

### A real trace (credit question, 2026-11-28; `traces/<run_id>.jsonl`, one JSON object per line)
```json
{"timestamp": 1795934470.548, "node": "input_guardrail", "decision": "query screened", "session_id": "<uuid>", "pii_redacted": []}
{"timestamp": 1795934470.576, "node": "route", "decision": "classified as 'credit_assessment'", "confidence": 0.4766, "query": "Can I get a loan?"}
{"timestamp": 1795934471.753, "node": "credit_assessment", "decision": "called assess_credit_profile", "tool_error": null}
{"timestamp": 1795934475.737, "node": "decision_check", "decision": "consistent", "llm_decision": "review", "prompt_version": "v2"}
{"timestamp": 1795934475.737, "node": "generate", "decision": "produced structured response", "answer": "...", "confidence": 0.0, "escalate_to_human": true, "llm_decision": "review", "prompt_version": "v2"}
{"node": "run_summary", "steps": 5, "wall_seconds": 5.194, "llm_calls": 1, "input_tokens": 1324, "output_tokens": 61, "tokens_estimated": false, "llm_seconds": 3.98, "estimated_cost_usd": null}
```
Every string a step logs passes through PII redaction first. Policy runs also log `retrieve` (top score, sufficiency, loop count) and `grounding_check` (word overlap, ungrounded numbers). A failed validation logs `decision_check` with `INCONSISTENT: <problem>` and, if the retry also fails, `fail-closed: decision unverified, handed to a person`. `estimated_cost_usd` is null unless token prices are configured.

### API response schema (`POST /agent/run`, `AgentRunResponse` in `api/main.py`)

| Field | Type | Meaning |
|---|---|---|
| `answer` | string | The text shown to the person (LLM-written, or fixed text on a hand-off) |
| `sources` | string[] | Citations from retrieval metadata, never written by the LLM |
| `confidence` | number | 0.0 on any hand-off |
| `escalate_to_human` | boolean | True when a person should take over |
| `disclaimer` | string or null | Fixed text appended by code on credit answers |
| `route`, `route_confidence` | string, number | The router's choice and its top probability (not calibrated) |
| `top_score`, `sufficient`, `loop_count` | number, boolean, int | Retrieval evidence for the policy route |
| `credit_assessment` | object or null | `credit_score`, `calibrated_probability_of_repayment`, `approved`, `fairness_mitigation_applied`, `income_band`, `is_anomalous`, `anomaly_note`, `top_3_factors[{factor, shap_contribution, direction, plain_english, action}]`, `latency_ms`, `tool_error` |
| `decision` | string or null | `approved`, `not_approved` or `review` (credit route only) |
| `run_id` | string | What `POST /agent/feedback` and the review queue refer to |
| `failure_reason` | string or null | Why the answer is a fixed fallback, for example `llm_unavailable`, `ungrounded_answer`, `decision_unverified`, `missing_profile_signals` |
| `guardrail_flags` | string[] | For example `decision_inconsistent`, `ungrounded_answer`, `injection_marker_neutralised` |
| `pii_redacted` | string[] | Kinds removed from the query |
| `cache_hit` | boolean | Served from the 6-hour cache |
| `evidence` | object[] | Policy route: `{source, page, score, text}` for each retrieved passage |
| `grounding` | string or null | `passed`, `rejected` or null |
| `consent_status`, `consent_url`, `consent_id` | string or null | Account Aggregator flow |

### Audit records (all append-only JSON lines, personal data redacted)

**Review-queue item** (`GET /agent/review-queue`, in memory, bounded to 500; `observability/review_queue.py`)

| Field | Meaning |
|---|---|
| `run_id`, `session_id`, `ts` | Identity and time |
| `query` | The redacted question |
| `route`, `route_confidence`, `decision` | What the system did |
| `answer` | Redacted, at most 600 characters |
| `reason_code` | Why it reached review, by precedence: `failure_reason`, `scoring_unreachable`, `anomaly_flagged`, `decision_review`, `off_topic`, `insufficient_evidence`, the first guardrail flag, `model_escalated` |
| `failure_reason`, `guardrail_flags`, `escalated`, `top_score`, `grounding`, `anomaly_flagged`, `credit_score` | Supporting evidence |
| `status` | `pending`, `approved`, `rejected` or `relabelled`; `verdict_ts`, `correct_route` once reviewed |

On the open demo API a caller sees only the items of the `session_id` they pass. Every item (reviewer mode) needs the API key to be configured and sent.

**Feedback record** (`POST /agent/feedback` writes `feedback/feedback.jsonl`, gitignored; `api/feedback.py`)

| Field | Meaning |
|---|---|
| `ts`, `run_id`, `query` | When, which run, the redacted question |
| `rating`, `comment` | Optional thumbs rating and a PII-redacted comment |
| `route_served`, `escalated` | What the system did |
| `route_was_correct`, `correct_route` | The reviewer's route correction (`verdict: relabel` requires `correct_route`, otherwise HTTP 422) |
| `verdict` | `approve`, `reject`, `relabel` or null |
| `reason_code` | The queue's reason code when it came through the Review Queue |
| `reviewed` | Always written `false`: a human must set it before an example can train anything |

**Scoring-service audit line** (production repo `scoring_service/logs/scoring_audit.jsonl`): `timestamp`, `endpoint`, `inputs` (the 8 signals), `outputs` (`credit_score`, `calibrated_probability_of_repayment`, `approved`, `fairness_mitigation_applied`, `income_band`, `is_anomalous`, `anomaly_note`, `top_3_factors`), `latency_ms`.

**Model release record** (`mlops/intent_router/release_archive/<version>/signoff.json`): the mandatory `signed_off_by` and `signed_off_at`; the archive's manifest records the file hashes, and the gate scores at promotion are in the router's registry record.

---

## 4. Limitations, Setu sandbox results, and the real-data readiness gate

### Known limitations (stated, not hidden)
1. **Scoring models are trained on synthetic data.** No result in section 2 for F-001, F-003, F-006, F-012 or Risk-Trend predicts real borrowers.
2. **The router is measured on 30 blind questions** written by its author; its probability is not calibrated.
3. **Retrieval and the sufficiency gate are measured only on a small set.** 22 answerable questions (the answer-bearing chunk is known by a regex proxy) and 22 unanswerable ones, `python -m eval.retrieval_eval`, `docs/retrieval_eval_results.json`: **recall@1 9/22 (41%), recall@3 16/22 (73%), recall@5 18/22 (82%, CI 61 to 93%)**; held-out set B alone: recall@5 7/10 (CI 40 to 89%). The sufficiency gate passed 17 of 22 answerable questions (77%) and wrongly passed 1 of 22 unanswerable ones ("How do I register a company in India?", score 0.982). Three of the 17 passes had no answer-bearing chunk in the top five, and the cross-encoder scored answer-bearing chunks anywhere from 0.0001 to 1.0 on this legal text. Sweeping the threshold (0.5, 0.3, 0.1, 0.05, 0.02) moves the result by one to three questions in either direction, and on the held-out set B the current 0.5 was the best of the five, so the gate was **not changed**: a different threshold would be tuning to noise. In a captured example (checked against the PDF on 2026-11-29), the rule itself (clause 23(i), page 17: DLG cover "shall not exceed five per cent of the total amount disbursed") ranked **third** at 0.2592, and the worked example (Annex II, Illustration 1, page 22: a 2 crore ceiling, 5% of a 40 crore portfolio) ranked second at 0.3255, while rank 1 scored 0.9182 on a definitions chunk (it holds the APR and DLG definitions: on topic, but it does not state the cap). The 0.5 sufficiency gate therefore passed on a chunk that does not answer the question; the answer was still correct because five chunks go to the LLM. A gate that tests only the top score cannot tell an answering chunk from an on-topic one, and no threshold fixes that.
4. **The grounding gate can reject a correct answer.** On 2026-11-29, 1 of 36 fresh answers from the 72B model (12 each of a consent question, the same with PII, and the DLG cap question) was rejected at word overlap 0.483, and five more passed at exactly 0.50, so the threshold was lowered from 0.5 to 0.4. No re-measurement at 0.4 beyond those 36 answers exists, and the check is lexical: it does not catch a wrong claim built from context words. The figure and unit checks are unchanged by this change. The three demo questions are still cached beforehand.
5. **LLM output is not deterministic** (temperature not set); the provider can stop serving a model (this happened on 2026-11-27), so the live model is set by Space variables and re-verified after any change.
6. **Fairness is partial**: gender is outside the deployed mitigation; equalized odds is open and flagged for sign-off.
7. **Operational state is in memory**: metrics, the cache and the review queue are lost on restart and exist per process. There is no alerting.
8. **Open demo API**: no caller authentication unless `FINBUDDY_API_KEY` is set; CORS is `*`; the rate limit is per client.
9. **The free tier sleeps**; the first request after idle took 83 s. A keep-warm workflow and a pre-demo warm-up mitigate this.
10. **Languages**: Hindi is generated and acceptable but rough; Kannada is a fixed message; Tamil and Telugu are out of scope.
11. **Account Aggregator** runs only against Setu's sandbox and only locally: the deployed Space has no Setu credentials, so an `aa_handle` request fails safe to a hand-off.
12. **Normalisation heuristics**: `merchant_diversity` counts distinct narration text and `b2b_ratio` is a keyword match; both were built for sandbox data and are not validated on real transactions.
13. **No load test of the retrieval + LLM path**, and no request coalescing for identical uncached questions.

### Setu sandbox results (measured, `docs/real_data_readiness.md`, 2026-11-02 to 2026-11-05)
- A real consent flow was run through the API, approved by a person in Setu's UAT webview, and data fetched: **4 of 6 shared accounts delivered** (the two `FAILUREXXXXX` test accounts time out by design). The payload was reduced to the 8 signals; the mobile number was absent from the response and every trace. Result of one pull: score 683, flagged unusual.
- **Four valid sandbox profiles** are held (one duplicate rejected). The cached demo profile scores **738, flagged, review**. They are Setu's *mock* bank accounts from one vendor and one phone number: the real protocol, not real behaviour.
- **Distribution shift against the synthetic training data** (`python -m mlops.real_data.shift`): each sandbox profile lies outside the training range on the same 3 of 8 signals.

  | Signal | Sandbox | Synthetic training data |
  |---|---|---|
  | `avg_monthly_income` | 81,938 to 128,420 | maximum 73,157 |
  | `tx_count_30d` | 9 to 13 | minimum 24 |
  | `b2b_ratio` | 0.0 | minimum 0.0009 |
  | `avg_transaction_size` | 23,248 to 28,567 | 99th percentile 1,695 (about 14 to 17x) |

  So the scoring models were never shown inputs like these; their output on them is extrapolation, consistent with the unusual-pattern flag.

### Real-data readiness gate (`python -m mlops.real_data.readiness`; thresholds in `config/settings.py` as `REAL_MIN_*`; a test fails if they are lowered)
Status on 2026-11-02, re-run 2026-11-29: **BLOCKED for all four models.** Nothing was retrained.

| Model | Required before retraining on real data | Held now (production-consented) |
|---|---|---|
| F-001 credit score | 1,000 profiles with an observed repayment outcome, at least 100 in the minority class | 0 labelled, 0 minority |
| F-003 SHAP explainer | Rebuilt with the retrained F-001: same data | blocked by the same gap |
| F-006 anomaly | 500 production-consented profiles (no labels needed) | 0 (4 sandbox profiles are excluded) |
| Risk-Trend | 1,000 users observed in two windows with an observed trend label, at least 100 minority | 0 |

Rationale: with 1,000 labelled profiles and at least 100 minority outcomes, the standard error of the AUC on a held-out 20% split is roughly 0.03, enough to tell a real improvement from noise. Sandbox data is excluded from every threshold, and no outcome can be created: outcomes happen over months.

The path to retraining (from `docs/real_data_readiness.md`): real consented borrowers through a regulated Financial Information User partner (an unlicensed product cannot be one itself); 6 to 12 months of tracked repayment outcomes; the gate reports ELIGIBLE; export the table with `mlops.real_data.export` (it refuses while BLOCKED); retrain in the production repo; the new model must beat the current one on a real held-out set and pass the fairness audit under the same governance as the router.

---

## 5. The reviewer's seven questions

| # | Question | Answer, with evidence |
|---|---|---|
| 1 | What exactly is the feature? | An English-first assistant for gig workers: cited answers to RBI / DPDP policy questions, and an explainable credit assessment from eight bank-derived signals, with a hand-off to a person whenever evidence or confidence is lacking (section 1) |
| 2 | Why this feature? | Gig workers have thin credit files, and an unexplained or invented answer about money causes harm, so every answer is cited or handed off and every credit decision is explained and reviewable |
| 3 | What are the reliability statistics? | Section 2: router 80.0% blind (CI 62.7 to 90.5%, n = 30); decisions 29 of 30; faithfulness 0.969 on n = 9; scoring AUC 0.8824 on synthetic data; unmeasured items listed |
| 4 | ML clustering or supervised learning? | Mostly supervised (router, F-001, Risk-Trend, fairness rule); one unsupervised anomaly detector (Isolation Forest); **no clustering**; retrieval and the LLM use pre-trained models not trained here |
| 5 | Where is it deployed? | Agent and scoring service as Docker Spaces on Hugging Face; console on GitHub Pages; CI on GitHub Actions (section 1, Deployment) |
| 6 | What algorithm is used? | The "Algorithm" column of section 2 |
| 7 | What is the accuracy? | There is no single accuracy: router 80.0% blind, decision rules 96.7% on golden profiles, synthetic AUC 0.8824 (a ranking measure). Real-borrower accuracy is not measured and cannot be until real labelled data exists (section 4) |
