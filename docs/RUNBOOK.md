# FinBuddy runbook

For the demonstration deployment. This is not a production on-call document: there is no alerting and no named on-call rota.

## What runs where

| Part | Where | Health check |
|---|---|---|
| Console | GitHub Pages (`ui/finbuddy_console.html`) | open the page; the header pill says `live` |
| Agent API | HuggingFace Space | `https://bhavyabhandary-finbuddy-langgraph-agent.hf.space/health` |
| Scoring API | HuggingFace Space (separate, sleeps separately) | `https://bhavyabhandary-finbuddy-scoring.hf.space/health` |

## Before a demonstration (10 to 30 minutes ahead)

1. Open both health links. A sleeping Space can take about a minute to answer the first time.
2. Run one credit assessment and one policy question in the console.
3. Live metrics and the review queue are held in memory. They reset when the agent Space restarts.

## Symptoms and first actions

| Symptom | Likely cause | Action |
|---|---|---|
| Pill says `offline`, or the first request times out | Space asleep or restarting | Wait a minute and reload |
| Score fails, chat still answers | Scoring Space asleep or down | Open its health link, then retry |
| Policy answers come back as a fixed "language model unavailable" hand-off | Model provider outage or model withdrawn | Check the provider; set `HF_MODEL` / `HF_PROVIDER` in the agent Space settings to a tested model, restart, re-run a question |
| Many hand-offs on questions that used to be answered | Retrieval or grounding change | Check the last commits; compare with `docs/retrieval_eval_results.json` |
| HTTP 429 | Rate limit | Wait for the `Retry-After` time |

## Rolling back

* **Console:** `git revert <commit>` and push to `master`. GitHub Pages redeploys on its own.
* **Agent API:** check out the last good commit, run `scripts/prepare_hf_space_deploy.sh`, and run the push command it prints.
  Keep unrelated files out of the project folder first: the script copies the working tree.
* **Intent router:** earlier releases and their sign-off records are in `mlops/intent_router/release_archive/`.

A rollback drill has not been carried out yet.

## Data handling

Aadhaar, PAN and mobile-number shapes are removed from a question before routing, the model call and the trace.
Account numbers and email addresses are not removed yet. Use made-up details in demonstrations.
