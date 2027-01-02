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

## Refreshing the source documents

Check monthly, and whenever the "Corpus freshness" workflow fails. Downloading is manual: RBI's site rejects automated fetching, and a person decides that a file is the official, current text.

1. `python -m ingestion.refresh_corpus status` lists each document and what to replace.
2. On the publisher's own site, download the latest "updated as on" version into `data/raw_pdfs/_inbox/`.
3. `python -m ingestion.refresh_corpus check data/raw_pdfs/_inbox/<file>.pdf` refuses a stamped or unreadable file.
4. `python -m ingestion.refresh_corpus build --add <file>.pdf --retire <old>.pdf` builds a separate index. The live one is untouched. The first run downloads Docling's layout models.
5. `python -m ingestion.refresh_corpus promote --signed-off-by "<name>"` swaps it in and archives the old version.
6. Update the file names and labels in `eval/retrieval_eval.py` and `eval/rag_criteria.py`, run `python -m eval.retrieval_eval`, and compare with the previous results before deploying.
7. When nothing has changed, update `checked_on` in `eval/source_registry.json`.

Passing `check` does not prove a file is the latest version. Only the publisher's site can show that.

## Data handling

Aadhaar, PAN and mobile-number shapes are removed from a question before routing, the model call and the trace.
Account numbers and email addresses are not removed yet. Use made-up details in demonstrations.

## Running the agent eval

`python -m eval.agent_eval_runner` sends every case in `eval/eval_cases.json` through `POST /agent/run` in-process and
checks the steps taken, citations, hand-offs, decisions, removal of private details and latency. It needs `HF_TOKEN`
and the scoring service, and **spends model credit**, so it is not part of CI. Unset `HF_HUB_OFFLINE` first.

- `--category credit --category safety --runs 3` gives pass@k and pass^k for the high-risk cases.
- Results land in `eval_runs/<time>_<model>/`: `results.csv`, `summary.json` and one trace per case. Not committed.
- To score a staged index before promoting it, set `CHROMA_PERSIST_DIR=data/raw_pdfs/_staging/index`. The expected
  document names in the cases, and in `eval/retrieval_eval.py`, must then match the new files.

