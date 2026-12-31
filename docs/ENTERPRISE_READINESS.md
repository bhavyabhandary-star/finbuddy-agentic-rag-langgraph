# Enterprise readiness

FinBuddy is **production-architected, not production-validated**. It is a demonstration: the credit models are trained on
synthetic data and no product, risk, security or data owner has signed it off.

The six gates are adapted from Dr. Rabi Prasad Padhy, *The Enterprise GenAI & Agentic AI Engineering Blueprint*
(Appendix E). The status is our own assessment, not an audit.

| Gate | Status | Evidence in this repository | Needed before production |
|---|---|---|---|
| G1 Data | Partial | Answers cite source documents; `mlops/real_data/readiness.py` blocks retraining without real data | Version and effective date per policy passage, deletion handling, consented real data |
| G2 Quality | Partial | `eval/`, `docs/decision_eval_results.json`, routing accuracy gate in CI | Larger test sets; faithfulness re-measured on the live model |
| G3 Security | Partial | `guardrails/`, `api/security.py`, `tests/test_red_team.py` | User login, fuller redaction, a threat model, independent attack testing |
| G4 Reliability | Partial | Time limits and one retry; fails closed to a person (`agent/nodes/generate.py`) | Automatic backup model, service targets, recovery tests |
| G5 Operations | Open | Live metrics, review queue, `docs/RUNBOOK.md` | Named owner, alerting, a rehearsed rollback, budget limits |
| G6 Approval | Open | None | Product, risk, security and data sign-off |

## Who decides what

| Output | Produced by |
|---|---|
| Credit score and reasons | Scoring model (XGBoost, explained with SHAP) |
| Verdict | The language model proposes; a validator refuses an approval the scoring service did not give or a flagged profile |
| Explanation text | Language model, or a fixed message if it fails |
| Anything under review | A person |

## Known security gaps

Recorded as strict expected failures in `tests/test_red_team.py`:

* Bank account numbers are not redacted.
* Email addresses are not redacted.
* Only a few English injection phrasings are recognised in retrieved text; a question itself is not screened.

Also: the public demonstration API has no user login, there is no human-approval pause in the graph (the service has no
action that changes anything), and there are no durable checkpoints.
