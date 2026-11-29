"""Snapshot the scoring models' evaluation artifacts from the production repo into this repo, read-only.

    python scripts/refresh_model_card_snapshot.py --production-repo "C:/path/to/finbuddy-project"

F-001, F-003, F-006, F-012 and Risk-Trend are trained and evaluated in the production FinBuddy repo; this agent only calls them. The
numbers in GET /metrics/model-card for those models must therefore be COPIED, never retyped. This script reads the production repo's
own metrics files (and changes nothing there), records the SHA-256 and last git commit of every source file, and writes
mlops/model_card/scoring_models_snapshot.json. Re-run it whenever the production models are retrained (the monthly Risk-Trend
retrain changes risk_trend_metrics.json), then commit the new snapshot.

The snapshot is labelled at every level as measured on SYNTHETIC data: it is the generator's own held-out split, not real borrowers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "mlops" / "model_card" / "scoring_models_snapshot.json"
ART = Path("scoring_service") / "models" / "artifacts"
SOURCES = {
    "f001": ART / "f001_metrics.json",
    "f006": ART / "f006_metrics.json",
    "risk_trend": ART / "risk_trend_metrics.json",
    "f012": ART / "f012_fairness_audit.json",
    # precision / recall / F1 / confusion matrix at the deployed approval threshold (python -m scoring_service.models.evaluate_classification)
    "classification": Path("scoring_service") / "monitoring" / "reports" / "classification_metrics.json",
}
F012_KEYS = ("approval_threshold", "target_approval_rate", "true_base_repayment_rates_by_group", "baseline", "deployed_mitigation",
             "gender_isolated_demo", "gender_on_deployed_model", "recommended_gate_a_interpretation")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def last_commit(repo: Path, rel: Path) -> dict:
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%H|%aI", "--", str(rel)], cwd=repo, capture_output=True, text=True, timeout=15)
        h, d = out.stdout.strip().split("|", 1)
        return {"commit": h, "committed_at": d}
    except Exception:  # noqa: BLE001 -- provenance is best effort
        return {"commit": None, "committed_at": None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--production-repo", required=True)
    repo = Path(ap.parse_args().production_repo)
    data, provenance = {}, {}
    for key, rel in SOURCES.items():
        path = repo / rel
        raw = json.loads(path.read_text(encoding="utf-8"))
        data[key] = {k: raw[k] for k in F012_KEYS if k in raw} if key == "f012" else raw
        provenance[key] = {"source": str(rel).replace("\\", "/"), "sha256": sha256(path), **last_commit(repo, rel)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    snapshot = {
        "snapshot_of": "finbuddy-project (production repo), read-only copy",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_nature": "SYNTHETIC: every figure is measured on the production repo's synthetic data generator, not on real borrowers",
        "provenance": provenance,
        **data,
    }
    OUT.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print("wrote", OUT, "from", {k: v["commit"][:7] if v["commit"] else None for k, v in provenance.items()})


if __name__ == "__main__":
    main()
