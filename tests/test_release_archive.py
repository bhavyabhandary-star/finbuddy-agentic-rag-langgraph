"""The archived, signed-off router must match its manifest, and must be loadable and sensible.

registry_store/ is gitignored, so without this archive the deployed router was reproducible only from one machine. These
tests make the archive a checked fact: a corrupted or edited file fails the build.
"""
import hashlib
import json
from pathlib import Path

import joblib

ARCHIVE = Path(__file__).resolve().parent.parent / "mlops" / "intent_router" / "release_archive"
MANIFEST = json.loads((ARCHIVE / "MANIFEST.json").read_text(encoding="utf-8"))
VERSION_DIR = ARCHIVE / MANIFEST["version"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_every_archived_file_matches_the_manifest():
    assert MANIFEST["files"], "manifest lists no files"
    for name, meta in MANIFEST["files"].items():
        path = VERSION_DIR / name
        assert path.exists(), f"{name} is in the manifest but missing from the archive"
        assert path.stat().st_size == meta["bytes"], f"{name} size changed"
        assert _sha256(path) == meta["sha256"], f"{name} no longer matches MANIFEST.json"


def test_archive_has_the_signoff_record_and_metrics():
    signoff = json.loads((VERSION_DIR / "signoff.json").read_text(encoding="utf-8"))
    assert signoff["signed_off_by"].strip(), "the archived router has no sign-off name"
    assert signoff["signed_off_at"]
    metrics = json.loads((VERSION_DIR / "metrics.json").read_text(encoding="utf-8"))
    assert "governance_gate" in metrics


def test_archived_router_loads_and_routes_a_clear_query():
    """Loaded only after the hash check above passes (a pickle must never be loaded unverified)."""
    assert _sha256(VERSION_DIR / "intent_router.joblib") == MANIFEST["files"]["intent_router.joblib"]["sha256"]
    model = joblib.load(VERSION_DIR / "intent_router.joblib")
    assert set(model.classes_) == {"policy", "credit_assessment", "off_topic"}
    assert model.predict(["What counts as valid consent under the DPDP Act?"])[0] == "policy"
    assert model.predict(["What is the weather today?"])[0] == "off_topic"
