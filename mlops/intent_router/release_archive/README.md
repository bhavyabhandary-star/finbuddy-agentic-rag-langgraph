# Router release archive

`registry_store/` is gitignored on purpose (CI trains a throwaway router into it), which meant the real, signed-off router
lived only on the developer's machine and was bundled into the Hugging Face Space snapshot from there. This folder fixes
that: a copy of each signed-off production router, with its metrics, its sign-off record and a SHA-256 manifest.

Nothing in the running code reads this folder. It is a record and a restore source. `tests/test_release_archive.py`
fails the build if any archived file no longer matches `MANIFEST.json`.

## Current production router

`20261027T083951` (see `MANIFEST.json` for the hashes). Governance result when it was promoted: blind set 73.3% to
80.0%, off-topic recall 66% to 91% (`docs/robustness_checklist.md`).

## Restore it as the production router (for example on a new machine)

```bash
mkdir -p mlops/intent_router/registry_store/production/20261027T083951
cp mlops/intent_router/release_archive/20261027T083951/* mlops/intent_router/registry_store/production/20261027T083951/
sha256sum mlops/intent_router/registry_store/production/20261027T083951/intent_router.joblib   # must match MANIFEST.json
```

## When you promote a new router

1. `promote_to_production(...)` as usual (needs a named human sign-off).
2. Copy the new `registry_store/production/<version>/` into `release_archive/<version>/`.
3. Regenerate `MANIFEST.json` (version, role, file hashes), and update the line above.
4. Build the deploy snapshot; `scripts/prepare_hf_space_deploy.sh` prints the hash of the router it bundles and warns if
   it is not in this archive.

A joblib file is a pickle: only load archives you trust, and never load one whose hash does not match the manifest.
