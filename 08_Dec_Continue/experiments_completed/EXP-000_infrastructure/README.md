# EXP-000 — Infrastructure & data staging

**Status**: completed
**Dates**: 2026-12-06
**PhD objective(s)**: enabling infrastructure for all objectives
**Hardware**: local Windows/WSL + Colab CLI + Cloudflare R2 + Modal (smoke only)

## Why

Every model experiment needs (a) the author-distributed feature pickles, which
live only on Google Drive and are absent from all author repos, and (b)
repeatable GPU access. This experiment staged both: datasets on R2 with
hashes+provenance, and a validated Colab provisioning path.

## How

- Six pickles downloaded from the papers' Google Drive folders, uploaded to
  R2 `datasets/<source>/` via `cloud_setup/r2_tool.py` / `upload_all.py`
  (16 MB multipart parts, 4 threads).
- `record_provenance.py` wrote paper/DOI/repo/Drive-folder provenance into
  `r2_manifest.json`.
- Colab provisioning smoke: 4 parallel sessions (2× L4, 2× T4) running a
  10k×10k torch matmul (`skills/colab_skills/test_scripts/`).

## Outcome

All six objects verified (size + SHA-256); `r2_tool.py verify` reports
6 ok / 0 mismatch. Colab L4 allocated twice, T4 once (one T4 attempt died to
kernel connection loss — capacity flakiness, not config).

## Results (detail)

See `results/RESULTS.md` — object table with bytes/SHA-256, throughput
measurements, and the parallel-GPU provisioning table.

## Interpretation

The data-acquisition layer is done and trustworthy: any future run can pull
byte-identical inputs from R2. The measured 3.78 MB/s sustained upload rate
and the Colab capacity quirks (A100 refused, L4 reliable) are operational
facts recorded for scheduling decisions.

## Artifacts

| What | Where |
|---|---|
| Manifest + provenance | `../cloud_setup/r2_manifest.json`, `record_provenance.py` |
| R2 docs/commands | `../cloud_setup/R2_STORAGE.md`, `r2_tool.py`, `upload_all.py` |
| Full object inventory (incl. results/ + meld/) | `../../cloud/R2_ARTIFACTS.md` |
| Provisioning logs | `../../skills/colab_skills/test_scripts/*.log` |

## Caveats

- `r2_manifest.json` covers only `datasets/`; `results/` and `meld/` objects
  are verified by upload-time head checks, not the manifest.
- Credentials transmitted in plaintext 2026-12-06, recorded compromised,
  rotation deferred (see `../../strategy/DECISIONS.md`).
