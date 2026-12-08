# EXP-000 — code & doc sources

This experiment is tooling + docs; nothing was copied. Canonical locations:

| Artifact | Original path |
|---|---|
| R2 CLI (`list/upload/download/verify/presign/probe/sha256/delete`) | `cloud_setup/r2_tool.py` |
| Batch uploader (skip-if-size-matches) | `cloud_setup/upload_all.py` |
| Provenance writer (paper/DOI/Drive folder per object) | `cloud_setup/record_provenance.py` |
| Manifest (sha256+bytes+provenance, datasets only) | `cloud_setup/r2_manifest.json` |
| Human doc + Colab restore snippet | `cloud_setup/R2_STORAGE.md` |
| Credentials (gitignored, source of truth) | `cloud_setup/r2_credentials.env` |
| Colab provisioning test scripts/logs | `skills/colab_skills/test_scripts/` |
| Drive→R2 how-to | `skills/google_drive_skills/11_drive_to_r2.md` |
| Colab↔R2 transfer patterns | `skills/colab_skills/12_r2_transfer.md` |
| CLI traps that cost time (WSL/PowerShell/colab) | `KT_exp.md` §8, `skills/colab_skills/13_cli_operations.md` |
