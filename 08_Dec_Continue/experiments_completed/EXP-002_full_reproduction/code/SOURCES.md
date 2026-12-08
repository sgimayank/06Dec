# EXP-002 — code & doc sources

| Artifact | Original path |
|---|---|
| Shared library (metrics, alignment, writers, R2) — **single source of truth** | `exp2_meld/exp2_lib.py` |
| AMB-DSGDN instrumented runner | `exp2_meld/run_amb.py` |
| DiGemo instrumented runner (DDP-preserving) | `exp2_meld/run_digemo.py` |
| Notebook cells (source of truth) | `exp2_meld/cells.py` |
| Generator | `exp2_meld/build.py` → `exp2_amb-meld.{ipynb,py}`, `exp2_digemo-meld.{ipynb,py}` |
| Launchers (Colab, R2 creds via env) | `exp2_meld/launch.sh`, `exec.sh` |
| Self-test (no GPU) | `exp2_meld/_selftest.py` |
| Human doc | `exp2_meld/README.md` |
| Canonical record (numbers, quirks, traps) | `KT_exp.md` §4–§9 |
| Upstream code (cloned, gitignored) | `literature review and code download/{AMB-DSGDN,DiGemo}/code_repo/` |
| Run artifacts | R2 `results/exp2/...` — see `../../cloud/R2_ARTIFACTS.md` |

Rerun (WSL): `cd exp2_meld && wsl -e bash launch.sh exp2_amb-meld.py L4`
Overrides: `EXP2_EPOCHS`, `EXP2_SEEDS`, `EXP2_RUN_TAG`, `EXP2_PULL`.
