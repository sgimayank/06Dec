# EXP-001 — code & doc sources

| Artifact | Original path |
|---|---|
| Notebook cell source of truth | `exp1_smokeTest/cells.py` |
| Generator | `exp1_smokeTest/build.py` → `exp1_smoke.ipynb` + `smoke.py` |
| Last run output | `exp1_smokeTest/exp1_results.json` |
| GPU walk / launch / exec / kill / orphan-release / fetch | `exp1_smokeTest/{try_gpus,launch_bg,run_remote,exec_remote,kill_all,fetch_results}.sh`, `release_orphans.py` |
| Human doc + Colab CLI trap table | `exp1_smokeTest/README.md` |
| Canonical trap list | `KT_exp.md` §8 |
| R2 keys used | `datasets/amb-dsgdn/meld_multimodal_features.pkl`, `datasets/digemo/meld_multi_features.pkl` (see `../../cloud/R2_ARTIFACTS.md`) |
