# EXP-003 — code & doc sources

| Artifact | Original path |
|---|---|
| Expert model + dataset + two-phase runner | `exp3_views/views_lib.py`, `exp3_views/run_experts.py` |
| All analyses (`posthoc`, `dialogue`, `pareto`, `gate`) | `exp3_views/analyze.py` |
| Shared metrics/writers/R2 (imported from exp2) | `exp2_meld/exp2_lib.py` |
| Notebook bundler for Colab (`colab run` single-file) | `exp3_views/build.py` → `exp3_experts.py` |
| Launchers (built, self-tested, never run on live GPU) | `exp3_views/launch.sh`, `exec.sh` |
| CPU self-test (synthetic pickle, ~60 s) | `exp3_views/_selftest.py` |
| Reported run outputs (gitignored) | `exp3_views/runs/cpu/` — `summary.json`, `meta.json`, per-expert dirs, `valid_probs.npz`, `test_probs.npz` |
| Per-analysis write-ups | `exp3_views/analysis_{posthoc,dialogue,gate,pareto,ensemble}.md` |
| Canonical narrative | `exp3_views/RESULTS.md`, `KT_exp.md` §12 |
| Input data | `exp3_views/data/meld.pkl` (AMB MELD pickle, sha256-verified vs manifest) or R2 `datasets/amb-dsgdn/meld_multimodal_features.pkl`; reference labels `exp2_meld/results/amb20/full/probs.npz` |

Rerun (CPU):
```bash
cd exp3_views
python run_experts.py --data data/meld.pkl --outdir runs/cpu --phase all \
  --experts text,audio,visual,concat --select-epochs 10 \
  --lr-grid 0.001,0.0003 --epochs 20 --workers 0 \
  --reference-labels ../exp2_meld/results/amb20/full/probs.npz --device cpu
python analyze.py posthoc && python analyze.py dialogue \
  && python analyze.py pareto && python analyze.py gate
```
