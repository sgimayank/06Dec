# EXP-006 — code & data sources

| Artifact | Path |
|---|---|
| Binary gate + cascade probe | `../../../experiments_ongoing/minirocket_visual_probe/binary_gate_probe.py` |
| Gate representation comparison | `../../../experiments_ongoing/minirocket_visual_probe/binary_gate_variants.py` |
| Shared MiniRocket probe utilities | `../../../experiments_ongoing/minirocket_visual_probe/minirocket_visual_probe.py` |
| Resize/control helpers | `../../../experiments_ongoing/minirocket_visual_probe/controls_minirocket.py` |
| Result JSONs | `../results/binary_gate_results.json`, `../results/binary_gate_variants.json` |
| Input archive | R2 `meld/SWE_meld_mediapipe_faceexpr_v1.tar` |
| Labels | R2 `meld/derived/labels/realigned_train_sent_emo.csv`, `realigned_dev_sent_emo.csv` |

Colab session: `mini-rocket-probe` (CPU). The processed entries cache was the
one created for EXP-005 at `/content/minirocket_visual_probe/entries_full.pkl`.
