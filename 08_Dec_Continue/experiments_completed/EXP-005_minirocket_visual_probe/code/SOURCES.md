# EXP-005 — code & data sources

| Artifact | Path |
|---|---|
| Main pad/truncate MiniRocket probe | `../../../experiments_ongoing/minirocket_visual_probe/minirocket_visual_probe.py` |
| Kernel/padding sensitivity sweep | `../../../experiments_ongoing/minirocket_visual_probe/sweep_minirocket.py` |
| Metadata/speaker/shuffle/resize/truncation controls | `../../../experiments_ongoing/minirocket_visual_probe/controls_minirocket.py` |
| Resize seed-stability probe | `../../../experiments_ongoing/minirocket_visual_probe/stability_resize.py` |
| Colab wrapper that injects R2 credentials without printing them | `../../../experiments_ongoing/minirocket_visual_probe/colab_exec_r2.py` |
| Label-schema inspection helper | `../../../experiments_ongoing/minirocket_visual_probe/inspect_labels.py` |
| Canonical corrected visual archive | R2 `meld/SWE_meld_mediapipe_faceexpr_v1.tar` |
| Labels | R2 `meld/derived/labels/realigned_train_sent_emo.csv`, `realigned_dev_sent_emo.csv` |

The Colab session used was `mini-rocket-probe` (CPU). Scripts are executed with
`colab exec --file` or through `colab_exec_r2.py`; result JSONs are copied into
`../results/` here for persistence.
