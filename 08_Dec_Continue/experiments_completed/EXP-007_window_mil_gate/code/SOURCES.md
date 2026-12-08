# EXP-007 — code & data sources

| Artifact | Path |
|---|---|
| MIL experiment code | `../../../experiments_ongoing/minirocket_visual_probe/mil_window_gate.py` |
| Final result JSON | `../results/mil_window_results.json` |
| Overfit diagnostic JSON | `../results/mil_window_results_12epoch_overfit.json` |
| Input cache | copied EXP-005 `entries_full.pkl` on Colab |
| Input archive | R2 `meld/SWE_meld_mediapipe_faceexpr_v1.tar` |
| Labels | R2 `meld/derived/labels/realigned_train_sent_emo.csv`, `realigned_dev_sent_emo.csv` |

Colab GPU session: `mil-visual-probe` (Tesla T4). Final run configuration:
hidden=64, kernel=4, 4 epochs, batch=64, lr=2e-3, weight_decay=1e-2,
max-MIL pooling, negative-window lambda=0.10.
