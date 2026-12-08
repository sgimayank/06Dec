# EXP-001 results — 2-epoch smoke record (2026-12-06, NVIDIA L4)

| | AMB-DSGDN | DiGemo | EvoGraph-Former |
|---|---|---|---|
| Status | PASS | PASS | BLOCKED |
| Epochs | 2/2 | 2/2 | — |
| Params | 12,481,973 | not printed by `run.py` | — |
| Epoch 1 | train loss 2.2542, test wF1 59.52 | train loss 2.7306, train F1 30.77 | — |
| Epoch 2 | train loss 1.7350, test wF1 62.47 | train loss 2.4382, train F1 30.84 | — |
| Test | wF1 62.47 | acc 48.12, wF1 31.27, macro F1 0.0928 | — |
| Peak VRAM | 4,579.54 MB | 921.79 MB reserved | — |
| Wall clock | 13.4 s | 17.5 s | — |

## Reference points

- Published AMB-DSGDN MELD trajectory: ep1 wF1 59.61, ep2 62.44, ep5 63.75,
  best 66.06 @ ep19. Our ep1/ep2 are within 0.09 — correct setup.
- DiGemo acc 48.12 at 2 epochs = predicting `neutral` for all 2,610 test
  utterances; published lr 5e-6 × 50 epochs needs the full schedule.
- Determinism: two consecutive runs byte-identical.
- Timing: cold VM 87.2 s end-to-end (venv + 566 MB R2 downloads + both runs);
  warm session 35.3 s.

## Environment

L4 23,034 MiB · driver 580.82.07 · torch 2.0.0+cu118 / CUDA 11.8 · python 3.10
· 12 vCPU · 53 GB RAM · 236 GB disk.

| Pin | AMB-DSGDN asks | DiGemo asks | Used |
|---|---|---|---|
| python | 3.10.13 | 3.9 | 3.10 |
| torch | 1.13.1+cu117 | 2.0.0 | 2.0.0+cu118 |
| numpy | 1.26.3 | 1.23 | 1.26.4 |
| pandas | 2.2.0 | 1.5 | 2.2.2 |
