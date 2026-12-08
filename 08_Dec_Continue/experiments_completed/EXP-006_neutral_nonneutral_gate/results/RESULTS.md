# EXP-006 detailed results — neutral/non-neutral gate

Canonical machine-readable outputs:

- `binary_gate_results.json` — three-seed gate, flat seven-class, non-neutral six-class, hard cascade, train-threshold cascade, oracle cascade
- `binary_gate_variants.json` — static/velocity/static+velocity/pooled-stat comparison with per-speaker AUCs and dev scores

All metrics are on the EXP-005 matched subset: 7,307 train / 837 dev rows. Binary dev prevalence: non-neutral 489/837 = **58.42%**.

## Binary gate stability — static MiniRocket

| Seed | Acc | Bal acc | ROC-AUC | PR-AUC | NN recall | Neutral specificity |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 59.62 | 58.07 | 0.6274 | 0.7078 | 67.28 | 48.85 |
| 1 | 61.05 | 59.54 | 0.6334 | 0.6976 | 68.51 | 50.57 |
| 2 | 59.26 | 57.76 | 0.6178 | 0.6943 | 66.67 | 48.85 |
| mean±sd | 59.98±0.95 | 58.45±0.95 | 0.626±0.008 | 0.700±0.007 | 67.48 | 49.43 |

Per-emotion non-neutral recall, mean over seeds:

| Emotion | Recall |
|---|---:|
| anger | 79.7% |
| joy | 70.9% |
| fear | 66.7% |
| surprise | 63.5% |
| sadness | 54.8% |
| disgust | 44.4% |

## Representation comparison, seed 0

| Representation | Acc | Bal acc | ROC-AUC | PR-AUC | NN precision | NN recall | NN F1 | Neutral specificity | alpha |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| static MiniRocket | 59.62 | 58.07 | 0.6274 | 0.7078 | 64.89 | 67.28 | 66.06 | 48.85 | 10k |
| velocity MiniRocket | 59.14 | 56.00 | 0.6088 | 0.6906 | 62.61 | 74.64 | 68.10 | 37.36 | 100k |
| static+velocity MiniRocket | **61.53** | **59.87** | **0.6298** | 0.6864 | **66.21** | 69.73 | **67.93** | **50.00** | 10k |
| pooled statistics | 60.45 | 58.45 | 0.6224 | 0.7053 | 64.91 | **70.35** | 67.52 | 46.55 | 10k |

Within-speaker ROC-AUC, six main speakers:

| Representation | Weighted mean | Unweighted mean | Median |
|---|---:|---:|---:|
| static | 0.643 | 0.639 | 0.648 |
| velocity | 0.626 | 0.621 | 0.621 |
| static+velocity | 0.641 | 0.642 | 0.644 |
| pooled stats | 0.632 | 0.628 | 0.642 |

Speaker-level static+velocity AUCs: Chandler 0.619, Joey 0.655, Monica 0.693,
Phoebe 0.632, Rachel 0.593, Ross 0.659. Only speakers with at least 20 dev rows
and both binary classes were included.

## Non-neutral six-way classifier

Mean over three seeds, evaluated only on true non-neutral dev rows:

| Metric | Value |
|---|---:|
| accuracy | **40.83±0.47%** |
| macro-F1 | 25.57±0.40% |
| weighted-F1 | 35.91±0.46% |

Seed 0 per-class recall: anger 54.7%, joy 70.9%, surprise 33.0%, sadness 10.3%,
fear 0%, disgust 0%. Prediction distribution on true non-neutral dev: anger 147,
joy 224, surprise 102, sadness 16, fear/disgust 0.

## Seven-class models — mean over seeds

| Model | Acc | Bal acc | Macro F1 | wF1 |
|---|---:|---:|---:|---:|
| flat seven-class | **43.65±0.66** | 17.70 | 13.63 | 30.10 |
| hard cascade, default threshold | 37.75±0.84 | **24.36** | **21.62** | 35.16 |
| hard cascade, train-selected threshold | 40.82±0.73 | 22.84 | 20.46 | **35.75** |
| oracle-gate diagnostic | **65.43±0.28** | **38.83** | **36.20** | **62.56** |

Train-selected thresholds were chosen by Youden's J using 3-fold out-of-fold
train decision scores. This is dev-clean model selection, though the broader
representation choice remains exploratory.

Per-seed train-threshold cascade:

| Seed | Gate threshold | Acc | Macro F1 | wF1 | Neutral recall |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.1133 | 41.46 | 19.75 | 35.49 | 69.8% |
| 1 | 0.0474 | 40.02 | 20.95 | 35.95 | 59.2% |
| 2 | 0.1097 | 40.98 | 20.68 | 35.81 | 67.5% |

Dev-optimal threshold diagnostics found only limited threshold headroom
(best around 44–45% acc / 36–37 wF1 depending on seed). These diagnostics are
not valid headline metrics.

## Practical conclusion

The binary gate is weak but real and speaker-resistant. The current gate is not
strong enough for a high-accuracy hard cascade, yet the oracle ceiling shows
why improving the gate is valuable. The next scientifically correct step is
weakly supervised segment-level localization/MIL, with amplitude-only controls
reported alongside any temporal motif model.
