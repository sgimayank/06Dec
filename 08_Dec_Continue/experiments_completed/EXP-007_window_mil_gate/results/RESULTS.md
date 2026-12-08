# EXP-007 detailed results

Canonical machine-readable output: `mil_window_results.json`.
Overfitting diagnostic: `mil_window_results_12epoch_overfit.json`.

## Final max-MIL run

Configuration: hidden=64, kernel=4, 4 epochs, weight decay 1e-2, max-MIL,
negative-window auxiliary loss 0.10, all 7,307 filtered train rows and 837 dev rows.

### Binary gate

| Threshold | Acc | Bal acc | ROC-AUC | PR-AUC | NN recall | Neutral specificity |
|---|---:|---:|---:|---:|---:|---:|
| 0.5 | 56.63 | 57.95 | 0.6133 | 0.6854 | 50.10 | **65.80** |
| train threshold 0.481 | **57.71** | **58.00** | 0.6133 | 0.6854 | **56.24** | 59.77 |

Per-emotion non-neutral recall at train threshold: anger 69.5%, disgust 55.6%,
fear 33.3%, joy 54.7%, sadness 52.9%, surprise 51.9%.

### Non-neutral six-way classifier

Evaluated on 489 true non-neutral dev rows:

| Acc | Bal acc | Macro F1 | wF1 |
|---:|---:|---:|---:|
| **38.24** | 27.65 | **26.63** | 36.27 |

Per-class recall: anger 52.3%, joy 50.4%, surprise 40.6%, sadness 19.5%, fear 3.0%, disgust 0%.

### Seven-class outputs

| Model | Acc | Bal acc | Macro F1 | wF1 | Prediction pattern |
|---|---:|---:|---:|---:|---|
| hard cascade, train threshold | 37.99 | 21.95 | 21.18 | **35.59** | 422 neutral, 152 surprise, 127 joy, 119 anger |
| soft probability cascade | **42.29** | 16.35 | 13.14 | 29.37 | neutral-collapsed: 769/837 neutral |
| oracle-gate diagnostic | **63.92** | **37.99** | **37.11** | **62.77** | uses true neutral/non-neutral labels |

### Window sparsity, mean over dev rows

| Emotion | active frac | max prob | mean prob | longest active run frac |
|---|---:|---:|---:|---:|
| neutral | 2.7% | 0.437 | 0.112 | 2.0% |
| anger | 5.0% | 0.549 | 0.120 | 3.2% |
| joy | 4.2% | 0.512 | 0.121 | 2.7% |
| surprise | 5.4% | 0.474 | 0.127 | 3.6% |
| sadness | 2.0% | 0.475 | 0.112 | 1.2% |
| fear | 3.5% | 0.436 | 0.110 | 1.9% |
| disgust | 5.4% | 0.518 | 0.108 | 3.4% |

## Diagnostic ablations from run logs

| Variant | Gate ROC-AUC | Gate bal acc | NN6 acc | Comment |
|---|---:|---:|---:|---|
| 1 epoch, hidden128/lme | 0.6177 | 57.84 | **40.49** | promising but diffuse/unvalidated |
| 12 epochs, hidden128/lme | 0.5783 | 57.05 | 32.52 | severe overfit despite lower train loss |
| 4 epochs, hidden64/lme | **0.6161** | **59.29** | 38.24 | best balanced gate but diffuse windows |
| 4 epochs, hidden64/max-MIL | 0.6133 | 57.95 | 38.24 | sparser/more interpretable windows; canonical final |

Conclusion: max-MIL is methodologically cleaner for localization, but the local
window evidence is still noisy. Do not hard-delete windows yet.
