# EXP-002 results — full measurement record

All numbers measured on NVIDIA L4, torch 2.0.0+cu118, python 3.10.22,
2026-12-06. Test sample = all 2,610 MELD test utterances, 7 classes
(`neutral, surprise, fear, sadness, joy, disgust, anger` = 0–6).
Neutral base rate = 48.12% (1,256/2,610).

## Run identity

| | AMB-DSGDN | DiGemo |
|---|---|---|
| Run tag | `exp2_amb-meld_20261206T015822Z` | `exp2_digemo-meld_20261206T020110Z` |
| R2 prefix | `results/exp2/AMB-DSGDN/exp2_amb-meld_20261206T015822Z/` | `results/exp2/DiGemo/exp2_digemo-meld_20261206T020110Z/seed_260/` |
| Data | `datasets/amb-dsgdn/meld_multimodal_features.pkl` (283,679,115 B) | `datasets/digemo/meld_multi_features.pkl` (282,181,201 B) |
| Recipe | `run_meld.sh` verbatim | README/`run.py` MELD recipe |
| Epochs / seed | 20 / 2094 | 50 / 260 |
| Params | 12,481,973 | 12,454,175 |
| Wall clock | ~98–100.3 s | ~214.6–217.2 s |
| Artifacts | 17 objects, 6.0 MB | 20 objects, 13.9 MB |

## Best-epoch metrics

| Metric | AMB-DSGDN (ep19) | DiGemo (ep37) |
|---|---:|---:|
| Accuracy | 67.5479 | 67.4713 |
| Weighted F1 | 66.0027 | 66.1106 |
| Macro F1 | 48.5999 | 49.4816 |
| ECE-10 | 0.0906 | 0.1038 |
| Brier | 0.4742 | 0.4797 |
| NLL | 1.0119 | 1.0448 |
| Mean confidence | 0.7651 | 0.7785 |
| Mean entropy | 0.6964 | 0.6665 |
| Peak VRAM | ~4,573 MB | 559.69 MB |
| Epoch time | 4.58 s (3.93 train + 0.65 test) | ~4.0 s |
| Inference | 0.251 ms/utterance | 0.159 ms/utterance |
| Published wF1 | 66.06 | 65.92 ± 0.29 |
| Delta | **−0.06** | **+0.19 (≈0.65σ)** |

exp1 smoke reference (2 epochs): AMB ep1 wF1 59.52, ep2 62.47 vs published
trajectory 59.61 / 62.44 / 63.75@ep5.

## Per-emotion F1, best epoch, same 2,610 utterances

| Emotion | Support | AMB P/R/F1 | DiGemo P/R/F1 | ΔF1 (DiGemo−AMB) |
|---|---:|---|---|---:|
| neutral | 1,256 | 0.7519 / 0.8639 / **0.8040** | 0.7479 / 0.8670 / **0.8031** | −0.0009 |
| surprise | 281 | 0.5808 / 0.6014 / **0.5909** | 0.6046 / 0.5658 / **0.5846** | −0.0063 |
| fear | 50 | 0.3182 / 0.1400 / **0.1944** | 0.2800 / 0.1400 / **0.1867** | −0.0077 |
| sadness | 208 | 0.5865 / 0.2933 / 0.3910 | 0.4898 / 0.3462 / **0.4056** | +0.0146 |
| joy | 402 | 0.6695 / 0.5945 / 0.6298 | 0.6630 / 0.6020 / **0.6310** | +0.0012 |
| disgust | 68 | 0.3824 / 0.1912 / 0.2549 | 0.4091 / 0.2647 / **0.3214** | **+0.0665** |
| anger | 345 | 0.5265 / 0.5478 / **0.5369** | 0.5613 / 0.5043 / 0.5313 | −0.0056 |

Six of seven emotions differ by <1 point; `fear` recall is identically 0.14
for both models; `disgust` is the only material difference (+6.6 F1 DiGemo).

## Top confusion pairs (share of all errors)

| AMB-DSGDN | share | DiGemo | share |
|---|---:|---|---:|
| joy→neutral | 12.5% (106) | joy→neutral | 12.8% (109) |
| sadness→neutral | 10.0% (85) | anger→neutral | 9.8% (83) |
| anger→neutral | 9.1% (77) | sadness→neutral | 9.1% (77) |
| neutral→joy | 6.7% (57) | neutral→joy | 6.9% (59) |
| neutral→anger | 6.3% (53) | surprise→neutral | 5.9% (50) |
| surprise→neutral | 5.1% (43) | neutral→anger | 4.1% (35) |
| anger→surprise | 4.5% (38) | surprise→anger | 4.1% (35) |
| surprise→anger | 4.1% (35) | anger→surprise | 3.8% (32) |
| neutral→surprise | 3.9% (33) | neutral→surprise | 3.7% (31) |
| sadness→anger | 3.9% (33) | neutral→sadness | 3.7% (31) |

Shared failure mode = attraction to `neutral`: joy/sadness/anger→neutral ≈
41% of AMB errors, ≈32% of DiGemo errors.

## Speaker spread (accuracy)

| Speaker | n | AMB acc | DiGemo acc |
|---|---:|---:|---:|
| 0 | 1,167 | 0.6752 | 0.6667 |
| 1 | 955 | 0.6743 | 0.6817 |
| 2 | 340 | ~0.679 | 0.6794 |
| 3 | 108 | 0.6759 | 0.6667 |
| 5 | 7 | 0.4286 | — |
| 6 | 10 | 0.50 | 0.50 |

Speaker identity is not a large lever on MELD.

## AMB-DSGDN unimodal heads (accuracy), epoch 19

| Head | Accuracy | Note |
|---|---:|---|
| fused | 67.55 | |
| text only | 60.73 | degrades over training (64.60 @ep1 → 60.73 @ep19) |
| audio only | 48.24 | base rate 48.12; moves ~0.5 pts over 20 epochs |
| visual only | 48.12 | **exactly base rate, all 20 epochs** |

`modality_kept_frac = 1.0000` in all 20 epochs — the paper's adaptive
modality mechanism never fires in the published MELD configuration.

## Confidence on wrong predictions (AMB, best epoch)

| Gold emotion | mean p(gold) | mean p(predicted) | gap |
|---|---:|---:|---:|
| disgust | 0.168 | 0.652 | 0.484 |
| fear | 0.103 | 0.558 | 0.455 |
| sadness | 0.261 | 0.682 | 0.421 |
| anger | 0.443 | 0.689 | 0.246 |
| joy | 0.509 | 0.727 | 0.218 |
| surprise | 0.523 | 0.723 | 0.200 |
| neutral | 0.780 | 0.836 | 0.056 |

Errors are confident, not uncertain — soft-voting-style combination cannot
override a confident head.

## Calibration trajectory (AMB)

| Epoch | ECE-10 |
|---:|---:|
| 1 | 0.032 |
| 2 | 0.065 |
| 5 | 0.085 |
| 19 | 0.091 |

Calibration degrades as accuracy improves; any calibration must be fitted on
the deployed epoch.

## Cross-baseline comparison

| Quantity | AMB-DSGDN | DiGemo | Delta |
|---|---:|---:|---:|
| acc | 67.55 | 67.47 | −0.08 |
| wf1 | 66.00 | 66.11 | +0.11 |
| macro F1 | 48.60 | 49.48 | +0.88 |
| ECE-10 | 0.0906 | 0.1038 | +0.0132 |
| params | 12,481,973 | 12,454,175 | −27,798 |
| peak VRAM | 4,573 MB | 559 MB | **8.2× less for DiGemo** |
| ms/utt | 0.251 | 0.159 | **1.6× faster for DiGemo** |
| published wf1 | 66.06 | 65.92 ± 0.29 | both reproduced |

## Data-format corrections (found by re-reading the loader)

- MELD text features are `videoText` (1024-d), **not** `roberta2`;
  `roberta2/3/4` are unused leftovers in the MELD path.
- MELD speakers are bare ids (IntTensor); one-hot is IEMOCAP-only.
- The MELD pickle container is a **list of 13 elements**, not a tuple.
