# EXP-003 results — full tables

Sanity anchors: neutral base rate **48.12** acc (1,256/2,610); AMB-DSGDN
67.55/66.00; DiGemo 67.47/66.11. All on the verified 2,610-row test alignment.
Source: `../exp3_views/RESULTS.md` + `analysis_*.md` + `runs/cpu/`.

## Exp 0 — standalone modality experts (CPU, torch 2.13.0+cpu, 621.8 s)

Two-phase: hyper-params on 115 held-out train dialogues (1,037 train utts),
retrained on full train, one test eval. Row-order verified identical to the
AMB reference.

| Expert | Params | Best ep | Acc | WF1 | Macro F1 | ECE-10 | Acc − base |
|---|---:|---:|---:|---:|---:|---:|---:|
| text | 861,959 | 5 | **67.43** | 65.78 | **49.41** | 0.1055 | +19.31 |
| concat (t+a+v) | 1,027,595 | 5 | 67.36 | **65.90** | 49.04 | 0.1136 | +19.23 |
| audio | 675,167 | 13 | **47.32** | 42.57 | 22.36 | 0.0333 | **−0.80** |
| visual | 686,003 | 20 | **47.82** | 33.59 | 11.89 | 0.0702 | **−0.31** |

Per-class F1:

| Emotion | text | audio | visual | concat |
|---|---:|---:|---:|---:|
| neutral | 0.7951 | 0.6512 | 0.6471 | 0.7968 |
| surprise | 0.5746 | 0.2625 | 0.0000 | 0.5805 |
| fear | 0.2133 | 0.0000 | 0.0000 | 0.2133 |
| sadness | 0.4026 | 0.1191 | 0.0000 | 0.3787 |
| joy | 0.6515 | 0.1923 | 0.0000 | 0.6471 |
| disgust | 0.3000 | 0.0000 | 0.0000 | 0.2712 |
| anger | 0.5219 | 0.3399 | 0.1855 | 0.5452 |

Training dynamics: visual converged to exactly 48.12 for validation epochs
14–16 (emitting majority class); audio froze at 45.85 for 3 consecutive
validation epochs; train losses ~1.4–1.6 barely move = learning the prior.

## Exp 1 — post-hoc prior correction + per-class thresholds (5-fold CV, OOF)

| Variant | Acc | WF1 | Macro F1 | ECE-10 |
|---|---:|---:|---:|---:|
| AMB given | 67.55 | 66.00 | 48.60 | 0.0906 |
| AMB prior removed (τ=1 forced) | 61.84 | 63.41 | 48.77 | 0.0572 |
| AMB prior τ, CV-chosen | 67.55 | 66.00 | 48.60 | 0.0906 |
| AMB per-class bias, CV | 65.82 | 65.18 | 49.18 | 0.0849 |
| DiGemo given | 67.47 | 66.11 | 49.48 | 0.1038 |
| DiGemo prior removed (τ=1 forced) | 61.76 | 63.62 | 48.46 | 0.0582 |
| DiGemo prior τ, CV-chosen | 67.47 | 66.11 | 49.48 | 0.1038 |
| DiGemo per-class bias, CV | 65.82 | 65.50 | 49.50 | 0.0878 |

Chosen τ per fold, both models: `[0,0,0,0,0]` — lever dead.

Per-class bias → F1 given→bias:

| Emotion | AMB bias | AMB F1 | DiGemo F1 |
|---|---:|---|---|
| neutral | −0.75 / −1.00 | 0.8040→0.7929 | 0.8031→0.7913 |
| surprise | −0.50 | 0.5909→0.5704 | 0.5846→0.5714 |
| **fear** | **+0.25** | **0.1944→0.2653 (+0.071)** | **0.1867→0.2545 (+0.068)** |
| sadness | 0.00 / −0.25 | 0.3910→0.3988 | 0.4056→0.4103 |
| joy | 0.00 / −0.25 | 0.6298→0.6248 | 0.6310→0.6225 |
| disgust | +1.00 / +0.25 | 0.2549→0.2707 | 0.3214→0.2685 |
| anger | −0.50 / 0.00 | 0.5369→0.5194 | 0.5313→0.5462 |

Net: macro +0.58 (AMB) for −0.82 wF1 — a re-allocation, not a contribution.
`fear` is under-predicted (recall 0.14), not confused.

## Exp 2 — dialogue-level neutral attraction + smoothing

Diagnostic — mean dialogue neutral share by group:

| Group | AMB n / share | DiGemo n / share |
|---|---:|---:|
| all utterances | 2,610 / 0.481 | 2,610 / 0.481 |
| correct | 1,763 / 0.505 | 1,761 / 0.505 |
| error → neutral | 358 / **0.415** | 367 / **0.411** |
| error → other | 489 / 0.443 | 482 / 0.448 |

Within-class correct vs →neutral shares differ by ~0.03 on large classes;
only `fear` (n=22–23) shows a large gap.

Smoothing (α by dialogue-grouped CV):

| Variant | Acc | WF1 | Macro F1 |
|---|---:|---:|---:|
| AMB given | 67.55 | 66.00 | 48.60 |
| AMB smoothing α CV | 67.55 | 66.00 | 48.60 |
| DiGemo given | 67.47 | 66.11 | 49.48 |
| DiGemo smoothing α CV | 67.47 | 66.11 | 49.48 |

Chosen α all folds, both models: `[0,0,0,0,0]`; α=0 reproduces given preds
100.00%. Dead.

## Exp 3 — reliability gate over the four experts

Multinomial logistic regression, 28 features (log-probs of 4 experts),
C by valid; fitted on 1,047 held-out train utts the experts never saw.

| Candidate | Valid acc | Valid wf1 | TEST acc | TEST wf1 | TEST macro | TEST ECE |
|---|---:|---:|---:|---:|---:|---:|
| text expert only | 73.83 | 73.59 | **67.43** | **65.78** | 49.41 | 0.1055 |
| concat expert only | 73.93 | 73.25 | 67.36 | 65.90 | 49.04 | 0.1136 |
| accuracy-weighted mean | 73.83 | 73.32 | 67.36 | 65.77 | 48.79 | 0.0937 |
| mean of all experts | 74.02 | 72.32 | 67.16 | 64.34 | 44.87 | 0.1142 |
| **learned gate (C=1)** | **75.74** | **75.18** | **64.90** | **62.17** | 44.49 | 0.1149 |

Accuracy-derived weights: audio 0.027, concat 0.487, text 0.485, visual
0.000 — the weighted mean *is* the text expert. Gate overfits: +13-pt
generalization gap vs its own valid score.

Gate coefficient mass by emotion (audio/concat/text/visual column order):

| Emotion | audio | concat | text | visual |
|---|---:|---:|---:|---:|
| neutral | 0.240 | 0.197 | 0.264 | 0.299 |
| surprise | 0.297 | 0.244 | 0.233 | 0.226 |
| fear | 0.300 | 0.256 | 0.272 | 0.172 |
| sadness | 0.381 | 0.278 | 0.188 | 0.153 |
| joy | 0.318 | 0.096 | 0.126 | 0.461 |
| disgust | 0.179 | 0.303 | 0.215 | 0.303 |
| anger | 0.251 | 0.187 | 0.321 | 0.240 |

Column means near-uniform (0.22–0.28) = signature of fitting noise. Not valid
modality-importance evidence.

## Exp 4 — cost/accuracy Pareto (same L4)

| Model | Params | Ep | Acc | WF1 | Macro | Gain/1Mpar | s/epoch | ms/utt | VRAM MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AMB-DSGDN | 12,481,973 | 19 | 67.55 | 66.00 | 48.60 | 1.56 | 4.58 | 0.251 | **4,573** |
| DiGemo | 12,454,175 | 37 | 67.47 | 66.11 | 49.48 | 1.55 | 4.00 | 0.159 | **559** |

AMB per-epoch trace (selected epochs):

| Ep | Acc | WF1 | text | audio | visual | kept frac | s | VRAM MB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 64.83 | 59.43 | 64.60 | 48.12 | 41.99 | 1.0000 | 4.90 | 2,399 |
| 2 | 66.67 | 62.93 | 63.87 | 48.12 | 48.12 | 1.0000 | 4.52 | 4,572 |
| 5 | 66.21 | 63.84 | 61.61 | 48.12 | 48.12 | 1.0000 | 4.61 | 4,575 |
| 10 | 67.32 | 65.19 | 61.99 | 48.12 | 48.12 | 1.0000 | 4.69 | 4,576 |
| 15 | 67.32 | 65.43 | 61.34 | 48.12 | 48.12 | 1.0000 | 4.57 | 4,574 |
| 19 | 67.55 | 66.00 | 60.73 | 48.24 | 48.12 | 1.0000 | 4.58 | 4,573 |
| 20 | 66.97 | 65.64 | 61.15 | 48.62 | 48.12 | 1.0000 | 4.57 | 4,571 |

## Ensemble headroom

Members: AMB 67.55/66.00 · DiGemo 67.47/66.11 · text 67.43/65.78 ·
concat 67.36/65.90.

Error-overlap Jaccard (wrong-utterance sets):

| Pair | both wrong | only A | only B | Jaccard |
|---|---:|---:|---:|---:|
| AMB vs DiGemo | 761 | 86 | 88 | 0.814 |
| AMB vs text | 775 | 72 | 75 | 0.841 |
| AMB vs concat | 782 | 65 | 70 | 0.853 |
| DiGemo vs text | 778 | 71 | 72 | 0.845 |
| DiGemo vs concat | 770 | 79 | 82 | 0.827 |
| text vs concat | 798 | 52 | 54 | 0.883 |

| Quantity | Acc | WF1 |
|---|---:|---:|
| best single (DiGemo) | 67.47 | 66.11 |
| unweighted mean ×4 | 67.43 | 65.88 |
| majority vote ×4 | **67.82** | **66.13** |
| oracle: any member correct | **72.57** | — |
| every member wrong | 27.43 | — |

Headroom above best single = **5.10 acc**; unweighted mean captures −0.04;
majority vote +0.35 acc / +0.02 wF1 ≈ 1/15 of DiGemo's seed std (±0.29) =
noise floor. Members cannot reach the oracle because they share errors.
