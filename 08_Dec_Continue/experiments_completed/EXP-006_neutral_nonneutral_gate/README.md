# EXP-006 — Neutral/non-neutral visual gate and cascade analysis

**Status**: completed (utterance-level probe; segment-level MIL still open)  
**Dates**: 2026-12-08  
**PhD objective(s)**: corrected visual-channel signal characterization; ensemble reliability/gating hypothesis  
**Hardware**: Colab CPU runtime `mini-rocket-probe` via colab CLI

## Why

EXP-005 found weak positive seven-class visual signal, mostly as a neutral-plus-
anger/joy detector. This experiment tests a more natural decomposition for
MELD visual:

1. decide whether the utterance contains non-neutral visual evidence
2. only then classify which non-neutral emotion it is

This matches the structure of the data: utterance labels are available, but
within-utterance emotional segments are not annotated. Even emotional
utterances are expected to contain neutral segments.

## How

Input and preprocessing follow EXP-005's best configuration: corrected-speaker
MediaPipe blendshape series, invalid rows interpolated, heavily invalid rows
excluded, full utterance linearly time-warped to `T=32`, channels z-normalized
from train statistics. MiniRocket (`K=1000`) + `RidgeClassifierCV` with extended
alpha grid `1e-3..1e5`.

Experiments:

- binary utterance gate: neutral vs any non-neutral emotion
- six-way classifier within non-neutral utterances only
- flat seven-class baseline using the same features
- hard cascade using the binary gate
- train-only threshold selection for the gate using out-of-fold train scores
- oracle-gate diagnostic showing the cascade ceiling
- representation comparison: static, velocity, static+velocity, simple pooled statistics
- within-speaker AUC control for speaker-identity leakage

## Outcome

**The neutral/non-neutral gate is real but modest.** Binary gate ROC-AUC is
stable at ~0.626 across three MiniRocket seeds; within-speaker AUC remains
~0.64, so the effect is not explained trivially by speaker identity alone.
The gate is much better at detecting anger/joy/fear/surprise than disgust.

**The cascade idea has a large ceiling but a weak current gate.** With a
perfect binary gate, the same visual features reach ~65.4% accuracy / ~62.6 wF1
— but that oracle uses true labels and is only a diagnostic ceiling. With the
actual gate, hard cascades sacrifice accuracy while improving weighted-F1 and
macro-F1 because they recover more anger/joy/surprise cases.

## Results (detail)

Binary class balance on matched dev: non-neutral 489/837 = **58.42%**. Thus
binary accuracy must be interpreted relative to that prevalence; ROC-AUC,
PR-AUC and balanced accuracy are more informative.

### Binary gate, static MiniRocket, seed mean±sd (n=3)

| Metric | Value |
|---|---:|
| accuracy | 59.98±0.95 |
| balanced accuracy | **58.45±0.95** |
| ROC-AUC | **0.626±0.008** |
| PR-AUC (non-neutral) | **0.700±0.007** |
| non-neutral recall | 67.48% |
| neutral specificity | 49.43% |

Approximate Hanley-McNeil 95% interval for mean ROC-AUC 0.626: ~0.589–0.664.

Per-emotion non-neutral recall, static gate mean:

| Emotion | Recall |
|---|---:|
| anger | 79.7% |
| joy | 70.9% |
| fear | 66.7% |
| surprise | 63.5% |
| sadness | 54.8% |
| disgust | 44.4% |

### Representation comparison, seed 0

| Representation | Acc | Bal acc | ROC-AUC | Non-neutral F1 | Specificity |
|---|---:|---:|---:|---:|---:|
| static MiniRocket | 59.62 | 58.07 | 0.627 | 0.661 | 48.85% |
| velocity MiniRocket | 59.14 | 56.00 | 0.609 | 0.681 | 37.36% |
| static+velocity MiniRocket | **61.53** | **59.87** | **0.630** | 0.679 | 50.00% |
| pooled statistics, no MiniRocket | 60.45 | 58.45 | 0.622 | 0.675 | 46.55% |

Pooled statistics were mean/std/max of static blendshapes plus mean-abs/std of
velocity per channel. Their near-MiniRocket performance is important: much of
the binary gate signal is probably general facial activation/amplitude rather
than fine temporal motif structure.

Within-speaker ROC-AUC over the six main speakers (weighted by rows) remained
similar to overall AUC:

| Representation | Overall AUC | Within-speaker weighted AUC |
|---|---:|---:|
| static | 0.627 | 0.643 |
| velocity | 0.609 | 0.626 |
| static+velocity | 0.630 | 0.641 |
| pooled stats | 0.622 | 0.632 |

### Non-neutral six-way classifier

Trained only on non-neutral train utterances and evaluated on non-neutral dev:

| Metric | Mean over 3 seeds |
|---|---:|
| accuracy | **40.83%** |
| macro-F1 | 25.57% |
| weighted-F1 | 35.91% |

References: random six-way = 16.7%; dev non-neutral majority (anger) = 26.2%;
using the train majority joy gives 23.9% on dev. Therefore the visual channel
contains some within-non-neutral emotion discrimination, mainly anger/joy and
some surprise/sadness; fear and disgust remained effectively undetected.

### Seven-class cascade comparison, mean over 3 seeds

| Model | Acc | Bal acc | Macro F1 | wF1 |
|---|---:|---:|---:|---:|
| flat seven-class | **43.65** | 17.70 | 13.63 | 30.10 |
| hard cascade, default gate threshold | 37.75 | 24.36 | 21.62 | 35.16 |
| hard cascade, train-selected gate threshold | 40.82 | 22.84 | 20.46 | **35.75** |
| oracle-gate diagnostic ceiling | **65.43** | 38.83 | 36.20 | **62.56** |

The actual cascade improves weighted-F1 and macro-F1 over flat classification
by moving decisions away from neutral, but loses accuracy because neutral
specificity is only ~50–60%. Train-only threshold selection recovered part of
the accuracy loss while preserving most of the wF1 gain. Dev-optimal threshold
diagnostics suggest only limited additional headroom from threshold tuning;
the oracle gap requires a better gate, not merely a better threshold.

## Interpretation

1. **Binary visual gating is a valid direction.** ROC-AUC ~0.63 is modest but
   stable, statistically above chance, and preserved within speakers.
2. **The gate is currently too weak for a hard production cascade.** It either
   false-alarms many neutral utterances or misses many emotional ones depending
   on threshold.
3. **The decomposition is still scientifically attractive.** The oracle result
   shows why: neutral classification is easy if emotional utterances can be
   routed correctly, and the non-neutral classifier is much better than chance.
4. **The next bottleneck is segment-level evidence localization.** Because
   emotional utterances contain neutral segments, utterance-level evidence is
   diluted. The correct next step is weakly supervised window-level modeling,
   not copying utterance labels onto every frame.
5. **Amplitude is a major part of the gate signal.** Simple pooled activation
   statistics almost match MiniRocket. Motif work must therefore demonstrate
   value beyond amplitude/validity/speaker controls.

## Artifacts

| What | Where |
|---|---|
| Gate/cascade code | `../../experiments_ongoing/minirocket_visual_probe/binary_gate_probe.py` |
| Representation comparison code | `../../experiments_ongoing/minirocket_visual_probe/binary_gate_variants.py` |
| JSON outputs | `results/binary_gate_results.json`, `results/binary_gate_variants.json` |
| Input cache/source | EXP-005; R2 faceexpr archive + realigned labels |

## Caveats

1. Utterance-level binary labels are clean, but they do not localize emotional
   segments. This experiment does **not** yet solve temporal localization.
2. Oracle-gate metrics use true dev labels and are only a ceiling diagnostic;
   they must never be reported as model performance.
3. Thresholds and representations were explored on dev. The train-selected
   threshold is cleaner, but the overall experiment remains exploratory.
4. Speaker leakage is only partially controlled. Within-speaker AUC remains
   positive, but speakers are not independent across MELD splits.
5. Coverage is the same filtered subset as EXP-005: 7,307 train / 837 dev rows.
6. The binary gate may partly measure arousal/intensity rather than emotion per
   se. This is useful, but should be named accurately in the thesis.
