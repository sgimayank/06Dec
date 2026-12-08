# EXP-007 — weakly supervised 4-frame-window MIL visual gate

**Status**: completed initial probe; not yet a production gate  
**Date**: 2026-12-08  
**Hardware**: Colab GPU session `mil-visual-probe`, Tesla T4

## Question

Can we combine local frame-window evidence with utterance-level labels without
fabricating frame labels? Emotional MELD utterances contain neutral segments, so
copying the utterance emotion onto every frame/window would be incorrect. The
right formulation is multiple-instance learning (MIL):

- neutral utterance: all local windows should be neutral
- non-neutral utterance: at least one local window is emotionally active

## Method

Inputs are corrected-speaker MediaPipe blendshape sequences from the EXP-005
filtered cohort: 7,307 train / 837 dev utterances. No time-warping was used.
Each timestep contained 156 features: z-scored static blendshapes, velocity and
acceleration. A small torch Conv1D encoder with kernel size 4 therefore sees
rolling four-sample windows (~0.25–0.33 s on the stride-2 grid).

Two models were trained:

1. **Binary window-MIL gate**: per-window non-neutral logits, max-pooled to an
   utterance score. A small auxiliary loss suppressed all windows in truly
   neutral utterances; windows inside positive utterances were not forced to be
   positive.
2. **Attention-pooled non-neutral classifier**: six-way emotion classifier
   trained only on true non-neutral utterances.

Final configuration: hidden width 64, 4 epochs, batch 64, AdamW lr 2e-3,
weight decay 1e-2. This was intentionally short because longer training rapidly
overfit.

## Main results

### Binary neutral/non-neutral gate

| Metric | Max-MIL gate | EXP-006 MiniRocket reference |
|---|---:|---:|
| ROC-AUC | **0.613** | 0.626±0.008 |
| PR-AUC, non-neutral | **0.685** | 0.700±0.007 |
| balanced accuracy | **57.95%** | 58.45±0.95% |
| accuracy | 56.63% | 59.98±0.95% |
| non-neutral recall | 50.1% | 67.5% |
| neutral specificity | **65.8%** | 49.4% |

At the train-selected threshold 0.481, accuracy was 57.71%, balanced accuracy
58.00%, non-neutral recall 56.2%, specificity 59.8%.

Per-emotion non-neutral recall at that threshold: anger 69.5%, disgust 55.6%,
fear 33.3%, joy 54.7%, sadness 52.9%, surprise 51.9%.

**Interpretation**: the first MIL implementation does not beat the utterance-level
MiniRocket gate in AUC, but it has a more balanced/less neutral-biased operating
point and produces local window evidence curves.

### Non-neutral six-way classifier

Evaluated on true non-neutral dev rows:

| Metric | Result |
|---|---:|
| accuracy | **38.24%** |
| balanced accuracy | 27.65% |
| macro-F1 | **26.63%** |
| weighted-F1 | 36.27% |

Reference: dev non-neutral majority 26.2%, random six-way 16.7%, EXP-006
MiniRocket non-neutral classifier 40.8 acc / 25.6 macro-F1. Thus the attention
model is competitive but not yet better overall.

Per-class recall: anger 52.3%, joy 50.4%, surprise 40.6%, sadness 19.5%, fear
3.0%, disgust 0%.

### Cascades

| Model | Acc | Macro F1 | wF1 |
|---|---:|---:|---:|
| hard cascade, train threshold | 37.99 | 21.18 | **35.59** |
| soft probability cascade | **42.29** | 13.14 | 29.37 |
| oracle-gate diagnostic ceiling | **63.92** | **37.11** | **62.77** |

The soft cascade combines `P(neutral)=1-gate` and
`P(emotion c)=gate * P_nn(c)`. In this uncalibrated form it collapses heavily
toward neutral (769/837 neutral predictions). Hard gating gives better F1 but
loses accuracy. The oracle ceiling again shows large upside if localization/gating
improves.

## Important ablation: overfitting and pooling

A 12-epoch/hidden-128 run rapidly overfit: gate AUC fell to 0.578 and
non-neutral accuracy to 32.5%, despite continually decreasing training loss.
The short 4-epoch/hidden-64 run was therefore used.

A smooth log-mean-exp pooling variant gave slightly better utterance gate
metrics (AUC 0.616, balanced acc 59.3%) but diffuse window probabilities:
even neutral utterances had mean window activation ~41% and ~33% active windows.
The final max-MIL + negative-window-loss variant sacrificed a little gate
performance but produced sparse, more interpretable windows:

| Emotion | mean active-window fraction | mean max window prob |
|---|---:|---:|
| neutral | 2.7% | 0.437 |
| anger | 5.0% | 0.549 |
| joy | 4.2% | 0.512 |
| surprise | 5.4% | 0.474 |
| sadness | 2.0% | 0.475 |
| fear | 3.5% | 0.436 |
| disgust | 5.4% | 0.518 |

These differences are still small and noisy; window curves are not yet reliable
enough for scientific interpretation or hard deletion of low-scoring windows.

## Scientific verdict

1. The MIL/window framing is correct and implementable with utterance labels only.
2. Initial window-MIL performance is close to, but not better than, the
   utterance-level MiniRocket gate.
3. The main current problem is not just classification capacity; it is noisy
   visual evidence, speaker leakage, weak localization supervision, and rapid
   overfitting.
4. Hard deletion of neutral windows is premature. Window scores should first be
   used as soft evidence or attention weights.
5. The oracle cascade remains high (~64% acc / ~63 wF1), so improving the gate
   is still worth pursuing.

## Next experiment recommendations

1. Train/validate with speaker-aware or at least grouped internal splits to
   reduce overfitting and measure leakage honestly.
2. Compare raw-window MIL against correlation-window/motif MIL using the same
   training and evaluation protocol.
3. Add stronger controls: utterance amplitude-only MIL, duration/validity-only,
   speaker-normalized features.
4. Calibrate gate probabilities before soft cascade/fusion; uncalibrated soft
   cascade is neutral-collapsed.
5. Use multi-scale windows (4/8/16 samples) only after the single-scale MIL
   baseline is stable.

## Artifacts

- Code: `../../experiments_ongoing/minirocket_visual_probe/mil_window_gate.py`
- Canonical final JSON: `results/mil_window_results.json`
- Overfitting diagnostic JSON: `results/mil_window_results_12epoch_overfit.json`
