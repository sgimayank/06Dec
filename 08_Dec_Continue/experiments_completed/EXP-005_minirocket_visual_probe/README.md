# EXP-005 — MiniRocket probe of corrected-speaker facial blendshapes

**Status**: completed (exploratory probe; confirmatory holdout still untested)  
**Dates**: 2026-12-08  
**PhD objective(s)**: corrected visual-channel signal test; hypothesis U1 / corrected-visual retraining screen  
**Hardware**: Colab CPU runtime via colab CLI

## Why

EXP-003 showed the distributed frozen visual features carry no usable emotion
signal. EXP-004 corrected the speaker crop and produced MediaPipe blendshape
series. This experiment asks the cheap supervised question before any deep
retraining: **is there exploitable emotion information in the corrected visual
channel at all?**

## How

Input: `meld/SWE_meld_mediapipe_faceexpr_v1.tar` on R2, joined to
`meld/derived/labels/realigned_{train,dev}_sent_emo.csv` by
`(split, Dialogue_ID, Utterance_ID)`.

Preprocessing:

- use `blendshapes [T,52]` on the stride-2 grid (~83.4 ms spacing)
- linearly interpolate rows with `bs_ok==0`
- drop utterances with no valid rows, `T<4`, or valid-row fraction `<0.5`
- z-normalize each blendshape channel using train-split statistics
- primary requested representation: pad/truncate to fixed length `T=32`
- sensitivity control: linearly time-warp each full utterance to `T=32`,
  eliminating padding/truncation boundaries

Model: `aeon` MiniRocket transform + sklearn `RidgeClassifierCV`. The initial
standard run used 10,000 kernels and the conventional alpha grid
`1e-3..1e3`; because alpha hit the upper boundary, the sensitivity sweep used
1,000/2,000 kernels and an extended grid `1e-3..1e5`.

## Outcome

**Weak positive signal, not a strong standalone visual channel.** The best
no-padding time-warped probe beats the matched dev majority baseline by
~2.1 accuracy points on average (43.65±0.54 vs 41.58), with consistent but
small anger/joy detection. However, it remains far below the EXP-003 text
expert and the multimodal baselines, and the win is exploratory/marginal —
not yet a publishable strong positive result.

The original pad/truncate probe is less impressive but directionally similar:
best padding variant 43.49 accuracy vs 41.58 matched majority. The first
standard 10k-kernel run did **not** beat majority until the under-regularized
alpha range was extended and the kernel count reduced.

## Results (detail)

Matched dev subset after video join + validity filtering: neutral majority
348/837 = **41.58%**. Full original dev majority: 470/1109 = **42.38%**.

| Model / control | Acc | Bal acc | Macro F1 | wF1 |
|---|---:|---:|---:|---:|
| majority baseline, matched dev | 41.58 | 14.29 | 8.39 | 24.42 |
| initial static, 10k kernels, alpha≤1e3, zero-pad | 38.71 | 18.38 | 17.05 | 32.19 |
| initial velocity, 10k kernels, alpha≤1e3, zero-pad | 36.80 | 16.21 | 14.38 | 29.41 |
| static T=32, edge-pad, 1k kernels, extended alpha | 43.49 | 16.89 | 13.52 | 29.93 |
| velocity T=32, zero-pad, 1k kernels, extended alpha | 42.65 | 15.70 | 11.37 | 27.66 |
| **static resized/no-padding, 1k kernels, seed mean** | **43.65±0.54** | **16.97** | **~13.63** | **30.10** |
| label-shuffle null, resized/padded controls | 41.58 | 14.29 | — | — |
| metadata-only linear control | 41.58 | 14.29 | 8.39 | 24.42 |
| speaker-only linear control | 41.46 | 14.41 | 8.82 | 24.77 |

Best single resized seed (seed 0): **44.32 acc**, 17.68 balanced acc,
14.72 macro-F1, 31.36 wF1. Per-class recall: anger 16.4%, joy 10.3%,
neutral 97.1%, all other classes 0%. It is therefore a neutral-plus-small-
high-precision-anger/joy detector, not a broad seven-class recognizer.

Detailed tables and JSONs: `results/RESULTS.md`,
`results/resize_stability.json`, `results/sweep_results.json`,
`results/controls_results.json`, `results/minirocket_results_full.json`.

## Interpretation

- There is probably **some real visual emotion information** in the corrected
  blendshape channel: label-shuffled training collapses exactly to majority,
  metadata-only and speaker-only controls do not reproduce the gain, and the
  effect is stable across three MiniRocket seeds.
- The effect is **small and narrow**: mostly anger/joy detections on top of a
  neutral classifier. Macro-F1 remains very low; fear, disgust, sadness are
  effectively undetected.
- Full utterance temporal extent matters: time-warped full sequences perform
  best, while truncating only the first 16 samples collapses to the subset
  majority baseline. This suggests the signal is not just a first-second
  static pose, though the negative truncation control is not definitive.
- This does **not** resurrect the distributed frozen visual features and does
  not yet justify a large multimodal retraining claim. It does justify using
  corrected visual features as a weak auxiliary channel or as input to the
  motif/GMM analysis.

## Artifacts

| What | Where |
|---|---|
| Probe code | `../../experiments_ongoing/minirocket_visual_probe/minirocket_visual_probe.py` |
| Sweep code | `../../experiments_ongoing/minirocket_visual_probe/sweep_minirocket.py` |
| Controls code | `../../experiments_ongoing/minirocket_visual_probe/controls_minirocket.py` |
| Seed stability code | `../../experiments_ongoing/minirocket_visual_probe/stability_resize.py` |
| JSON outputs + confusion figures | `results/` in this folder |
| Source data | R2 `meld/SWE_meld_mediapipe_faceexpr_v1.tar` and `meld/derived/labels/realigned_{train,dev}_sent_emo.csv` |

## Caveats

1. **Coverage is incomplete**: only 7,307/9,989 train rows (73.1%) and
   837/1,109 dev rows (75.5%) survived archive join + validity filtering.
   Excluded rows include missing videos, zero-valid rows, and heavily invalid
   rows. Results are on this matched subset unless explicitly stated.
2. **Speaker leakage is real in MELD**: 30/44 dev speakers overlap train,
   covering 96.2% of dev rows. A simple speaker-only linear control did not
   explain the gain, but speaker-specific facial mannerisms may still be
   entangled with the visual classifier.
3. **Exploratory dev sensitivity**: alpha range, kernel count, padding mode,
   and resizing were compared on dev. Treat the exact win size as optimistic
   until a frozen configuration is confirmed on test or a fresh validation
   split.
4. EXP-003's 47.82 visual-expert number is a test-set accuracy against a
   48.12% test majority; it is not apples-to-apples with these dev-subset
   numbers.
5. Time-warping removes explicit duration information. Metadata-only probes
   did not beat majority, but duration/quality confounds cannot be ruled out
   completely.
6. No test-set evaluation was run in this experiment.
