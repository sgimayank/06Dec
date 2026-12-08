# EXP-005 detailed results — MiniRocket visual probe

All metrics are train→dev on the matched corrected-visual subset unless noted.
Label order in confusion matrices: `anger, disgust, fear, joy, neutral, sadness, surprise`.

## 1. Join and coverage

| Split | Label rows | Archive candidates | Kept after validity filtering | Kept / labels |
|---|---:|---:|---:|---:|
| train | 9,989 | 9,658 | 7,307 | 73.1% |
| dev | 1,109 | 1,081 | 837 | 75.5% |

Drop reasons:

| Split | no valid rows | too short (`T<4`) | heavily invalid (`valid_frac<0.5`) |
|---|---:|---:|---:|
| train | 875 | 15 | 1,461 |
| dev | 80 | 1 | 163 |

Kept-dev label distribution: neutral 348, anger 128, joy 117, surprise 106,
sadness 87, fear 33, disgust 18. Matched-dev majority baseline:
**348/837 = 41.58%**. Original full-dev neutral majority: **470/1109 = 42.38%**.

Length/quality summary for kept rows:

| Split | T mean | T p10/p50/p90 | valid_frac p10/p50 |
|---|---:|---:|---:|
| train | 30.5 | 9/24/61 | 0.65/0.97 |
| dev | 30.9 | 9/26/61 | 0.65/0.95 |

## 2. Initial requested pad/truncate probe

Representation: interpolated `[52,T]` series, z-normalized from train stats,
zero-padded/truncated to `T=32`; MiniRocket + `RidgeClassifierCV`;
10,000 kernels; alpha grid `1e-3..1e3`.

| Variant | Acc | Bal acc | Macro F1 | wF1 | alpha |
|---|---:|---:|---:|---:|---:|
| static | 38.71 | 18.38 | 17.05 | 32.19 | 1,000 |
| static, class-balanced ridge | 24.73 | 19.24 | 18.56 | 26.55 | 1,000 |
| velocity | 36.80 | 16.21 | 14.38 | 29.41 | 1,000 |
| velocity, class-balanced ridge | 21.98 | 17.09 | 16.52 | 23.66 | 1,000 |

Every alpha hit the top of the conventional grid (1,000), so this initial
configuration was under-regularized. It is not the final verdict.

## 3. Padding/kernel sensitivity sweep

Extended alpha grid: `1e-3..1e5` (9 logarithmic points), unweighted ridge.

| Config | Acc | Bal acc | Macro F1 | wF1 | alpha | train acc |
|---|---:|---:|---:|---:|---:|---:|
| static T32 zero-pad K1000 | 43.25 | 16.54 | 12.90 | 29.32 | 10,000 | 48.24 |
| **static T32 edge-pad K1000** | **43.49** | **16.89** | **13.52** | **29.93** | 10,000 | 48.50 |
| static T24 zero-pad K1000 | 43.13 | 16.49 | 12.84 | 29.19 | 10,000 | 48.31 |
| velocity T32 zero-pad K1000 | 42.65 | 15.70 | 11.37 | 27.66 | 10,000 | 48.00 |
| static T32 zero-pad K2000 | 42.05 | 14.84 | 9.58 | 25.68 | 100,000 | 47.35 |
| static T40 zero-pad K1000 | 43.37 | 16.82 | 13.38 | 29.71 | 10,000 | 48.47 |

Best pad/truncate configuration: static, edge-pad, `T=32`, 1,000 kernels.
It predicts 786/837 dev rows as neutral, 30 anger, 20 joy, 1 surprise.

## 4. Resize/no-padding probe — seed stability

Here every full utterance is linearly time-warped to `T=32`; no padding or
truncation boundary exists. Static channel, 1,000 kernels, extended alpha grid.

| Seed | Acc | Bal acc | Macro F1 | wF1 | alpha |
|---:|---:|---:|---:|---:|---:|
| 0 | **44.32** | **17.68** | **14.72** | **31.36** | 10,000 |
| 1 | 43.01 | 16.47 | 12.87 | 29.23 | 10,000 |
| 2 | 43.61 | 16.76 | 13.30 | 29.71 | 10,000 |
| mean±sd | **43.65±0.54** | 16.97 | 13.63 | 30.10 | — |

Label-shuffle null accuracy was exactly **41.58** for every seed (the model
collapses to majority). Paired comparison against the majority classifier:

| Seed | Correct only by MiniRocket | Correct only by majority | McNemar exact p |
|---:|---:|---:|---:|
| 0 | 33 | 10 | 0.000606 |
| 1 | 23 | 11 | 0.0576 |
| 2 | 23 | 6 | 0.00232 |

This is statistically encouraging but still exploratory because preprocessing
choices were screened on dev.

## 5. Best resized seed (seed 0) per-class metrics

| Emotion | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| anger | 0.636 | 0.164 | 0.261 | 128 |
| disgust | 0.000 | 0.000 | 0.000 | 18 |
| fear | 0.000 | 0.000 | 0.000 | 33 |
| joy | 0.462 | 0.103 | 0.168 | 117 |
| neutral | 0.436 | 0.971 | 0.602 | 348 |
| sadness | 0.000 | 0.000 | 0.000 | 87 |
| surprise | 0.000 | 0.000 | 0.000 | 106 |

Confusion counts, rows=true / columns=predicted:

```text
                predicted
                anger disgust fear joy neutral sadness surprise
true anger        21      0    0   2    104      0       1
     disgust       1      0    0   0     17      0       0
     fear          2      0    0   0     31      0       0
     joy           2      0    0  12    101      0       2
     neutral       3      0    0   7    338      0       0
     sadness       1      0    0   2     84      0       0
     surprise      3      0    0   3    100      0       0
```

## 6. Controls

| Control | Acc | Interpretation |
|---|---:|---|
| metadata-only linear (T, log T, n_valid, valid_frac) | 41.58 | exactly majority |
| metadata-only random forest, shallow/regularized | 39.78–41.58 | no gain over majority |
| metadata-only HistGradientBoosting | 40.86 | below majority |
| speaker-only linear | 41.46 | approximately majority |
| label shuffle on MiniRocket features | 41.58 every run | exactly majority |
| truncate first 16 samples, no padding | 38.28 = subset majority | no measurable signal in first ~1.3 s under this probe |
| resized full sequence, no padding | 43.65 mean | best positive result |

Speaker overlap audit: 231 train speakers, 44 dev speakers, 30 overlapping;
96.2% of dev rows have a speaker seen in train. Top train speakers are the six
main Friends characters (Joey 1,111; Ross 1,052; Rachel 1,035; Chandler 977;
Phoebe 964; Monica 941 rows).

Train length differs by emotion (mean samples): sadness 37.0, disgust 35.4,
anger 34.1, fear 32.9, joy 31.8, neutral 29.0, surprise 25.0. Metadata-only
classifiers did not exploit this enough to beat majority, but duration remains
a conceptual confound.

## 7. Full-dev fallback arithmetic (not the primary metric)

If every excluded dev row (missing/zero-valid/heavily invalid) were assigned
neutral as a fallback, using the known full-dev label distribution:

| Resize seed | Full-dev neutral-fallback acc |
|---:|---:|
| 0 | 44.45 |
| 1 | 43.46 |
| 2 | 43.91 |
| full-dev neutral majority | 42.38 |

This is only a deployment-style thought experiment, not the primary inner-join
evaluation requested for the probe.

## 8. Runtime / environment

- archive download: 8.7 s at ~93 MB/s
- tar processing/interpolation: ~10 s
- MiniRocket transform, 1k kernels: ~2–5 s per configuration
- `RidgeClassifierCV`, 1k features: ~3–5 s per fit
- initial 10k-feature ridge fits dominated runtime (~5 min per variant pair)
- Colab Python 3.13.18, sklearn 1.6.1, aeon 1.6.0, numba 0.64.0, numpy 2.4.6
