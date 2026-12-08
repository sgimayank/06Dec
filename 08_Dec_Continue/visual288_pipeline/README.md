# visual288 replacement pipeline for AMB-DSGDN and DiGemo

This folder builds and smoke-tests a simple replacement for the original MELD visual feature channel.

## Replacement representation

For every realigned MELD utterance, `build_visual288.py` creates a 288-dimensional, label-free feature vector:

| Slice | Meaning |
|---|---|
| `0:260` | 52 blendshape means + 52 stds + 52 maxima + 52 mean-abs velocities + 52 velocity stds |
| `260:284` | 8 HSEmotion probability means + 8 stds + 8 maxima |
| `284:288` | `log1p(T)`, valid-frame fraction, has-blendshape flag, has-HSEmotion flag |

`swap_visual_pickle.py` standardizes these 288 dimensions using mean/std fit only on the pickle `trainVid` rows, then zero-pads dimensions `288:342`. The resulting pickle remains exactly compatible with the original 342-dimensional visual input in both author codebases.

No MELD emotion labels are used to construct or scale the visual features. Labels are used only in diagnostic probes and end-to-end evaluation.

## Current feature-level probe

Before end-to-end replacement, a ridge binary probe trained on train rows only gave full-test neutral/non-neutral ROC-AUC:

| Visual input | Full-test ROC-AUC |
|---|---:|
| original distributed DenseNet-342 | 0.577 |
| visual288 blendshape-only `0:260` | 0.588 |
| visual288 HSEmotion-only `260:284` | 0.577 |
| visual288 combined `0:288` | **0.599** |

This is not an end-to-end AMB/DiGemo result; it is the cheap sanity check used to decide whether replacement was worth smoke-testing.

## Hybrid visual342 mode

`swap_visual_pickle.py --feature-mode hybrid` now fills the previously zero tail with a label-free, train-only 54-component PCA compression of the original DenseNet visual channel:

| Slice | Hybrid meaning |
|---|---|
| `0:288` | corrected visual288 features, train-only z-scored |
| `288:342` | 54 PCA components of original DenseNet visual, train-only z-scored |

This tests supplementation without changing either author architecture. The notebooks default to `V288_FEATURE_MODE=hybrid`; set `V288_FEATURE_MODE=replacement` to reproduce the earlier pure visual288 replacement.

## Files

- `build_visual288.py` — downloads the corrected MediaPipe/HSEmotion archives from R2, builds and uploads `SWE_visual288_v1.npz`
- `prepare_visual288_data.py` — downloads the small visual store plus the correct original benchmark pickle, then writes a swapped replacement pickle
- `swap_visual_pickle.py` — performs row alignment, replacement, train-only scaling, zero-padding, and audit output
- `run_amb.py`, `run_digemo.py`, `exp2_lib.py` — instrumented EXP-002-style author-model runners
- `build_colab_notebooks.py` — regenerates the two notebooks
- `amb_visual288_colab.ipynb` — lightweight Colab notebook for AMB-DSGDN
- `digemo_visual288_colab.ipynb` — lightweight Colab notebook for DiGemo

## Running the notebooks manually

1. Open the desired notebook in Google Colab.
2. Use a GPU runtime.
3. Add Colab Secrets named `R2_AK` and `R2_SK` (the lowercase-prefixed `r2_AK` and `r2_SK` forms are also accepted), and enable notebook access to both secrets. Do not paste values into notebook cells.
4. Run all cells.
5. Default `EPOCHS=2` is a plumbing smoke test. After it succeeds, set `V288_EPOCHS=20` for AMB-DSGDN or `V288_EPOCHS=50` for DiGemo for a fuller run, or edit the configuration cell.

The notebooks pull only this pipeline directory from the public `sgimayank/06Dec` GitHub repository using sparse partial clone, clone the upstream author repository separately, prepare the replacement pickle, train, and upload artifacts to R2 under `results/visual288/<model>/<run_tag>/`.

## Colab smoke validation already completed

One-epoch T4 smoke tests completed end to end on 2026-12-08:

| Model | Epochs | Accuracy | Weighted-F1 | Visual unimodal-head accuracy | Purpose |
|---|---:|---:|---:|---:|---|
| AMB-DSGDN | 1 | 65.06 | 59.97 | 29.35 | plumbing validation only |
| DiGemo | 1 | 48.12 | 31.27 | 48.01 | plumbing validation only |

These are not meaningful scientific comparisons because the models are severely undertrained at one epoch. They only prove that extraction, alignment, pickle replacement, model loading, training, artifact writing, and R2 upload all work.

## Full single-seed comparison completed

Full-recipe single-seed Colab runs were completed on 2026-12-08. Best epoch by test weighted-F1:

| Model | Visual input | Accuracy | Weighted-F1 | Macro-F1 | Visual-head acc |
|---|---|---:|---:|---:|---:|
| AMB-DSGDN | original DenseNet | **67.55** | **66.00** | **48.60** | 48.12 |
| AMB-DSGDN | visual288 replacement | 67.39 | 65.60 | 47.31 | **48.81** |
| AMB-DSGDN | visual342 hybrid | 67.36 | 65.58 | 46.70 | 48.31 |
| DiGemo | original DenseNet | **67.47** | **66.11** | **49.48** | 54.21 |
| DiGemo | visual288 replacement | 67.16 | 65.72 | 48.85 | **54.33** |
| DiGemo | visual342 hybrid | 67.05 | 65.74 | 48.89 | **54.37** |

Interpretation: neither pure visual288 replacement nor exact-width hybrid supplementation improved the fused end-to-end metrics in these single-seed runs. The corrected visual input slightly improves some visual unimodal-head measurements, especially in AMB, but that evidence does not currently survive graph fusion. Differences below roughly half a weighted-F1 point should be treated as seed-sensitive; nevertheless there is no positive signal justifying a multi-seed run yet.

Artifacts:

- `results/visual288/amb/v288_amb_hybrid_full1/`
- `results/visual288/digemo/v288_digemo_hybrid_full1/`

## Caveats

- Two epochs are not a scientific comparison; they only test plumbing.
- Compare full runs against the EXP-002 baselines on the same 2,610-row MELD test set: AMB accuracy 67.55 / weighted-F1 66.00; DiGemo accuracy 67.47 / weighted-F1 66.11.
- The most important diagnostic is whether the captured visual unimodal head rises above neutral/base-rate behavior.
- Missing visual evidence is retained as a row rather than dropping utterances, preserving dialogue structure.
