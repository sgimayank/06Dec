# EXP-002 — Full instrumented MELD reproductions (AMB-DSGDN + DiGemo)

**Status**: completed
**Dates**: 2026-12-06
**PhD objective(s)**: 1 (feature importance), 4 (validate vs literature)
**Hardware**: NVIDIA L4, torch 2.0.0+cu118, python 3.10.22

## Why

The thesis needs (a) verified literature-comparable numbers and (b) rich
per-epoch instrumentation the papers don't publish — unimodal head accuracy,
calibration, per-utterance probabilities — to answer "which features actually
drive prediction?" This experiment runs the authors' own training code
unmodified, hooked only for observation.

## How

- **Nothing upstream is edited.** Runners import the author modules and hook
  `model.forward` (probabilities) and `optimizer.step` (grad norms).
  AMB-DSGDN: instance hooks. DiGemo: class-level `DiGemo.forward` hook so it
  fires through DDP; a real 1-process nccl group preserves DDP +
  `DistributedSampler` + AdamW (`mp.spawn(nprocs=1)` equivalent).
- **Two invariants asserted every epoch** before any artifact is written:
  captured `argmax(probs)` equals the author's predictions exactly, and
  recomputed acc/wF1 match the author's within 0.02. Violations raise.
- **AMB-DSGDN**: `run_meld.sh` recipe verbatim — 20 epochs, seed 2094,
  lr 5e-5, batch 64, hidden 512. Data: AMB MELD pickle (283,679,115 B,
  sha256 `7ad660eb…`).
- **DiGemo**: README/`run.py` MELD recipe — 50 epochs, seed 260 (first of the
  published 10-seed list; `EXP2_SEEDS` widens), lr 5e-6, batch 16, hidden 512,
  win 4 4, heter layers 2 2 2. Data: DiGemo MELD pickle (282,181,201 B,
  sha256 `f14e99c0…`). `run.py` is not importable (module-scope
  `parse_args`), so its wiring is reproduced line-for-line.
- Every metric uses the paper's own evaluation sample: all 2,610 MELD test
  utterances, 7 classes, no filtering (an earlier Ekman-six variant was
  deliberately removed for comparability).
- Artifacts per run (uploaded to R2 `results/exp2/<repo>/<run_tag>/`):
  `meta.json`, `epochs.csv/.json`, `per_class_all_epochs.csv`,
  `per_class_best.csv`, `confusion_best.csv`, `utterances_best.csv`,
  `errors_top500.csv`, `gold_pred_pairs.csv`, `errors_by_emotion.csv`,
  `confidence_by_emotion.csv`, `speakers.csv`, `probs.npz`, `stdout.log`,
  `env_freeze.txt`, `summary.md` (+ `aggregate.*` for DiGemo).

## Outcome

Both baselines reproduce within published noise:

| | AMB-DSGDN | DiGemo |
|---|---|---|
| Best epoch | 19 / 20 | 37 / 50 |
| Accuracy | 67.55 | 67.47 |
| Weighted F1 | **66.00** (pub 66.06, Δ−0.06) | **66.11** (pub 65.92±0.29, Δ+0.19 ≈ 0.65σ) |
| Macro F1 | 48.60 | 49.48 |
| Params | 12,481,973 | 12,454,175 |
| Wall clock | ~100 s | ~217 s |

The substantive findings are in the per-epoch traces: the audio and visual
unimodal heads sit at the neutral base rate, AMB's adaptive modality
mechanism never fires (`modality_kept_frac = 1.0000` all 20 epochs), errors
are confident rather than uncertain, and calibration degrades with training.

## Results (detail)

`results/RESULTS.md` — best-epoch metrics, per-emotion F1 tables, confusion
pairs, speaker spread, unimodal-head table, confidence-on-errors, ECE
trajectory, cross-baseline comparison, cost accounting.

## Interpretation

- Reproduction is faithful: best epochs landed independently at 19 and 37,
  and AMB's 100 s vs the paper's 285.8 s reflects a faster GPU, not a
  different recipe.
- The fused accuracy is **text (60.73) + ~6.8 points of cross-modal
  interaction** — whether that interaction is real signal or graph artefact
  is exactly what EXP-003 measured (answer: mostly artefact of capacity, the
  unimodal channels themselves carry ~nothing).
- This run is the evidence base for objective 1 and the "validate against
  literature" half of objective 4.

## Artifacts

| What | Where |
|---|---|
| AMB run (20 objects → 17) | R2 `results/exp2/AMB-DSGDN/exp2_amb-meld_20261206T015822Z/` |
| DiGemo run | R2 `results/exp2/DiGemo/exp2_digemo-meld_20261206T020110Z/seed_260/` |
| Harness | `../exp2_meld/` — see `code/SOURCES.md` |
| Human doc | `../exp2_meld/README.md`, `../KT_exp.md` §5/§7 |

## Caveats

- DiGemo is **one seed** (260) vs a published 10-seed mean±0.29 — deltas are
  within seed noise; `EXP2_SEEDS=260,9161,...` widens it (hypothesis U7).
- AMB used the paper's single seed (2094); no seed sweep exists for either.
- `valid=0.0` in the published AMB recipe → no true validation split;
  downstream analyses that need one must carve it from train (as exp3 did).
- Upstream quirks preserved deliberately (documented in `../KT_exp.md` §4):
  empty valid loader → nan valid metrics; `thop.profile` extra batch consuming
  a DataLoader RNG draw; DiGemo's discarded sampler rebuilds → identical
  shuffle every epoch. These are part of "faithful reproduction".
