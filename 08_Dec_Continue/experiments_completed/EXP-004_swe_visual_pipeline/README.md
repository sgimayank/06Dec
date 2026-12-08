# EXP-004 — SWE corrected-speaker visual feature pipeline (MELD)

**Status**: completed (data production); downstream retrain pending → see
`../../experiments_ongoing/swe_corrected_visual_retrain.md`
**Dates**: 2026-12-06 → 2026-12-07
**PhD objective(s)**: 2 (enables a real multimodal ensemble), 1 (new feature
quantification), infrastructure for objective 4
**Hardware**: Modal (smoke only, user constraint) + Colab (production: CPU
8–12 workers for landmarks/crops, T4 GPU for HSEmotion ONNX)

## Why

EXP-003 proved the distributed MELD visual features (DenseNet-342 over
largest-face crops) carry no usable signal — the dedicated visual expert
scored *below* the neutral base rate. Root cause hypothesis: MELD's visual
channel was extracted with a **largest-face heuristic** that frequently locks
onto the listening non-speaker. This experiment builds the corrective: use
the published **MELD-FAIR** realignment timestamps + active-speaker bounding
boxes to produce per-frame crops of the *actual speaking face*, then extract
multiple independent deep-feature channels over them.

## How

Single driver `SWE_meld_fair_colab.py` (GitHub `sgimayank/06Dec`,
`SWE_meld_pipeline/`), stages idempotent/resumable:

`download` → `csvs` → `assemble` → `crop` → `features` → `hsemotion` →
`hsem_merge` → `holistic`; plus standalone `SWE_faceexpr_pipeline.py`.

1. **Download**: `MELD.Raw.tar.gz` (~10.9 GB) from HuggingFace
   `declare-lab/MELD`, top-level extract. Modal volume `meld-data`.
2. **CSVs**: 5 published MELD-FAIR CSVs (realignment timestamps, active-
   speaker bboxes, realigned train/dev/test sent_emo).
3. **Assemble**: per-utterance realigned mp4s via ffmpeg trim+concat using
   the timestamp CSV (native ~24 fps kept).
4. **Crop**: every 5th frame (~5 fps) cropped to the active-speaker bbox —
   tight crops, no padding.
5. **features**: MediaPipe FaceMesh geometric features →
   `SWE_visual_geom_{split}.npz` (33-dim smoke-verified).
6. **hsemotion**: HSEmotion EfficientNet-B0 (AffectNet-trained) per-frame on
   GPU-batched onnxruntime → fp16 `emb[1280]` + `probs[8]` sequences.
7. **holistic**: MediaPipe pose-lite (≤4 persons, stride 2) + dense face
   mesh (478 pts, stride 2) per utterance npz; hands deliberately dropped;
   CPU-bound (GPU delegation unavailable on Colab/headless pip wheels).
8. **faceexpr**: MediaPipe face-expression pipeline over all utterances,
   per-utterance npz, ~474 decoded frames/s on CPU.

Every stage was smoke-tested on Modal (dev dialogues 0–2, 24 utterances)
before the Colab production run. Each finished stage was audited (counts,
sample decode/schema validation) and archived as an uncompressed tar
(jpegs/npz don't benefit from gzip) with `code/` snapshot + `MANIFEST.txt` +
`README.md`, then uploaded to R2 `meld/` behind a Y/N gate with
`head_object` byte verification.

## Outcome

All four archives are on R2 and byte-verified:

| Archive | R2 key | Size | Verified |
|---|---|---:|---|
| Face crops + CSVs + code | `meld/SWE_meld_faces_v1.tar` | 2.14 GB | size MATCH |
| HSEmotion per-frame sequences | `meld/SWE_hsemotion_seq_v1.tar` | 0.95 GB | size MATCH |
| Holistic pose+face landmarks | `meld/SWE_meld_holistic_v1.tar` | 852,398,080 B | **byte-exact** |
| MediaPipe face-expression | `meld/SWE_meld_mediapipe_faceexpr_v1.tar` | 807,464,960 B | **byte-exact** |

This is the project's largest completed artifact: a corrected-speaker,
per-frame, multi-channel visual dataset for all ~13.2k MELD utterances.

## Results (detail)

`results/RESULTS.md` — per-stage counts, throughput, archive audit numbers,
npz schemas, and the coverage caveats.

## Interpretation

The pipeline converts a known data defect (wrong-speaker visual features)
into a verified, reusable asset. It does **not** yet contain a result — no
model has been retrained on these features. Its value is as the precondition
for hypothesis U1 (does the visual channel exceed base rate with correct
features?) and for the Arm A/B emotion-supervision study.

## Artifacts

| What | Where |
|---|---|
| All four archives | R2 `meld/` — see `../../cloud/R2_ARTIFACTS.md` |
| Pipeline code | GitHub `sgimayank/06Dec` → `SWE_meld_pipeline/`; local mirror `../SWE_meld_pipeline/` (note: `SWE_faceexpr_pipeline.py` exists on GitHub but is **not yet in the local mirror** — needs `git pull`) |
| Run notebook (end-to-end record) | `../../CodeDump/SWE_06Dec.ipynb` |
| Pipeline docs | `../SWE_meld_pipeline/{README_SWE,SWE_KT,SWE_ARCHIVE_README,SWE_HSEMOTION_README}.md` |
| Modal smoke logs | `../SWE_meld_pipeline/SWE_{smoke,download,extract,fullrun}.log` |

## Caveats

- Bbox CSV contains **only the active speaker** per frame — no listener faces.
- ~a few hundred utterances (mostly train) have no bbox rows → no crops;
  treat missing visual channel as a flag, not corruption.
- HSEmotion is emotion-supervised (AffectNet) → belongs to Arm B; its 8
  classes ≠ MELD's 7 — use probs as features, not label proxies.
- Holistic: persons not assigned to speakers (deferred); hands dropped.
- Colab VM disk is ephemeral — archives on R2 are the durable copy.
- MELD license inherited: research use only, no public redistribution.
- `SWE_KT.md` is stale (written mid-holistic-run); this document + the
  notebook supersede its §5.3–5.4 status claims.
