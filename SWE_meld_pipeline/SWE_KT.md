# SWE MELD Pipeline — Knowledge Transfer Document

**Purpose**: complete handover for continuing this project in a new session.
Read this first; it is the single source of truth for what exists, why, and what is next.

**Last updated**: after MediaPipe face-expression extraction completion and full-corpus blendshape EDA.

---

## 1. Project context

PhD project: **trimodal emotion recognition in conversation (ERC)** on the MELD dataset,
using ensemble learning with a **cloud-computing efficiency angle** (cost-aware feature
extraction is part of the thesis narrative). MELD = multi-party TV-show dialogue clips
(Friends etc.), ~13.6k utterances, 7 emotion labels, heavy class imbalance
(neutral dominates; fear/disgust rare).

The pipeline extracts multiple independent feature channels per utterance; pooling and
fusion are deliberately deferred to experiment time. **All channels are stored as
per-frame sequences in fp16.**

## 2. Infrastructure (unchanging facts)

- **Production runs: Google Colab** (browser, T4 GPU VM). User runs copy-paste notebook cells.
- **Smoke tests: Modal** (account `mrg-pbcoe`, volume `meld-data` containing MELD.Raw +
  MELD_FAIR CSVs). User forbade production on Modal — smoke tests only.
- **Distribution channel: GitHub repo `sgimayank/06Dec`** (public). Colab pulls code via git.
  Local mirror on the Windows machine: `C:\06 Dec Publication Reverse Engineering\SWE_meld_pipeline\`;
  git working copy at `/tmp/06Dec` (or re-clone).
- **Archive: Cloudflare R2**, bucket `ai-ml-files-1`, prefix `meld/`.
  Credentials exist in earlier session history — do NOT commit them to the repo.
- All project files are prefixed `SWE` to distinguish from third-party code.

## 3. Operational gotchas (hard-won, do not rediscover)

1. **Windows-side patch scripts must write UTF-8 explicitly** (`io.open(..., encoding='utf-8',
   newline='')`) — cp1252 corrupts em-dashes (bug `0388c6b`).
2. **Colab subprocess output is invisible** unless streamed — always use the `stream()`
   helper (Popen + line-by-line print). Every cell given to the user embeds it.
3. **User preference (explicit)**: every code cell handed over must be **self-contained**:
   git pull first, then any needed deletion of stale outputs, then the run command.
4. MediaPipe `detect_for_video` requires **monotonically increasing timestamps** per
   landmarker instance. Worker processes persist instances across jobs while each video
   restarts frame indexing at 0 — the fix accumulates a per-process timestamp base
   (`ts_base`, +1s gap between videos). This bug was invisible in single-job Modal smoke
   tests and only appeared at production scale.
5. **MediaPipe GPU delegation does not work on Colab/headless Linux** — pip wheels lack
   support, `BaseOptions.Delegate.GPU` raises RuntimeError. Pipeline attempts GPU and
   falls back to CPU automatically; holistic extraction is CPU-bound by design.
6. XNNPACK CPU accelerator logs are normal noise, as is the
   `landmark_projection_calculator` NORM_RECT warning.
7. Colab VM disk (`/content/meld_fair`) is ephemeral — features must be archived to R2
   (or Drive) before session end.
8. `getpass` inside a non-interactive notebook subprocess raises EOFError. For R2 uploads,
   credentials must be present as environment variables or Colab secrets before launching
   the subprocess. Accepted pairs: `R2_AK/R2_SK`, `R2_AK_1/R2_SK_1`,
   `R2_ACCESS_KEY_ID/R2_SECRET_ACCESS_KEY` (or AWS-standard names).

## 4. Pipeline layout

Single driver: `SWE_meld_pipeline/SWE_meld_fair_colab.py`, CLI stages:
`download, csvs, assemble, crop, features, hsemotion, hsem_merge, holistic, all`.
Smoke-test subsetting: `--split dev --dia 0 1 2` (24 utterances).

Data layout on the Colab VM (ROOT=`/content/meld_fair`):

```
MELD.Raw/             raw dataset
csvs/                 MELD-FAIR CSVs
realigned/{split}/videos/diaXXXX/dia{D}_utt{U}.mp4    13,625 utterance clips
faces/{split}/diaXXXX/{utt}/NNNN.jpg                  135,932 face crops (5fps, tight bbox)
features/SWE_hsemotion_seq_{split}.npz                HSEmotion per-frame sequences
features/holistic/{split}/diaXXXX/utt{N}.npz          landmark sequences per utterance
```

## 5. Completed milestones

### 5.1 Assemble + crop (DONE)
13,625 utterance videos assembled, 0 failed. 135,932 face crops at 5fps stride.
Crops are tight bbox crops (no padding).

### 5.2 R2 backup 1 (DONE)
`SWE_meld_faces_v1.tar` (2.14 GB) in R2 key `meld/SWE_meld_faces_v1.tar` — crops, CSVs,
SWE code, `SWE_ARCHIVE_README.md`, MANIFEST.

### 5.3 HSEmotion extraction (DONE, GPU)
Per-frame sequences fp16, GPU-batched onnxruntime-gpu. Output:
`features/SWE_hsemotion_seq_{train,dev,test}.npz`:
train 9,655 utts / 98,819 frames (230MB), dev 1,080 / 11,295 (26MB), test 2,463 / 25,793 (60MB).
Arrays: `emb [F,1280] fp16`, `probs [F,8] fp16` (softmaxed), `frame_idx [F]`,
`offsets [U+1]`, plus utt_id/emotion/speaker metadata. ONNX outputs exactly 2 heads:
`output` [B,8] logits, `onnx::Gemm_952` [B,1280]. ~12 min for train on T4.

**OPEN ISSUE**: the archive/audit cell has a boolean-indexing bug — `probs` is frame-level
[F,8] but `emotions` is utterance-level [U]; must map utterance emotions to frames via
`offsets` before indexing. Fix never delivered. **R2 upload status of hsemotion npz is
UNCERTAIN — verify and upload if missing.**

### 5.4 Holistic landmark extraction (EXTRACTION DONE — archive verification open)
Per utterance npz in `features/holistic/{split}/diaXXXX/utt{N}.npz`:
- `pose` [T2,4,33,4] fp16 — pose-LITE skeletons, up to 4 persons, stride 2, with
  `pose_frame_idx` and `pose_n` (person count per frame). x,y,z,visibility per keypoint.
  Assignment of persons to speakers is deliberately deferred.
- `face` [T2,478,3] fp16 — dense face mesh, bbox-anchored to full-frame normalized coords,
  stride 2, `face_frame_idx`, `face_ok` detection flags.
- `frame_idx` — full decoded-frame timeline.
- `video_w`, `video_h`.
- **Hand channel deliberately dropped** — wrist trajectories in pose carry the
  gesture-level signal; finger articulation was judged unnecessary for utterance-level ERC.
- GPU delegation impossible (see gotcha 5); CPU with 8-12 workers.
- Production completed 13,206/13,206 utterance npz files (train 9,658, dev 1,081,
  test 2,467), ~841.5 MB, ~818,876 decoded frames, final measured throughput
  **142.5 frames/s aggregate** on 8 CPU workers. Resumable per utterance.
- Validated on Modal smoke before production and by sampled npz schema checks after production.

**OPEN ISSUE**: archive/upload of `features/holistic/` as `SWE_meld_holistic_v1.tar`
was started on Colab, but remote/local byte equality still must be confirmed before
closing the runtime.

### 5.5 MediaPipe face-expression channel (DONE)
`SWE_faceexpr_pipeline.py` extracted correct-speaker face-expression sequences from the
full realigned videos using the same bbox-anchored crop logic as holistic:
- `face` [T2,478,3] fp16 — dense mesh, full-frame normalized x/y.
- `blendshapes` [T2,52] fp16 plus `blendshape_names` — MediaPipe/ARKit pseudo-expression
  coefficients. These are **not true FACS action units**.
- `face_transform` [T2,4,4] fp16 — raw canonical-to-observed transformation matrix;
  this is authoritative and is **not** supposed to be applied to the blendshapes.
- `headpose_ypr` [T2,3] fp16 — convenience yaw/pitch/roll ZYX decomposition in radians;
  sign/axis convention must be visually validated before publication use.
- `face_ok`, `bs_ok`, `xform_ok`, `crop_xyxy`, `face_frame_idx`, `stride` — provenance and
  validity flags.
Production settings/results: stride 2, 8 CPU workers, atomic per-utterance npz writes,
resumable. Completed **13,206/13,206 utterances** (train 9,658, dev 1,081, test 2,467),
776.6 MB feature data, final measured throughput **474 decoded frames/s**. Archive
`SWE_meld_mediapipe_faceexpr_v1.tar` (0.81 GB) was uploaded and byte-verified at
`meld/SWE_meld_mediapipe_faceexpr_v1.tar`.

Important use semantics: rows with failed detection are zero-filled, so `bs_ok`/`face_ok`
must be used for masking/interpolation. Convert fp16 to fp32 before analysis/training.
The transformation matrix describes rigid canonical-to-observed face pose; it is useful
for pose/geometry normalization and head-motion analysis but is not a missing
preprocessing step for blendshapes.

### 5.6 Face-expression exploratory data analysis (DONE, first full-corpus pass)
`SWE_faceexpr_eda.py` streams the per-utterance npz files directly from the tar archive
(no extraction copy needed) and computes distribution, temporal, artifact, spectral, and
correlation diagnostics for the 52 blendshape channels. Outputs include:
`SWE_faceexpr_eda_report.md`, per-channel CSV, all 1,326 pairwise correlations, npz arrays,
AC waveform/spectrum/distribution/correlation/jump plots. Full results archived at
`meld/SWE_meld_faceexpr_eda_v1.tar.gz` (1.0 MB, sha256
`98ca60c876eec88539ea467c0c60e145e662e36942898ae1f672d3045d77433e`).

Key full-corpus measurements (13,206 files):
- 406,840 sampled rows at effective ~12 Hz; 288,269 valid blendshape rows (**70.86%**).
  Split validity: train 70.67%, dev 72.10%, test 71.00%. Per-utterance coverage is bimodal:
  median valid fraction 0.875, but 1,164 utterances (8.81%) have zero valid rows, 3,163 have
  <50% valid rows, and 4,807 are fully valid.
- Internal detection gaps are usually short: 5,767 gaps, median length 2 samples, mean 4.0,
  p90 9; 61.4% are <=2 samples and 82.1% are <=5 samples. Short gaps are plausible
  interpolation targets; leading/trailing/long gaps should stay masked.
- 17,809 contiguous valid segments; median segment length 11 samples, mean 16.2,
  p90 38, max 138. Only 10,780 segments met length >= 8 for spectral analysis.
- Effective sampling rate median 11.99 Hz, range 11.99–12.50 Hz (Nyquist ~6 Hz).
- Most variable central-95% channels: mouthSmileL/R, eyeLookDownL/R, eyeBlinkL/R,
  browDownL/R, eye gaze channels, eyeSquintL/R, brow raises.
- Seven near-dead/negligible-range channels have max < 0.05 across all valid rows:
  `_neutral`, cheekPuff, cheekSquintL/R, noseSneerL/R, jawForward. A local raw-output
  spot audit found all 52 categories present in the expected canonical order with no exact-zero
  missing outputs, so these tiny amplitudes are authentic model behavior rather than an obvious
  mapping failure. They are practical drop candidates, though broader visual audit remains prudent.
- Abrupt strict `<0.05 ↔ >0.5` transitions are concentrated in mouthPucker
  (~7.6 events/min at 12fps), mouthSmileL/R (~6.2/5.7/min), mouthShrugLower (~5.6/min).
  These are candidate artifacts but may include real fast mouth movement.
- Spectra are broad/red-noise-like, not narrowband oscillations. Dominant peaks are often
  ~0.25–0.45 Hz but may partly reflect short-segment/window effects. f95 is commonly
  ~4–5 Hz, close to Nyquist; do not downsample further without checking blink/mouth-event loss.
  High-frequency power may be real articulation/blinks or measurement jitter.
- Strong meaningful correlations: mouthFrownL/R .952, mouthLowerDownL/R .941,
  mouthSmileL/R .936, mouthUpperUpL/R .922–.931, conjugate horizontal gaze pairs
  eyeLookInLeft+eyeLookOutRight .927 and eyeLookInRight+eyeLookOutLeft .921,
  eyeLookDownL/R .822, browDownL/R up to .772, blinkL/R within-segment .753.
  These are candidates for grouped tokens/shared dimensions, but first-pass codebooks
  should retain left/right asymmetry.

## 6. Design decisions (the why — do not relitigate without reason)

1. **Per-frame fp16 sequences for everything; pooling deferred to experiment time.**
2. **Person/gender-agnostic but NOT emotion-agnostic extractors** — emotion information
   is the signal; identity information is leakage. MELD has recurring characters
   (Rachel etc.) — identity-contaminated features leak speaker into emotion.
3. **MARLIN is identity-contaminated** (reconstruction SSL objective); planned mitigation
   is per-utterance or per-speaker mean subtraction at experiment time.
4. **Arm A/B experimental design**:
   - Arm A: zero-emotion-supervision channels — MARLIN, action units, motion/geometry
   - Arm B: + emotion-supervised channels — HSEmotion, TF-IDF text features
   The A-vs-B comparison is itself a publishable result.
5. **TF-IDF bag-of-emotions idea** (user's, well-liked): treat 8-class probs as tokens,
   IDF computed on train split only amplifies rare minority emotions — zero-training
   attention-like pooling. Extension: bag-of-visual-words via k-means on embeddings.
6. **Fine-tuning economics** (for thesis cost angle): probe ~$0-2, LoRA ~$5-25,
   full FT $20-80, SSL from scratch $2k-20k. LoRA-adapting MARLIN/DFER-CLIP on MELD
   is a candidate thesis experiment.
7. emotion2vec exists for audio ("emotionally-inclined data2vec") — check whether the
   audio pipeline uses it.
8. Extraction is re-runnable; raw videos are archived. Cheap-first extraction choices
   (pose-lite, stride) can be upgraded later if the thesis needs finer temporal detail.

## 7. Planned channels not yet built

| channel | status | notes |
|---|---|---|
| V1 HSEmotion | DONE (archive pending verify) | static emotion-supervised |
| geom landmarks (pose+face) | EXTRACTED | holistic stage; R2 byte-verify open |
| face expression pseudo-AU (MediaPipe blendshapes+pose) | DONE + EDA DONE | `SWE_faceexpr_pipeline.py`; archive in R2; first codebook-design evidence ready |
| V2 action units (py-feat/LibreFace) | not built | zero emotion supervision candidate, Arm A |
| V3 MARLIN | not built | video-native SSL face encoder, "WavLM for faces"; GPU |
| V4 DFER-CLIP | not built | FERV39k checkpoint; temporal + emotion-supervised, domain-matched to TV/movies |
| V5 head-motion trajectory | not built | pure pandas from bbox CSV, near-free, person-agnostic by construction |
| TF-IDF pooling post-proc | not built | experiment-time |

No merge stage exists for holistic — assignment/pooling is a post-processing decision.

## 8. Immediate next steps (in order)

1. **Confirm the holistic R2 byte-level upload verification** for
   `meld/SWE_meld_holistic_v1.tar` before closing the runtime.
2. **Verify hsemotion R2 upload**; fix the audit-cell offsets bug and upload if missing.
3. **Optionally visually audit a few high-jump blendshape events** against the videos to separate
   true fast motion from landmark jitter; raw category-order spot audit is already consistent.
4. **Design the first blendshape codeword/codebook experiment** using the EDA:
   drop/flag near-dead channels, clip/scale by observed central95 ranges, keep left/right
   channels separate initially, compare raw vs lightly smoothed sequences, and test scalar
   quantization versus short-temporal-window vector quantization.
5. Head-motion channel: nearly free, high value — pure CSV derivation.
6. Decide whether the true-AU channel should use LibreFace 2.0 or a cleaner py-feat v1 path.
7. MARLIN/DFER-CLIP remain later GPU channels; begin pooling/probing once enough channels are archived.

## 9. Key file inventory (Windows working dir + repo)

```
SWE_meld_fair_colab.py     main pipeline driver (all stages)
SWE_hsemotion_extract.py   hsemotion extraction (reference/standalone)
SWE_faceexpr_pipeline.py   MediaPipe blendshape + face-transform extraction/archive/upload
SWE_faceexpr_eda.py        full-corpus blendshape distribution/spectral/correlation EDA
SWE_holistic_modal_test.py Modal smoke test for holistic
SWE_holistic_smoke.py      earlier smoke utilities
SWE_meld_download.py       MELD download helpers
SWE_ARCHIVE_README.md      archive format documentation
SWE_HSEMOTION_README.md    hsemotion format documentation
README_SWE.md              general pipeline readme
SWE_KT.md                  this document
```

Repo: `github.com/sgimayank/06Dec` — push all changes; Colab pulls from it.
Commit style so far: `SWE: <description>`, incremental commits per fix.
