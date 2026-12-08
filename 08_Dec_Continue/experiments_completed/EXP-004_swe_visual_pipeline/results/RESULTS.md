# EXP-004 results — pipeline stage counts and archives

## Stage results (Colab production run, 2026-12-06/07)

| Stage | Result |
|---|---|
| MELD.Raw download | 10.88 GB tarball, extracted; ~10k train + dev + test mp4s verified (Modal) |
| MELD-FAIR CSVs | 5 CSVs staged |
| Assemble (realigned mp4s) | **13,625 utterances, 0 failed** (~65 min on 8 cores; 9,168 remaining done at ~141.5/min) |
| Crop (active-speaker, stride 5) | **135,932 crops** over 13,206 utterance dirs (~10 crops/utt avg), 13,206/13,206 done at ~1,351/min |
| Smoke: dev dia 0–2 | 1,219 crops from 3 dialogues; sample crop `SWE_sample_crop.jpg` inspected |
| Geometric features smoke | `SWE_visual_geom_dev.npz`: 33-dim, 10 utterances, emotions {joy,neutral,sadness,surprise} |
| HSEmotion extraction | train 9,655 utts / 98,819 frames (230.2 MB); dev 1,080 / 11,295 (26.4 MB); test 2,463 / 25,793 (60.1 MB); ~12 min train on T4; GPU onnxruntime |
| Holistic landmarks | **13,182 utterances / 818,876 frames**, 142.5 frames/s aggregate (~1.5 h; +24 smoke utts = 13,206 npz total); CPU MediaPipe, 8 workers |
| Face-expression | **13,206 utterances**, ~474 decoded frames/s, ~30 min; per-utt npz train 563.0 / dev 65.5 / test 148.1 MB |

## Archive audits (all passed before upload)

| Archive | Audit | Tar size | R2 verify |
|---|---|---:|---|
| faces | train 98,831 crops/9,655 dirs · dev 11,295/1,080 · test 25,806/2,463 = 135,932; 30/30 sample decode OK; bbox csv 659,894 rows; commit `ddf77cf` | 2.14 GB | size MATCH |
| hsemotion | per split: emb `[F,1280]` fp16, probs `[F,8]` rowsum maxerr 0.0004; label sanity: mean prob Happiness in joy utts > non-joy; commit `82fa508` | 0.95 GB | size MATCH |
| holistic | 13,206 npz (train 9,658 / dev 1,081 / test 2,467), 841.5 MB raw; 30/30 schema-valid (`pose [T2,4,33,4]`, `face [T2,478,3]`, fp16); commit `1cc6800` | 852,398,080 B | **byte MATCH** |
| faceexpr | 13,206 npz, 776.6 MB raw (563.0/65.5/148.1 per split) | 807,464,960 B | **byte MATCH** |

## Feature schemas (pointer summary)

- **faces**: `faces/{split}/{diaDir}/{uttDir}/{frame:04d}.jpg`, tight bboxes,
  frame idx into realigned video, ~5 fps.
- **hsemotion**: `SWE_hsemotion_seq_{split}.npz` — per-utt `dia_id, utt_id,
  orig_utt_id, emotion, speaker, offsets`; per-frame `emb fp16 [F,1280]`,
  `probs fp16 [F,8]` (softmaxed), `frame_idx`. Classes = HSEmotion AffectNet
  8: Anger, Contempt, Disgust, Fear, Happiness, Neutral, Sadness, Surprise.
  Cap: >64 crop-frames (~13 s) truncated.
- **holistic**: `features/holistic/{split}/{dia}/{utt}.npz` — `frame_idx`,
  `pose [T2,4,33,4] fp16` + `pose_frame_idx`/`pose_n`, `face [T2,478,3] fp16`
  + `face_frame_idx`/`face_ok`, `video_w/h`. Stride 2. Hands dropped.
- **faceexpr**: per-utt npz; schema inside the tar's `README.md`/`MANIFEST.txt`
  (produced by `SWE_faceexpr_pipeline.py`, not yet in local mirror).

## Coverage caveats

- Realigned videos: 13,625 utterances; crops exist for ~13.2k utterance dirs
  (a few hundred mostly-train utterances have no bbox rows at all).
- Utterance-count differences between stages are structural: crop/hsemotion
  iterate utterances *with* bbox/crop rows (13,198 dirs), holistic/faceexpr
  iterate all realigned utterance videos (13,206 npz incl. 24 dev smoke).
- Videos themselves are NOT archived (regenerable in ~1 h from MELD.Raw +
  CSVs via the included code).
