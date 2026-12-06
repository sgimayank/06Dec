# SWE MELD Correct-Speaker Face-Crop Dataset — Archive README

## What this archive is

Per-frame **correct-speaker face crops** for the MELD emotion-recognition-in-
conversation dataset, produced by the SWE pipeline (repo: `sgimayank/06Dec`,
folder `SWE_meld_pipeline/`). Unlike the original MELD visual features — which
used a largest-face heuristic that frequently locks onto the wrong (listening)
speaker — these crops track the **active speaker's** face, using bounding boxes
derived from the MELD-FAIR project's active-speaker annotations applied to
temporally realigned utterance videos.

## Archive contents

```
faces/{train,dev,test}/{diaDir}/{uttDir}/{frame:04d}.jpg
    tight bounding-box crops, variable native resolution, JPEG
    frame numbers are indices into the REALIGNED utterance video
    (see below), sampled at stride 5 (~5 fps, ~200 ms spacing)

csvs/
    MELD_active_speaker_face_bboxes.csv   per-frame bbox (X Left, Y Top, X Right,
                                          Y Bottom, Frame Number) + utterance metadata
    MELD_video_realignment_timestamps.csv mapping from realigned utterance videos
                                          back to original MELD clips/timestamps
    (remaining csvs: MELD-FAIR metadata used by the pipeline)

code/
    SWE_meld_fair_colab.py   the exact pipeline script that produced this archive
    supporting SWE_* files   extraction/monitoring utilities

MANIFEST.txt                 audit: file counts, sizes, sample verification,
                             creation date, pipeline version (git commit)
```

## Provenance — how the crops were made

1. **Temporal realignment.** MELD utterance videos were re-assembled from the
   original raw dialogue clips using `MELD_video_realignment_timestamps.csv`
   (ffmpeg per-segment trim + concat). Videos retain native ~24 fps timing.
2. **Active-speaker bboxes.** `MELD_active_speaker_face_bboxes.csv` provides
   per-frame bounding boxes of the speaking face only (not listeners).
3. **Cropping at stride 5.** Every 5th frame of each realigned utterance
   video was cropped to its bbox rectangle — ~5 fps effective sampling
   (~200 ms), indices unchanged so frame numbers stay consistent with the CSV.

Intended consumers: per-frame deep feature extraction (HSEmotion, MARLIN,
DFER-CLIP, AU extractors), temporal pooling research, ensemble ERC.

## Known properties and caveats

- ~13.2k utterances have at least one crop; a few hundred utterances
  (mostly train) have NO bbox rows at all (face occluded/turned) and hence
  no crops. Treat "no visual channel" as a flag, not corruption.
- Not every sampled frame has a bbox (detector dropouts); gaps in frame
  numbering are expected — average coverage ~10 crops/utterance.
- Crops are variable-size tight rectangles; resize/letterbox at extraction
  time. No black padding was added anywhere.
- Videos are NOT included: they are intermediate artifacts regenerable from
  MELD.Raw + the realignment CSV in ~1 h using the included code.
- MELD is a research dataset with its own license/terms. This archive
  inherits those terms — use for research only, do not redistribute publicly.

## Regenerating from scratch (if ever needed)

```
git clone https://github.com/sgimayank/06Dec
# download MELD.Raw (~10.9 GB), extract, then:
python SWE_meld_pipeline/SWE_meld_fair_colab.py download   # or manual
python SWE_meld_pipeline/SWE_meld_fair_colab.py csvs
python SWE_meld_pipeline/SWE_meld_fair_colab.py assemble   # ~65 min on 8 cores
python SWE_meld_pipeline/SWE_meld_fair_colab.py crop       # ~10 min
```

Requires: ffmpeg, python3, opencv, pandas. GPU not needed for this stage.
