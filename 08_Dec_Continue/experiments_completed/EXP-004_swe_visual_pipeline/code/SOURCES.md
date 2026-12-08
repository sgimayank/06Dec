# EXP-004 — code & doc sources

| Artifact | Location |
|---|---|
| Main pipeline driver (all stages) | GitHub `sgimayank/06Dec` → `SWE_meld_pipeline/SWE_meld_fair_colab.py`; local mirror `SWE_meld_pipeline/SWE_meld_fair_colab.py` |
| Face-expression pipeline | GitHub `sgimayank/06Dec` → `SWE_meld_pipeline/SWE_faceexpr_pipeline.py` (**missing from local mirror — run `git pull` in `SWE_meld_pipeline/` or re-clone**) |
| MELD download helper | `SWE_meld_pipeline/SWE_00_download_meld.py`, `SWE_meld_download.py` |
| Modal (smoke-only) pipeline | `SWE_meld_pipeline/SWE_meld_fair_pipeline.py` |
| HSEmotion standalone reference | `SWE_meld_pipeline/SWE_hsemotion_extract.py` |
| Holistic smoke utilities | `SWE_meld_pipeline/SWE_holistic_{smoke,modal_test}.py` |
| Monitor/debug utils | `SWE_meld_pipeline/SWE_{monitor,debug_ls}.py` |
| Upstream MELD-FAIR repo (reference only, we reimplemented CPU stages) | `SWE_meld_pipeline/SWE_MELD_FAIR/` |
| MediaPipe models | `SWE_meld_pipeline/SWE_mp_models/{face,hand,pose}_landmarker*.task` |
| Docs | `SWE_meld_pipeline/{README_SWE,SWE_KT,SWE_ARCHIVE_README,SWE_HSEMOTION_README}.md` |
| End-to-end run notebook | `CodeDump/SWE_06Dec.ipynb` (cells 0–13: download → git-sync → smoke → full assemble/crop → 4 archive+upload cells) |
| Run logs | `SWE_meld_pipeline/SWE_{smoke,download,extract,fullrun}.log` |
| Archives | R2 `meld/SWE_meld_{faces_v1,hsemotion_seq_v1,holistic_v1,mediapipe_faceexpr_v1}.tar` — `../../cloud/R2_ARTIFACTS.md` |

## Stage CLI (on the Colab VM / any Linux box, ~25 GB disk)

```bash
python SWE_meld_fair_colab.py download
python SWE_meld_fair_colab.py csvs
python SWE_meld_fair_colab.py assemble          # ~65 min, 8 workers
python SWE_meld_fair_colab.py crop              # ~10 min
python SWE_meld_fair_colab.py features          # geometric features -> npz
python SWE_meld_fair_colab.py hsemotion         # GPU onnxruntime
python SWE_meld_fair_colab.py hsem_merge
python SWE_meld_fair_colab.py holistic          # CPU MediaPipe, resumable
python SWE_faceexpr_pipeline.py --workers 8 --stride 2 --progress-seconds 60 --auto-upload
python SWE_faceexpr_pipeline.py --archive-only --auto-upload
```

Env overrides: `MELD_FAIR_ROOT` (default `/content/meld_fair`),
`MELD_RAW_DIR`. Smoke subset: `--split dev --dia 0 1 2`.
R2 creds via Colab Secrets `R2_AK`/`R2_SK` or env vars — never hardcode in
new cells (notebook cell 5 predates this rule and contains a literal key).
