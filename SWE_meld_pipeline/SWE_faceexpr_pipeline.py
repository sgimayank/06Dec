"""SWE — MediaPipe correct-speaker face-expression extraction for MELD.

Extracts per-utterance sequences of:
  - 478-point dense face mesh (full-frame normalized coordinates)
  - 52 MediaPipe/ARKit blendshape coefficients (pseudo-expression channel)
  - 4x4 facial transformation matrix
  - approximate yaw/pitch/roll convenience decomposition

Production use on Colab:

  python -u SWE_faceexpr_pipeline.py --workers 8 --stride 2 --auto-upload

The default behavior is: extract (resumable) -> audit -> tar -> upload to R2.
Use --extract-only while iterating, or --archive-only after a completed extraction.
"""

import argparse
import datetime
import getpass
import glob
import math
import multiprocessing as mpproc
import os
import random
import shutil
import subprocess
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np
import pandas as pd

ROOT = os.environ.get("MELD_FAIR_ROOT", "/content/meld_fair")
CSV_DIR = os.path.join(ROOT, "csvs")
REALIGNED = os.path.join(ROOT, "realigned")
FEATS = os.path.join(ROOT, "features")
OUTROOT = os.path.join(FEATS, "faceexpr")
BBOX_CSV = os.path.join(CSV_DIR, "MELD_active_speaker_face_bboxes.csv")
MODEL = os.path.join(ROOT, "face_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

SPLITS = ["train", "dev", "test"]
EXPECTED = {"train": 9658, "dev": 1081, "test": 2467}
ARCHIVE_NAME = "SWE_meld_mediapipe_faceexpr_v1.tar"
TAROUT = os.path.join("/content", ARCHIVE_NAME)
STAGE = "/content/swe_faceexpr_archive_stage"
BUCKET = os.environ.get("SWE_R2_BUCKET", "ai-ml-files-1")
R2_KEY = os.environ.get("SWE_R2_FACEEXPR_KEY", f"meld/{ARCHIVE_NAME}")
R2_ENDPOINT = os.environ.get(
    "SWE_R2_ENDPOINT",
    "https://528b6a26667204a35fb8b881df51e605.r2.cloudflarestorage.com",
)

BLENDSHAPE_NAMES = (
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp",
    "browOuterUpLeft", "browOuterUpRight", "cheekPuff",
    "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight",
    "eyeLookDownLeft", "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight",
    "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft", "eyeLookUpRight",
    "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight", "mouthClose",
    "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
)
assert len(BLENDSHAPE_NAMES) == 52
BS_INDEX = {name: i for i, name in enumerate(BLENDSHAPE_NAMES)}
BS_NAME_ARRAY = np.array(BLENDSHAPE_NAMES, dtype="U32")

_WORKER = {}
# Set by the parent before Pool creation; inherited through fork on Colab/Linux.
_STRIDE_ACTIVE = 2


def log(msg):
    print(f"[SWE] {msg}", flush=True)


def _dia_dir(d):
    return f"{int(d):04d}"


def _lm_arr(lms):
    return np.array([[l.x, l.y, l.z] for l in lms], dtype=np.float32)


def ensure_model():
    os.makedirs(ROOT, exist_ok=True)
    if not os.path.exists(MODEL):
        log("downloading face_landmarker.task")
        urllib.request.urlretrieve(MODEL_URL, MODEL)


def ensure_python_package(module_name, pip_name=None):
    import importlib.util

    if importlib.util.find_spec(module_name) is None:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", pip_name or module_name],
            check=True,
        )


def _faceexpr_init():
    """Per-process FaceLandmarker construction; landmarker objects are not picklable."""
    global _STRIDE_ACTIVE
    import importlib

    _STRIDE_ACTIVE = int(os.environ.get("SWE_FACEEXPR_STRIDE", _STRIDE_ACTIVE))
    mpv = importlib.import_module("mediapipe.tasks.python.vision")
    mpp = importlib.import_module("mediapipe.tasks.python")
    cv2.setNumThreads(1)
    opts = mpv.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=MODEL),
        running_mode=mpv.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    _WORKER["face"] = mpv.FaceLandmarker.create_from_options(opts)
    _WORKER["ts_base"] = 0


def _matrix_from_mp(raw):
    """Convert MediaPipe matrix output to 4x4 float32, preserving its returned layout."""
    try:
        mat = np.array(raw, dtype=np.float32)
    except Exception:
        return np.zeros((4, 4), dtype=np.float32)
    mat = np.squeeze(mat)
    if mat.shape == (16,):
        mat = mat.reshape(4, 4)
    if mat.shape != (4, 4):
        return np.zeros((4, 4), dtype=np.float32)
    return mat.astype(np.float32)


def _ypr_from_matrix(mat):
    """Approximate yaw/pitch/roll in radians using a ZYX decomposition.

    The raw matrix is authoritative. The axis/sign convention of these convenience
    angles must be visually validated before publication-grade interpretation.
    """
    rot = mat[:3, :3].astype(np.float64)
    try:
        u, _, vt = np.linalg.svd(rot)
        rot = u @ vt
    except Exception:
        pass
    sy = math.sqrt(rot[0, 0] ** 2 + rot[1, 0] ** 2)
    if sy < 1e-8:
        yaw = 0.0
        pitch = math.atan2(-rot[2, 0], sy)
        roll = math.atan2(-rot[1, 2], rot[1, 1])
    else:
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        pitch = math.atan2(-rot[2, 0], sy)
        roll = math.atan2(rot[2, 1], rot[2, 2])
    return np.array([yaw, pitch, roll], dtype=np.float32)


def _faceexpr_one(job):
    """Extract face mesh + blendshapes + transform for one realigned utterance video."""
    vid, out_path, bbox_rows = job
    if os.path.exists(out_path):
        return (1, 0)
    if not os.path.exists(vid):
        return (0, 0)

    import mediapipe as mp

    stride = _STRIDE_ACTIVE
    bbox = {
        int(fr): (int(x1), int(y1), int(x2), int(y2))
        for fr, x1, y1, x2, y2 in bbox_rows
    }

    cap = cv2.VideoCapture(vid)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 23.976
    ms_per_frame = 1000.0 / fps
    # A landmarker instance is reused across videos in each worker. VIDEO mode
    # requires monotonic timestamps, so the base accumulates across jobs.
    ts_base = _WORKER.get("ts_base", 0)

    frames, faces, bss, xforms, yprs = [], [], [], [], []
    face_fidx, face_oks, bs_oks, xform_oks, crops = [], [], [], [], []

    idx = -1
    while True:
        ret, frame = cap.read()
        idx += 1
        if not ret:
            break
        frames.append(idx)
        if idx % stride != 0:
            continue

        timestamp = ts_base + int(idx * ms_per_frame)
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        face_arr = np.zeros((478, 3), dtype=np.float32)
        bs_arr = np.zeros((52,), dtype=np.float32)
        xform = np.zeros((4, 4), dtype=np.float32)
        ypr = np.zeros((3,), dtype=np.float32)
        crop_xyxy = np.array([-1, -1, -1, -1], dtype=np.int32)
        fok = bsok = xok = 0

        bb = bbox.get(idx)
        if bb is not None:
            x1, y1, x2, y2 = bb
            bw, bh = x2 - x1, y2 - y1
            ex1 = max(0, int(x1 - 0.25 * bw))
            ex2 = min(width, int(x2 + 0.25 * bw))
            ey1 = max(0, int(y1 - 0.25 * bh))
            ey2 = min(height, int(y2 + 0.25 * bh))
            crop_xyxy = np.array([ex1, ey1, ex2, ey2], dtype=np.int32)
            crop = np.ascontiguousarray(rgb[ey1:ey2, ex1:ex2])

            if crop.size:
                mim = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop)
                result = _WORKER["face"].detect_for_video(mim, timestamp)

                if result.face_landmarks:
                    face = _lm_arr(result.face_landmarks[0])
                    cw, ch = ex2 - ex1, ey2 - ey1
                    face[:, 0] = (ex1 + face[:, 0] * cw) / width
                    face[:, 1] = (ey1 + face[:, 1] * ch) / height
                    face_arr = face
                    fok = 1

                if result.face_blendshapes:
                    cats = result.face_blendshapes[0]
                    for cat in cats:
                        pos = BS_INDEX.get(getattr(cat, "category_name", ""))
                        if pos is not None:
                            bs_arr[pos] = float(cat.score)
                    bsok = int(len(cats) > 0)

                if result.facial_transformation_matrixes:
                    mat = _matrix_from_mp(result.facial_transformation_matrixes[0])
                    if np.any(mat != 0):
                        xform = mat
                        ypr = _ypr_from_matrix(mat)
                        xok = 1

        faces.append(face_arr)
        bss.append(bs_arr)
        xforms.append(xform)
        yprs.append(ypr)
        crops.append(crop_xyxy)
        face_fidx.append(idx)
        face_oks.append(fok)
        bs_oks.append(bsok)
        xform_oks.append(xok)

    cap.release()
    _WORKER["ts_base"] = ts_base + int((idx + 2) * ms_per_frame) + 1000
    if not frames:
        return (0, 0)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    tmp_path = out_path + ".tmp"
    try:
        with open(tmp_path, "wb") as fh:
            np.savez_compressed(
                fh,
                frame_idx=np.array(frames, dtype=np.int32),
                face=np.stack(faces).astype(np.float16),
                blendshapes=np.stack(bss).astype(np.float16),
                blendshape_names=BS_NAME_ARRAY,
                face_transform=np.stack(xforms).astype(np.float16),
                headpose_ypr=np.stack(yprs).astype(np.float16),
                face_frame_idx=np.array(face_fidx, dtype=np.int32),
                face_ok=np.array(face_oks, dtype=np.int8),
                bs_ok=np.array(bs_oks, dtype=np.int8),
                xform_ok=np.array(xform_oks, dtype=np.int8),
                crop_xyxy=np.array(crops, dtype=np.int32),
                video_w=width,
                video_h=height,
                stride=np.int32(stride),
            )
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        raise
    return (1, idx + 1)


def build_jobs(split=None, dia_ids=None, max_utts=None):
    bbox_df = pd.read_csv(BBOX_CSV)
    splits = [split] if split else SPLITS
    jobs = []
    for sp in splits:
        sub = bbox_df[bbox_df["Split"] == sp]
        if dia_ids:
            sub = sub[sub["Dialogue ID"].isin(dia_ids)]
        count = 0
        for (dia, utt), group in sub.groupby(["Dialogue ID", "Utterance ID"]):
            if max_utts is not None and count >= max_utts:
                break
            dia_i, utt_i = int(dia), int(utt)
            vid = os.path.join(
                REALIGNED, sp, "videos", _dia_dir(dia_i), f"dia{dia_i}_utt{utt_i}.mp4"
            )
            out = os.path.join(OUTROOT, sp, _dia_dir(dia_i), f"utt{utt_i}.npz")
            rows = [
                (
                    int(r["Frame Number"]), int(r["X Left"]), int(r["Y Top"]),
                    int(r["X Right"]), int(r["Y Bottom"]),
                )
                for _, r in group.iterrows()
            ]
            if os.path.exists(vid):
                jobs.append((vid, out, rows))
                count += 1
    return jobs


def _validate_smoke_npz(path):
    with np.load(path) as z:
        # face_transform is [T,4,4], hence ndim 3. The original notebook-cell
        # smoke test incorrectly required ndim 4 and rejected valid outputs.
        shapes_ok = (
            z["face"].ndim == 3 and z["face"].shape[1:] == (478, 3) and
            z["blendshapes"].ndim == 2 and z["blendshapes"].shape[1] == 52 and
            z["face_transform"].ndim == 3 and z["face_transform"].shape[1:] == (4, 4) and
            z["headpose_ypr"].ndim == 2 and z["headpose_ypr"].shape[1] == 3
        )
        got_outputs = bool(z["bs_ok"].any() and z["xform_ok"].any())
        return shapes_ok, got_outputs, int(z["bs_ok"].sum()), int(z["xform_ok"].sum())


def smoke_test(todo):
    """Validate model outputs in an isolated one-worker pool before the full run.

    Keeping OpenCV/MediaPipe inference out of the parent process avoids fork-after-use
    problems and prevents native landmarker state from being inherited by workers.
    """
    log("running smoke extraction on up to 3 utterances")
    smoke_path = "/content/SWE_faceexpr_smoke_test.npz"
    with mpproc.Pool(1, initializer=_faceexpr_init) as pool:
        for job in todo[:3]:
            if os.path.exists(smoke_path):
                os.remove(smoke_path)
            ok, _ = pool.apply(_faceexpr_one, ((job[0], smoke_path, job[2]),))
            if ok and os.path.exists(smoke_path):
                shapes_ok, got_outputs, n_bs, n_x = _validate_smoke_npz(smoke_path)
                log(
                    f"smoke {os.path.basename(job[0])}: shapes_ok={shapes_ok}, "
                    f"bs_frames={n_bs}, xform_frames={n_x}"
                )
                if shapes_ok and got_outputs:
                    try:
                        os.remove(smoke_path)
                    except OSError:
                        pass
                    return
    try:
        os.remove(smoke_path)
    except OSError:
        pass
    raise RuntimeError("smoke extraction did not produce valid blendshapes + transform")


def extract(split=None, dia_ids=None, workers=8, stride=2, force=False,
            max_utts=None, run_smoke=True, progress_seconds=60):
    global _STRIDE_ACTIVE
    if int(stride) < 1:
        raise ValueError("stride must be >= 1")
    if int(workers) < 1:
        raise ValueError("workers must be >= 1")
    _STRIDE_ACTIVE = int(stride)
    os.environ["SWE_FACEEXPR_STRIDE"] = str(int(stride))

    if force and os.path.isdir(OUTROOT):
        log(f"FORCE: deleting existing {OUTROOT}")
        shutil.rmtree(OUTROOT)
    os.makedirs(OUTROOT, exist_ok=True)
    ensure_python_package("mediapipe")
    ensure_model()

    jobs = build_jobs(split=split, dia_ids=dia_ids, max_utts=max_utts)
    todo = [job for job in jobs if not os.path.exists(job[1])]
    log(f"faceexpr: {len(jobs)} utterances total, {len(todo)} to do, stride={stride}")

    full_run = split is None and not dia_ids and max_utts is None
    if full_run:
        expected_total = sum(EXPECTED.values())
        if len(jobs) != expected_total:
            raise RuntimeError(f"expected {expected_total} jobs, found {len(jobs)}")
    if not todo:
        log("nothing to extract; outputs already present")
        return full_run

    if run_smoke:
        smoke_test(todo)

    state = {
        "jobs_done": 0,
        "success": 0,
        "frames": 0,
        "start": time.time(),
        "total": len(todo),
    }

    def print_progress(prefix="[SWE]"):
        total = max(state["total"], 1)
        done = state["jobs_done"]
        elapsed = max(time.time() - state["start"], 1e-6)
        pct = 100.0 * done / total
        rate_min = done / elapsed * 60.0 if done else 0.0
        eta_h = ((total - done) / (done / elapsed) / 3600.0) if done else float("inf")
        fps = state["frames"] / elapsed
        print(
            f"{prefix} faceexpr: ~{pct:.1f}% ({done}/{state['total']}) | "
            f"{rate_min:.1f} utt/min | ETA ~{eta_h:.2f} h | "
            f"{fps:.1f} decoded frames/s",
            flush=True,
        )

    def heartbeat(stop_event):
        while not stop_event.wait(progress_seconds):
            print_progress("[SWE-heartbeat]")

    log(f"faceexpr extraction starting with {workers} workers")
    print_progress("[SWE-start]")
    stop_event = threading.Event()
    heartbeat_thread = threading.Thread(target=heartbeat, args=(stop_event,), daemon=True)
    heartbeat_thread.start()
    try:
        with mpproc.Pool(int(workers), initializer=_faceexpr_init) as pool:
            for ok, nframes in pool.imap_unordered(_faceexpr_one, todo, chunksize=1):
                state["jobs_done"] += 1
                state["success"] += ok
                state["frames"] += nframes
                if state["jobs_done"] % 100 == 0:
                    print_progress()
    finally:
        stop_event.set()
        heartbeat_thread.join(timeout=2)

    print_progress("[SWE-final]")
    if state["success"] != len(todo):
        raise RuntimeError(f"only {state['success']}/{len(todo)} extraction jobs succeeded")
    return full_run


def audit_outputs(full_run=True):
    required = {
        "frame_idx", "face", "blendshapes", "blendshape_names", "face_transform",
        "headpose_ypr", "face_frame_idx", "face_ok", "bs_ok", "xform_ok",
        "crop_xyxy", "video_w", "video_h", "stride",
    }
    lines = [
        "SWE MELD MediaPipe face-expression archive — integrity manifest",
        f"created: {datetime.datetime.utcnow().isoformat()}Z",
    ]
    all_files, total_bytes = [], 0
    counts = {}
    for sp in SPLITS:
        files = sorted(glob.glob(os.path.join(OUTROOT, sp, "*", "*.npz")))
        nbytes = sum(os.path.getsize(path) for path in files)
        counts[sp] = len(files)
        total_bytes += nbytes
        all_files.extend(files)
        lines.append(f"{sp}: {len(files)} utterance npz files, {nbytes / 1e6:.1f} MB")
    total_files = len(all_files)
    lines.append(f"total: {total_files} utterance npz files, {total_bytes / 1e6:.1f} MB")
    log("audit counts: " + "; ".join(lines[2:]))

    if not all_files:
        raise RuntimeError("no faceexpr npz files found")
    if full_run:
        for sp, expected in EXPECTED.items():
            if counts.get(sp) != expected:
                raise RuntimeError(f"{sp}: expected {expected}, found {counts.get(sp)}")
        if total_files != sum(EXPECTED.values()):
            raise RuntimeError("total file count mismatch")

    random.seed(7)
    sample = [all_files[0], all_files[len(all_files) // 2], all_files[-1]]
    if len(all_files) > 3:
        sample.extend(random.sample(all_files, min(27, len(all_files))))
    bad = []
    for path in sample:
        try:
            with np.load(path) as z:
                missing = required - set(z.files)
                if missing:
                    raise ValueError("missing keys: " + ",".join(sorted(missing)))
                n = len(z["face_frame_idx"])
                face = z["face"]
                blendshapes = z["blendshapes"]
                xform = z["face_transform"]
                ypr = z["headpose_ypr"]
                if face.shape != (n, 478, 3):
                    raise ValueError(f"bad face shape {face.shape}")
                if blendshapes.shape != (n, 52):
                    raise ValueError(f"bad blendshape shape {blendshapes.shape}")
                if xform.shape != (n, 4, 4):
                    raise ValueError(f"bad transform shape {xform.shape}")
                if ypr.shape != (n, 3):
                    raise ValueError(f"bad ypr shape {ypr.shape}")
                if len(z["face_ok"]) != n or len(z["bs_ok"]) != n or len(z["xform_ok"]) != n:
                    raise ValueError("flag length mismatch")
                if z["crop_xyxy"].shape != (n, 4):
                    raise ValueError("crop_xyxy shape mismatch")
                if len(z["blendshape_names"]) != 52:
                    raise ValueError("blendshape_names length mismatch")
        except Exception as exc:
            bad.append((path, type(exc).__name__, str(exc)))

    lines.append(f"sample npz validation: {len(sample) - len(bad)}/{len(sample)} readable + schema-valid")
    if bad:
        lines.append("bad samples:")
        lines.extend(f"  {path}: {etype} {msg}" for path, etype, msg in bad[:5])
        raise RuntimeError("corrupt or schema-invalid npz files found:\n" + "\n".join(lines[-6:]))
    return "\n".join(lines), total_files, total_bytes


def _copy_code_snapshot(stage):
    code_dir = os.path.join(stage, "code")
    os.makedirs(code_dir, exist_ok=True)
    here = os.path.dirname(os.path.abspath(__file__))
    for pattern in ("SWE_*.py", "SWE_*.md", "README_SWE.md"):
        for path in glob.glob(os.path.join(here, pattern)):
            try:
                shutil.copy2(path, code_dir)
            except shutil.Error:
                pass


def build_archive(manifest):
    if os.path.isdir(STAGE):
        shutil.rmtree(STAGE)
    os.makedirs(STAGE, exist_ok=True)

    readme = """# SWE MELD MediaPipe Face-Expression Archive — README

Correct-speaker facial expression sequences for MELD, extracted from full realigned
utterance videos using MediaPipe FaceLandmarker. Active-speaker boxes from MELD-FAIR
were expanded by 25% before inference; mesh x/y coordinates were remapped back into
full-frame normalized coordinates.

## Layout

```
features/faceexpr/{train,dev,test}/{diaNNNN}/utt{N}.npz
csvs/MELD_active_speaker_face_bboxes.csv
code/                  SWE extraction/pipeline source snapshot
MANIFEST.txt           audit counts, validation, creation date, git commit
README.md              this file
```

## npz schema

```
frame_idx         int32 [T]       full decoded-frame timeline
face              fp16 [T2,478,3] dense face mesh in full-frame normalized x/y;
                                  z is MediaPipe relative depth
blendshapes       fp16 [T2,52]    MediaPipe/ARKit expression coefficients
blendshape_names  str [52]        coefficient names in stored order
face_transform    fp16 [T2,4,4]   raw MediaPipe canonical-to-observed transform
headpose_ypr      fp16 [T2,3]     approximate yaw/pitch/roll radians, ZYX decomposition
face_frame_idx    int32 [T2]      source frame index per sampled row
face_ok           int8 [T2]       face landmarks detected
bs_ok             int8 [T2]       blendshape output present
xform_ok          int8 [T2]       nonzero transform matrix present
crop_xyxy         int32 [T2,4]    expanded crop rectangle used for inference;
                                  -1 when no bbox was available
video_w, video_h  scalar          decoded video dimensions
stride            scalar          sampling stride
```

Important caveats:

1. Blendshapes are pseudo-expression coefficients, not true FACS action units.
2. The raw face_transform matrix is authoritative. headpose_ypr is a convenience
   decomposition; validate sign/axis conventions visually before publication use.
3. No smoothing, interpolation, tracking repair, AU inference, pooling, or fusion.
4. Rows with failed detection are zeros with corresponding ok flags set to 0.
5. MELD license/terms inherited: research use only, do not redistribute publicly.

Counts in this v1 archive: train 9658, dev 1081, test 2467 = 13206 utterances.
"""
    with open(os.path.join(STAGE, "README.md"), "w", encoding="utf-8", newline="") as fh:
        fh.write(readme)

    commit = subprocess.run(
        ["git", "-C", os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "rev-parse", "--short", "HEAD"],
        capture_output=True, text=True,
    ).stdout.strip()
    manifest_out = manifest + f"\npipeline git commit: {commit}\narchive: {ARCHIVE_NAME}\nr2_key: {R2_KEY}\n"
    with open(os.path.join(STAGE, "MANIFEST.txt"), "w", encoding="utf-8", newline="") as fh:
        fh.write(manifest_out)
    _copy_code_snapshot(STAGE)

    if os.path.exists(TAROUT):
        os.remove(TAROUT)
    cmd = ["tar", "cf", TAROUT, "-C", ROOT, "features/faceexpr"]
    if os.path.exists(BBOX_CSV):
        cmd.extend(["-C", CSV_DIR, "MELD_active_speaker_face_bboxes.csv"])
    cmd.extend(["-C", STAGE, "README.md", "MANIFEST.txt", "code"])
    subprocess.run(cmd, check=True)
    size_bytes = os.path.getsize(TAROUT)
    log(f"ARCHIVE READY: {TAROUT} — {size_bytes / 1e9:.2f} GB")
    return TAROUT, size_bytes


def _r2_credentials():
    """Find R2 credentials without ever printing or logging their values.

    Accepted names include both the compact SWE names and the numbered names used
    by the older cloud_setup/r2_credentials.env tooling.
    """
    active = os.environ.get("R2_ACTIVE", "1")
    candidate_pairs = [
        ("R2_AK", "R2_SK"),
        (f"R2_AK_{active}", f"R2_SK_{active}"),
        ("R2_AK_1", "R2_SK_1"),
        ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"),
        ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"),
    ]
    pairs = []
    for pair in candidate_pairs:
        if pair not in pairs:
            pairs.append(pair)

    def colab_secret(name):
        try:
            from google.colab import userdata
            return userdata.get(name)
        except Exception:
            return None

    for getter in (os.environ.get, colab_secret):
        for ak_name, sk_name in pairs:
            ak, sk = getter(ak_name), getter(sk_name)
            if ak and sk:
                return ak, sk

    if sys.stdin is not None and sys.stdin.isatty():
        ak = getpass.getpass("R2 access key ID: ")
        sk = getpass.getpass("R2 secret access key: ")
        return ak, sk

    accepted = " or ".join(f"{a}/{s}" for a, s in pairs[:4])
    raise RuntimeError(
        "R2 credentials unavailable in this non-interactive subprocess. "
        f"Set environment variables or Colab secrets named {accepted} before launch. "
        "The local archive is already built; rerun with --archive-only after fixing credentials."
    )


def upload_archive(tar_path, size_bytes, auto_upload=False):
    do_upload = auto_upload
    if not auto_upload:
        ans = input(f"Upload {size_bytes / 1e9:.2f} GB to R2 as '{R2_KEY}'? [Y/N]: ")
        do_upload = ans.strip().upper() == "Y"
    if not do_upload:
        log(f"upload skipped — archive kept at {tar_path}")
        return False

    ensure_python_package("boto3")
    import boto3
    from boto3.s3.transfer import TransferConfig

    ak, sk = _r2_credentials()
    s3 = boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        aws_access_key_id=ak,
        aws_secret_access_key=sk,
    )
    cfg = TransferConfig(
        multipart_threshold=64 * 1024 ** 2,
        multipart_chunksize=64 * 1024 ** 2,
        max_concurrency=8,
    )
    progress = {"done": 0, "lastprint": time.time()}

    def callback(nbytes):
        progress["done"] += nbytes
        now = time.time()
        if now - progress["lastprint"] >= 10 or progress["done"] >= size_bytes:
            print(f"uploaded {progress['done'] / 1e9:.2f}/{size_bytes / 1e9:.2f} GB", flush=True)
            progress["lastprint"] = now

    log(f"uploading to r2://{BUCKET}/{R2_KEY}")
    s3.upload_file(tar_path, BUCKET, R2_KEY, Config=cfg, Callback=callback)
    head = s3.head_object(Bucket=BUCKET, Key=R2_KEY)
    remote_bytes = int(head["ContentLength"])
    status = "MATCH" if remote_bytes == size_bytes else "MISMATCH!!"
    log(f"VERIFY: remote bytes {remote_bytes} / local bytes {size_bytes} — {status}")
    if remote_bytes != size_bytes:
        raise RuntimeError("R2 upload size mismatch")
    log("faceexpr archive upload complete")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=2,
                        help="sample every Nth frame; 2 aligns with holistic face rows")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--split", choices=SPLITS, default=None)
    parser.add_argument("--dia", type=int, nargs="*", default=None)
    parser.add_argument("--max-utts", type=int, default=None)
    parser.add_argument("--force", action="store_true",
                        help="delete existing faceexpr outputs before extraction")
    parser.add_argument("--skip-smoke", action="store_true")
    parser.add_argument("--progress-seconds", type=int, default=60)
    parser.add_argument("--extract-only", action="store_true")
    parser.add_argument("--archive-only", action="store_true")
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--auto-upload", action="store_true")
    args = parser.parse_args()

    if args.archive_only:
        manifest, _, _ = audit_outputs(full_run=True)
        tar_path, size_bytes = build_archive(manifest)
        if not args.skip_upload:
            upload_archive(tar_path, size_bytes, auto_upload=args.auto_upload)
        return

    full_run = extract(
        split=args.split,
        dia_ids=args.dia,
        workers=args.workers,
        stride=args.stride,
        force=args.force,
        max_utts=args.max_utts,
        run_smoke=not args.skip_smoke,
        progress_seconds=args.progress_seconds,
    )
    if args.extract_only:
        return
    if not full_run:
        log("subset extraction complete; archive/upload skipped because this is not the full run")
        return

    manifest, _, _ = audit_outputs(full_run=True)
    tar_path, size_bytes = build_archive(manifest)
    if not args.skip_upload:
        upload_archive(tar_path, size_bytes, auto_upload=args.auto_upload)


if __name__ == "__main__":
    main()
