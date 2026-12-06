"""SWE — MELD-FAIR pipeline, Colab edition.

Self-contained re-implementation of the CPU stages of MELD-FAIR
(github.com/knowledgetechnologyuhh/MELD-FAIR) that do NOT require TalkNet
or ASR — the active-speaker bounding boxes and realignment timestamps are
already published as CSVs and are downloaded directly from the repo.

Stages (run in order, each is idempotent / resumable):

  python SWE_meld_fair_colab.py download      # MELD.Raw.tar.gz + nested tars
  python SWE_meld_fair_colab.py csvs          # fetch the 5 published CSVs
  python SWE_meld_fair_colab.py assemble      # realigned mp4s (ffmpeg)
  python SWE_meld_fair_colab.py crop          # speaker face crops (cv2)
  python SWE_meld_fair_colab.py features      # visual features -> npz
  python SWE_meld_fair_colab.py all           # everything

Designed to run on a Colab VM (paths default to /content/meld_fair) but
works on any Linux box with ~25 GB free disk.

Key paths (override with env vars):
  MELD_FAIR_ROOT   default /content/meld_fair
  MELD_RAW_DIR     default $MELD_FAIR_ROOT/MELD.Raw
"""

import argparse
import os
import subprocess
import sys
import urllib.request

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ config
ROOT = os.environ.get("MELD_FAIR_ROOT", "/content/meld_fair")
RAW = os.environ.get("MELD_RAW_DIR", os.path.join(ROOT, "MELD.Raw"))
CSV_DIR = os.path.join(ROOT, "csvs")
REALIGNED = os.path.join(ROOT, "realigned")
FACES = os.path.join(ROOT, "faces")
FEATS = os.path.join(ROOT, "features")

MELD_TAR_URL = (
    "https://huggingface.co/datasets/declare-lab/MELD/resolve/main/MELD.Raw.tar.gz"
)
MELD_TAR = os.path.join(RAW, "..", "MELD.Raw.tar.gz")

# raw split dir names inside MELD.Raw (verified against the tar listing)
RAW_SPLIT_DIRS = {
    "train": "train_splits",
    "dev": "dev_splits_complete",
    "test": "output_repeated_splits_test",
}
SPLITS = ["train", "dev", "test"]

# MELD-FAIR published CSVs (raw.githubusercontent.com)
CSV_BASE = "https://raw.githubusercontent.com/knowledgetechnologyuhh/MELD-FAIR/main/csvs"
CSV_FILES = [
    "MELD_video_realignment_timestamps.csv",
    "MELD_active_speaker_face_bboxes.csv",
    "realigned_train_sent_emo.csv",
    "realigned_dev_sent_emo.csv",
    "realigned_test_sent_emo.csv",
]

TS_CSV = os.path.join(CSV_DIR, "MELD_video_realignment_timestamps.csv")
BBOX_CSV = os.path.join(CSV_DIR, "MELD_active_speaker_face_bboxes.csv")

# from MELD-FAIR config.py
ALT_FPS_DIAS = {
    "train": {128, 203, 383, 517, 710, 967},
    "dev": {88},
    "test": {184},
}
CROP_STRIDE = 5  # keep every 5th frame ~= 4.8-5 fps (~200 ms)
MAIN_FPS = 24000 / 1001
ALT_FPS = 25.0


def log(msg):
    print(f"[SWE] {msg}", flush=True)


def _dia_dir(d):
    return f"{int(d):04d}"


def _utt_dir(u):
    return f"{int(u):02d}"


# ------------------------------------------------------------------ stage 1
def stage_download():
    os.makedirs(ROOT, exist_ok=True)
    tar_path = os.path.abspath(MELD_TAR)
    if not os.path.exists(tar_path):
        log(f"downloading {MELD_TAR_URL}")
        urllib.request.urlretrieve(MELD_TAR_URL, tar_path)
    # top-level extract -> MELD.Raw/{train,dev,test}.tar.gz + csvs
    if not os.path.isdir(RAW):
        log("extracting top-level tar")
        subprocess.run(["tar", "-xzf", tar_path, "-C", ROOT], check=True)
    # nested per-split tars
    for name in ("train", "dev", "test"):
        nested = os.path.join(RAW, f"{name}.tar.gz")
        marker = os.path.join(RAW, RAW_SPLIT_DIRS[name])
        if os.path.exists(nested) and not os.path.isdir(marker):
            log(f"extracting nested {name}.tar.gz")
            subprocess.run(["tar", "-xzf", nested, "-C", RAW], check=True)
    # sanity
    for sp, d in RAW_SPLIT_DIRS.items():
        p = os.path.join(RAW, d)
        n = len([f for f in os.listdir(p) if f.endswith(".mp4")]) if os.path.isdir(p) else 0
        log(f"{sp}: {n} mp4 in {d}")


# ------------------------------------------------------------------ stage 2
def stage_csvs():
    os.makedirs(CSV_DIR, exist_ok=True)
    for f in CSV_FILES:
        dst = os.path.join(CSV_DIR, f)
        if not os.path.exists(dst):
            log(f"fetching {f}")
            urllib.request.urlretrieve(f"{CSV_BASE}/{f}", dst)
    log("csvs ready")



# ------------------------------------------------------- progress reporter
class _ProgressReporter:
    """Background thread printing approx progress every `interval` seconds."""
    def __init__(self, total, label, interval=120):
        import threading
        self.total = max(total, 1)
        self.label = label
        self.interval = interval
        self.done = 0
        self._stop = threading.Event()
        self._t0 = __import__("time").time()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def _loop(self):
        import time
        while not self._stop.wait(self.interval):
            self._report()

    def tick(self, n=1):
        self.done += n

    def _report(self):
        import time
        el = time.time() - self._t0
        pct = 100.0 * self.done / self.total
        rate = self.done / max(el, 1) * 60
        eta_min = (self.total - self.done) / max(rate, 1e-9) if rate else float("inf")
        log(f"{self.label}: ~{pct:.1f}% ({self.done}/{self.total}) "
            f"| {rate:.1f}/min | ETA ~{eta_min/60:.1f} h" if rate
            else f"{self.label}: starting...")

    def finish(self):
        self._stop.set()
        self._report()


# ------------------------------------------------------------------ stage 3
def _assemble_one(job):
    """Worker: assemble ONE realigned utterance video. Must be top-level
    (picklable) for multiprocessing."""
    split, dia, utt, segments, raw_dir, dia_folder, fps = job
    out_path = os.path.join(dia_folder, f"dia{dia}_utt{utt}.mp4")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return ("ok", split, dia, utt)
    os.makedirs(dia_folder, exist_ok=True)
    tmp_dir = os.path.join(dia_folder, f"tmp_{dia}_{utt}")
    os.makedirs(tmp_dir, exist_ok=True)
    list_path = os.path.join(dia_folder, f"tmp_{dia}_{utt}.txt")
    n = 0
    with open(list_path, "w") as lst:
        for odia, outt, start_ts, end_ts in segments:
            src = os.path.join(raw_dir, f"dia{odia}_utt{outt}.mp4")
            if not os.path.exists(src):
                continue
            tmpv = os.path.join(tmp_dir, f"v{n}.mp4")
            cmd = [
                "ffmpeg", "-y", "-threads", "1", "-i", src,
                "-ss", f"{start_ts}", "-to", f"{end_ts}",
                "-c:v", "libx264", "-preset", "ultrafast",
                "-ac", "2", "-c:a", "aac",
                "-b:a", "127k", "-r", f"{fps}", tmpv,
            ]
            if subprocess.call(cmd, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL) == 0:
                lst.write(f"file '{tmpv}'\n")
                n += 1
    ok = False
    if n:
        cmd = [
            "ffmpeg", "-y", "-threads", "1", "-f", "concat", "-safe", "0",
            "-i", list_path, "-c:v", "libx264", "-preset", "ultrafast",
            "-ac", "2", "-c:a", "aac",
            "-b:a", "127k", "-r", f"{fps}", out_path,
        ]
        ok = subprocess.call(cmd, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL) == 0
    # cleanup
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)
    try:
        os.remove(list_path)
    except OSError:
        pass
    return ("ok" if ok else "fail", split, dia, utt)


def stage_assemble(split=None, dia_ids=None, workers=None):
    """Assemble realigned videos in parallel (one worker per utterance)."""
    import multiprocessing as mp

    ts = pd.read_csv(TS_CSV)
    splits = [split] if split else SPLITS
    jobs = []
    for sp in splits:
        sub = ts[ts["Split"] == sp]
        if dia_ids:
            sub = sub[sub["Dialogue ID"].isin(dia_ids)]
        raw_dir = os.path.join(RAW, RAW_SPLIT_DIRS[sp])
        for (dia, utt), g in sub.groupby(["Dialogue ID", "Utterance ID"]):
            dia_folder = os.path.join(REALIGNED, sp, "videos", _dia_dir(dia))
            fps = ALT_FPS if dia in ALT_FPS_DIAS.get(sp, set()) else MAIN_FPS
            segments = [
                (int(r["Original Dialogue ID"]), int(r["Original Utterance ID"]),
                 float(r["Start Time"]), float(r["End Time"]))
                for _, r in g.iterrows()
            ]
            jobs.append((sp, int(dia), int(utt), segments, raw_dir, dia_folder, fps))

    todo = [j for j in jobs
            if not os.path.exists(os.path.join(j[5], f"dia{j[1]}_utt{j[2]}.mp4"))]
    log(f"assemble: {len(jobs)} utterances total, {len(todo)} to do "
        f"({len(jobs)-len(todo)} already exist)")

    nw = workers or min(os.cpu_count() or 4, 12)
    log(f"assemble: using {nw} workers")
    made = failed = 0
    prog = _ProgressReporter(len(todo), "assemble").start()
    with mp.Pool(nw) as pool:
        for res in pool.imap_unordered(_assemble_one, todo, chunksize=4):
            made += int(res[0] == "ok")
            failed += int(res[0] == "fail")
            prog.tick()
    prog.finish()
    log(f"assemble done: {made} ok, {failed} failed")


# ------------------------------------------------------------------ stage 4
def _crop_one(job):
    """Worker: crop speaker faces for ONE utterance video."""
    vid, out_dir, bbox_rows = job
    existing = [f for f in os.listdir(out_dir) if f.endswith(".jpg")] \
        if os.path.isdir(out_dir) else []
    if existing:
        return len(existing)
    if not os.path.exists(vid):
        return 0
    os.makedirs(out_dir, exist_ok=True)

    import cv2
    cv2.setNumThreads(1)
    by_frame = {int(fr): (int(x1), int(y1), int(x2), int(y2))
                for fr, x1, y1, x2, y2 in bbox_rows}
    total = 0
    cap = cv2.VideoCapture(vid)
    idx = -1
    while True:
        ret, frame = cap.read()
        idx += 1
        if not ret:
            break
        if idx % CROP_STRIDE != 0:
            continue  # ~5 fps sampling: keep every 5th frame (~200 ms)
        bb = by_frame.get(idx)
        if bb is None:
            continue
        x1, y1, x2, y2 = bb
        crop = frame[max(y1, 0):y2, max(x1, 0):x2]
        if crop.size:
            cv2.imwrite(os.path.join(out_dir, f"{idx:04d}.jpg"), crop)
            total += 1
    cap.release()
    return total


def stage_crop(split=None, dia_ids=None, workers=None):
    import multiprocessing as mp

    bbox = pd.read_csv(BBOX_CSV)
    splits = [split] if split else SPLITS
    jobs = []
    for sp in splits:
        sub = bbox[bbox["Split"] == sp]
        if dia_ids:
            sub = sub[sub["Dialogue ID"].isin(dia_ids)]
        for (dia, utt), g in sub.groupby(["Dialogue ID", "Utterance ID"]):
            vid = os.path.join(
                REALIGNED, sp, "videos", _dia_dir(dia), f"dia{dia}_utt{utt}.mp4"
            )
            out_dir = os.path.join(FACES, sp, _dia_dir(dia), _utt_dir(utt))
            rows = [(int(r["Frame Number"]), int(r["X Left"]), int(r["Y Top"]),
                     int(r["X Right"]), int(r["Y Bottom"]))
                    for _, r in g.iterrows()]
            jobs.append((vid, out_dir, rows))

    todo = [j for j in jobs
            if not (os.path.isdir(j[1]) and
                    any(f.endswith(".jpg") for f in os.listdir(j[1])))]
    log(f"crop: {len(jobs)} utterances total, {len(todo)} to do")

    nw = workers or min(os.cpu_count() or 4, 12)
    log(f"crop: using {nw} workers")
    total = 0
    prog = _ProgressReporter(len(todo), "crop").start()
    with mp.Pool(nw) as pool:
        for n in pool.imap_unordered(_crop_one, todo, chunksize=4):
            total += n
            prog.tick()
    prog.finish()
    log(f"crop done: {total} crops written")


# ------------------------------------------------------------------ stage 5
def stage_features(split=None, method="geom", max_utts=None):
    """Extract per-utterance visual features from face crops -> npz.

    method="geom": MediaPipe FaceMesh geometric descriptors (CPU-friendly,
                   interpretable, emotion-relevant).
    Output: features/SWE_visual_{method}_{split}.npz with keys
      split, dia_id, utt_id, label, feat (float32 vector)
    """
    import cv2
    import importlib
    import mediapipe as mp
    mpv = importlib.import_module("mediapipe.tasks.python.vision")
    mpp = importlib.import_module("mediapipe.tasks.python")
    import glob

    os.makedirs(FEATS, exist_ok=True)
    # emotion labels from the realigned csvs (authoritative ordering)
    emo_rows = []
    for sp in ([split] if split else SPLITS):
        emo_rows.append(pd.read_csv(os.path.join(CSV_DIR, f"realigned_{sp}_sent_emo.csv")))
    emo_df = pd.concat(emo_rows, ignore_index=True)
    emo_df["Split"] = np.concatenate(
        [[sp] * len(pd.read_csv(os.path.join(CSV_DIR, f"realigned_{sp}_sent_emo.csv")))
         for sp in ([split] if split else SPLITS)]
    )

    # FaceLandmarker via tasks API (bundled model downloaded once)
    model_path = os.path.join(ROOT, "face_landmarker.task")
    if not os.path.exists(model_path):
        log("downloading face_landmarker.task (~30MB)")
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task",
            model_path,
        )
    opts = mpv.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=model_path),
        running_mode=mpv.RunningMode.IMAGE,
        num_faces=1,
    )
    landmarker = mpv.FaceLandmarker.create_from_options(opts)

    # geometric feature indices on the 478-landmark mesh
    LIP_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291]
    LIP_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
    LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    RIGHT_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
    LEFT_BROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
    RIGHT_BROW = [336, 296, 334, 293, 300, 283, 282, 295, 285, 417]
    NOSE_TIP, CHIN, FOREHEAD = 1, 152, 10

    def geom_feats(lm):
        """lm: (478,3) array of normalized landmarks -> geometric vector."""
        p = lambda i: lm[i]
        def d(a, b):
            return float(np.linalg.norm(p(a) - p(b)))
        def mean_pair(idxs):
            return float(np.mean([d(idxs[i], idxs[(i + 1) % len(idxs)])
                                  for i in range(len(idxs))]))
        feats = [
            d(61, 291),          # lip aperture (outer)
            d(78, 308),          # lip aperture (inner)
            mean_pair(LIP_OUTER),
            d(33, 263),          # inter-eye distance
            d(159, 386),
            d(145, 374),
            d(70, 300),          # brow spread
            d(105, 334),
            d(NOSE_TIP, CHIN),   # lower face length
            d(FOREHEAD, NOSE_TIP),
            float(lm[1, 1] - lm[152, 1]),   # head tilt proxy
        ]
        return feats

    rows = []
    splits = [split] if split else SPLITS
    for sp in splits:
        emo_sp = emo_df[emo_df["Split"] == sp]
        utts = emo_sp[["Dialogue_ID", "Utterance_ID"]].drop_duplicates()
        count = 0
        for _, u in utts.iterrows():
            dia, utt = int(u["Dialogue_ID"]), int(u["Utterance_ID"])
            cdir = os.path.join(FACES, sp, _dia_dir(dia), _utt_dir(utt))
            crops = sorted(glob.glob(os.path.join(cdir, "*.jpg")))
            if not crops:
                continue
            # sample up to 16 frames evenly
            idxs = np.linspace(0, len(crops) - 1, min(16, len(crops))).astype(int)
            frame_feats = []
            for ci in idxs:
                img = cv2.imread(crops[ci])
                if img is None:
                    continue
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                mpimg = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
                res = landmarker.detect(mpimg)
                if res.face_landmarks:
                    lm = res.face_landmarks[0]
                    arr = np.array([[l.x, l.y, l.z] for l in lm])
                    frame_feats.append(geom_feats(arr))
            if not frame_feats:
                continue
            F = np.stack(frame_feats)  # (T, D)
            agg = np.concatenate([
                F.mean(0), F.std(0), F.max(0) - F.min(0),
            ]).astype(np.float32)
            lab = emo_sp[(emo_sp["Dialogue_ID"] == dia) &
                         (emo_sp["Utterance_ID"] == utt)]["Emotion"].iloc[0]
            rows.append({
                "split": sp, "dia_id": dia, "utt_id": utt,
                "emotion": lab, "feat": agg,
                "n_frames": len(crops),
            })
            count += 1
            if max_utts and count >= max_utts:
                break
        out = os.path.join(FEATS, f"SWE_visual_geom_{sp}.npz")
        np.savez_compressed(
            out,
            split=np.array([r["split"] for r in rows]),
            dia_id=np.array([r["dia_id"] for r in rows]),
            utt_id=np.array([r["utt_id"] for r in rows]),
            emotion=np.array([r["emotion"] for r in rows]),
            feat=np.stack([r["feat"] for r in rows]),
            n_frames=np.array([r["n_frames"] for r in rows]),
        )
        log(f"features {sp}: {len(rows)} utterances -> {out}")


# ------------------------------------------------------------------ stage 6
HSEM_ONNX_URL = (
    "https://raw.githubusercontent.com/sgimayank/06Dec/main/"
    "SWE_models/enet_b0_8_best_vgaf_embed.onnx"
)
HSEM_ONNX = os.path.join(ROOT, "enet_b0_8_best_vgaf_embed.onnx")
HSEM_OUT = os.path.join(FEATS, "hsemotion")
N_HSEM_FRAMES = 16  # legacy constant, unused after sparse-crop switch
HSEM_MAX_FRAMES = 64  # cap frames per utterance at ~5fps (covers ~13 s)
HSEM_CLASSES = ["Anger", "Contempt", "Disgust", "Fear",
                "Happiness", "Neutral", "Sadness", "Surprise"]


def _hsem_preprocess(img):
    import cv2
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224)).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std
    return img.transpose(2, 0, 1).astype(np.float32)


def stage_hsemotion(split=None, dia_ids=None, batch_size=128):
    """Per-frame deep visual features via modified HSEmotion ONNX.
    GPU-batched flat inference across each whole dialogue; stores PER-FRAME
    sequences in fp16 so pooling is deferred to experiment time.
    Shard layout per dialogue npz:
        utt_id [U] int32 | offsets [U+1] int64 | frame_idx [F] int32 |
        emb [F,1280] fp16 | probs [F,8] fp16
    Resumable per dialogue shard."""
    import glob

    import cv2
    import onnxruntime as ort

    os.makedirs(HSEM_OUT, exist_ok=True)
    if not os.path.exists(HSEM_ONNX):
        log(f"downloading HSEmotion onnx (16 MB) -> {HSEM_ONNX}")
        urllib.request.urlretrieve(HSEM_ONNX_URL, HSEM_ONNX)

    avail = ort.get_available_providers()
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"]         if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(HSEM_ONNX, providers=prov)
    used = sess.get_providers()[0]
    log(f"hsemotion provider: {used}"
        + (" (GPU)" if used.startswith("CUDA")
           else " (CPU only - install onnxruntime-gpu for ~10x speedup)"))
    inp_name = sess.get_inputs()[0].name

    splits = [split] if split else SPLITS
    for sp in splits:
        base = os.path.join(FACES, sp)
        if not os.path.isdir(base):
            log(f"{sp}: no crops at {base} - run crop stage first")
            continue
        dias = sorted(d for d in os.listdir(base) if d.isdigit())
        if dia_ids:
            dias = [d for d in dias if int(d) in dia_ids]
        total_utts, total_frames = 0, 0
        prog = _ProgressReporter(len(dias), f"hsemotion {sp} dialogues").start()
        for d in dias:
            dia = int(d)
            shard = os.path.join(HSEM_OUT, sp, f"{dia:04d}.npz")
            if os.path.exists(shard):
                z = np.load(shard)
                if "offsets" in z.files:
                    total_utts += len(z["utt_id"])
                    total_frames += int(z["offsets"][-1])
                    prog.tick()
                    continue
                os.remove(shard)  # stale pre-redesign shard (pooled format)
            utt_dirs = sorted(
                ud for ud in os.listdir(os.path.join(base, d))
                if os.path.isdir(os.path.join(base, d, ud)))
            tasks = []
            for up, ud in enumerate(utt_dirs):
                for pp in sorted(glob.glob(os.path.join(base, d, ud, "*.jpg"))):
                    tasks.append((up, int(os.path.basename(pp)[:4]), pp))
            acc = [[] for _ in utt_dirs]
            for i in range(0, len(tasks), batch_size):
                chunk = tasks[i:i + batch_size]
                imgs, valid = [], []
                for t, (_, _, pp) in enumerate(chunk):
                    img = cv2.imread(pp)
                    if img is not None and img.size:
                        imgs.append(_hsem_preprocess(img))
                        valid.append(t)
                if not imgs:
                    continue
                outs = sess.run(None, {inp_name: np.stack(imgs)})
                logits, embs = np.asarray(outs[0]), np.asarray(outs[1])
                if logits.ndim != 2 or logits.shape[1] != 8:
                    logits, embs = embs, logits
                pr = np.exp(logits - logits.max(1, keepdims=True))
                pr /= pr.sum(1, keepdims=True)
                for j, t in enumerate(valid):
                    up, fi, _ = chunk[t]
                    acc[up].append((fi, embs[j], pr[j]))
            utt_ids, offsets, fidx, femb, fprob = [], [0], [], [], []
            for up, ud in enumerate(utt_dirs):
                items = sorted(acc[up])[:HSEM_MAX_FRAMES]
                if not items:
                    continue
                utt_ids.append(int(ud))
                for fi, e, pv in items:
                    fidx.append(fi)
                    femb.append(e)
                    fprob.append(pv)
                offsets.append(len(fidx))
            if utt_ids:
                os.makedirs(os.path.dirname(shard), exist_ok=True)
                np.savez_compressed(
                    shard,
                    utt_id=np.array(utt_ids, dtype=np.int32),
                    offsets=np.array(offsets, dtype=np.int64),
                    frame_idx=np.array(fidx, dtype=np.int32),
                    emb=np.stack(femb).astype(np.float16),
                    probs=np.stack(fprob).astype(np.float16),
                )
            total_utts += len(utt_ids)
            total_frames += len(fidx)
            prog.tick()
        prog.finish()
        log(f"hsemotion {sp}: {total_utts} utterances, {total_frames} frames")


def stage_hsem_merge(split=None):
    """Merge per-dialogue shards + labels -> SWE_hsemotion_seq_{split}.npz.
    Same per-frame concatenated layout as shards, plus per-utterance
    metadata (emotion/speaker/orig_utt_id)."""
    import glob

    splits = [split] if split else SPLITS
    for sp in splits:
        shards = sorted(glob.glob(os.path.join(HSEM_OUT, sp, "*.npz")))
        if not shards:
            log(f"{sp}: no shards - run hsemotion stage first")
            continue
        emo = pd.read_csv(os.path.join(CSV_DIR, f"realigned_{sp}_sent_emo.csv"))
        m_dia, m_utt, m_orig, m_emo, m_spk, m_off = [], [], [], [], [], [0]
        fr_idx, fr_emb, fr_prob = [], [], []
        for sh in shards:
            dia = int(os.path.basename(sh)[:4])
            z = np.load(sh)
            for i in range(len(z["utt_id"])):
                utt = int(z["utt_id"][i])
                row = emo[(emo["Dialogue_ID"] == dia) &
                          (emo["Utterance_ID"] == utt)]
                if row.empty:
                    continue
                s, e = int(z["offsets"][i]), int(z["offsets"][i + 1])
                m_dia.append(dia)
                m_utt.append(utt)
                m_orig.append(int(row["Original Utterance_ID"].iloc[0]))
                m_emo.append(row["Emotion"].iloc[0])
                m_spk.append(row["Speaker"].iloc[0])
                fr_idx.append(z["frame_idx"][s:e])
                fr_emb.append(z["emb"][s:e])
                fr_prob.append(z["probs"][s:e])
                m_off.append(m_off[-1] + (e - s))
        if not m_dia:
            log(f"merge {sp}: nothing matched")
            continue
        out = os.path.join(FEATS, f"SWE_hsemotion_seq_{sp}.npz")
        np.savez_compressed(
            out,
            split=np.array([sp] * len(m_dia)),
            dia_id=np.array(m_dia, dtype=np.int32),
            utt_id=np.array(m_utt, dtype=np.int32),
            orig_utt_id=np.array(m_orig, dtype=np.int32),
            emotion=np.array(m_emo),
            speaker=np.array(m_spk),
            offsets=np.array(m_off, dtype=np.int64),
            frame_idx=np.concatenate(fr_idx).astype(np.int32),
            emb=np.concatenate(fr_emb).astype(np.float16),
            probs=np.concatenate(fr_prob).astype(np.float16),
            classes=np.array(HSEM_CLASSES),
        )
        log(f"merge {sp}: {len(m_dia)} utterances, {m_off[-1]} frames -> {out} "
            f"({os.path.getsize(out)/1e6:.1f} MB)")


# ------------------------------------------------------- holistic landmarks
HOLI_OUT = os.path.join(FEATS, "holistic")
HOLI_MAX_PERSONS = 4
HOLI_MODELS = {
    "pose": ("pose_landmarker_heavy.task",
             "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"),
    "face": ("face_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task"),
    "hand": ("hand_landmarker.task",
             "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task"),
}
HOLI_WRISTS = (15, 16)  # pose landmark indices: left wrist, right wrist
HOLI_VIS_MIN = 0.5      # min wrist visibility to seed a hand crop
HOLI_HAND_GATE = 0.15   # max normalized wrist-to-handwrist distance
HOLI_POSE_STRIDE = 2    # run pose every 2nd frame (body motion is slow)
HOLI_FACE_STRIDE = 2    # run face mesh every 2nd frame
# hands run EVERY frame, seeded from the most recent pose result -
# staleness is at most one stride interval (~42ms at 24fps)

_HOLI = {}


def _holi_init():
    """Per-process landmarker construction (objects are not picklable)."""
    import importlib
    mpv = importlib.import_module("mediapipe.tasks.python.vision")
    mpp = importlib.import_module("mediapipe.tasks.python")
    for kind, (fname, url) in HOLI_MODELS.items():
        path = os.path.join(ROOT, fname)
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
    _HOLI["mpv"] = mpv
    def _build(delegate):
        kw = {} if delegate is None else {"delegate": delegate}
        pose = mpv.PoseLandmarker.create_from_options(mpv.PoseLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=os.path.join(ROOT, HOLI_MODELS["pose"][0]), **kw),
            running_mode=mpv.RunningMode.VIDEO, num_poses=HOLI_MAX_PERSONS))
        face = mpv.FaceLandmarker.create_from_options(mpv.FaceLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=os.path.join(ROOT, HOLI_MODELS["face"][0]), **kw),
            running_mode=mpv.RunningMode.VIDEO, num_faces=1))
        hand = mpv.HandLandmarker.create_from_options(mpv.HandLandmarkerOptions(
            base_options=mpp.BaseOptions(model_asset_path=os.path.join(ROOT, HOLI_MODELS["hand"][0]), **kw),
            running_mode=mpv.RunningMode.VIDEO, num_hands=2))
        return pose, face, hand

    _HOLI["accel"] = "cpu"
    if os.environ.get("SWE_HOLI_GPU", "1") != "0":
        try:
            gpu_del = mpp.BaseOptions.Delegate.GPU
            _HOLI["pose"], _HOLI["face"], _HOLI["hand"] = _build(gpu_del)
            _HOLI["accel"] = "gpu"
        except Exception as e:
            log(f"holistic: GPU delegate failed ({type(e).__name__}), using CPU")
    if "pose" not in _HOLI:
        _HOLI["pose"], _HOLI["face"], _HOLI["hand"] = _build(None)


def _lm_arr(lms):
    return np.array([[l.x, l.y, l.z] for l in lms], dtype=np.float32)


def _holistic_one(job):
    """Worker: native-fps holistic extraction for ONE realigned utterance video.
    Stores ALL detected persons' poses (assignment deferred), bbox-anchored
    face mesh, and hands seeded from every sufficiently-visible wrist."""
    vid, out_path, bbox_rows = job
    if os.path.exists(out_path):
        return (1, 0)
    if not os.path.exists(vid):
        return (0, 0)
    import cv2
    import mediapipe as mp
    cv2.setNumThreads(1)
    bbox = {int(fr): (int(x1), int(y1), int(x2), int(y2)) for
            fr, x1, y1, x2, y2 in bbox_rows}

    cap = cv2.VideoCapture(vid)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 23.976
    ms_per_frame = 1000.0 / fps
    # landmarker instances persist across jobs within a worker process, so
    # timestamps must accumulate across videos - restarting at 0 violates
    # VIDEO mode monotonicity on every job after the first
    ts_base = _HOLI.get("ts_base", 0)

    frames, poses, pose_ns, faces, face_oks = [], [], [], [], []
    pose_fidx, face_fidx = [], []
    _last_pose = (np.zeros((HOLI_MAX_PERSONS, 33, 4), np.float32), [])
    h_frame, h_person, h_side, h_seed, h_lm = [], [], [], [], []
    idx = -1
    while True:
        ret, frame = cap.read()
        idx += 1
        if not ret:
            break
        ts = ts_base + int(idx * ms_per_frame)
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        mim = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        frames.append(idx)

        # pose: strided - body motion is slow, inference is the dominant cost.
        # last pose result carries forward to seed hands on skipped frames.
        if idx % HOLI_POSE_STRIDE == 0:
            pose_arr = np.zeros((HOLI_MAX_PERSONS, 33, 4), np.float32)
            res = _HOLI["pose"].detect_for_video(mim, ts)
            nper = min(len(res.pose_landmarks), HOLI_MAX_PERSONS) if res.pose_landmarks else 0
            persons = []
            for pi in range(nper):
                lms = res.pose_landmarks[pi]
                P = _lm_arr(lms)
                vis = np.array([[getattr(l, "visibility", 1.0)] for l in lms], dtype=np.float32)
                pose_arr[pi] = np.concatenate([P, vis], axis=1)
                persons.append(P)
            poses.append(pose_arr)
            pose_ns.append(nper)
            pose_fidx.append(idx)
            _last_pose = (pose_arr.copy(), list(persons))
        pose_arr, persons = _last_pose

        # face mesh, bbox-anchored (correct by construction), strided
        if idx % HOLI_FACE_STRIDE == 0:
            face_arr = np.zeros((478, 3), np.float32)
            fok = 0
            bb = bbox.get(idx)
            if bb is not None:
                x1, y1, x2, y2 = bb
                bw, bh = x2 - x1, y2 - y1
                ex1 = max(0, int(x1 - 0.25 * bw)); ex2 = min(W, int(x2 + 0.25 * bw))
                ey1 = max(0, int(y1 - 0.25 * bh)); ey2 = min(H, int(y2 + 0.25 * bh))
                crop = np.ascontiguousarray(rgb[ey1:ey2, ex1:ex2])
                if crop.size:
                    fr = _HOLI["face"].detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=crop), ts)
                    if fr.face_landmarks:
                        F = _lm_arr(fr.face_landmarks[0])
                        cw, ch = ex2 - ex1, ey2 - ey1
                        F[:, 0] = (ex1 + F[:, 0] * cw) / W
                        F[:, 1] = (ey1 + F[:, 1] * ch) / H
                        face_arr = F
                        fok = 1
            faces.append(face_arr)
            face_oks.append(fok)
            face_fidx.append(idx)

        # hands: seed at every sufficiently-visible wrist of every person,
        # dedupe nearby seeds; store sparsely with person/side provenance
        seeds = []
        for pi, P in enumerate(persons):
            for side_i, wi in enumerate(HOLI_WRISTS):
                if pose_arr[pi, wi, 3] < HOLI_VIS_MIN:
                    continue
                wx, wy = float(P[wi, 0]), float(P[wi, 1])
                if any(np.hypot(wx - sx, wy - sy) < 0.05 for sx, sy, _, _ in seeds):
                    continue
                seeds.append((wx, wy, pi, side_i))
        face_scale = (bb[2] - bb[0]) / W if bb is not None else 0.0
        for seed_i, (wx, wy, pi, side_i) in enumerate(seeds):
            side = int(max(1.6 * face_scale * W if face_scale else 0,
                           0.12 * max(W, H)))
            cx, cy = wx * W, wy * H
            hx1 = int(np.clip(cx - side, 0, W - 2)); hx2 = int(np.clip(cx + side, hx1 + 2, W))
            hy1 = int(np.clip(cy - side, 0, H - 2)); hy2 = int(np.clip(cy + side, hy1 + 2, H))
            hcrop = np.ascontiguousarray(rgb[hy1:hy2, hx1:hx2])
            if hcrop.size == 0:
                continue
            # +seed_i ms: VIDEO mode needs strictly increasing timestamps
            # even for multiple same-frame detections (1ms offset is
            # negligible vs the ~42ms inter-frame gap)
            hr = _HOLI["hand"].detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=hcrop), ts + seed_i)
            if not hr.hand_landmarks:
                continue
            hw, hh = hx2 - hx1, hy2 - hy1
            best_d, best_hd = 1e9, None
            for hl in hr.hand_landmarks:
                Hd = _lm_arr(hl)
                Hd[:, 0] = (hx1 + Hd[:, 0] * hw) / W
                Hd[:, 1] = (hy1 + Hd[:, 1] * hh) / H
                dw = float(np.hypot(Hd[0, 0] - wx, Hd[0, 1] - wy))
                if dw < best_d:
                    best_d, best_hd = dw, Hd
            if best_hd is not None and best_d < HOLI_HAND_GATE:
                h_frame.append(idx); h_person.append(pi); h_side.append(side_i)
                h_seed.append([wx, wy]); h_lm.append(best_hd)

    cap.release()
    _HOLI["ts_base"] = ts_base + int((idx + 2) * ms_per_frame) + 1000
    if not frames:
        return (0, 0)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(
        out_path,
        frame_idx=np.array(frames, dtype=np.int32),
        pose=np.stack(poses).astype(np.float16) if poses else np.zeros((0, HOLI_MAX_PERSONS, 33, 4), np.float16),
        pose_frame_idx=np.array(pose_fidx, dtype=np.int32),
        pose_n=np.array(pose_ns, dtype=np.int8),
        face=np.stack(faces).astype(np.float16) if faces else np.zeros((0, 478, 3), np.float16),
        face_frame_idx=np.array(face_fidx, dtype=np.int32),
        face_ok=np.array(face_oks, dtype=np.int8),
        hand_frame=np.array(h_frame, dtype=np.int32),
        hand_person=np.array(h_person, dtype=np.int8),
        hand_side=np.array(h_side, dtype=np.int8),
        hand_seed=np.array(h_seed, dtype=np.float16) if h_seed else np.zeros((0, 2), np.float16),
        hand_lm=np.stack(h_lm).astype(np.float16) if h_lm else np.zeros((0, 21, 3), np.float16),
        video_w=W, video_h=H,
    )
    return (1, idx + 1)


def stage_holistic(split=None, dia_ids=None, workers=None):
    """Native-fps holistic landmark extraction over realigned utterance videos.
    Parallel across utterances; resumable per utterance npz."""
    import multiprocessing as mp

    bbox = pd.read_csv(BBOX_CSV)
    splits = [split] if split else SPLITS
    jobs = []
    for sp in splits:
        sub = bbox[bbox["Split"] == sp]
        if dia_ids:
            sub = sub[sub["Dialogue ID"].isin(dia_ids)]
        for (dia, utt), g in sub.groupby(["Dialogue ID", "Utterance ID"]):
            vid = os.path.join(
                REALIGNED, sp, "videos", _dia_dir(dia), f"dia{dia}_utt{utt}.mp4")
            out = os.path.join(HOLI_OUT, sp, _dia_dir(dia), f"utt{utt}.npz")
            rows = [(int(r["Frame Number"]), int(r["X Left"]), int(r["Y Top"]),
                     int(r["X Right"]), int(r["Y Bottom"])) for _, r in g.iterrows()]
            jobs.append((vid, out, rows))

    todo = [j for j in jobs if not os.path.exists(j[1]) and os.path.exists(j[0])]
    log(f"holistic: {len(jobs)} utterances total, {len(todo)} to do")
    if not todo:
        return
    for kind, (fname, url) in HOLI_MODELS.items():
        path = os.path.join(ROOT, fname)
        if not os.path.exists(path):
            log(f"downloading {fname}")
            urllib.request.urlretrieve(url, path)

    nw = workers or min(os.cpu_count() or 4, 12)
    log(f"holistic: using {nw} workers")
    prog = _ProgressReporter(len(todo), "holistic").start()
    done, frames_done = 0, 0
    import time as _time
    t_start = _time.time()
    with mp.Pool(nw, initializer=_holi_init) as pool:
        for n, nf in pool.imap_unordered(_holistic_one, todo, chunksize=1):
            done += n
            frames_done += nf
            prog.tick()
    prog.finish()
    dt = max(_time.time() - t_start, 1)
    log(f"holistic done: {done} utterances, {frames_done} frames, "
        f"{frames_done / dt:.1f} frames/s aggregate")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["download", "csvs", "assemble", "crop",
                                      "features", "hsemotion", "hsem_merge", "holistic", "all"])
    ap.add_argument("--split", choices=SPLITS, default=None)
    ap.add_argument("--dia", type=int, nargs="*", default=None,
                    help="limit to these dialogue ids (smoke test)")
    ap.add_argument("--method", default="geom")
    ap.add_argument("--max-utts", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel worker processes (default: cpu_count, capped at 12)")
    args = ap.parse_args()

    if args.stage in ("download", "all"):
        stage_download()
    if args.stage in ("csvs", "all"):
        stage_csvs()
    if args.stage in ("assemble", "all"):
        stage_assemble(args.split, args.dia, args.workers)
    if args.stage in ("crop", "all"):
        stage_crop(args.split, args.dia, args.workers)
    if args.stage in ("features", "all"):
        stage_features(args.split, args.method, args.max_utts)
    if args.stage in ("hsemotion", "all"):
        stage_hsemotion(args.split, args.dia)
    if args.stage in ("hsem_merge", "all"):
        stage_hsem_merge(args.split)
    if args.stage in ("holistic", "all"):
        stage_holistic(args.split, args.dia, args.workers)


if __name__ == "__main__":
    main()
