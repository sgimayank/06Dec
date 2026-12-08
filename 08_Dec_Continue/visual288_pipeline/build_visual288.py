"""Build simple utterance-level corrected-visual features for MELD.

Output feature vector (288 dims):
  260 blendshape dynamics + 24 pooled HSEmotion probabilities + 4 quality flags.
The extraction is label-free. Labelled binary probes are computed only as diagnostics.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

R2_ENDPOINT = os.environ.get(
    "R2_ENDPOINT",
    "https://528b6a26667204a35fb8b881df51e605.r2.cloudflarestorage.com",
)
R2_BUCKET = os.environ.get("R2_BUCKET", "ai-ml-files-1")
FACEEXPR_KEY = os.environ.get("FACEEXPR_KEY", "meld/SWE_meld_mediapipe_faceexpr_v1.tar")
HSEM_KEY = os.environ.get("HSEM_KEY", "meld/SWE_hsemotion_seq_v1.tar")
OUT_KEY = os.environ.get("OUT_KEY", "meld/derived/SWE_visual288_v1.npz")
RESULT_KEY = os.environ.get("RESULT_KEY", "meld/derived/SWE_visual288_v1_probe.json")
SPLITS = ("train", "dev", "test")


def log(msg: str) -> None:
    print(f"[visual288] {msg}", flush=True)


def ensure_boto3():
    try:
        import boto3
        return boto3
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "boto3"], check=True)
        import boto3
        return boto3


def r2_client():
    ak = os.environ.get("R2_AK")
    sk = os.environ.get("R2_SK")
    if not (ak and sk):
        try:
            from google.colab import userdata
            ak = ak or userdata.get("R2_AK")
            sk = sk or userdata.get("R2_SK")
        except Exception as exc:
            raise RuntimeError("R2_AK/R2_SK not available in env or Colab userdata") from exc
    boto3 = ensure_boto3()
    return boto3.client(
        "s3",
        endpoint_url=R2_ENDPOINT,
        region_name="auto",
        aws_access_key_id=ak,
        aws_secret_access_key=sk,
    )


def download_file_if_needed(s3, key: str, local: Path) -> None:
    from boto3.s3.transfer import TransferConfig

    remote_size = s3.head_object(Bucket=R2_BUCKET, Key=key)["ContentLength"]
    if local.exists() and local.stat().st_size == remote_size:
        log(f"reuse {local.name}: {remote_size/1e6:.1f} MB")
        return
    local.parent.mkdir(parents=True, exist_ok=True)
    log(f"download {key}: {remote_size/1e6:.1f} MB")
    cfg = TransferConfig(multipart_threshold=32 * 1024 * 1024, multipart_chunksize=16 * 1024 * 1024, max_concurrency=8)
    t0 = time.time()
    s3.download_file(R2_BUCKET, key, str(local), Config=cfg)
    if local.stat().st_size != remote_size:
        raise RuntimeError(f"size mismatch for {key}")
    log(f"downloaded in {time.time()-t0:.1f}s")


def read_labels(s3, split: str):
    import pandas as pd

    key = f"meld/derived/labels/realigned_{split}_sent_emo.csv"
    obj = s3.get_object(Bucket=R2_BUCKET, Key=key)
    return pd.read_csv(io.BytesIO(obj["Body"].read()))


def load_faceexpr_npz(data: bytes):
    zf = np.load(io.BytesIO(data), allow_pickle=False)
    key = "blendshapes" if "blendshapes" in zf.files else "bs"
    bs = zf[key].astype(np.float32, copy=False)
    valid = None
    for cand in ("bs_ok", "bs_oks", "blendshape_ok"):
        if cand in zf.files:
            valid = zf[cand].astype(bool).reshape(-1)
            break
    if valid is None or valid.shape[0] != bs.shape[0]:
        valid = np.any(bs != 0.0, axis=1)
    return bs, valid


def interpolate_invalid(bs: np.ndarray, valid: np.ndarray):
    if bs.shape[0] == 0 or valid.sum() == 0:
        return None
    if bool(valid.all()):
        return bs.astype(np.float32, copy=True)
    good = np.flatnonzero(valid)
    out = bs.astype(np.float32, copy=True)
    if len(good) == 1:
        out[:] = bs[good[0]]
        return out
    idx = np.arange(bs.shape[0], dtype=np.float64)
    goodf = good.astype(np.float64)
    for c in range(bs.shape[1]):
        out[:, c] = np.interp(idx, goodf, bs[good, c].astype(np.float64)).astype(np.float32)
    return out


def pooled_blendshape(bs: np.ndarray) -> np.ndarray:
    vel = np.diff(bs, axis=0) if bs.shape[0] >= 2 else np.zeros_like(bs[:1])
    feats = [bs.mean(axis=0), bs.std(axis=0), bs.max(axis=0), np.abs(vel).mean(axis=0), vel.std(axis=0)]
    return np.concatenate(feats).astype(np.float32)


def parse_faceexpr_member(name: str):
    parts = name.replace("\\", "/").split("/")
    if len(parts) < 3 or not parts[-1].endswith(".npz"):
        return None
    try:
        split = parts[-3]
        dia = int(parts[-2])
        utt = int(parts[-1].replace("utt", "").replace(".npz", ""))
    except Exception:
        return None
    if split not in SPLITS:
        return None
    return split, dia, utt


def scan_faceexpr(tar_path: Path):
    log("scanning face-expression tar")
    t0 = time.time()
    max_rows = int(os.environ.get("MAX_FACE_ROWS", "0") or "0")
    out = {}
    stats = Counter()
    with tarfile.open(str(tar_path), mode="r|") as tf:
        for member in tf:
            if max_rows and stats["seen"] >= max_rows:
                log(f"stopping early at MAX_FACE_ROWS={max_rows}")
                break
            if not member.isfile():
                continue
            parsed = parse_faceexpr_member(member.name)
            if parsed is None:
                continue
            split, dia, utt = parsed
            stats["seen"] += 1
            fh = tf.extractfile(member)
            if fh is None:
                stats["extract_error"] += 1
                continue
            try:
                bs, valid = load_faceexpr_npz(fh.read())
            except Exception:
                stats["load_error"] += 1
                continue
            T = int(bs.shape[0])
            nvalid = int(valid.sum())
            valid_frac = float(nvalid / max(T, 1))
            interp = interpolate_invalid(bs, valid)
            if interp is None:
                feat260 = np.zeros(260, dtype=np.float32)
                has_blend = 0.0
                stats["no_valid"] += 1
            else:
                feat260 = pooled_blendshape(interp)
                has_blend = 1.0
                stats["ok"] += 1
            out[(split, dia, utt)] = {
                "feat260": feat260,
                "T": float(T),
                "valid_frac": valid_frac,
                "has_blend": has_blend,
            }
            if stats["seen"] % 2500 == 0:
                log(f"faceexpr scanned {stats['seen']} rows")
    log(f"faceexpr scan complete: {len(out)} rows in {time.time()-t0:.1f}s; {dict(stats)}")
    return out, dict(stats)


def extract_hsemotion_npz(tar_path: Path, work: Path):
    dest_dir = work / "hsem_npz"
    dest_dir.mkdir(parents=True, exist_ok=True)
    wanted = {f"SWE_hsemotion_seq_{split}.npz": split for split in SPLITS}
    found = {}
    if all((dest_dir / name).exists() for name in wanted):
        log("reusing extracted HSEmotion npz files")
        return {split: dest_dir / name for name, split in wanted.items()}
    log("extracting merged HSEmotion npz members")
    with tarfile.open(str(tar_path), mode="r|") as tf:
        for member in tf:
            base = Path(member.name).name
            if base not in wanted or not member.isfile():
                continue
            split = wanted[base]
            dest = dest_dir / base
            log(f"extract {member.name} ({member.size/1e6:.1f} MB)")
            with tf.extractfile(member) as src, open(dest, "wb") as dst:
                while True:
                    chunk = src.read(16 * 1024 * 1024)
                    if not chunk:
                        break
                    dst.write(chunk)
            found[split] = dest
    missing = set(SPLITS) - set(found) - {sp for sp in SPLITS if (dest_dir / f"SWE_hsemotion_seq_{sp}.npz").exists()}
    if missing:
        raise RuntimeError(f"missing HSEmotion split npz: {sorted(missing)}")
    return {split: dest_dir / f"SWE_hsemotion_seq_{split}.npz" for split in SPLITS}


def scan_hsemotion(paths):
    log("loading pooled HSEmotion probabilities")
    out = {}
    stats = {}
    for split, path in paths.items():
        zf = np.load(path, allow_pickle=False)
        dia = zf["dia_id"].astype(int)
        utt = zf["utt_id"].astype(int)
        offsets = zf["offsets"].astype(int)
        probs = zf["probs"].astype(np.float32, copy=False)
        n_ok = 0
        for i in range(len(dia)):
            s, e = int(offsets[i]), int(offsets[i + 1])
            seq = probs[s:e]
            if len(seq):
                feat24 = np.concatenate([seq.mean(axis=0), seq.std(axis=0), seq.max(axis=0)]).astype(np.float32)
                has = 1.0
                n_ok += 1
            else:
                feat24 = np.zeros(24, dtype=np.float32)
                has = 0.0
            out[(split, int(dia[i]), int(utt[i]))] = {"feat24": feat24, "has_hsem": has}
        stats[split] = {"rows": len(dia), "nonempty": n_ok}
        log(f"hsem {split}: {n_ok}/{len(dia)} non-empty")
    return out, stats


def binary_probe(Xtr, ytr, Xev, yev):
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=np.logspace(-3, 5, 9), class_weight="balanced"))
    clf.fit(Xtr, ytr)
    scores = clf.decision_function(Xev)
    pred = (scores >= 0).astype(int)
    return {
        "roc_auc": float(roc_auc_score(yev, scores)),
        "pr_auc_nonneutral": float(average_precision_score(yev, scores)),
        "accuracy": float(accuracy_score(yev, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(yev, pred)),
    }


def build_probes(rows_by_split, emotion_by_split):
    labels = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
    result = {}
    train_X = rows_by_split["train"][:, :288]
    train_y = np.array([0 if x == "neutral" else 1 for x in emotion_by_split["train"]], dtype=int)
    for eval_split in ("dev", "test"):
        ev_y = np.array([0 if x == "neutral" else 1 for x in emotion_by_split[eval_split]], dtype=int)
        result[eval_split] = {"n": int(len(ev_y)), "nonneutral_prevalence": float(ev_y.mean())}
        for name, sl in {
            "blendshape260": slice(0, 260),
            "hsemotion24": slice(260, 284),
            "combined288": slice(0, 288),
        }.items():
            result[eval_split][name] = binary_probe(train_X[:, sl], train_y, rows_by_split[eval_split][:, sl], ev_y)
    return result


def main():
    work = Path(os.environ.get("WORKDIR", "/content/visual288_work"))
    work.mkdir(parents=True, exist_ok=True)
    s3 = r2_client()
    face_tar = work / "SWE_meld_mediapipe_faceexpr_v1.tar"
    hsem_tar = work / "SWE_hsemotion_seq_v1.tar"
    download_file_if_needed(s3, FACEEXPR_KEY, face_tar)
    download_file_if_needed(s3, HSEM_KEY, hsem_tar)

    face, face_stats = scan_faceexpr(face_tar)
    hsem_paths = extract_hsemotion_npz(hsem_tar, work)
    hsem, hsem_stats = scan_hsemotion(hsem_paths)

    arrays = {}
    meta = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "splits": {}, "face_stats": face_stats, "hsem_stats": hsem_stats}
    rows_by_split = {}
    emotion_by_split = {}
    for split in SPLITS:
        df = read_labels(s3, split)
        feats = np.zeros((len(df), 288), dtype=np.float32)
        dia_arr = df["Dialogue_ID"].astype(int).to_numpy()
        utt_arr = df["Utterance_ID"].astype(int).to_numpy()
        orig_arr = df["Original Utterance_ID"].astype(int).to_numpy()
        emotions = df["Emotion"].astype(str).to_numpy()
        coverage = Counter()
        for i, (dia, utt) in enumerate(zip(dia_arr, utt_arr)):
            key = (split, int(dia), int(utt))
            f = face.get(key)
            h = hsem.get(key)
            if f is not None:
                feats[i, :260] = f["feat260"]
                T, valid_frac, has_blend = f["T"], f["valid_frac"], f["has_blend"]
                coverage["face_present"] += 1
            else:
                T, valid_frac, has_blend = 0.0, 0.0, 0.0
                coverage["face_missing"] += 1
            if h is not None:
                feats[i, 260:284] = h["feat24"]
                has_hsem = h["has_hsem"]
                coverage["hsem_present"] += 1
            else:
                has_hsem = 0.0
                coverage["hsem_missing"] += 1
            feats[i, 284:288] = [np.log1p(T), valid_frac, has_blend, has_hsem]
        arrays[f"{split}_features"] = feats
        arrays[f"{split}_dia"] = dia_arr.astype(np.int32)
        arrays[f"{split}_utt"] = utt_arr.astype(np.int32)
        arrays[f"{split}_orig_utt"] = orig_arr.astype(np.int32)
        arrays[f"{split}_emotion"] = emotions.astype(str)
        rows_by_split[split] = feats
        emotion_by_split[split] = emotions
        meta["splits"][split] = {"rows": int(len(df)), **dict(coverage)}
        log(f"{split}: built {feats.shape}; coverage {dict(coverage)}")

    meta["feature_layout"] = {
        "0:260": "blendshape mean52/std52/max52/meanabs_velocity52/std_velocity52",
        "260:284": "HSEmotion probability mean8/std8/max8",
        "284:288": "log1p_T, valid_frac, has_blendshape, has_hsemotion",
    }
    probe = build_probes(rows_by_split, emotion_by_split)
    meta["binary_probe_train_to_dev_test"] = probe
    for split in ("dev", "test"):
        log(f"probe {split}: " + "; ".join(f"{k} auc={v['roc_auc']:.4f}" for k, v in probe[split].items() if isinstance(v, dict)))

    out_npz = work / "SWE_visual288_v1.npz"
    np.savez_compressed(out_npz, **arrays)
    meta_path = work / "SWE_visual288_v1_probe.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"wrote {out_npz} ({out_npz.stat().st_size/1e6:.1f} MB compressed)")

    if os.environ.get("UPLOAD_R2", "1") != "0":
        s3.upload_file(str(out_npz), R2_BUCKET, OUT_KEY)
        s3.upload_file(str(meta_path), R2_BUCKET, RESULT_KEY)
        log(f"uploaded {OUT_KEY} and {RESULT_KEY}")
    print(json.dumps({"out_npz": str(out_npz), "probe": probe}, indent=2))


if __name__ == "__main__":
    main()
