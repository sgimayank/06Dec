"""exp2 instrumentation library.

Embedded into both exp2 notebooks by build.py (the Colab CLI uploads a single
file, so the library cannot be imported from a sibling module). Keep this file
free of triple-quoted strings -- build.py wraps it in one.
"""

import csv
import datetime
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

MELD_CLASSES = ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]
N_CLASSES = 7

R2_ENDPOINT = "https://528b6a26667204a35fb8b881df51e605.r2.cloudflarestorage.com"
R2_BUCKET = "ai-ml-files-1"


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc)


def tag_now():
    return utc_now().strftime("%Y%m%dT%H%M%SZ")


def iso(dt):
    return dt.isoformat(timespec="seconds")


# ---------------------------------------------------------------- metrics


def _onehot(y, n=N_CLASSES):
    m = np.zeros((len(y), n), dtype=np.float64)
    m[np.arange(len(y)), y] = 1.0
    return m


def ece(probs, y, n_bins=10):
    """Expected calibration error over the top-1 confidence."""
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    hit = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        total += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(total)


def brier(probs, y):
    return float(np.mean(np.sum((probs - _onehot(y)) ** 2, axis=1)))


def nll(probs, y):
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def entropy(probs):
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=1)


def metrics_block(y, pred, probs, per_class_names=MELD_CLASSES):
    """Accuracy / weighted F1 / macro F1 / per-class report / calibration."""
    from sklearn.metrics import (accuracy_score, f1_score, precision_recall_fscore_support)

    y = np.asarray(y)
    pred = np.asarray(pred)
    out = {
        "n": int(len(y)),
        "acc": float(accuracy_score(y, pred) * 100),
        "wf1": float(f1_score(y, pred, average="weighted", zero_division=0) * 100),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0) * 100),
    }
    if per_class_names is not None:
        p, r, f, s = precision_recall_fscore_support(
            y, pred, labels=list(range(len(per_class_names))), zero_division=0)
        out["per_class"] = {
            per_class_names[i]: {
                "precision": float(p[i]), "recall": float(r[i]),
                "f1": float(f[i]), "support": int(s[i]),
            } for i in range(len(per_class_names))
        }
    if probs is not None:
        out["ece10"] = ece(probs, y)
        out["brier"] = brier(probs, y)
        out["nll"] = nll(probs, y)
        out["mean_confidence"] = float(probs.max(axis=1).mean())
        out["mean_entropy"] = float(entropy(probs).mean())
    return out


def confusion(y, pred):
    from sklearn.metrics import confusion_matrix
    return confusion_matrix(y, pred, labels=list(range(N_CLASSES)))


def gold_pred_pairs(y, pred):
    """Ranked (gold -> pred) confusion pairs, off-diagonal only."""
    from collections import Counter
    c = Counter((int(a), int(b)) for a, b in zip(y, pred) if int(a) != int(b))
    rows = [
        {"gold": MELD_CLASSES[a], "pred": MELD_CLASSES[b], "count": n,
         "share_of_errors": n / max(1, sum(c.values()))}
        for (a, b), n in c.most_common()
    ]
    return rows


# ---------------------------------------------------------------- environment


def sh(cmd, cwd=None, env=None, timeout=None):
    """Run a command, replay its output through Python's stdout.

    A child inherits fd 1, which the Colab kernel does not forward to the
    notebook stream, so output is captured and re-printed here.
    """
    printable = cmd if isinstance(cmd, str) else " ".join(map(str, cmd))
    print("$ " + printable, flush=True)
    p = subprocess.run(cmd, shell=isinstance(cmd, str), text=True, cwd=cwd,
                       env=env, timeout=timeout, capture_output=True)
    out = (p.stdout or "") + (p.stderr or "")
    if out.strip():
        print(out.rstrip(), flush=True)
    return p


def git_head(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def file_sig(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": os.path.basename(path), "bytes": os.path.getsize(path),
            "sha256": h.hexdigest()}


def runtime_env():
    out = {"python": sys.version.split()[0], "platform": sys.platform}
    try:
        import torch
        out.update({
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_capability": list(torch.cuda.get_device_capability(0))
            if torch.cuda.is_available() else None,
            "gpu_count": torch.cuda.device_count(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
        })
    except Exception as exc:
        out["torch_error"] = str(exc)
    for mod in ("numpy", "pandas", "sklearn", "scipy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    out["ram_gb"] = round(int(line.split()[1]) / 1024 ** 2, 1)
    except OSError:
        pass
    out["cpu_cores"] = os.cpu_count()
    try:
        out["disk_free_gb"] = round(
            __import__("shutil").disk_usage("/content").free / 1024 ** 3, 1)
    except Exception:
        pass
    r = subprocess.run("nvidia-smi --query-gpu=driver_version --format=csv,noheader",
                       shell=True, capture_output=True, text=True)
    out["driver"] = (r.stdout or "").strip() or None
    return out


def pip_freeze(py):
    """pip freeze, falling back to importlib.metadata (a uv venv has no pip)."""
    r = subprocess.run([py, "-m", "pip", "freeze"], capture_output=True, text=True)
    out = (r.stdout or "").strip()
    if out:
        return out
    probe = ("import importlib.metadata as m\n"
             "for d in sorted(m.distributions(), key=lambda d: (d.metadata['Name'] or '').lower()):\n"
             "    print((d.metadata['Name'] or '?') + '==' + d.version)\n")
    r = subprocess.run([py, "-c", probe], capture_output=True, text=True)
    return (r.stdout or "").strip()


# ---------------------------------------------------------------- utterance table


def speaker_id(x):
    """AMB-DSGDN stores MELD speakers one-hot; DiGemo stores bare ids."""
    try:
        if hasattr(x, "__len__") and not isinstance(x, str):
            arr = np.asarray(x).reshape(-1)
            return int(arr.argmax()) if arr.size > 1 else int(arr[0])
    except Exception:
        pass
    return str(x)


def utterance_frame(keys, labels, sentences, speakers, y, pred, probs,
                    extra_probs=None):
    """Row-aligned table: dialogue, utterance index, speaker, text, gold, pred.

    Both baselines flatten a test batch dialogue-major then utterance-major and
    keep only the unmasked rows, and neither test loader shuffles, so consuming
    len(labels[vid]) rows per dialogue in `keys` order recovers the mapping
    exactly.
    """
    import pandas as pd

    rows = []
    cursor = 0
    for vid in keys:
        n = len(labels[vid])
        for t in range(n):
            if cursor >= len(y):
                break
            row = {
                "dialogue": vid,
                "utt_index": t,
                "speaker": speaker_id(speakers[vid][t]),
                "text": str(sentences[vid][t]),
                "gold": int(y[cursor]),
                "gold_name": MELD_CLASSES[int(y[cursor])],
                "pred": int(pred[cursor]),
                "pred_name": MELD_CLASSES[int(pred[cursor])],
                "correct": int(y[cursor]) == int(pred[cursor]),
                "p_gold": float(probs[cursor, int(y[cursor])]),
                "p_pred": float(probs[cursor, int(pred[cursor])]),
                "entropy": float(entropy(probs[cursor:cursor + 1])[0]),
                "margin": float(
                    np.sort(probs[cursor])[-1] - np.sort(probs[cursor])[-2]),
            }
            for c, name in enumerate(MELD_CLASSES):
                row["p_" + name] = float(probs[cursor, c])
            if extra_probs:
                for tag, arr in extra_probs.items():
                    row["pred_" + tag] = int(np.argmax(arr[cursor]))
                    row["ok_" + tag] = int(np.argmax(arr[cursor])) == int(y[cursor])
            rows.append(row)
            cursor += 1
    if cursor != len(y):
        raise RuntimeError(f"row mapping consumed {cursor} of {len(y)} predictions")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- writers


def write_run(outdir, meta, epochs, per_class, best, utt, confusion_m,
              pairs, speakers, npz_payload, stdout_text, freeze_text):
    """Write every artifact for one run into outdir. Returns the file list."""
    import pandas as pd

    os.makedirs(outdir, exist_ok=True)
    written = []

    def _json(name, obj):
        p = os.path.join(outdir, name)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, default=str)
        written.append(p)

    def _df(name, df):
        p = os.path.join(outdir, name)
        df.to_csv(p, index=False)
        written.append(p)

    def _text(name, s):
        p = os.path.join(outdir, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(s)
        written.append(p)

    _json("meta.json", meta)
    _df("epochs.csv", pd.DataFrame(epochs))
    _json("epochs.json", epochs)
    _df("per_class_all_epochs.csv", pd.DataFrame(per_class))
    _json("best_epoch.json", best)
    _df("utterances_best.csv", utt)
    _df("confusion_best.csv",
        pd.DataFrame(confusion_m, index=MELD_CLASSES, columns=MELD_CLASSES))
    _df("gold_pred_pairs.csv", pd.DataFrame(pairs))
    _df("per_class_best.csv",
        pd.DataFrame(best["per_class"]).T.reset_index().rename(
            columns={"index": "emotion"}))
    if speakers is not None:
        _df("speakers.csv", speakers)

    err = utt[~utt["correct"]].sort_values("p_pred", ascending=False).head(500)
    _df("errors_top500.csv", err)
    _df("errors_by_emotion.csv",
        utt.groupby("gold_name").agg(
            n=("correct", "size"), errors=("correct", lambda s: int((~s).sum())),
            acc=("correct", "mean")).reset_index())
    _df("confidence_by_emotion.csv",
        utt.groupby("gold_name").agg(
            mean_p_gold=("p_gold", "mean"), mean_p_pred=("p_pred", "mean"),
            mean_entropy=("entropy", "mean"), mean_margin=("margin", "mean"),
        ).reset_index())

    npz_path = os.path.join(outdir, "probs.npz")
    np.savez_compressed(npz_path, **npz_payload)
    written.append(npz_path)

    _text("stdout.log", stdout_text or "")
    _text("env_freeze.txt", freeze_text or "")
    _text("summary.md", summary_md(meta, best, pairs, speakers))
    return sorted(written)


def summary_md(meta, best, pairs, speakers):
    L = []
    L.append(f"# {meta.get('experiment')} / {meta.get('dataset')} - {meta.get('run_tag')}")
    L.append("")
    L.append(f"- started  {meta.get('started')}")
    L.append(f"- finished {meta.get('finished')}")
    L.append(f"- wall     {meta.get('wall_secs')} s")
    L.append(f"- gpu      {meta.get('env', {}).get('gpu')} "
             f"(driver {meta.get('env', {}).get('driver')})")
    L.append(f"- torch    {meta.get('env', {}).get('torch')} / "
             f"cuda {meta.get('env', {}).get('torch_cuda')}")
    L.append(f"- data sha {str(meta.get('data', {}).get('sha256'))[:16]} "
             f"({meta.get('data', {}).get('bytes')} B)")
    L.append("")
    L.append("## best epoch")
    L.append("")
    L.append("| metric | value |")
    L.append("|---|---|")
    for k in ("epoch", "acc", "wf1", "macro_f1", "ece10", "brier", "nll",
              "mean_confidence", "mean_entropy"):
        if k in best:
            v = best[k]
            L.append(f"| {k} | {v:.4f} |" if isinstance(v, float) else f"| {k} | {v} |")
    L.append("")
    L.append("## per emotion (best epoch)")
    L.append("")
    L.append("| emotion | precision | recall | f1 | support |")
    L.append("|---|---|---|---|---|")
    for name, d in best.get("per_class", {}).items():
        L.append(f"| {name} | {d['precision']:.4f} | {d['recall']:.4f} | "
                 f"{d['f1']:.4f} | {d['support']} |")
    L.append("")
    L.append("## top confusion pairs")
    L.append("")
    L.append("| gold | pred | count | share of errors |")
    L.append("|---|---|---|---|")
    for r in pairs[:15]:
        L.append(f"| {r['gold']} | {r['pred']} | {r['count']} | "
                 f"{r['share_of_errors'] * 100:.1f}% |")
    L.append("")
    if speakers is not None and len(speakers):
        L.append("## speaker spread (worst 5)")
        L.append("")
        L.append("| speaker | n | acc |")
        L.append("|---|---|---|")
        for _, r in speakers.sort_values("acc").head(5).iterrows():
            L.append(f"| {r['speaker']} | {int(r['n'])} | {r['acc']:.4f} |")
        L.append("")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- cloudflare r2


def r2_client():
    ak, sk = os.environ.get("R2_AK"), os.environ.get("R2_SK")
    if not (ak and sk):
        try:
            from google.colab import userdata
            ak, sk = userdata.get("R2_AK"), userdata.get("R2_SK")
        except Exception as exc:
            raise SystemExit(f"no R2 credentials: {exc}")
    try:
        import boto3
    except ImportError:
        sh([sys.executable, "-m", "pip", "install", "-q", "boto3"])
        import boto3
    return boto3.client("s3", endpoint_url=R2_ENDPOINT, region_name="auto",
                        aws_access_key_id=ak, aws_secret_access_key=sk)


def r2_put_tree(client, outdir, prefix):
    """Upload every file under outdir (recursively) to prefix, keeping paths."""
    keys = []
    for root, _dirs, files in os.walk(outdir):
        for name in sorted(files):
            p = os.path.join(root, name)
            rel = os.path.relpath(p, outdir).replace(os.sep, "/")
            key = prefix.rstrip("/") + "/" + rel
            client.upload_file(p, R2_BUCKET, key)
            keys.append(key)
            print(f"  r2 <- {key}  ({os.path.getsize(p):,} B)")
    return keys


def r2_list(client, prefix):
    paginator = client.get_paginator("list_objects_v2")
    out = []
    for page in paginator.paginate(Bucket=R2_BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            out.append({"key": obj["Key"], "bytes": obj["Size"],
                        "modified": obj["LastModified"].isoformat()})
    return out


def r2_get(client, key, dest):
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    client.download_file(R2_BUCKET, key, dest)
    return dest
