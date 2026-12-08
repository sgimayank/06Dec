"""Replace the visual channel in AMB-DSGDN/DiGemo MELD pickles with visual288.

The output is a drop-in pickle: visual vectors are zero-padded from 288 to the
original 342 dimensions, so neither author repo needs an input-dimension patch.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickle
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

EMOTION_TO_IDX = {"neutral": 0, "surprise": 1, "fear": 2, "sadness": 3, "joy": 4, "disgust": 5, "anger": 6}


def norm_text(s) -> str:
    if not isinstance(s, str):
        return ""
    s = s.replace("\x92", "'").replace("\x91", "'").replace("\x96", "-").replace("\x93", '"').replace("\x94", '"')
    s = unicodedata.normalize("NFKC", s).lower()
    return re.sub(r"\s+", " ", s).strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def layout_for(obj):
    if len(obj) == 13:
        return {"visual": 8, "sentence": 9, "train": 10, "test": 11, "name": "AMB-DSGDN"}
    if len(obj) == 14:
        return {"visual": 9, "sentence": 10, "train": 11, "test": 12, "name": "DiGemo"}
    raise RuntimeError(f"unrecognized MELD pickle tuple length {len(obj)}")


def split_dialogue_key(vid: int):
    # MELD pickle layout verified on the distributed train/dev/test rows:
    # train keys 0..1038 (key 60 absent), dev keys 1039..1152, test keys 1153..1432.
    if vid <= 1038:
        return "train", vid
    if vid <= 1152:
        return "dev", vid - 1039
    return "test", vid - 1153


def load_label_rows():
    import pandas as pd

    base = Path(__file__).resolve().parent
    rows = {}
    for split in ("train", "dev", "test"):
        env_path = os.environ.get(f"REALIGNED_{split.upper()}_CSV")
        candidates = []
        if env_path:
            candidates.append(Path(env_path))
        candidates += [
            base / f"realigned_{split}_sent_emo.csv",
            Path("/content/visual288_work") / f"realigned_{split}_sent_emo.csv",
        ]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError(f"missing realigned_{split}_sent_emo.csv; set REALIGNED_{split.upper()}_CSV")
        df = pd.read_csv(path)
        df["norm"] = [norm_text(x) for x in df["Utterance"]]
        rows[split] = df
    return rows


def dialogue_rows(label_rows):
    out = defaultdict(list)
    for split, df in label_rows.items():
        for row in df.itertuples(index=False):
            key = (split, int(row.Dialogue_ID))
            out[key].append({
                "utt": int(row.Utterance_ID),
                "emotion": str(row.Emotion),
                "norm": str(row.norm),
            })
    for key in out:
        out[key].sort(key=lambda r: r["utt"])
    return out


def align_dialogue(rows, texts, gold_labels):
    used = set()
    mapping = []
    methods = Counter()
    label_matches = 0
    for j, text in enumerate(texts):
        q = norm_text(text)
        candidates = [i for i, r in enumerate(rows) if i not in used and r["norm"] == q]
        if candidates:
            # Duplicate short utterances are common; choose the realigned position nearest j.
            choice = min(candidates, key=lambda i: (abs(rows[i]["utt"] - j), rows[i]["utt"]))
            method = "text"
        else:
            pos = [i for i, r in enumerate(rows) if i not in used and r["utt"] == j]
            if pos:
                choice = pos[0]
                method = "position_fallback"
            elif j < len(rows) and j not in used:
                choice = j
                method = "index_fallback"
            else:
                remaining = [i for i in range(len(rows)) if i not in used]
                if not remaining:
                    raise RuntimeError("dialogue alignment exhausted rows")
                choice = remaining[0]
                method = "leftover_fallback"
        used.add(choice)
        row = rows[choice]
        methods[method] += 1
        gold = EMOTION_TO_IDX.get(row["emotion"])
        if gold is not None and int(gold_labels[j]) == gold:
            label_matches += 1
        mapping.append({"pickle_pos": j, "visual_utt": int(row["utt"]), "method": method, "emotion": row["emotion"]})
    return mapping, methods, label_matches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-pickle", required=True)
    ap.add_argument("--visual-npz", required=True)
    ap.add_argument("--output-pickle", required=True)
    ap.add_argument("--audit-json", default="")
    ap.add_argument("--feature-mode", choices=("replacement", "hybrid"), default=os.environ.get("FEATURE_MODE", "replacement"))
    args, _unknown = ap.parse_known_args()

    inp = Path(args.input_pickle)
    outpath = Path(args.output_pickle)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    with open(inp, "rb") as fh:
        obj = pickle.load(fh, encoding="latin1")
    lay = layout_for(obj)
    items = list(obj)
    visual = items[lay["visual"]]
    sentences = items[lay["sentence"]]
    labels = items[2]
    train_vid = sorted(items[lay["train"]])
    test_vid = sorted(items[lay["test"]])
    all_vid = train_vid + test_vid

    z = np.load(args.visual_npz, allow_pickle=False)
    feat_lookup = {}
    for split in ("train", "dev", "test"):
        feats = z[f"{split}_features"].astype(np.float32)
        dias = z[f"{split}_dia"].astype(int)
        utts = z[f"{split}_utt"].astype(int)
        for i in range(len(dias)):
            feat_lookup[(split, int(dias[i]), int(utts[i]))] = feats[i]

    label_rows = load_label_rows()
    rows_by_dialogue = dialogue_rows(label_rows)

    raw_visual = {}
    audit = {
        "input_pickle": str(inp),
        "visual_npz": str(args.visual_npz),
        "layout": lay,
        "dialogues": {},
        "method_counts": {},
        "coverage": {},
    }
    total_methods = Counter()
    coverage = Counter()
    label_match_total = 0
    utterance_total = 0

    for vid in all_vid:
        split, dia = split_dialogue_key(int(vid))
        rows = rows_by_dialogue.get((split, dia))
        if rows is None or len(rows) != len(visual[vid]):
            raise RuntimeError(f"dialogue {vid} -> {split}/{dia}: pickle rows {len(visual[vid])}, csv rows {0 if rows is None else len(rows)}")
        mapping, methods, label_matches = align_dialogue(rows, sentences[vid], labels[vid])
        n = len(mapping)
        arr = np.zeros((n, 288), dtype=np.float32)
        for row in mapping:
            key = (split, dia, row["visual_utt"])
            feat = feat_lookup.get(key)
            if feat is None:
                coverage["missing_feature"] += 1
            else:
                arr[row["pickle_pos"]] = feat
                coverage["present_feature"] += 1
        raw_visual[vid] = arr
        total_methods.update(methods)
        label_match_total += label_matches
        utterance_total += n
        audit["dialogues"][str(vid)] = {"split": split, "realigned_dialogue_id": dia, "n": n, "label_matches": label_matches, "methods": dict(methods)}

    # Fit feature scaling on the pickle's training dialogues (train+dev in the
    # distributed benchmark). This uses input features only, never labels.
    train_rows = np.concatenate([raw_visual[vid] for vid in train_vid], axis=0)
    mean = train_rows.mean(axis=0)
    std = train_rows.std(axis=0)
    std = np.maximum(std, 1e-6)

    hybrid_info = None
    if args.feature_mode == "hybrid":
        # Fill the otherwise zero tail with a train-only PCA compression of the
        # original DenseNet visual channel: 288 corrected dims + 54 original-visual
        # compressed dims = exactly the original 342-dimensional input width.
        orig_train = np.concatenate([np.asarray(visual[vid], dtype=np.float32) for vid in train_vid], axis=0)
        orig_mean = orig_train.mean(axis=0)
        centered = orig_train - orig_mean
        cov = (centered.T @ centered) / max(centered.shape[0] - 1, 1)
        eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
        order = np.argsort(eigvals)[::-1][:54]
        comps = eigvecs[:, order].T.astype(np.float32)
        # Deterministic PCA sign convention.
        pivot = np.argmax(np.abs(comps), axis=1)
        signs = np.sign(comps[np.arange(comps.shape[0]), pivot])
        signs[signs == 0] = 1
        comps *= signs[:, None]
        orig_proj_train = centered @ comps.T
        proj_mean = orig_proj_train.mean(axis=0)
        proj_std = np.maximum(orig_proj_train.std(axis=0), 1e-6)
        total_var = float(np.maximum(eigvals, 0).sum())
        hybrid_info = {
            "tail_dims": "288:342",
            "method": "train-only PCA compression of original DenseNet visual channel",
            "n_components": 54,
            "variance_explained_frac": float(np.maximum(eigvals[order], 0).sum() / max(total_var, 1e-12)),
        }
    else:
        orig_mean = comps = proj_mean = proj_std = None

    new_visual = {}
    for vid in all_vid:
        scaled = (raw_visual[vid] - mean) / std
        padded = np.zeros((scaled.shape[0], 342), dtype=np.float32)
        padded[:, :288] = scaled.astype(np.float32)
        if args.feature_mode == "hybrid":
            orig = np.asarray(visual[vid], dtype=np.float32)
            proj = (orig - orig_mean) @ comps.T
            padded[:, 288:342] = ((proj - proj_mean) / proj_std).astype(np.float32)
        new_visual[vid] = padded

    items[lay["visual"]] = new_visual
    with open(outpath, "wb") as fh:
        pickle.dump(tuple(items), fh, protocol=pickle.HIGHEST_PROTOCOL)

    audit["method_counts"] = dict(total_methods)
    audit["coverage"] = dict(coverage)
    audit["label_match_frac"] = float(label_match_total / max(utterance_total, 1))
    audit["n_dialogues"] = len(all_vid)
    audit["n_utterances"] = utterance_total
    audit["output_pickle"] = str(outpath)
    audit["output_bytes"] = outpath.stat().st_size
    audit["output_sha256"] = sha256(outpath)
    audit["feature_mode"] = args.feature_mode
    audit["scaler"] = "mean/std fit on trainVid rows only; first 288 dims scaled"
    if hybrid_info is not None:
        audit["hybrid_tail"] = hybrid_info
    else:
        audit["hybrid_tail"] = "dims 288:342 are zero padding"
    audit_path = Path(args.audit_json) if args.audit_json else outpath.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ("method_counts", "coverage", "label_match_frac", "n_utterances", "output_bytes", "output_sha256")}, indent=2))
    print(f"wrote {outpath}")
    print(f"wrote {audit_path}")


if __name__ == "__main__":
    main()
