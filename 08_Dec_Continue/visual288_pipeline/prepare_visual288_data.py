"""Prepare a visual288-swapped MELD pickle for AMB-DSGDN or DiGemo.

Downloads the small precomputed visual288 store, realigned label CSVs and the
requested original benchmark pickle from R2, then writes a drop-in replacement
pickle with the visual channel zero-padded back to 342 dimensions.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

R2_ENDPOINT = os.environ.get(
    "R2_ENDPOINT",
    "https://528b6a26667204a35fb8b881df51e605.r2.cloudflarestorage.com",
)
R2_BUCKET = os.environ.get("R2_BUCKET", "ai-ml-files-1")
VISUAL_KEY = os.environ.get("VISUAL288_KEY", "meld/derived/SWE_visual288_v1.npz")
PICKLE_KEYS = {
    "amb": "datasets/amb-dsgdn/meld_multimodal_features.pkl",
    "digemo": "datasets/digemo/meld_multi_features.pkl",
}


def log(msg):
    print(f"[prepare288] {msg}", flush=True)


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
    try:
        import boto3
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "boto3"], check=True)
        import boto3
    return boto3.client("s3", endpoint_url=R2_ENDPOINT, region_name="auto", aws_access_key_id=ak, aws_secret_access_key=sk)


def download(s3, key, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    remote = s3.head_object(Bucket=R2_BUCKET, Key=key)["ContentLength"]
    if dest.exists() and dest.stat().st_size == remote:
        log(f"reuse {dest.name} ({remote/1e6:.1f} MB)")
        return dest
    log(f"download {key} ({remote/1e6:.1f} MB)")
    t0 = time.time()
    s3.download_file(R2_BUCKET, key, str(dest))
    if dest.stat().st_size != remote:
        raise RuntimeError(f"download size mismatch: {key}")
    log(f"downloaded in {time.time()-t0:.1f}s")
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(PICKLE_KEYS), default=os.environ.get("MODEL"))
    ap.add_argument("--workdir", default=os.environ.get("WORKDIR", "/content/visual288_work"))
    ap.add_argument("--out", default=os.environ.get("OUT", ""))
    ap.add_argument("--feature-mode", choices=("replacement", "hybrid"), default=os.environ.get("FEATURE_MODE", "replacement"))
    args, _unknown = ap.parse_known_args()
    if not args.model:
        ap.error("--model or MODEL env is required")

    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    s3 = r2_client()
    visual = download(s3, VISUAL_KEY, work / "SWE_visual288_v1.npz")
    original = download(s3, PICKLE_KEYS[args.model], work / Path(PICKLE_KEYS[args.model]).name)

    env = os.environ.copy()
    for split in ("train", "dev", "test"):
        key = f"meld/derived/labels/realigned_{split}_sent_emo.csv"
        dest = download(s3, key, work / f"realigned_{split}_sent_emo.csv")
        env[f"REALIGNED_{split.upper()}_CSV"] = str(dest)

    suffix = "visual288" if args.feature_mode == "replacement" else "visual342hybrid"
    out = Path(args.out) if args.out else work / f"{args.model}_meld_{suffix}.pkl"
    script = Path(os.environ["SWAP_SCRIPT"]) if os.environ.get("SWAP_SCRIPT") else Path(__file__).with_name("swap_visual_pickle.py")
    audit = out.with_suffix(".audit.json")
    cmd = [sys.executable, str(script), "--input-pickle", str(original), "--visual-npz", str(visual), "--output-pickle", str(out), "--audit-json", str(audit), "--feature-mode", args.feature_mode]
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)
    print(str(out))


if __name__ == "__main__":
    main()
