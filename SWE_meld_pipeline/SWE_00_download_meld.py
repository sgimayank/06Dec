"""SWE — idempotent MELD raw dataset downloader (Colab/Linux).

Safe to run repeatedly: every stage checks for its output before doing
work, and a partially-downloaded tarball is RESUMED (HTTP Range), not
restarted.

Stages:
  1. tarball   -> /content/meld_fair/MELD.Raw.tar.gz   (~10.9 GB)
  2. top-level -> /content/meld_fair/MELD.Raw/          (nested split tars)
  3. splits    -> MELD.Raw/{train_splits,dev_splits_complete,
                         output_repeated_splits_test}/  (~23k mp4)

Usage on Colab:
  !pip install -q tqdm            # optional, nicer progress
  !python SWE_00_download_meld.py            # full idempotent run
  !python SWE_00_download_meld.py --check    # report state only

Env overrides: MELD_FAIR_ROOT, MELD_TAR_URL
"""

import argparse
import os
import subprocess
import sys
import time

MELD_TAR_URL = os.environ.get(
    "MELD_TAR_URL",
    "https://huggingface.co/datasets/declare-lab/MELD/resolve/main/MELD.Raw.tar.gz",
)
ROOT = os.environ.get("MELD_FAIR_ROOT", "/content/meld_fair")
RAW = os.path.join(ROOT, "MELD.Raw")
TAR_PATH = os.path.join(ROOT, "MELD.Raw.tar.gz")

RAW_SPLIT_DIRS = {
    "train": "train_splits",
    "dev": "dev_splits_complete",
    "test": "output_repeated_splits_test",
}
SPLITS = list(RAW_SPLIT_DIRS)
# sanity floors — MELD has ~23.7k utterance clips total
MIN_MP4 = {"train": 9000, "dev": 900, "test": 2000}


def log(msg):
    print(f"[SWE] {msg}", flush=True)


def count_mp4(path):
    if not os.path.isdir(path):
        return 0
    return sum(1 for f in os.listdir(path) if f.endswith(".mp4"))


def state():
    """Return dict describing what's already on disk."""
    st = {"tar": None, "raw_dir": os.path.isdir(RAW), "splits": {}}
    if os.path.exists(TAR_PATH):
        st["tar"] = os.path.getsize(TAR_PATH)
    for sp, d in RAW_SPLIT_DIRS.items():
        st["splits"][sp] = count_mp4(os.path.join(RAW, d))
    return st


def report(st):
    log(f"tarball : {st['tar'] and round(st['tar']/1e9, 2)} GB")
    log(f"MELD.Raw dir: {st['raw_dir']}")
    for sp, n in st["splits"].items():
        ok = "OK " if n >= MIN_MP4[sp] else "  "
        log(f"  {ok}{sp:5s}: {n} mp4 (need >={MIN_MP4[sp]})")


def download_tar():
    """Download with resume. Tries wget -c, falls back to urllib+Range."""
    existing = os.path.getsize(TAR_PATH) if os.path.exists(TAR_PATH) else 0
    # HEAD for total size
    import urllib.request
    req = urllib.request.Request(MELD_TAR_URL, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            total = int(r.headers.get("Content-Length", 0))
    except Exception:
        total = 0
    log(f"tarball: have {existing/1e9:.2f} GB, want ~{total/1e9:.2f} GB")

    if total and existing >= total:
        log("tarball already complete")
        return

    # wget -c handles resume natively and shows progress
    if subprocess.call(["which", "wget"], stdout=subprocess.DEVNULL) == 0:
        log("resuming via wget -c")
        rc = subprocess.call(["wget", "-c", "-O", TAR_PATH, MELD_TAR_URL])
        if rc == 0:
            return
        log("wget failed — falling back to urllib")

    # urllib with Range resume, 8 MB chunks
    mode = "ab" if existing else "wb"
    headers = {"Range": f"bytes={existing}-"} if existing else {}
    req = urllib.request.Request(MELD_TAR_URL, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r, open(TAR_PATH, mode) as f:
        done = existing
        t0 = time.time()
        while True:
            chunk = r.read(8 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                rate = (done - existing) / max(time.time() - t0, 1) / 1e6
                print(f"\r[SWE] {done/1e9:.2f}/{total/1e9:.2f} GB "
                      f"({rate:.1f} MB/s)", end="", flush=True)
        print()


def extract_top():
    """MELD.Raw.tar.gz -> MELD.Raw/ containing nested split tars + csvs."""
    if os.path.isdir(RAW):
        log("MELD.Raw/ already exists — skipping top-level extract")
        return
    log("extracting top-level tar (this takes a few minutes)")
    subprocess.run(["tar", "-xzf", TAR_PATH, "-C", ROOT], check=True)


def extract_splits():
    for name, marker_dir in RAW_SPLIT_DIRS.items():
        nested = os.path.join(RAW, f"{name}.tar.gz")
        marker = os.path.join(RAW, marker_dir)
        n = count_mp4(marker)
        if n >= MIN_MP4[name]:
            log(f"{name}: already extracted ({n} mp4) — skipping")
            continue
        if not os.path.exists(nested):
            log(f"{name}: MISSING {nested} — cannot extract")
            continue
        log(f"extracting {name}.tar.gz (~{os.path.getsize(nested)/1e9:.1f} GB)")
        subprocess.run(["tar", "-xzf", nested, "-C", RAW], check=True)
        # AppleDouble junk from the macOS-created tar
        for root, _, files in os.walk(RAW):
            for f in files:
                if f.startswith("._"):
                    os.remove(os.path.join(root, f))
        log(f"{name}: now {count_mp4(marker)} mp4")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="report download state and exit")
    args = ap.parse_args()

    os.makedirs(ROOT, exist_ok=True)
    st = state()
    report(st)
    if args.check:
        done = all(st["splits"][sp] >= MIN_MP4[sp] for sp in SPLITS)
        sys.exit(0 if done else 2)

    # 1-2. tarball + top-level
    download_tar()
    extract_top()
    # 3. nested splits (each independently resumable)
    extract_splits()

    st = state()
    report(st)
    done = all(st["splits"][sp] >= MIN_MP4[sp] for sp in SPLITS)
    log("ALL DONE — dataset ready" if done else "INCOMPLETE — rerun to resume")
    sys.exit(0 if done else 2)


if __name__ == "__main__":
    main()
