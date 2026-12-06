#!/usr/bin/env python3
"""SWE — pipeline progress monitor for the MELD-FAIR assemble/crop stages.

Run in a SECOND terminal / shell while the main pipeline is working:

    python3 SWE_monitor.py                 # one-shot snapshot
    python3 SWE_monitor.py --watch 30      # refresh every 30 s, with rate + ETA

Counts utterance videos and face crops under MELD_FAIR_ROOT
(default /content/meld_fair) — pure filesystem scan, never touches the
running processes.
"""

import argparse
import os
import time

ROOT = os.environ.get("MELD_FAIR_ROOT", "/content/meld_fair")
RE_ALIGNED = os.path.join(ROOT, "realigned")
FACES = os.path.join(ROOT, "faces")

# total realigned utterances per split (from the timestamps CSV grouping)
EXPECTED = {"train": 9989, "dev": 1110, "test": 2611}
TOTAL_EXPECTED = sum(EXPECTED.values())   # ~13.7k


def count_tree(base, suffix, prefix=None):
    n = 0
    size = 0
    if not os.path.isdir(base):
        return 0, 0
    for root, _, files in os.walk(base):
        # skip tmp working dirs — their v*.mp4 are intermediates, not results
        if os.path.basename(root).startswith("tmp"):
            continue
        for f in files:
            if f.endswith(suffix) and (prefix is None or f.startswith(prefix)):
                n += 1
                try:
                    size += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
    return n, size


def snapshot():
    vids, vsize = count_tree(RE_ALIGNED, ".mp4", prefix="dia")
    crops, csize = count_tree(FACES, ".jpg")
    # count per-split videos for finer detail
    per_split = {}
    for sp in ("train", "dev", "test"):
        d = os.path.join(RE_ALIGNED, sp, "videos")
        if os.path.isdir(d):
            n, _ = count_tree(d, ".mp4", prefix="dia")
            per_split[sp] = (n, EXPECTED[sp])
    return vids, vsize, crops, csize, per_split


def fmt(vids, vsize, crops, csize, per_split, rate=None):
    lines = []
    pct = 100 * vids / TOTAL_EXPECTED if TOTAL_EXPECTED else 0
    lines.append(f"videos : {vids}/{TOTAL_EXPECTED} ({pct:.1f}%)  [{vsize/1e9:.2f} GB]")
    for sp, (n, exp) in per_split.items():
        lines.append(f"  {sp:5s}: {n}/{exp}")
    lines.append(f"crops  : {crops} jpg  [{csize/1e9:.2f} GB]")
    if rate is not None:
        remaining = TOTAL_EXPECTED - vids
        eta_h = remaining / rate / 3600 if rate > 0 else float("inf")
        lines.append(f"rate   : {rate:.1f} videos/min  ->  ETA ~{eta_h:.1f} h "
                     f"(assemble stage only)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", type=int, default=0,
                    help="seconds between refreshes (0 = one-shot)")
    args = ap.parse_args()

    if not args.watch:
        print(fmt(*snapshot()))
        return

    prev_vids, prev_t = None, None
    try:
        while True:
            vids, vsize, crops, csize, per_split = snapshot()
            now = time.time()
            rate = None
            if prev_vids is not None and now > prev_t:
                rate = (vids - prev_vids) / (now - prev_t) * 60
            print("\033c", end="")  # clear screen
            print(time.strftime("%H:%M:%S"), "| MELD-FAIR pipeline monitor")
            print(fmt(vids, vsize, crops, csize, per_split, rate))
            print(f"\n(refreshing every {args.watch}s — ctrl-C to quit)")
            prev_vids, prev_t = vids, now
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()
