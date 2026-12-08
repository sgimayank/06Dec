"""SWE — windowed blendshape correlation descriptors for MELD (faceexpr).

Computes, per utterance, rolling 4-sample windows (hop 1) over the stride-2
blendshape grid (~83.4 ms spacing, ~250 ms effective window span) and emits
52x52 Pearson correlation matrices for three channels:

  static       x_t                      (level co-activation)
  velocity     v_t = x_t - x_{t-1}      (first difference)
  acceleration a_t = v_t - v_{t-1}      (second difference)

Only windows whose samples are ALL valid (bs_ok == 1) are kept — strict rule,
justified by the dense 1-frame hop. Undefined correlations (constant channel
inside a window) are set to 0 and counted.

Storage format: upper triangle (i<j, row-major) as fp16 -> [nw, 1326] per
channel. The diagonal is always 1 and symmetry is exact by construction, so
nothing is lost. Reconstruction: place into upper triangle, mirror, diag = 1.

This module is dependency-light (numpy + requests) so it can be embedded in a
Colab notebook cell verbatim.
"""

import io
import json
import os
import time

import numpy as np

N_BS = 52
WIN = 4
HOP = 1

# row-major upper-triangle indices (i < j) for a 52x52 matrix
TRIU_I, TRIU_J = np.triu_indices(N_BS, k=1)
N_TRIU = len(TRIU_I)  # 1326


def _pick(zf, *names):
    for n in names:
        if n in zf.files:
            return zf[n]
    return None


def load_utterance(path_or_bytes):
    """Load one faceexpr npz and return (blendshapes fp32 [T,52], valid bool [T], meta).

    Tolerates small schema variations in key names.
    """
    if isinstance(path_or_bytes, (bytes, bytearray)):
        zf = np.load(io.BytesIO(path_or_bytes), allow_pickle=False)
    else:
        zf = np.load(path_or_bytes, allow_pickle=False)

    bs = _pick(zf, "blendshapes", "bs")
    if bs is None:
        raise KeyError(f"no blendshapes array; keys={zf.files}")
    bs = bs.astype(np.float32)

    bsok = _pick(zf, "bs_ok", "bs_oks", "blendshape_ok")
    if bsok is not None:
        valid = bsok.astype(bool)
    else:
        # fallback: rows that are all-zero are almost certainly undetected
        valid = np.any(bs != 0.0, axis=1)

    fidx = _pick(zf, "face_frame_idx", "face_fidx", "frame_idx")
    meta = {
        "keys": list(zf.files),
        "n_rows": int(bs.shape[0]),
        "frame_idx": None if fidx is None else fidx.astype(np.int32),
    }
    return bs, valid, meta


def _sliding_corr(x, valid, win=WIN, hop=HOP):
    """Pearson correlation upper-triangle vectors for all valid sliding windows.

    x: [T, 52] fp32, valid: [T] bool.
    Returns (tri [nw, 1326] fp32, start_idx [nw] int32, stats dict).
    Windows with any invalid sample are dropped. Constant-channel pairs -> 0.
    """
    T = x.shape[0]
    nw_total = max(0, (T - win) // hop + 1)
    stats = {"n_win_total": int(nw_total), "n_win_kept": 0,
             "n_win_dropped_invalid": 0, "n_const_pairs": 0}
    if nw_total == 0:
        return (np.zeros((0, N_TRIU), dtype=np.float32),
                np.zeros((0,), dtype=np.int32), stats)

    # sliding windows: [nw, win, 52]
    shape = (nw_total, win, x.shape[1])
    strides = (x.strides[0] * hop, x.strides[0], x.strides[1])
    W = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
    vshape = (nw_total, win)
    vstrides = (valid.strides[0] * hop, valid.strides[0])
    VW = np.lib.stride_tricks.as_strided(valid, shape=vshape, strides=vstrides)

    keep = VW.all(axis=1)
    stats["n_win_dropped_invalid"] = int((~keep).sum())
    Wk = np.ascontiguousarray(W[keep])  # [nw, win, 52]
    starts = np.arange(nw_total, dtype=np.int32)[keep]
    nw = Wk.shape[0]
    stats["n_win_kept"] = int(nw)
    if nw == 0:
        return (np.zeros((0, N_TRIU), dtype=np.float32), starts, stats)

    # Pearson over the time axis (axis=1) for every window at once
    mu = Wk.mean(axis=1, keepdims=True)
    Xc = Wk - mu
    denom = float(win - 1)
    cov = np.einsum("wtc,wts->wcs", Xc, Xc) / denom          # [nw, 52, 52]
    var = np.einsum("wtc,wtc->wc", Xc, Xc) / denom           # [nw, 52]
    std = np.sqrt(np.maximum(var, 0.0))
    denom_mat = std[:, :, None] * std[:, None, :]            # [nw, 52, 52]
    with np.errstate(divide="ignore", invalid="ignore"):
        R = cov / denom_mat
    bad = ~np.isfinite(R)
    stats["n_const_pairs"] = int(bad[:, TRIU_I, TRIU_J].sum())
    R[bad] = 0.0
    R = np.clip(R, -1.0, 1.0)
    tri = R[:, TRIU_I, TRIU_J].astype(np.float32)            # [nw, 1326]
    return tri, starts, stats


def extract_utterance(bs, valid):
    """All three channels for one utterance. Returns dict of arrays + stats."""
    out = {}
    stats = {}

    tri, starts, st = _sliding_corr(bs, valid)
    out["static"] = tri
    out["static_starts"] = starts
    stats["static"] = st

    # velocity needs both endpoints valid
    if bs.shape[0] >= 2:
        v = np.diff(bs, axis=0)
        vv = valid[:-1] & valid[1:]
    else:
        v = np.zeros((0, bs.shape[1]), dtype=np.float32)
        vv = np.zeros((0,), dtype=bool)
    tri, starts, st = _sliding_corr(v, vv)
    out["vel"] = tri
    out["vel_starts"] = starts
    stats["vel"] = st

    if v.shape[0] >= 2:
        a = np.diff(v, axis=0)
        av = vv[:-1] & vv[1:]
    else:
        a = np.zeros((0, bs.shape[1]), dtype=np.float32)
        av = np.zeros((0,), dtype=bool)
    tri, starts, st = _sliding_corr(a, av)
    out["acc"] = tri
    out["acc_starts"] = starts
    stats["acc"] = st

    return out, stats


def stream_sample_tar(s3, bucket, key, want_split, n_utt, out_dir, log=print):
    """Stream-download a tar from R2/S3 and extract only the first n_utt npz
    files belonging to want_split. Stops early — downloads only a few MB.
    s3 must be a boto3 client configured with signature_version='s3v4'.
    Returns list of extracted paths."""
    import tarfile

    os.makedirs(out_dir, exist_ok=True)
    got = []
    obj = s3.get_object(Bucket=bucket, Key=key)
    body = obj["Body"]
    tf = tarfile.open(fileobj=body, mode="r|")
    n_scanned = 0
    for member in tf:
        n_scanned += 1
        name = member.name
        if not member.isfile() or not name.endswith(".npz"):
            continue
        parts = name.replace("\\", "/").split("/")
        if want_split not in parts:
            continue
        fh = tf.extractfile(member)
        if fh is None:
            continue
        data = fh.read()
        dst = os.path.join(out_dir, "_".join(parts[-3:]))
        with open(dst, "wb") as out:
            out.write(data)
        got.append(dst)
        log(f"  sampled {len(got)}/{n_utt}: {name} ({len(data)/1e6:.1f} MB)")
        if len(got) >= n_utt:
            break
    body.close()
    log(f"  scanned {n_scanned} tar entries, extracted {len(got)} utterance npz")
    return got


def triu_to_matrix(tri):
    """Rebuild symmetric 52x52 matrix from an upper-triangle vector."""
    R = np.zeros((N_BS, N_BS), dtype=np.float32)
    R[TRIU_I, TRIU_J] = tri
    R[TRIU_J, TRIU_I] = tri
    np.fill_diagonal(R, 1.0)
    return R


# ---------------------------------------------------------------------------
# Full-run driver: single streaming pass over the local faceexpr tar
# ---------------------------------------------------------------------------

def extract_tar(fileobj, log=print, progress_every=500):
    """Stream every utterance npz from an open local tar and extract all
    windowed correlation descriptors.

    Returns dict: per split -> per-channel arrays + utterance table + stats.
    Memory: ~2-3 GB fp16 accumulations, fine for a Colab CPU VM.
    """
    import tarfile

    # accumulators: acc[split][channel] -> list of per-utt arrays
    acc = {}
    for split in ("train", "dev", "test"):
        acc[split] = {
            "static": [], "vel": [], "acc": [],
            "static_starts": [], "vel_starts": [], "acc_starts": [],
            "static_utt": [], "vel_utt": [], "acc_utt": [],
            "dia": [], "utt": [], "n_rows": [], "n_valid": [],
        }
    stats = {"files": 0, "errors": 0, "skipped_notnpz": 0,
             "win_total": {"static": 0, "vel": 0, "acc": 0},
             "win_kept": {"static": 0, "vel": 0, "acc": 0},
             "const_pairs": {"static": 0, "vel": 0, "acc": 0}}
    t0 = time.time()

    tf = tarfile.open(fileobj=fileobj, mode="r|")
    for member in tf:
        if not member.isfile() or not member.name.endswith(".npz"):
            stats["skipped_notnpz"] += 1
            continue
        parts = member.name.replace("\\", "/").split("/")
        # layout: features/faceexpr/<split>/<dia>/<utt>.npz
        try:
            split = parts[-3]
            dia = int(parts[-2])
            utt = int(parts[-1].replace("utt", "").replace(".npz", ""))
        except Exception:
            stats["errors"] += 1
            continue
        if split not in acc:
            stats["skipped_notnpz"] += 1
            continue

        fh = tf.extractfile(member)
        if fh is None:
            stats["errors"] += 1
            continue
        try:
            bs, valid, _meta = load_utterance(fh.read())
            out, st = extract_utterance(bs, valid)
        except Exception as e:  # one bad file must not kill the pass
            log(f"  !! error in {member.name}: {e}")
            stats["errors"] += 1
            continue

        s = acc[split]
        ui = len(s["dia"])
        s["dia"].append(dia)
        s["utt"].append(utt)
        s["n_rows"].append(int(bs.shape[0]))
        s["n_valid"].append(int(valid.sum()))
        for ch in ("static", "vel", "acc"):
            arr = out[ch]
            s[ch].append(arr)
            s[ch + "_starts"].append(out[ch + "_starts"])
            s[ch + "_utt"].append(np.full(arr.shape[0], ui, dtype=np.int32))
            stats["win_total"][ch] += st[ch]["n_win_total"]
            stats["win_kept"][ch] += st[ch]["n_win_kept"]
            stats["const_pairs"][ch] += st[ch]["n_const_pairs"]

        stats["files"] += 1
        if stats["files"] % progress_every == 0:
            el = time.time() - t0
            log(f"  {stats['files']} utterances "
                f"({el:.0f}s, {stats['files']/max(el,1e-9):.0f} utt/s)")

    # concatenate per split
    out_splits = {}
    for split, s in acc.items():
        if not s["dia"]:
            continue
        pack = {
            "dia": np.array(s["dia"], dtype=np.int32),
            "utt": np.array(s["utt"], dtype=np.int32),
            "n_rows": np.array(s["n_rows"], dtype=np.int32),
            "n_valid": np.array(s["n_valid"], dtype=np.int32),
        }
        for ch in ("static", "vel", "acc"):
            pack["corr_" + ch] = (np.concatenate(s[ch]).astype(np.float16)
                                  if s[ch] else np.zeros((0, N_TRIU), np.float16))
            pack[ch + "_start"] = (np.concatenate(s[ch + "_starts"]).astype(np.int16)
                                   if s[ch + "_starts"] else np.zeros((0,), np.int16))
            pack[ch + "_uttidx"] = (np.concatenate(s[ch + "_utt"]).astype(np.int32)
                                    if s[ch + "_utt"] else np.zeros((0,), np.int32))
        out_splits[split] = pack
        log(f"  split {split}: {len(s['dia'])} utterances, "
            f"static windows {pack['corr_static'].shape[0]}")

    stats["elapsed_s"] = time.time() - t0
    return out_splits, stats
