"""SWE — exploratory data analysis for the MediaPipe face-expression channel.

Characterizes each of the 52 blendshape signals before codebook/vector-quantizer
design. The analysis separately reports:

  - robust value distributions and central-95% coverage
  - abrupt large-to-zero / zero-to-large transition rates
  - temporal AC-waveform statistics and aggregate frequency spectra
  - frequencies containing 50/90/95% of non-DC spectral energy
  - instantaneous and within-segment temporal cross-channel correlations

Production use on Colab:

  python -u SWE_faceexpr_eda.py --auto-upload

Outputs CSV/NPZ/JSON/Markdown/PNG artifacts under the chosen output directory.
"""

import argparse
import glob
import io
import json
import math
import os
import tarfile
import time

import numpy as np
import pandas as pd

ROOT = os.environ.get("MELD_FAIR_ROOT", "/content/meld_fair")
EXTRACTED_INROOT = os.path.join(ROOT, "features", "faceexpr")
FACEEXPR_TAR = "/content/SWE_meld_mediapipe_faceexpr_v1.tar"
INROOT = EXTRACTED_INROOT if os.path.isdir(EXTRACTED_INROOT) else FACEEXPR_TAR
OUTDIR = os.path.join(ROOT, "eda", "faceexpr_v1")
SPLITS = ["train", "dev", "test"]

MAIN_FPS = 24000 / 1001
ALT_FPS = 25.0
ALT_FPS_DIAS = {
    "train": {128, 203, 383, 517, 710, 967},
    "dev": {88},
    "test": {184},
}

ARCHIVE_OUT = "/content/SWE_meld_faceexpr_eda_v1.tar.gz"
R2_KEY = "meld/SWE_meld_faceexpr_eda_v1.tar.gz"


def log(msg):
    print(f"[SWE-EDA] {msg}", flush=True)


def fps_for(split, dia, stride):
    fps = ALT_FPS if dia in ALT_FPS_DIAS.get(split, set()) else MAIN_FPS
    return fps / float(stride)


def parse_meta(path, base=INROOT):
    rel = os.path.relpath(path, base).replace("\\", "/")
    parts = rel.split("/")
    split = parts[-3]
    dia = int(parts[-2])
    utt = int(os.path.basename(path).replace("utt", "").replace(".npz", ""))
    return split, dia, utt


def valid_runs(mask):
    start = None
    for i, val in enumerate(mask):
        if val and start is None:
            start = i
        if start is not None and (not val or i == len(mask) - 1):
            end = i if not val else i + 1
            yield start, end
            start = None


def load_faceexpr(inroot=INROOT, max_files=None, progress_every=1000):
    """Load only lightweight blendshape/mask arrays, not the large face meshes.

    `inroot` may be either the extracted features/faceexpr directory or the
    SWE_meld_mediapipe_faceexpr_v1.tar archive. Tar mode streams each small npz
    into memory, avoiding a second full copy of the archive on disk.
    """
    tar_obj = None
    member_map = {}
    is_tar = os.path.isfile(inroot) and tarfile.is_tarfile(inroot)
    if is_tar:
        tar_obj = tarfile.open(inroot, "r:*")
        members = [
            m for m in tar_obj.getmembers()
            if m.isfile() and m.name.startswith("features/faceexpr/") and m.name.endswith(".npz")
        ]
        member_map = {m.name: m for m in members}
        files = sorted(member_map)
    else:
        files = sorted(glob.glob(os.path.join(inroot, "*", "*", "*.npz")))
    if max_files:
        files = files[:max_files]
    if not files:
        raise RuntimeError(f"no faceexpr npz files found under/in {inroot}")

    blocks, clean_blocks, seg_blocks, pos_blocks, delta_blocks = [], [], [], [], []
    seg_meta = []
    names = None
    rows_total = 0
    valid_rows = 0
    adjacent_pairs = 0
    jump_in_counts = np.zeros(52, dtype=np.int64)
    jump_out_counts = np.zeros(52, dtype=np.int64)
    delta_gt_03_counts = np.zeros(52, dtype=np.int64)
    delta_gt_05_counts = np.zeros(52, dtype=np.int64)
    isolated_spike_counts = np.zeros(52, dtype=np.int64)
    isolated_dropout_counts = np.zeros(52, dtype=np.int64)
    valid_triplets = 0
    files_by_split = {}
    rows_total_by_split = {}
    valid_rows_by_split = {}
    file_stats = []
    internal_gap_lengths = []
    leading_gap_lengths = []
    trailing_gap_lengths = []
    bad_files = []

    t0 = time.time()
    for file_i, path in enumerate(files):
        try:
            if is_tar:
                extracted = tar_obj.extractfile(member_map[path])
                if extracted is None:
                    raise ValueError("tar member is not readable")
                source = io.BytesIO(extracted.read())
            else:
                source = path
            with np.load(source) as z:
                if names is None:
                    names = [str(x) for x in z["blendshape_names"]]
                bs = z["blendshapes"].astype(np.float32)
                ok = z["bs_ok"].astype(bool)
                stride = int(np.asarray(z["stride"]).item())
            if bs.ndim != 2 or bs.shape[1] != 52 or len(ok) != len(bs):
                raise ValueError(f"unexpected shapes bs={bs.shape} ok={ok.shape}")

            if is_tar:
                parts = path.split("/")
                k = parts.index("faceexpr")
                split = parts[k + 1]
                dia = int(parts[k + 2])
                utt = int(parts[k + 3].replace("utt", "").replace(".npz", ""))
            else:
                split, dia, utt = parse_meta(path, inroot)
            fs = fps_for(split, dia, stride)
            rows_total += len(bs)
            valid_rows += int(ok.sum())
            files_by_split[split] = files_by_split.get(split, 0) + 1
            rows_total_by_split[split] = rows_total_by_split.get(split, 0) + len(bs)
            valid_rows_by_split[split] = valid_rows_by_split.get(split, 0) + int(ok.sum())
            n_valid_file = int(ok.sum())
            file_stats.append({
                "split": split, "dia": dia, "utt": utt,
                "rows": len(bs), "valid_rows": n_valid_file,
                "valid_fraction": n_valid_file / max(len(bs), 1),
            })
            valid_idx = np.flatnonzero(ok)
            if len(valid_idx):
                leading_gap_lengths.append(int(valid_idx[0]))
                trailing_gap_lengths.append(int(len(bs) - 1 - valid_idx[-1]))
                gaps = np.diff(valid_idx) - 1
                internal_gap_lengths.extend(int(x) for x in gaps[gaps > 0])
            else:
                leading_gap_lengths.append(len(bs))
                trailing_gap_lengths.append(0)

            # Abrupt transition diagnostics. Both endpoints are marked as suspect
            # because the sign of the artifact is unknown; statistics are reported
            # separately rather than silently discarded.
            jump_rows = np.zeros_like(bs, dtype=bool)
            if len(bs) > 1:
                adjacent = ok[:-1] & ok[1:]
                adjacent_pairs += int(adjacent.sum())
                if np.any(adjacent):
                    prev = bs[:-1]
                    curr = bs[1:]
                    deltas = curr - prev
                    delta_blocks.append(deltas[adjacent].astype(np.float32))
                    abs_deltas = np.abs(deltas)
                    delta_gt_03_counts += (adjacent[:, None] & (abs_deltas > 0.3)).sum(axis=0)
                    delta_gt_05_counts += (adjacent[:, None] & (abs_deltas > 0.5)).sum(axis=0)
                    jump_in = (
                        adjacent[:, None] &
                        (prev < 0.05) & (curr > 0.5)
                    )
                    jump_out = (
                        adjacent[:, None] &
                        (prev > 0.5) & (curr < 0.05)
                    )
                    jump_in_counts += jump_in.sum(axis=0)
                    jump_out_counts += jump_out.sum(axis=0)
                    jumps = jump_in | jump_out
                    jump_rows[:-1] |= jumps
                    jump_rows[1:] |= jumps

            # Isolated one-sample impulses/dropouts are stronger artifact candidates
            # than a sustained step: they enter and leave an extreme state within
            # two sampled frames (~167 ms at the usual effective sampling rate).
            if len(bs) > 2:
                valid3 = ok[:-2] & ok[1:-1] & ok[2:]
                valid_triplets += int(valid3.sum())
                if np.any(valid3):
                    prev3 = bs[:-2]
                    mid3 = bs[1:-1]
                    next3 = bs[2:]
                    v3 = valid3[:, None]
                    isolated_spike_counts += (
                        v3 & (prev3 < 0.1) & (mid3 > 0.5) & (next3 < 0.1)
                    ).sum(axis=0)
                    isolated_dropout_counts += (
                        v3 & (prev3 > 0.5) & (mid3 < 0.05) & (next3 > 0.5)
                    ).sum(axis=0)

            for start, end in valid_runs(ok):
                seg_id = len(seg_meta)
                seg_meta.append({
                    "seg_id": seg_id,
                    "split": split, "dia": dia, "utt": utt, "fs": fs,
                    "start": start, "end": end, "length": end - start,
                    "path": path, "stride": stride,
                })
                blocks.append(bs[start:end].copy())
                clean_blocks.append((~jump_rows[start:end]).copy())
                seg_blocks.append(np.full(end - start, seg_id, dtype=np.int32))
                pos_blocks.append(np.arange(start, end, dtype=np.int32))
        except Exception as exc:
            bad_files.append((path, type(exc).__name__, str(exc)))

        if (file_i + 1) % progress_every == 0 or file_i + 1 == len(files):
            rate = (file_i + 1) / max(time.time() - t0, 1e-6)
            log(f"loaded {file_i + 1}/{len(files)} files ({rate:.1f} files/s)")

    if tar_obj is not None:
        tar_obj.close()

    if bad_files:
        sample = "; ".join(f"{p}: {e}" for p, e, _ in bad_files[:3])
        raise RuntimeError(f"{len(bad_files)} unreadable/invalid npz files; first: {sample}")
    if not blocks:
        raise RuntimeError("no valid blendshape rows found")

    data = {
        "bs": np.concatenate(blocks, axis=0),
        "clean": np.concatenate(clean_blocks, axis=0),
        "seg_id": np.concatenate(seg_blocks, axis=0),
        "pos": np.concatenate(pos_blocks, axis=0),
        "deltas": np.concatenate(delta_blocks, axis=0) if delta_blocks else np.zeros((0, 52), np.float32),
        "seg_meta": seg_meta,
        "names": names,
        "files": len(files),
        "rows_total": rows_total,
        "valid_rows": valid_rows,
        "adjacent_pairs": adjacent_pairs,
        "jump_in_counts": jump_in_counts,
        "jump_out_counts": jump_out_counts,
        "delta_gt_03_counts": delta_gt_03_counts,
        "delta_gt_05_counts": delta_gt_05_counts,
        "isolated_spike_counts": isolated_spike_counts,
        "isolated_dropout_counts": isolated_dropout_counts,
        "valid_triplets": valid_triplets,
        "files_by_split": files_by_split,
        "rows_total_by_split": rows_total_by_split,
        "valid_rows_by_split": valid_rows_by_split,
        "file_stats": file_stats,
        "internal_gap_lengths": internal_gap_lengths,
        "leading_gap_lengths": leading_gap_lengths,
        "trailing_gap_lengths": trailing_gap_lengths,
    }
    log(
        f"loaded {len(files)} files | valid rows {data['bs'].shape[0]} "
        f"({100.0 * valid_rows / max(rows_total, 1):.2f}% of sampled rows) | "
        f"segments {len(seg_meta)}"
    )
    return data


def distribution_stats(data):
    bs = data["bs"]
    clean = data["clean"]
    deltas = data["deltas"]
    names = data["names"]
    rows = []
    for ci, name in enumerate(names):
        v = bs[:, ci].astype(np.float64)
        cv = v[clean[:, ci]] if np.any(clean[:, ci]) else v
        p = np.percentile(v, [0, 1, 2.5, 5, 25, 50, 75, 95, 97.5, 99, 100])
        central = v[(v >= p[2]) & (v <= p[8])]
        cp = np.percentile(cv, [2.5, 97.5]) if len(cv) else [np.nan, np.nan]
        if len(deltas):
            d = deltas[:, ci].astype(np.float64)
            ad = np.abs(d)
            dmean = float(ad.mean())
            dp95, dp99 = np.percentile(ad, [95, 99])
        else:
            dmean = dp95 = dp99 = np.nan
        ji = float(data["jump_in_counts"][ci])
        jo = float(data["jump_out_counts"][ci])
        d03 = float(data["delta_gt_03_counts"][ci])
        d05 = float(data["delta_gt_05_counts"][ci])
        isp = float(data["isolated_spike_counts"][ci])
        ido = float(data["isolated_dropout_counts"][ci])
        denom = max(data["adjacent_pairs"], 1)
        tri_denom = max(data["valid_triplets"], 1)
        rows.append({
            "blendshape": name,
            "n_valid": int(len(v)),
            "mean": float(v.mean()),
            "std": float(v.std()),
            "median": float(p[5]),
            "mad": float(np.median(np.abs(v - p[5]))),
            "min": float(p[0]),
            "p1": float(p[1]),
            "p2_5": float(p[2]),
            "p5": float(p[3]),
            "p25": float(p[4]),
            "p75": float(p[6]),
            "p95": float(p[7]),
            "p97_5": float(p[8]),
            "p99": float(p[9]),
            "max": float(p[10]),
            "central95_mean": float(central.mean()),
            "central95_std": float(central.std()),
            "central95_low": float(p[2]),
            "central95_high": float(p[8]),
            "clean_mean": float(cv.mean()),
            "clean_std": float(cv.std()),
            "clean_p2_5": float(cp[0]),
            "clean_p97_5": float(cp[1]),
            "zero_frac_lt_1e-4": float(np.mean(v < 1e-4)),
            "nearzero_frac_lt_0.01": float(np.mean(v < 0.01)),
            "active_frac_gt_0.1": float(np.mean(v > 0.1)),
            "moderate_frac_gt_0.3": float(np.mean(v > 0.3)),
            "high_frac_gt_0.5": float(np.mean(v > 0.5)),
            "below_zero_frac": float(np.mean(v < 0)),
            "above_one_frac": float(np.mean(v > 1)),
            "absdiff_mean_per_sample": dmean,
            "absdiff_p95": float(dp95),
            "absdiff_p99": float(dp99),
            "jump_in_count": int(ji),
            "jump_out_count": int(jo),
            "jump_in_rate": ji / denom,
            "jump_out_rate": jo / denom,
            "jump_total_rate": (ji + jo) / denom,
            "jump_events_per_min_at_12fps": (ji + jo) / denom * 12.0 * 60.0,
            "delta_gt_03_rate": d03 / denom,
            "delta_gt_05_rate": d05 / denom,
            "isolated_spike_rate": isp / tri_denom,
            "isolated_dropout_rate": ido / tri_denom,
        })
    return pd.DataFrame(rows)


def interp_power(freqs, power, grid):
    """Vectorized linear interpolation of power spectra [F,C] onto a frequency grid."""
    out = np.zeros((len(grid), power.shape[1]), dtype=np.float64)
    inside = (grid >= freqs[0]) & (grid <= freqs[-1])
    if not np.any(inside):
        return out
    idx = np.searchsorted(freqs, grid[inside], side="left")
    idx = np.clip(idx, 1, len(freqs) - 1)
    x0 = freqs[idx - 1]
    x1 = freqs[idx]
    y0 = power[idx - 1, :]
    y1 = power[idx, :]
    denom = np.maximum(x1 - x0, 1e-12)
    alpha = (grid[inside] - x0) / denom
    out[inside, :] = y0 * (1 - alpha[:, None]) + y1 * alpha[:, None]
    return out


def spectral_metrics_from_matrix(freq_grid, spec):
    rows = []
    band_edges = [0.0, 0.5, 1.0, 2.0, 4.0, float(freq_grid[-1])]
    for ci in range(spec.shape[1]):
        p = spec[:, ci].astype(np.float64).copy()
        if len(p) > 0:
            p[0] = 0.0
        total = p.sum()
        if total <= 0:
            rows.append({
                "dominant_freq_hz": np.nan, "dominant_period_s": np.nan,
                "spectral_centroid_hz": np.nan, "f50_hz": np.nan,
                "f90_hz": np.nan, "f95_hz": np.nan,
                "spectral_entropy_norm": np.nan,
                "band_0_0.5": np.nan, "band_0.5_1": np.nan,
                "band_1_2": np.nan, "band_2_4": np.nan,
                "band_4_plus": np.nan,
            })
            continue
        p /= total
        cum = np.cumsum(p)
        nonzero = np.where(p > 0)[0]
        dom_i = int(nonzero[np.argmax(p[nonzero])]) if len(nonzero) else 0

        def edge(q):
            j = int(np.searchsorted(cum, q, side="left"))
            return float(freq_grid[min(j, len(freq_grid) - 1)])

        bands = []
        for lo, hi in zip(band_edges[:-1], band_edges[1:]):
            if hi < band_edges[-1]:
                mask = (freq_grid >= lo) & (freq_grid < hi)
            else:
                mask = (freq_grid >= lo) & (freq_grid <= hi)
            bands.append(float(p[mask].sum()))
        rows.append({
            "dominant_freq_hz": float(freq_grid[dom_i]),
            "dominant_period_s": float(1.0 / freq_grid[dom_i]) if freq_grid[dom_i] > 0 else np.inf,
            "spectral_centroid_hz": float(np.sum(freq_grid * p)),
            "f50_hz": edge(0.50),
            "f90_hz": edge(0.90),
            "f95_hz": edge(0.95),
            "spectral_entropy_norm": float(-np.sum(p[p > 0] * np.log(p[p > 0])) / math.log(len(p))),
            "band_0_0.5": bands[0], "band_0.5_1": bands[1],
            "band_1_2": bands[2], "band_2_4": bands[3],
            "band_4_plus": bands[4],
        })
    return pd.DataFrame(rows)


def temporal_spectra(data, min_segment_len=8, nfreq=128):
    bs = data["bs"].astype(np.float32, copy=False)
    seg_id = data["seg_id"]
    seg_meta = data["seg_meta"]
    max_nyq = max(m["fs"] / 2.0 for m in seg_meta)
    freq_grid = np.linspace(0.0, max_nyq, nfreq)
    acc = np.zeros((nfreq, 52), dtype=np.float64)
    energy_weight = np.zeros(52, dtype=np.float64)
    spectrum_segments = np.zeros(52, dtype=np.int64)
    lag_num = np.zeros(52, dtype=np.float64)
    lag_den = np.zeros(52, dtype=np.float64)
    zc_count = np.zeros(52, dtype=np.float64)
    zc_duration = np.zeros(52, dtype=np.float64)
    segments_used = 0

    boundaries = np.flatnonzero(np.r_[True, seg_id[1:] != seg_id[:-1], True])
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        sid = int(seg_id[a])
        meta = seg_meta[sid]
        T = b - a
        if T < min_segment_len:
            continue
        segments_used += 1
        X = bs[a:b, :]
        Xc = X - X.mean(axis=0, keepdims=True)
        energy = (Xc * Xc).sum(axis=0)
        if not np.any(energy > 0):
            continue
        fs = float(meta["fs"])
        window = np.hanning(T).astype(np.float32)
        power = np.abs(np.fft.rfft(Xc * window[:, None], axis=0)) ** 2
        power[0, :] = 0.0  # exclude DC; report oscillatory/AC energy
        freqs = np.fft.rfftfreq(T, d=1.0 / fs)
        interp = interp_power(freqs, power, freq_grid)
        totals = interp.sum(axis=0)
        valid = totals > 0
        if np.any(valid):
            norm = interp[:, valid] / totals[valid][None, :]
            acc[:, valid] += norm * energy[valid][None, :]
            energy_weight[valid] += energy[valid]
            spectrum_segments[valid] += 1

        # Pooled lag-1 autocorrelation and zero-crossing diagnostics.
        num = (Xc[:-1, :] * Xc[1:, :]).sum(axis=0)
        den = (Xc * Xc).sum(axis=0)
        lag_num += num
        lag_den += den
        sign_changes = (np.signbit(Xc[:-1, :]) != np.signbit(Xc[1:, :])).sum(axis=0)
        duration = max((T - 1) / fs, 1e-9)
        zc_count += sign_changes
        zc_duration += duration

    colsum = acc.sum(axis=0)
    nonzero = colsum > 0
    spectra = np.zeros_like(acc)
    spectra[:, nonzero] = acc[:, nonzero] / colsum[nonzero][None, :]
    metrics = spectral_metrics_from_matrix(freq_grid, spectra)
    metrics.insert(0, "blendshape", data["names"])
    metrics["lag1_autocorr"] = np.where(lag_den > 0, lag_num / np.maximum(lag_den, 1e-12), np.nan)
    metrics["zero_crossings_per_s"] = np.where(zc_duration > 0, zc_count / np.maximum(zc_duration, 1e-12), np.nan)
    metrics["spectrum_energy_weight"] = energy_weight
    metrics["spectrum_segments"] = spectrum_segments
    return freq_grid, spectra, metrics, segments_used


def segment_centered(bs, seg_id, min_segment_len=8):
    nseg = int(seg_id.max()) + 1
    lengths = np.bincount(seg_id, minlength=nseg)
    sums = np.zeros((nseg, bs.shape[1]), dtype=np.float64)
    np.add.at(sums, seg_id, bs)
    means = sums / np.maximum(lengths[:, None], 1)
    centered = bs.astype(np.float64) - means[seg_id]
    keep_segments = np.where(lengths >= min_segment_len)[0]
    keep = np.isin(seg_id, keep_segments)
    return centered[keep], int(keep.sum())


def corr_numpy(X):
    X = X.astype(np.float64, copy=False)
    X = X - X.mean(axis=0, keepdims=True)
    denom = np.maximum(X.shape[0] - 1, 1)
    cov = X.T @ X / denom
    sd = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    return cov / (sd[:, None] * sd[None, :])


def corr_auto_device(X, prefer_gpu=True):
    """Tiny 52x52 correlation; GPU is convenient but not required."""
    if prefer_gpu:
        try:
            import torch
            if torch.cuda.is_available():
                xt = torch.from_numpy(X.astype(np.float32, copy=False)).cuda()
                xt = xt - xt.mean(dim=0, keepdim=True)
                cov = xt.T @ xt / max(xt.shape[0] - 1, 1)
                sd = torch.sqrt(torch.clamp(torch.diag(cov), min=1e-18))
                corr = cov / (sd[:, None] * sd[None, :])
                return corr.detach().cpu().numpy().astype(np.float64), "torch-cuda"
        except Exception:
            pass
    return corr_numpy(X), "numpy-cpu"


def correlation_analysis(data, min_segment_len=8, prefer_gpu=True):
    raw_corr, raw_dev = corr_auto_device(data["bs"], prefer_gpu=prefer_gpu)
    centered, n_center_rows = segment_centered(data["bs"], data["seg_id"], min_segment_len)
    ac_corr, ac_dev = corr_auto_device(centered, prefer_gpu=prefer_gpu)
    pairs = []
    names = data["names"]
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            pairs.append({
                "blendshape_a": names[i],
                "blendshape_b": names[j],
                "corr_instantaneous": float(raw_corr[i, j]),
                "corr_within_segment_ac": float(ac_corr[i, j]),
                "abs_ac": abs(float(ac_corr[i, j])),
                "abs_instantaneous": abs(float(raw_corr[i, j])),
            })
    pair_df = pd.DataFrame(pairs)
    pair_df["max_abs_corr"] = pair_df[["abs_ac", "abs_instantaneous"]].max(axis=1)
    pair_df = pair_df.sort_values("max_abs_corr", ascending=False).reset_index(drop=True)
    return raw_corr, ac_corr, pair_df, {"raw_device": raw_dev, "ac_device": ac_dev, "ac_rows": n_center_rows}


def histograms(bs, names, bins=None):
    bins = np.linspace(0.0, 1.0, 65) if bins is None else bins
    hist = np.zeros((len(names), len(bins) - 1), dtype=np.int64)
    for ci in range(len(names)):
        hist[ci], _ = np.histogram(bs[:, ci], bins=bins)
    return hist, bins


def segment_bounds(seg_id):
    boundaries = np.flatnonzero(np.r_[True, seg_id[1:] != seg_id[:-1], True])
    return {int(seg_id[a]): (int(a), int(b)) for a, b in zip(boundaries[:-1], boundaries[1:])}


def make_plots(outdir, data, summary, freq_grid, spectra, hist, hist_bins, ac_corr, min_segment_len):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = data["names"]
    top = summary.sort_values("central95_std", ascending=False)["blendshape"].head(8).tolist()
    top_idx = [names.index(x) for x in top]

    # 1. Representative AC waveforms from the longest valid segment.
    candidates = [m for m in data["seg_meta"] if m["length"] >= min_segment_len]
    if candidates:
        meta = max(candidates, key=lambda m: m["length"])
        sid = meta["seg_id"]
        bounds = segment_bounds(data["seg_id"])
        a, b = bounds[sid]
        X = data["bs"][a:b]
        max_len = min(len(X), int(meta["fs"] * 12))
        X = X[:max_len]
        t = np.arange(max_len) / meta["fs"]
        fig, axes = plt.subplots(4, 2, figsize=(15, 11), sharex=True)
        for ax, ci in zip(axes.ravel(), top_idx):
            y = X[:, ci] - X[:, ci].mean()
            ax.plot(t, y, lw=1.1)
            ax.set_title(names[ci], fontsize=9)
            ax.grid(alpha=0.25)
        fig.suptitle(
            f"AC waveforms, zero-mean — {meta['split']} dia{meta['dia']} utt{meta['utt']} "
            f"(valid segment, fs={meta['fs']:.2f} Hz)"
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(os.path.join(outdir, "SWE_faceexpr_waveforms_examples.png"), dpi=170)
        plt.close(fig)

    # 2. Aggregate normalized spectra for high-variance channels.
    fig, axes = plt.subplots(4, 2, figsize=(15, 11), sharex=True)
    for ax, ci in zip(axes.ravel(), top_idx):
        ax.plot(freq_grid, spectra[:, ci], lw=1.2)
        row = summary.iloc[ci]
        if np.isfinite(row.get("f95_hz", np.nan)):
            ax.axvline(row["f95_hz"], color="red", ls="--", lw=0.8, alpha=0.7)
        ax.set_title(f"{names[ci]} | f95={row.get('f95_hz', np.nan):.2f} Hz", fontsize=9)
        ax.grid(alpha=0.25)
    fig.suptitle("Energy-weighted aggregate AC spectra (DC excluded; red line = 95% energy edge)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(os.path.join(outdir, "SWE_faceexpr_spectra_top.png"), dpi=170)
    plt.close(fig)

    # 3. Distribution heatmap over [0,1].
    fig, ax = plt.subplots(figsize=(10, 13))
    ax.imshow(np.log10(hist + 1), aspect="auto", interpolation="nearest",
              extent=[hist_bins[0], hist_bins[-1], len(names) - 0.5, -0.5])
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=5)
    ax.set_xlabel("blendshape value")
    ax.set_title("log10 histogram counts over valid frames")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "SWE_faceexpr_distributions_heatmap.png"), dpi=170)
    plt.close(fig)

    # 4. Within-segment AC correlation heatmap.
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(ac_corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(np.arange(len(names)))
    ax.set_yticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=90, fontsize=4)
    ax.set_yticklabels(names, fontsize=4)
    ax.set_title("within-segment mean-centered blendshape correlation")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "SWE_faceexpr_correlation_heatmap.png"), dpi=170)
    plt.close(fig)

    # 5. Abrupt-transition rates.
    jump = summary.sort_values("jump_total_rate", ascending=False).head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(jump["blendshape"], jump["jump_total_rate"])
    ax.set_xlabel("fraction of adjacent valid samples involved in <0.05 ↔ >0.5 jumps")
    ax.set_title("top abrupt-transition rates")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "SWE_faceexpr_jump_rates.png"), dpi=170)
    plt.close(fig)


def _fmt(x, nd=4):
    try:
        if pd.isna(x):
            return ""
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def md_table(df, cols, max_rows=None, nd=4):
    if max_rows:
        df = df.head(max_rows)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        vals = [str(row[c]) if c == "blendshape" or c.endswith("_a") or c.endswith("_b") else _fmt(row[c], nd) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_report(outdir, data, summary, pair_df, corr_info, segments_used):
    os.makedirs(outdir, exist_ok=True)
    total_pairs = max(data["adjacent_pairs"], 1)
    top_var = summary.sort_values("central95_std", ascending=False)
    top_jump = summary.sort_values("jump_total_rate", ascending=False)
    top_sparse = summary.sort_values("nearzero_frac_lt_0.01", ascending=False)
    meaningful_names = set(summary.loc[
        (summary["central95_std"] >= 0.01) | (summary["active_frac_gt_0.1"] >= 0.01),
        "blendshape",
    ])
    pair_df["both_meaningful"] = pair_df["blendshape_a"].isin(meaningful_names) & pair_df["blendshape_b"].isin(meaningful_names)
    top_corr = pair_df[pair_df["both_meaningful"]].head(15)
    near_dead = summary[summary["max"] < 0.05].sort_values("max")
    seg_lengths = np.asarray([m["length"] for m in data["seg_meta"]], dtype=np.float64)
    fs_values = np.asarray([m["fs"] for m in data["seg_meta"]], dtype=np.float64)
    file_valid = np.asarray([f["valid_fraction"] for f in data["file_stats"]], dtype=np.float64)
    internal_gaps = np.asarray(data["internal_gap_lengths"], dtype=np.float64)
    leading_gaps = np.asarray(data["leading_gap_lengths"], dtype=np.float64)
    trailing_gaps = np.asarray(data["trailing_gap_lengths"], dtype=np.float64)

    lines = []
    lines.append("# SWE MediaPipe face-expression EDA")
    lines.append("")
    lines.append("## Data coverage")
    lines.append("")
    lines.append(f"- files analyzed: **{data['files']}**")
    lines.append(f"- sampled rows total: **{data['rows_total']}**")
    lines.append(f"- valid blendshape rows: **{data['valid_rows']}** "
                 f"({100.0 * data['valid_rows'] / max(data['rows_total'], 1):.2f}%)")
    lines.append(f"- contiguous valid segments: **{len(data['seg_meta'])}**")
    lines.append(f"- segments used for spectra (length threshold): **{segments_used}**")
    lines.append(f"- adjacent valid frame pairs: **{data['adjacent_pairs']}**")
    lines.append(f"- valid consecutive triplets: **{data['valid_triplets']}**")
    if len(seg_lengths):
        lines.append(
            "- valid segment length samples: "
            f"median **{np.median(seg_lengths):.0f}**, mean **{seg_lengths.mean():.1f}**, "
            f"p90 **{np.percentile(seg_lengths, 90):.0f}**, max **{seg_lengths.max():.0f}**"
        )
        lines.append(
            "- effective sampling rate: "
            f"median **{np.median(fs_values):.2f} Hz**, range "
            f"**{fs_values.min():.2f}–{fs_values.max():.2f} Hz**"
        )
    lines.append(f"- correlation devices: instantaneous `{corr_info['raw_device']}`, within-segment `{corr_info['ac_device']}`")
    lines.append("")
    lines.append("| split | files | valid rows / sampled rows | valid fraction |")
    lines.append("|---|---:|---:|---:|")
    for split in sorted(data["rows_total_by_split"]):
        rt = data["rows_total_by_split"][split]
        vr = data["valid_rows_by_split"][split]
        nf = data["files_by_split"][split]
        lines.append(f"| {split} | {nf} | {vr}/{rt} | {100.0 * vr / max(rt, 1):.2f}% |")
    lines.append("")
    if len(file_valid):
        zero_valid = int(np.sum(file_valid == 0))
        lines.append(
            "- per-utterance valid fraction: "
            f"median **{np.median(file_valid):.3f}**, mean **{file_valid.mean():.3f}**, "
            f"p10 **{np.percentile(file_valid, 10):.3f}**, p90 **{np.percentile(file_valid, 90):.3f}**"
        )
        lines.append(
            "- utterance coverage counts: "
            f"zero-valid **{zero_valid}** ({100.0 * zero_valid / len(file_valid):.2f}%), "
            f"<10% valid **{int(np.sum(file_valid < 0.10))}**, "
            f"<50% valid **{int(np.sum(file_valid < 0.50))}**, "
            f">90% valid **{int(np.sum(file_valid > 0.90))}**, "
            f"fully valid **{int(np.sum(file_valid > 0.999))}**"
        )
    if len(internal_gaps):
        lines.append(
            "- internal detection gaps: "
            f"count **{len(internal_gaps)}**, median length **{np.median(internal_gaps):.0f}** samples, "
            f"mean **{internal_gaps.mean():.1f}**, p90 **{np.percentile(internal_gaps, 90):.0f}**, "
            f"max **{internal_gaps.max():.0f}**; "
            f"**{100.0 * np.mean(internal_gaps <= 2):.1f}%** are <=2 samples and "
            f"**{100.0 * np.mean(internal_gaps <= 5):.1f}%** are <=5 samples"
        )
    if len(leading_gaps):
        lines.append(
            "- leading/trailing missing rows: "
            f"leading median **{np.median(leading_gaps):.0f}**, p90 **{np.percentile(leading_gaps, 90):.0f}**; "
            f"trailing median **{np.median(trailing_gaps):.0f}**, p90 **{np.percentile(trailing_gaps, 90):.0f}**"
        )
    lines.append("")
    lines.append("## Definitions and interpretation")
    lines.append("")
    lines.append("- **central95** is the observed middle 95% interval `[p2.5,p97.5]`, not a Gaussian assumption.")
    lines.append("- **clean** statistics exclude both endpoints of abrupt `<0.05 ↔ >0.5` adjacent-frame jumps.")
    lines.append("- Spectra are energy-weighted aggregates over contiguous valid segments, with DC excluded. They describe variation around each segment mean, not mean expression level.")
    lines.append("- Because many segments are short and Hann-windowed, the spectra are a coarse bandwidth diagnostic rather than precise physiological rhythm estimates; a peak near 0.25–0.45 Hz can partly reflect finite-segment/window effects.")
    lines.append("- **f95_hz** is the frequency below which 95% of non-DC spectral energy lies. High-frequency energy may be real articulation/blink dynamics, measurement jitter, or both.")
    lines.append("- `corr_within_segment_ac` is pooled correlation of within-segment mean-centered waveforms; it measures synchronous movement, not causality.")
    lines.append("- Correlations involving near-zero-amplitude channels are excluded from the main redundancy table because tiny numerical fluctuations can produce misleadingly large correlation coefficients.")
    lines.append("- High jump rates are not automatically artifacts: eye blinks and rapid mouth closures are physiologically fast. Treat these as candidate quality-control diagnostics, not automatic deletions.")
    lines.append("- At the usual effective rate of ~12 Hz, the Nyquist frequency is ~6 Hz. This is adequate for many affective facial dynamics but not for full-speed speech articulation/lipreading, which can contain faster components.")
    lines.append("- Short internal gaps of 1–5 samples are plausible interpolation targets; leading/trailing and long gaps should remain masked rather than invented.")
    lines.append("")
    lines.append("## Most variable channels by central-95% std")
    lines.append("")
    cols = ["blendshape", "central95_mean", "central95_std", "central95_low", "central95_high",
            "active_frac_gt_0.1", "high_frac_gt_0.5", "dominant_freq_hz", "f95_hz", "spectral_entropy_norm"]
    lines.append(md_table(top_var, cols, max_rows=15))
    lines.append("")
    lines.append("## Sparsest/most zero-dominated channels")
    lines.append("")
    cols_sparse = ["blendshape", "nearzero_frac_lt_0.01", "active_frac_gt_0.1", "central95_high", "mean"]
    lines.append(md_table(top_sparse, cols_sparse, max_rows=12))
    lines.append("")
    lines.append("## Highest abrupt-transition rates")
    lines.append("")
    cols_jump = ["blendshape", "jump_total_rate", "jump_events_per_min_at_12fps", "delta_gt_03_rate", "delta_gt_05_rate", "isolated_spike_rate", "absdiff_p95", "absdiff_p99"]
    lines.append(md_table(top_jump, cols_jump, max_rows=15, nd=5))
    lines.append("")
    lines.append("## Near-dead / negligible-dynamic-range channels")
    lines.append("")
    lines.append("These channels have maximum observed value below 0.05 across all valid rows. They are effectively unused by this model/dataset combination, or their output mapping should be audited before use.")
    lines.append("")
    cols_dead = ["blendshape", "mean", "p97_5", "max", "nearzero_frac_lt_0.01"]
    lines.append(md_table(near_dead, cols_dead, max_rows=15, nd=6))
    lines.append("")
    lines.append("## Strongest cross-channel correlations among meaningfully active channels")
    lines.append("")
    cols_pair = ["blendshape_a", "blendshape_b", "corr_within_segment_ac", "corr_instantaneous", "max_abs_corr"]
    lines.append(md_table(top_corr, cols_pair, max_rows=15, nd=4))
    lines.append("")
    redundant = pair_df[(pair_df["max_abs_corr"] >= 0.70) & pair_df["both_meaningful"]]
    lines.append(f"Pairs with absolute correlation >= 0.70 among meaningfully active channels: **{len(redundant)}**")
    lines.append("")
    lines.append("## Implications for codeword/codebook design")
    lines.append("")
    lines.append("1. Use the measured `central95_low/high` or clean percentile range for channel-wise clipping/scaling rather than assuming every coefficient uses `[0,1]` equally.")
    lines.append("2. Zero-dominated channels may benefit from a separate inactive/near-zero token plus magnitude tokens, rather than uniform scalar quantization.")
    lines.append("3. Channels with maximum value below 0.05 should be dropped or audited before tokenization; they contribute almost no usable amplitude range.")
    lines.append("4. Channels with high `f95_hz` or abrupt-transition rates should not be downsampled further without checking event loss; blinks in particular are short events.")
    lines.append("5. Highly correlated left/right or conjugate-gaze pairs are candidates for averaging/shared tokens, but keep them separate in the first codebook because asymmetry may itself carry emotion information.")
    lines.append("6. Spectrally complex/high-entropy channels likely need more temporal context or more codewords than low-frequency channels.")
    lines.append("7. Because high-frequency power can be measurement jitter, compare codebook quality with and without light temporal smoothing before committing to a quantization design.")
    lines.append("")
    lines.append("## Output files")
    lines.append("")
    lines.append("- `SWE_faceexpr_blendshape_stats.csv` — full per-channel distribution + spectral statistics")
    lines.append("- `SWE_faceexpr_correlation_pairs.csv` — all 1326 pairwise correlations")
    lines.append("- `SWE_faceexpr_eda_arrays.npz` — spectra, histograms, frequency grid, correlation matrices")
    lines.append("- PNGs — representative AC waveforms, spectra, distributions, correlation heatmap, jump rates")

    path = os.path.join(outdir, "SWE_faceexpr_eda_report.md")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def archive_outputs(outdir, archive_path=ARCHIVE_OUT):
    os.makedirs(os.path.dirname(os.path.abspath(archive_path)), exist_ok=True)
    if os.path.exists(archive_path):
        os.remove(archive_path)
    with tarfile.open(archive_path, "w:gz") as tar:
        for path in sorted(glob.glob(os.path.join(outdir, "*"))):
            tar.add(path, arcname=os.path.join("faceexpr_eda", os.path.basename(path)))
    return archive_path, os.path.getsize(archive_path)


def upload_eda_archive(tar_path, auto_upload=False):
    if not auto_upload:
        log(f"EDA archive ready but upload disabled: {tar_path}")
        return False
    try:
        from SWE_faceexpr_pipeline import _r2_credentials, ensure_python_package, BUCKET, R2_ENDPOINT
    except Exception as exc:
        raise RuntimeError("could not import shared R2 helpers from SWE_faceexpr_pipeline.py") from exc
    ensure_python_package("boto3")
    import boto3
    ak, sk = _r2_credentials()
    s3 = boto3.client(
        "s3", endpoint_url=R2_ENDPOINT,
        aws_access_key_id=ak, aws_secret_access_key=sk,
    )
    size = os.path.getsize(tar_path)
    log(f"uploading EDA archive to r2://{BUCKET}/{R2_KEY} ({size / 1e6:.1f} MB)")
    s3.upload_file(tar_path, BUCKET, R2_KEY)
    head = s3.head_object(Bucket=BUCKET, Key=R2_KEY)
    remote = int(head["ContentLength"])
    if remote != size:
        raise RuntimeError(f"R2 upload size mismatch remote={remote} local={size}")
    log(f"EDA upload verified: {remote} bytes — MATCH")
    return True


def run(args):
    os.makedirs(args.outdir, exist_ok=True)
    log(f"input={args.inroot} output={args.outdir}")
    data = load_faceexpr(args.inroot, max_files=args.max_files)
    log("computing distribution statistics")
    dist = distribution_stats(data)

    log("computing temporal spectra")
    freq_grid, spectra, freq_stats, segments_used = temporal_spectra(
        data, min_segment_len=args.min_segment_len, nfreq=args.nfreq,
    )
    summary = dist.merge(freq_stats, on="blendshape", how="left")

    log("computing correlations")
    raw_corr, ac_corr, pair_df, corr_info = correlation_analysis(
        data, min_segment_len=args.min_segment_len, prefer_gpu=not args.cpu_only,
    )

    log("computing histograms")
    hist, hist_bins = histograms(data["bs"], data["names"])

    stats_csv = os.path.join(args.outdir, "SWE_faceexpr_blendshape_stats.csv")
    pairs_csv = os.path.join(args.outdir, "SWE_faceexpr_correlation_pairs.csv")
    arrays_npz = os.path.join(args.outdir, "SWE_faceexpr_eda_arrays.npz")
    summary_json = os.path.join(args.outdir, "SWE_faceexpr_eda_summary.json")

    summary.to_csv(stats_csv, index=False)
    pair_df.to_csv(pairs_csv, index=False)
    np.savez_compressed(
        arrays_npz,
        blendshape_names=np.array(data["names"], dtype="U32"),
        freq_grid=freq_grid.astype(np.float32),
        spectra=spectra.astype(np.float32),
        histogram=hist,
        histogram_bins=hist_bins.astype(np.float32),
        corr_instantaneous=raw_corr.astype(np.float32),
        corr_within_segment_ac=ac_corr.astype(np.float32),
    )
    file_valid = np.asarray([f["valid_fraction"] for f in data["file_stats"]], dtype=np.float64)
    internal_gaps = np.asarray(data["internal_gap_lengths"], dtype=np.float64)
    coverage_meta = {
        "per_utterance_valid_fraction_mean": float(file_valid.mean()) if len(file_valid) else None,
        "per_utterance_valid_fraction_median": float(np.median(file_valid)) if len(file_valid) else None,
        "per_utterance_valid_fraction_p10": float(np.percentile(file_valid, 10)) if len(file_valid) else None,
        "per_utterance_valid_fraction_p90": float(np.percentile(file_valid, 90)) if len(file_valid) else None,
        "zero_valid_files": int(np.sum(file_valid == 0)) if len(file_valid) else 0,
        "files_lt10pct_valid": int(np.sum(file_valid < 0.10)) if len(file_valid) else 0,
        "files_lt50pct_valid": int(np.sum(file_valid < 0.50)) if len(file_valid) else 0,
        "files_gt90pct_valid": int(np.sum(file_valid > 0.90)) if len(file_valid) else 0,
        "fully_valid_files": int(np.sum(file_valid > 0.999)) if len(file_valid) else 0,
        "internal_gap_count": int(len(internal_gaps)),
        "internal_gap_median": float(np.median(internal_gaps)) if len(internal_gaps) else None,
        "internal_gap_mean": float(internal_gaps.mean()) if len(internal_gaps) else None,
        "internal_gap_p90": float(np.percentile(internal_gaps, 90)) if len(internal_gaps) else None,
        "internal_gap_frac_le2": float(np.mean(internal_gaps <= 2)) if len(internal_gaps) else None,
        "internal_gap_frac_le5": float(np.mean(internal_gaps <= 5)) if len(internal_gaps) else None,
    }
    meta = {
        "files": data["files"],
        "rows_total": data["rows_total"],
        "valid_rows": data["valid_rows"],
        "valid_row_fraction": data["valid_rows"] / max(data["rows_total"], 1),
        "segments": len(data["seg_meta"]),
        "segments_used_for_spectra": segments_used,
        "adjacent_pairs": data["adjacent_pairs"],
        "valid_triplets": data["valid_triplets"],
        "files_by_split": data["files_by_split"],
        "rows_total_by_split": data["rows_total_by_split"],
        "valid_rows_by_split": data["valid_rows_by_split"],
        "corr_devices": corr_info,
        "coverage": coverage_meta,
        "min_segment_len": args.min_segment_len,
    }
    with open(summary_json, "w", encoding="utf-8", newline="") as fh:
        json.dump(meta, fh, indent=2)

    if not args.no_plots:
        log("rendering plots")
        make_plots(args.outdir, data, summary, freq_grid, spectra, hist, hist_bins,
                   ac_corr, args.min_segment_len)

    report = write_report(args.outdir, data, summary, pair_df, corr_info, segments_used)
    log(f"report written: {report}")
    log(f"stats csv: {stats_csv}")

    tar_path, tar_size = archive_outputs(args.outdir, args.archive_path)
    log(f"EDA archive ready: {tar_path} ({tar_size / 1e6:.1f} MB)")
    if args.auto_upload:
        upload_eda_archive(tar_path, auto_upload=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inroot", default=INROOT)
    parser.add_argument("--outdir", default=OUTDIR)
    parser.add_argument("--max-files", type=int, default=None,
                        help="debug/testing subset")
    parser.add_argument("--min-segment-len", type=int, default=8,
                        help="minimum contiguous valid samples for temporal spectra/correlation")
    parser.add_argument("--nfreq", type=int, default=128)
    parser.add_argument("--cpu-only", action="store_true",
                        help="disable optional torch CUDA correlation path")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--archive-path", default=ARCHIVE_OUT)
    parser.add_argument("--auto-upload", action="store_true",
                        help="upload the EDA artifact archive to R2")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
