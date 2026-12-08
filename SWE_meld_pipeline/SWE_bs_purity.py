"""SWE — cluster emotional-purity analysis.

Joins window-level cluster assignments onto MELD emotion labels and measures
how emotionally pure/spread the clusters are.

Inputs:
  - corrwin split npz: utterance table (dia/utt) + <channel>_uttidx window map
  - assignments: cluster label per window (from GMM or anything else)
  - MELD realigned CSVs: (split, Dialogue_ID, Utterance_ID) -> Emotion

Outputs: per-cluster emotion counts, per-dominant-emotion aggregates,
dataset-level NMI/purity metrics, and matplotlib figures.

No heavy dependencies beyond numpy/pandas/matplotlib/sklearn(metrics).
"""

import numpy as np
import pandas as pd

EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
EMO_IDX = {e: i for i, e in enumerate(EMOTIONS)}
N_EMO = len(EMOTIONS)


def load_emotion_csv(path, split):
    """One realigned_*_sent_emo.csv -> dict {(dia, utt): emotion}."""
    df = pd.read_csv(path)
    out = {}
    for _, row in df.iterrows():
        out[(split, int(row["Dialogue_ID"]), int(row["Utterance_ID"]))] = str(row["Emotion"])
    return out


def window_emotions(pack, ch, labels_map, split):
    """Emotion index per window for one split's corrwin pack.

    pack: dict from the corrwin npz (dia/utt tables + <ch>_uttidx).
    Returns (emo_idx [Nw] int8 with -1 for unlabeled, n_utts_labeled, n_utts).
    """
    uttidx = pack[ch + "_uttidx"]
    dia = pack["dia"]
    utt = pack["utt"]
    utt_emo = np.full(len(dia), -1, dtype=np.int8)
    for i in range(len(dia)):
        e = labels_map.get((split, int(dia[i]), int(utt[i])))
        if e is not None and e in EMO_IDX:
            utt_emo[i] = EMO_IDX[e]
    return utt_emo[uttidx], int((utt_emo >= 0).sum()), len(dia)


def cluster_emotion_counts(labels, emo_idx, K):
    """[K, 7] window counts per cluster per emotion (unlabeled dropped)."""
    counts = np.zeros((K, N_EMO), dtype=np.int64)
    m = emo_idx >= 0
    for e in range(N_EMO):
        sel = m & (emo_idx == e)
        counts[:, e] = np.bincount(labels[sel], minlength=K)
    return counts


def per_cluster_stats(counts):
    """Per-cluster: dominant emotion, purity, entropy, total windows."""
    total = counts.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = counts / total[:, None]
    dom = P.argmax(axis=1)
    purity = P.max(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        logP = np.where(P > 0, np.log(np.where(P > 0, P, 1.0)), 0.0)
    entropy = -(P * logP).sum(axis=1)
    entropy_norm = entropy / np.log(N_EMO)
    return {"total": total, "dom": dom, "purity": purity,
            "entropy": entropy, "entropy_norm": entropy_norm, "P": P}


def dominant_group_table(stats, counts, min_windows=1):
    """Aggregate clusters by their dominant emotion -> presentable table rows."""
    rows = []
    nonempty = stats["total"] >= min_windows
    for e in range(N_EMO):
        sel = nonempty & (stats["dom"] == e)
        if not sel.any():
            rows.append({"dominant_emotion": EMOTIONS[e], "n_clusters": 0})
            continue
        w = stats["total"][sel].astype(np.float64)
        pur = stats["purity"][sel]
        ent = stats["entropy_norm"][sel]
        comp = counts[sel].sum(axis=0)
        rows.append({
            "dominant_emotion": EMOTIONS[e],
            "n_clusters": int(sel.sum()),
            "windows": int(w.sum()),
            "wmean_purity": float((pur * w).sum() / w.sum()),
            "mean_entropy_norm": float((ent * w).sum() / w.sum()),
            "composition": comp / max(comp.sum(), 1),
        })
    return rows


def nmi(labels, emo_idx):
    """Normalized mutual information between cluster ids and emotion labels."""
    from sklearn.metrics import normalized_mutual_info_score
    m = emo_idx >= 0
    return float(normalized_mutual_info_score(emo_idx[m], labels[m]))


def weighted_purity(counts):
    """Micro-averaged purity: fraction of windows in their cluster's dominant emotion."""
    total = counts.sum()
    if total == 0:
        return 0.0
    per_win_dominant = counts.max(axis=1).sum()
    return float(per_win_dominant / total)


def make_figures(counts, stats, out_prefix, title=""):
    """Two figures: group-composition heatmap + purity diagnostics. Returns paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = dominant_group_table(stats, counts)
    paths = []

    # --- fig 1: heatmap of emotion composition per dominant-emotion group -----
    mat = np.zeros((N_EMO, N_EMO))
    ncl = np.zeros(N_EMO, dtype=int)
    for r in rows:
        if r["n_clusters"]:
            e = EMO_IDX[r["dominant_emotion"]]
            mat[e] = r["composition"]
            ncl[e] = r["n_clusters"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(N_EMO), EMOTIONS, rotation=45, ha="right")
    ax.set_yticks(range(N_EMO), [f"{EMOTIONS[e]} ({ncl[e]} cl.)" for e in range(N_EMO)])
    ax.set_xlabel("member emotion (window share)")
    ax.set_ylabel("cluster dominant emotion")
    ax.set_title(f"cluster composition by dominant emotion {title}")
    for e in range(N_EMO):
        for j in range(N_EMO):
            ax.text(j, e, f"{mat[e,j]:.2f}", ha="center", va="center",
                    color="white" if mat[e, j] < 0.6 else "black", fontsize=8)
    fig.colorbar(im, label="share")
    fig.tight_layout()
    p1 = out_prefix + "_composition.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths.append(p1)

    # --- fig 2: purity vs mass scatter + purity histogram ----------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    nonempty = stats["total"] > 0
    colors = [plt.cm.tab10(e % 10) for e in stats["dom"][nonempty]]
    axes[0].scatter(np.log10(stats["total"][nonempty]), stats["purity"][nonempty],
                    c=colors, s=8, alpha=0.5)
    axes[0].set_xlabel("log10 windows in cluster")
    axes[0].set_ylabel("purity (dominant emotion share)")
    axes[0].set_title(f"cluster mass vs purity {title}")
    for e in range(N_EMO):
        sel = nonempty & (stats["dom"] == e)
        if sel.any():
            axes[1].hist(stats["purity"][sel], bins=30, alpha=0.5,
                         label=f"{EMOTIONS[e]} ({sel.sum()})", density=True)
    axes[1].set_xlabel("purity")
    axes[1].set_ylabel("density")
    axes[1].set_title("purity distribution by dominant emotion")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    p2 = out_prefix + "_purity.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths.append(p2)
    return paths


def format_group_table(rows):
    """Pretty text table of per-dominant-emotion aggregates."""
    lines = [f"{'dominant':10s} {'#cl':>5s} {'windows':>9s} {'w-purity':>9s} {'entN':>5s}  composition (ang/dis/fea/joy/neu/sad/sur)"]
    for r in rows:
        if not r["n_clusters"]:
            lines.append(f"{r['dominant_emotion']:10s} {0:5d}")
            continue
        comp = " ".join(f"{v:.2f}" for v in r["composition"])
        lines.append(f"{r['dominant_emotion']:10s} {r['n_clusters']:5d} {r['windows']:9d} "
                     f"{r['wmean_purity']:9.1%} {r['mean_entropy_norm']:5.2f}  {comp}")
    return "\n".join(lines)
