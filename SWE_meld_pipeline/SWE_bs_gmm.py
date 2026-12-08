"""SWE — PCA + tied-covariance GMM clustering of windowed blendshape
correlation descriptors.

Input: per-split npz archives produced by SWE_bs_corrwin_colab.ipynb
(corr_static/corr_vel/corr_acc fp16 [N,1326] upper triangles).

Pipeline per channel:
  1. PCA fit on train split only (randomized SVD, fp32)
  2. transform all windows into PCA space
  3. sklearn GaussianMixture(covariance_type='tied') at several K
  4. batch assignment of all windows (labels + posterior of top component)
  5. occupancy statistics per cluster

No GPU: sklearn is CPU-only. The cost model is O(N*K*d) per EM iteration
with BLAS-parallel dense matmuls, which for the MELD window counts
(N~170k train static), K=1024-2048 and d~50-150 lands in the
minutes-to-tens-of-minutes range per fit on a Colab CPU VM.
"""

import time

import numpy as np


def load_split(path):
    """Load one split npz into a plain dict of arrays."""
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def channel_fp32(pack, ch):
    """fp32 copy of one channel's triangle vectors [N,1326]."""
    return pack["corr_" + ch].astype(np.float32)


def fit_pca(X, n_components, seed=0, log=print):
    """Randomized PCA. Returns fitted sklearn PCA."""
    from sklearn.decomposition import PCA

    t0 = time.time()
    pca = PCA(n_components=n_components, svd_solver="randomized",
              random_state=seed)
    pca.fit(X)
    log(f"  PCA fit: {time.time()-t0:.0f}s, "
        f"explained variance {pca.explained_variance_ratio_.sum():.1%} "
        f"in {n_components} comps")
    return pca


def transform_in_batches(pca, X, batch=20000):
    out = np.empty((X.shape[0], pca.n_components), dtype=np.float32)
    for i in range(0, X.shape[0], batch):
        out[i:i + batch] = pca.transform(X[i:i + batch])
    return out


def fit_gmm(X, K, max_iter=200, reg_covar=1e-5, seed=0, log=print,
            init_params="k-means++", verbose=True):
    """Tied-covariance GMM. Returns (gmm, info) with per-iteration timing."""
    from sklearn.mixture import GaussianMixture

    t0 = time.time()
    gmm = GaussianMixture(
        n_components=K, covariance_type="tied", max_iter=max_iter,
        reg_covar=reg_covar, init_params=init_params, n_init=1,
        random_state=seed, verbose=1 if verbose else 0,
        verbose_interval=10,
    )
    gmm.fit(X)
    el = time.time() - t0
    info = {
        "K": K, "n_iter": int(gmm.n_iter_), "converged": bool(gmm.converged_),
        "fit_time_s": round(el, 1), "time_per_iter_s": round(el / max(gmm.n_iter_, 1), 2),
        "lower_bound": float(gmm.lower_bound_),
    }
    log(f"  GMM K={K}: {el/60:.1f} min, {gmm.n_iter_} iters "
        f"({info['time_per_iter_s']} s/iter), converged={gmm.converged_}, "
        f"ll/x/dim={gmm.lower_bound_:.3f}")
    return gmm, info


def assign_in_batches(gmm, X, batch=20000, log=print):
    """Hard labels + posterior probability of the winning component."""
    N = X.shape[0]
    labels = np.empty(N, dtype=np.int32)
    probs = np.empty(N, dtype=np.float32)
    t0 = time.time()
    for i in range(0, N, batch):
        r = gmm.predict_proba(X[i:i + batch])
        lab = r.argmax(axis=1)
        labels[i:i + batch] = lab
        probs[i:i + batch] = r[np.arange(len(lab)), lab]
    log(f"  assignment: {N} windows in {time.time()-t0:.0f}s")
    return labels, probs


def occupancy_stats(labels, K):
    """Cluster occupancy / density statistics.

    Returns counts plus derived metrics: normalized entropy (0-1),
    effective number of clusters (perplexity), fill fraction, top shares.
    """
    counts = np.bincount(labels, minlength=K).astype(np.int64)
    p = counts / max(counts.sum(), 1)
    nz = p[p > 0]
    entropy = float(-(nz * np.log(nz)).sum())
    return {
        "K": int(K),
        "counts": counts,
        "n_nonempty": int((counts > 0).sum()),
        "fill_fraction": float((counts > 0).mean()),
        "entropy_nats": entropy,
        "entropy_norm": entropy / max(np.log(K), 1e-9),
        "effective_clusters": float(np.exp(entropy)),
        "top1_share": float(p.max()),
        "top10_share": float(np.sort(p)[-10:].sum()),
        "median_count_nonempty": float(np.median(counts[counts > 0]))
        if (counts > 0).any() else 0.0,
    }
