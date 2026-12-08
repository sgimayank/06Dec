"""SWE — GPU (PyTorch) tied-covariance GMM for correlation-window clustering.

sklearn's CPU GMM measured ~68 s/iteration at K=1024 on 20k x 128 dev
windows -> ~28 h/fit at train scale. This module implements the same model
(tied/shared covariance Gaussian mixture, full EM) in PyTorch:

  E-step: one [N,K] matmul in pre-whitened space (fp32, GPU)
  M-step: means via resp^T @ X; tied covariance via the sufficient-statistics
          trick  Sigma = X'X/N - sum_k pi_k mu_k mu_k'  (X'X precomputed once,
          cost per iteration independent of N)
  init:   kmeans++-style greedy seeding + a few Lloyd iterations (GPU)

Validated numerically against sklearn.mixture.GaussianMixture on small data.
"""

import time

import numpy as np


def _torch():
    import torch
    return torch


def to_gpu(X, device=None):
    torch = _torch()
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float32, device=dev)


def kmeanspp_init(Xt, K, seed=0, candi=8, log=print):
    """Greedy kmeans++-style seeding on GPU. Returns initial centers [K,d]."""
    torch = _torch()
    g = torch.Generator(device="cpu").manual_seed(seed)
    N = Xt.shape[0]
    centers = []
    idx0 = int(torch.randint(N, (1,), generator=g).item())
    centers.append(Xt[idx0].clone())
    d2 = ((Xt - centers[0]) ** 2).sum(dim=1)
    t0 = time.time()
    for k in range(1, K):
        # sample a candidate batch proportional to d2, pick the best-scoring
        probs = d2 / d2.sum()
        cidx = torch.multinomial(probs.cpu(), min(candi, N), replacement=False)
        cidx = cidx.to(Xt.device)
        # candidate with max min-distance (deterministic-ish diversification)
        cand = Xt[cidx]
        cd = torch.cdist(cand, torch.stack(centers)).min(dim=1).values
        best = cidx[int(cd.argmax().item())]
        centers.append(Xt[best].clone())
        d2 = torch.minimum(d2, ((Xt - centers[-1]) ** 2).sum(dim=1))
        if k % 256 == 0:
            log(f"    kmeans++ seed {k}/{K} ({time.time()-t0:.0f}s)")
    log(f"    kmeans++ seeding done in {time.time()-t0:.0f}s")
    return torch.stack(centers)


def kmeans_refine(Xt, centers, iters=10, batch=65536, log=print):
    """A few Lloyd iterations to stabilize initial centers."""
    torch = _torch()
    t0 = time.time()
    K = centers.shape[0]
    for it in range(iters):
        sums = torch.zeros_like(centers)
        counts = torch.zeros(K, device=Xt.device)
        for i in range(0, Xt.shape[0], batch):
            xb = Xt[i:i + batch]
            d = torch.cdist(xb, centers)  # [b,K]
            lab = d.argmin(dim=1)
            sums.index_add_(0, lab, xb)
            counts.index_add_(0, lab, torch.ones_like(lab, dtype=torch.float32))
        counts = counts.clamp(min=1.0)
        centers = sums / counts[:, None]
    log(f"    kmeans refine ({iters} iters) in {time.time()-t0:.0f}s")
    return centers


def fit_tied_gmm(Xt, K, max_iter=200, tol=1e-4, reg_covar=1e-5, seed=0,
                 batch=65536, log=print, init="kmeans++", verbose_every=10):
    """Full EM for tied-covariance GMM on GPU.

    Xt: torch tensor [N,d] on device. Returns dict of torch tensors + info.
    """
    torch = _torch()
    N, d = Xt.shape
    dev = Xt.device
    t0 = time.time()

    # ---- init ----------------------------------------------------------------
    if init == "kmeans++":
        means = kmeanspp_init(Xt, K, seed=seed, log=log)
        means = kmeans_refine(Xt, means, iters=10, log=log)
    else:
        g = torch.Generator(device="cpu").manual_seed(seed)
        idx = torch.randperm(N, generator=g)[:K].to(dev)
        means = Xt[idx].clone()
    weights = torch.full((K,), 1.0 / K, device=dev)

    # constant sufficient statistics
    XtX = (Xt.T @ Xt) / N  # [d,d]

    # init covariance = covariance of data
    xmean = Xt.mean(dim=0)
    cov = XtX - torch.outer(xmean, xmean)
    cov += reg_covar * torch.eye(d, device=dev)

    logliks = []
    prev_ll = -np.inf
    resp = None
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        # ---- whiten by chol(cov) ---------------------------------------------
        cov = 0.5 * (cov + cov.T)  # numerical symmetry
        L = torch.linalg.cholesky(cov)
        # Xw = X @ inv(L).T ; means likewise — solve triangular systems
        eye = torch.eye(d, device=dev)
        Linv = torch.linalg.solve_triangular(L, eye, upper=False)
        Xw = Xt @ Linv.T
        Mw = means @ Linv.T
        logdet = torch.log(torch.diagonal(L)).sum() * 2.0

        x2 = (Xw ** 2).sum(dim=1, keepdim=True)      # [N,1]
        m2 = (Mw ** 2).sum(dim=1)[None, :]           # [1,K]
        const = -0.5 * (d * np.log(2 * np.pi) + logdet)
        logw = torch.log(weights.clamp(min=1e-12))

        # ---- E-step (batched over N) ------------------------------------------
        ll_total = 0.0
        nk = torch.zeros(K, device=dev)
        means_new = torch.zeros_like(means)
        for i in range(0, N, batch):
            xw = Xw[i:i + batch]
            xb2 = x2[i:i + batch]
            lp = const + logw[None, :] - 0.5 * (xb2 + m2 - 2.0 * (xw @ Mw.T))
            lse = torch.logsumexp(lp, dim=1)         # [b]
            ll_total += float(lse.sum().item())
            r = torch.exp(lp - lse[:, None])         # [b,K]
            nk += r.sum(dim=0)
            means_new += r.T @ Xt[i:i + batch]
            del lp, r, lse
        ll = ll_total / N

        # ---- M-step -------------------------------------------------------------
        weights = nk / N
        means = means_new / nk.clamp(min=1e-9)[:, None]
        # reseed dead components at the currently-worst-explained points
        dead = nk < 1.0
        if dead.any():
            ndead = int(dead.sum().item())
            g = torch.Generator(device="cpu").manual_seed(seed + it)
            ridx = torch.randperm(N, generator=g)[:ndead].to(dev)
            means[dead] = Xt[ridx]
            weights[dead] = 1.0 / N
            weights = weights / weights.sum()
        # tied covariance via sufficient statistics
        cov = XtX - (means * weights[:, None]).T @ means
        cov += reg_covar * torch.eye(d, device=dev)

        if it % verbose_every == 0 or it == 1:
            log(f"    iter {it}: ll/x {ll:.3f} ({time.time()-t0:.0f}s)")
        logliks.append(ll)
        if abs(ll - prev_ll) < tol:
            break
        prev_ll = ll

    el = time.time() - t0
    info = {
        "K": int(K), "n_iter": int(n_iter), "converged": bool(n_iter < max_iter),
        "fit_time_s": round(el, 1), "time_per_iter_s": round(el / max(n_iter, 1), 2),
        "final_ll_per_x": float(logliks[-1]), "logliks": [float(v) for v in logliks],
    }
    log(f"  torch GMM K={K}: {el/60:.1f} min, {n_iter} iters "
        f"({info['time_per_iter_s']} s/iter), final ll/x {logliks[-1]:.3f}")
    return {"weights": weights, "means": means, "covariance": cov}, info


def assign_torch(model, Xt, batch=65536, log=print):
    """Hard labels + winning posterior for all rows, batched."""
    torch = _torch()
    weights, means, cov = model["weights"], model["means"], model["covariance"]
    N, d = Xt.shape
    K = means.shape[0]
    cov = 0.5 * (cov + cov.T)
    L = torch.linalg.cholesky(cov)
    eye = torch.eye(d, device=Xt.device)
    Linv = torch.linalg.solve_triangular(L, eye, upper=False)
    Mw = means @ Linv.T
    logdet = torch.log(torch.diagonal(L)).sum() * 2.0
    m2 = (Mw ** 2).sum(dim=1)[None, :]
    const = -0.5 * (d * np.log(2 * np.pi) + logdet)
    logw = torch.log(weights.clamp(min=1e-12))

    labels = torch.empty(N, dtype=torch.long)
    probs = torch.empty(N, dtype=torch.float32)
    t0 = time.time()
    for i in range(0, N, batch):
        xw = (Xt[i:i + batch] @ Linv.T)
        x2 = (xw ** 2).sum(dim=1, keepdim=True)
        lp = const + logw[None, :] - 0.5 * (x2 + m2 - 2.0 * (xw @ Mw.T))
        lse = torch.logsumexp(lp, dim=1)
        r = torch.exp(lp - lse[:, None])
        p, lab = r.max(dim=1)
        labels[i:i + batch] = lab.cpu()
        probs[i:i + batch] = p.cpu()
    log(f"  torch assignment: {N} rows in {time.time()-t0:.0f}s")
    return labels.numpy().astype(np.int32), probs.numpy()
