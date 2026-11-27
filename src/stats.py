"""Tests on daily losses: Diebold-Mariano with Newey-West variance, Holm, and the model confidence set (Hansen,
Lunde and Nason 2011, range statistic, block bootstrap)."""
import numpy as np
from scipy.stats import norm


def nw_var(d, lags=7):
    d = d - d.mean()
    n, v = len(d), d @ d / len(d)
    for k in range(1, lags + 1):
        v += 2 * (1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n
    return v


def dm(la, lb, lags=7):
    """a vs b on daily losses (lower is better). stat < 0: a better. one-sided p for 'a better than b'"""
    d = np.asarray(la) - np.asarray(lb)
    d = d[np.isfinite(d)]
    s = d.mean() / np.sqrt(nw_var(d, lags) / len(d))
    return s, norm.cdf(s), len(d)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.maximum.accumulate(np.minimum(1, p[o] * (len(p) - np.arange(len(p)))))
    out = np.empty_like(adj)
    out[o] = adj
    return out


def mcs(L, alpha=0.10, reps=2000, block=7, seed=1):
    """L: days x models daily losses. returns the models kept (column indices) and each model's mcs p-value"""
    L = L[np.isfinite(L).all(1)]
    n, m = L.shape
    rng = np.random.default_rng(seed)
    idx = []
    for _ in range(reps):   # moving blocks
        starts = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
        idx.append(np.concatenate([np.arange(s, s + block) for s in starts])[:n])
    idx = np.array(idx)
    keep, pvals, pmax = list(range(m)), np.ones(m), 0.0
    while len(keep) > 1:
        X = L[:, keep]
        dbar = X.mean(0) - X.mean()   # each model vs the average of the set
        B = np.stack([X[i].mean(0) - X[i].mean() for i in idx])
        se = np.sqrt(((B - dbar) ** 2).mean(0))
        t = dbar / se
        tmax = t.max()
        tb = ((B - dbar) / se).max(1)
        p = (tb >= tmax).mean()
        pmax = max(pmax, p)
        worst = keep[int(np.argmax(t))]
        pvals[worst] = pmax
        if p >= alpha:
            break
        keep.remove(worst)
    for k in keep:   # the ones left: p of the last test, 1 if only one is left
        pvals[k] = 1.0 if len(keep) == 1 else pmax
    return keep, pvals
