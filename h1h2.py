"""Shared statistics for H1 and H2."""
import numpy as np

def logit(p): p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))
def loss(y, p): p = np.clip(p, 1e-6, 1 - 1e-6); return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def weights(groups, B=2000, seed=2026):
    """Cluster bootstrap: one weight vector per resample."""
    code = np.unique(groups, return_inverse=True)[1]; n = code.max() + 1
    rng = np.random.default_rng(seed)
    for _ in range(B):
        yield np.bincount(rng.integers(0, n, n), minlength=n)[code].astype(float)

def ci(x): return tuple(np.nanpercentile(x, [2.5, 97.5]))
def pboot(x): x = np.asarray(x); return min(1.0, 2 * min((1 + (x <= 0).sum()), (1 + (x >= 0).sum())) / (1 + len(x)))

def rates(y, flag, w):
    sens = (w * flag * y).sum() / (w * y).sum()
    spec = (w * ~flag * (1 - y)).sum() / (w * (1 - y)).sum()
    return sens, spec, (w * flag).sum() / w.sum()

def matched(y, order, rate, w):
    """AI alone re-thresholded to flag `rate` (order = indices from highest to lowest score)."""
    ww, yy = w[order], y[order]
    before = np.cumsum(ww) - ww
    take = np.clip(rate * ww.sum() - before, 0, ww)          # fractional last case
    return (take * yy).sum() / (ww * yy).sum(), 1 - (take * (1 - yy)).sum() / (ww * (1 - yy)).sum()

def net_benefit(y, flag, pt):
    return (flag & (y == 1)).mean() - (flag & (y == 0)).mean() * pt / (1 - pt)

def trend_test(y, h, strata, B=10000, seed=2026):
    """Permute the human level within strata; statistic = summed (level - stratum mean) over events."""
    rng = np.random.default_rng(seed); obs = 0.0; null = np.zeros(B)
    levels = np.unique(h)
    for s in np.unique(strata):
        m = strata == s
        counts = np.array([(h[m] == v).sum() for v in levels]); n1 = int(y[m].sum()); mean = h[m].mean()
        obs += h[m][y[m] == 1].sum() - n1 * mean
        null += rng.multivariate_hypergeometric(counts, n1, size=B) @ levels - n1 * mean
    return obs, (1 + (np.abs(null) >= abs(obs) - 1e-9).sum()) / (B + 1)

def error_dependence(y, h, a):
    out = {}
    for v in (1, 0):
        hw, aw = (h[y == v] != v), (a[y == v] != v)
        phi = np.corrcoef(hw, aw)[0, 1] if hw.std() and aw.std() else np.nan
        out[f"Y={v}"] = dict(both_wrong=(hw & aw).mean(), phi=phi, exactly_one_right=(hw ^ aw).mean())
    return out

def bh(p):
    p = np.asarray(p, float); o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1)
    out = np.empty(len(p)); out[o] = np.minimum(1, np.minimum.accumulate(q[::-1])[::-1]); return out