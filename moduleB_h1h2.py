"""Module B: H1 and H2 (plan B4). Run after the registration is saved.

1) python moduleB_model.py circor_features.csv circor_folds.csv training_data.csv with_h
2) python moduleB_h1h2.py circor_folds.csv training_data.csv
"""
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from h1h2 import *

folds, info = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2]).set_index("Patient ID")
info = info.loc[folds.patient_id]
A = pd.read_csv("circor_ai_oof.csv"); AH = pd.read_csv("circor_aih_oof.csv")
y = (info.Outcome == "Abnormal").astype(int).values
h = info.Murmur.map({"Present": 1, "Unknown": .5, "Absent": 0}).values
H = h > 0; g = folds.group.values; N = len(y)

dl = np.zeros(N); flags = []
for r in range(10):
    a, ah, f = A[f"rep{r}"].values, AH[f"rep{r}"].values, folds[f"rep{r}"].values
    Z0 = logit(a)[:, None]; Z1 = np.c_[Z0, h == 1, h == .5]
    p0, p1 = np.zeros(N), np.zeros(N)
    fl = {k: np.zeros(N, bool) for k in ["W1_human", "W2_AI_with_H", "W3_defer20", "W4_safety_net"]}
    for k in range(5):
        tr, te = f != k, f == k
        for Z, out in ((Z0, p0), (Z1, p1)):
            out[te] = LogisticRegression(C=1e6, max_iter=5000).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
        rh = H[tr].mean()
        t0, th = np.quantile(a[tr], 1 - rh), np.quantile(ah[tr], 1 - rh)
        cuts = [np.quantile(a[tr], [q, q + .2]) for q in np.linspace(0, .8, 801)]
        lo, hi = min(cuts, key=lambda c: abs(((a[tr] > c[1]) | ((a[tr] >= c[0]) & (a[tr] <= c[1]) & H[tr])).mean() - rh))
        fl["W1_human"][te] = H[te]
        fl["W2_AI_with_H"][te] = ah[te] >= th
        fl["W3_defer20"][te] = (a[te] > hi) | ((a[te] >= lo) & (a[te] <= hi) & H[te])
        fl["W4_safety_net"][te] = H[te] | (a[te] >= t0)
    dl += (loss(y, p1) - loss(y, p0)) / 10
    flags.append((fl, np.argsort(-a, kind="stable"), a))

def cost(flag, w):
    """Official Challenge 2022 outcome cost per patient (lower is better)."""
    n = w.sum(); m = (w * flag).sum(); tp = (w * flag * y).sum(); fn = (w * ~flag * y).sum(); x = m / n
    return (10 * n + (25 + 397 * x - 1718 * x ** 2 + 11296 * x ** 4) * n + 10000 * tp + 50000 * fn) / n

def estimates(w):
    out = {"H1_dlogloss": np.average(dl, weights=w)}
    for name in flags[0][0]:
        v = []
        for fl, order, _ in flags:
            se, sp, rate = rates(y, fl[name], w); se0, sp0 = matched(y, order, rate, w)
            ai = np.zeros(N, bool); ai[order[:int(round(rate * N))]] = True
            v.append((se, sp, rate, se - se0, cost(fl[name], w), cost(ai, w)))
        for m, x in zip(["sens", "spec", "referral_rate", "dsens_vs_AI", "cost", "cost_AI_same_rate"], np.mean(v, 0)):
            out[f"{name}_{m}"] = x
    return out

groups = {"all": np.ones(N, bool), "female": (info.Sex == "Female").values, "male": (info.Sex == "Male").values,
          **{f"age_{k}": (info.Age == k).values for k in info.Age.dropna().unique()}}
rows = []
for gname, m in groups.items():
    if min(y[m].sum(), (1 - y[m]).sum()) < 20: continue
    point = estimates(m.astype(float))
    boot = pd.DataFrame([estimates(w * m) for w in weights(g)])
    rows += [(gname, k, v, *ci(boot[k]), pboot(boot[k]) if ("H1_" in k or "dsens" in k) else np.nan) for k, v in point.items()]
    print("done:", gname, flush=True)
pd.DataFrame(rows, columns=["group", "measure", "estimate", "ci_low", "ci_high", "p"]).to_csv("moduleB_results.csv", index=False)
mean_a = A[[f"rep{r}" for r in range(10)]].mean(axis=1).values
strata = np.searchsorted(np.quantile(mean_a, [.2, .4, .6, .8]), mean_a)
print("H1 audit (quintile strata) permutation p =", trend_test(y, h, strata)[1])
ai_flag = np.zeros(N, bool); ai_flag[np.argsort(-mean_a)[:H.sum()]] = True
print("error dependence:", error_dependence(y, H, ai_flag))
