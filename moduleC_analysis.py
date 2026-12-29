"""Module C, step 2: readers vs AI, H1, H2, crowd curve (plan C4).
Usage: python moduleC_analysis.py ExpertAnnCTU-UHB-CTG_20150203.csv [y_ph715]
Needs h1h2.py. Writes moduleC_results_<outcome>.csv, moduleC_experts_<outcome>.csv, two PNG figures.
"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
from h1h2 import *

OUTCOME = sys.argv[2] if len(sys.argv) > 2 else "y_ph715"
AI = pd.read_csv(f"ctg_ai_{OUTCOME}.csv")
E = pd.read_csv(sys.argv[1], sep=None, engine="python")
E = E.replace({c: {-1: np.nan} for c in ["eval_step1", "eval_step2", "eval_step3", "eval_step4"]})
experts = sorted(E.expert_id.unique())
tables = {s: E.pivot_table(index="rec_id", columns="expert_id", values=f"eval_step{s}").reindex(index=AI.rec_id, columns=experts).values
          for s in (1, 2, 3, 4)}
y = AI.y.values.astype(int); N = len(y); R = 10

def folds(rep):
    from sklearn.model_selection import StratifiedKFold
    return list(StratifiedKFold(5, shuffle=True, random_state=2026 + rep).split(y, y))
FOLDS = [folds(r) for r in range(R)]
WF = ["W1_human", "W2_AI_with_H", "W3_defer20", "W4_safety_net"]

def one_expert(h, prefix="A", workflows=True):
    """Cross-fitted log-loss change (and workflow flags) for one expert's ordinal ratings h."""
    idx = np.where(~np.isnan(h))[0]
    dl = np.zeros(N); runs_ = []
    for r in range(R):
        a = AI[f"{prefix}_rep{r}"].values
        Z0 = logit(a)[:, None]; Z1 = np.c_[Z0, np.nan_to_num(h) == 2, np.nan_to_num(h) == 3]
        flag = {k: np.zeros(N, bool) for k in WF}; stack = np.zeros(N)
        for tr, te in FOLDS[r]:
            tr, te = tr[~np.isnan(h[tr])], te[~np.isnan(h[te])]
            m0 = LogisticRegression(C=1e6, max_iter=5000).fit(Z0[tr], y[tr])
            m1 = LogisticRegression(C=1e6, max_iter=5000).fit(Z1[tr], y[tr])
            p0, p1 = m0.predict_proba(Z0[te])[:, 1], m1.predict_proba(Z1[te])[:, 1]
            dl[te] += (loss(y[te], p1) - loss(y[te], p0)) / R
            stack[te] = p1
            if not workflows: continue
            H = np.nan_to_num(h) >= 2
            rh = H[tr].mean(); t = np.quantile(a[tr], 1 - rh)
            t2 = np.quantile(m1.predict_proba(Z1[tr])[:, 1], 1 - rh)
            cuts = [np.quantile(a[tr], [q, q + .2]) for q in np.linspace(0, .8, 161)]
            lo, hi = min(cuts, key=lambda c: abs(((a[tr] > c[1]) | ((a[tr] >= c[0]) & (a[tr] <= c[1]) & H[tr])).mean() - rh))
            flag["W1_human"][te] = H[te]
            flag["W2_AI_with_H"][te] = p1 >= t2
            flag["W3_defer20"][te] = (a[te] > hi) | ((a[te] >= lo) & (a[te] <= hi) & H[te])
            flag["W4_safety_net"][te] = H[te] | (a[te] >= t)
        runs_.append((flag, idx[np.argsort(-a[idx], kind="stable")], stack))
    return dl, runs_, idx

def estimates(one, w):
    dl, runs_, idx = one
    ww = np.zeros(N); ww[idx] = w[idx]
    out = {"H1_dlogloss": np.average(dl, weights=ww)}
    for name in WF:
        v = []
        for flag, order, _ in runs_:
            se, sp, rate = rates(y, flag[name], ww); se0, sp0 = matched(y, order, rate, ww)
            v.append((se, sp, rate, se - se0))
        for m, x in zip(["sens", "spec", "flag_rate", "dsens_vs_AI"], np.mean(v, 0)):
            out[f"{name}_{m}"] = x
    return out

H4 = tables[4]
ones = [one_expert(H4[:, j]) for j in range(len(experts))]
point = pd.DataFrame([estimates(o, np.ones(N)) for o in ones], index=experts)
point.to_csv(f"moduleC_experts_{OUTCOME}.csv")
rng = np.random.default_rng(2026)
boot = []                                           # resample x expert x measure
for i, w in enumerate(weights(np.arange(N))):
    boot.append(pd.DataFrame([estimates(o, w) for o in ones]).values)
    if i % 100 == 0: print(f"bootstrap {i}/2000", flush=True)
boot = np.array(boot)
two_way = np.array([b[rng.integers(0, len(experts), len(experts))].mean(0) for b in boot])
rows = []
for k, m in enumerate(point.columns):
    est, var = point[m].values, boot[:, :, k].var(0) + 1e-12
    wf = 1 / var; fixed = (wf * est).sum() / wf.sum()
    tau2 = max(0, ((wf * (est - fixed) ** 2).sum() - (len(est) - 1)) / (wf.sum() - (wf ** 2).sum() / wf.sum()))
    wr = 1 / (var + tau2)
    p = pboot(two_way[:, k]) if ("H1_" in m or "dsens" in m) else np.nan
    rows.append((m, est.mean(), *ci(two_way[:, k]), (wr * est).sum() / wr.sum(), tau2, p))
res = pd.DataFrame(rows, columns=["measure", "mean_over_experts", "ci_low", "ci_high", "random_effects", "tau2", "p"])
for s, name in [(1, "w1"), (2, "w2"), (3, "w3")]:    # timing: H1 per window
    t = [one_expert(tables[s][:, j], f"A_{name}", False) for j in range(len(experts))]
    b = []
    for w in weights(np.arange(N)):
        v = np.array([np.average(dl[idx], weights=w[idx]) for dl, _, idx in t])
        b.append(v[rng.integers(0, len(v), len(v))].mean())
    est = np.mean([dl[idx].mean() for dl, _, idx in t])
    res.loc[len(res)] = [f"H1_dlogloss_{name}", est, *ci(b), np.nan, np.nan, pboot(b)]
res.to_csv(f"moduleC_results_{OUTCOME}.csv", index=False)
print(res.round(4).to_string(index=False))

# audit (tertiles of A) and error dependence, per expert
a_mean = AI[[f"A_rep{r}" for r in range(R)]].mean(1).values
tert = np.searchsorted(np.quantile(a_mean, [1 / 3, 2 / 3]), a_mean)
for j, e in enumerate(experts):
    ok = ~np.isnan(H4[:, j]); h = H4[ok, j]; H = h >= 2
    ai = np.zeros(ok.sum(), bool); ai[np.argsort(-a_mean[ok])[:H.sum()]] = True
    d = error_dependence(y[ok], H, ai)
    print(f"expert {e}: audit p={trend_test(y[ok], h, tert[ok])[1]:.4f} | "
          + " | ".join(f"{k}: both wrong {v['both_wrong']:.3f}, phi {v['phi']:.3f}, one right {v['exactly_one_right']:.3f}" for k, v in d.items()))

# readers: mixed-effects logistic model, random intercepts for expert and record
long = E[E.rec_id.isin(AI.rec_id)].dropna(subset=["eval_step4"]).merge(AI[["rec_id", "y"]], on="rec_id")
long["flag"] = (long.eval_step4 >= 2).astype(int)
for cls, label in [(1, "sensitivity"), (0, "specificity")]:
    s = long[long.y == cls].copy()
    if cls == 0: s["flag"] = 1 - s.flag
    m = BinomialBayesMixedGLM.from_formula("flag ~ 1", {"expert": "0 + C(expert_id)", "record": "0 + C(rec_id)"}, s).fit_vb()
    print(f"mixed model reader {label}: {1 / (1 + np.exp(-m.fe_mean[0])):.3f} "
          f"(SD of record effect on log-odds: {np.exp(m.vcp_mean[1]):.2f})")

fpr, tpr, _ = roc_curve(y, a_mean)
plt.figure(figsize=(5, 5)); plt.plot(fpr, tpr, label="AI"); plt.plot([0, 1], [0, 1], ":", color="grey")
for j, e in enumerate(experts):
    plt.scatter(1 - point.W1_human_spec[e], point.W1_human_sens[e], color="black")
    plt.annotate(str(e), (1 - point.W1_human_spec[e], point.W1_human_sens[e]))
plt.xlabel("1 - specificity"); plt.ylabel("sensitivity"); plt.legend(); plt.tight_layout()
plt.savefig(f"moduleC_readers_{OUTCOME}.png", dpi=300)

curve = []
for k in range(1, len(experts) + 1):
    vals = []
    for _ in range(200):
        pick = rng.choice(len(experts), k, replace=False)
        sub = H4[:, pick]; ok = (~np.isnan(sub)).any(1)
        vals.append(roc_auc_score(y[ok], np.nanmean(sub[ok], axis=1)))
    curve.append(np.mean(vals))
ai_auc = np.mean([roc_auc_score(y, AI[f"A_rep{r}"]) for r in range(R)])
plus = np.mean([roc_auc_score(y[o[2]], st[o[2]]) for o in ones for _, _, st in o[1]])
plt.figure(figsize=(5, 4)); plt.plot(range(1, len(experts) + 1), curve, marker="o", label="expert crowd")
plt.axhline(ai_auc, ls="--", label="AI alone"); plt.axhline(plus, ls=":", color="green", label="AI + one expert")
plt.xlabel("number of experts"); plt.ylabel("AUROC"); plt.legend(); plt.tight_layout()
plt.savefig(f"moduleC_crowd_{OUTCOME}.png", dpi=300)
print(f"AI AUROC {ai_auc:.3f} | AI + one expert {plus:.3f} | crowd " + " ".join(f"{v:.3f}" for v in curve))
