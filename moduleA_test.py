"""Module A, step 3: H1, H2, error dependence, subgroups on the TEST set (run once).

python moduleA_test.py --registered [--outcome y_critical] [--llm moduleA_llm_X_p0.csv ...]
Writes moduleA_results_<outcome>.txt / .csv: summary numbers only.
"""
import argparse, datetime
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score, average_precision_score, brier_score_loss
from sklearn.tree import DecisionTreeRegressor
from h1h2 import *

a = argparse.ArgumentParser()
a.add_argument("--registered", action="store_true"); a.add_argument("--outcome", default="y_critical")
a.add_argument("--llm", nargs="*", default=[]); a = a.parse_args()
if not a.registered: raise SystemExit("Save your dated registration first, then add --registered.")
lock = Path(f"moduleA_test_log_{a.outcome}.txt")
if lock.exists(): raise SystemExit(f"The test set was already evaluated: see {lock}")

c = pd.read_csv("moduleA_cohort.csv.gz", low_memory=False)
p = pd.read_csv(f"moduleA_preds_{a.outcome}.csv.gz")
d = p.merge(c.drop(columns=["subject_id", "split"]), on="stay_id")
F = pd.read_csv("moduleA_features.csv.gz").set_index("stay_id").loc[d.stay_id].fillna(-999).values
y = d[a.outcome].astype(int).values
val, test = (d.split == "validation").values, (d.split == "test").values

for f in a.llm:                                   # Platt scaling on validation
    s = d.stay_id.map(pd.read_csv(f).set_index("stay_id").score)
    if s[val | test].isna().any(): raise SystemExit(f"{f}: missing or invalid scores")
    name = "A_L_" + Path(f).stem.replace("moduleA_llm_", "")
    z = logit(s.fillna(0.5).values)[:, None]
    d[name] = LogisticRegression(C=1e6).fit(z[val], y[val]).predict_proba(z)[:, 1]
    d[name + "_raw"] = s.values
candidates = [k for k in ("A_S", "A_T") if k in d] + [c for c in d if c.startswith("A_L_") and not c.endswith("_raw") and c.endswith("_p0")]
ai = min(candidates, key=lambda k: log_loss(y[val], d[k][val]))
S = (d[ai] + 1e-7 * d[ai + "_raw"]).values           # raw score only breaks ties
SH = (d.A_H + 1e-7 * d.A_H_raw).values
H = (d.acuity <= 2).values
level = (6 - d.acuity).values

lock.write_text(f"test evaluated {datetime.datetime.now()} with AI = {ai}\n")
lines, rows = [], []
def say(*x): lines.append(" ".join(map(str, x))); print(lines[-1], flush=True)
say("outcome:", a.outcome, "| AI arm (lowest validation log-loss):", ai)

# ---- thresholds, validation only ----
rh = H[val].mean()
t0 = np.quantile(S[val], 1 - rh); th = np.quantile(SH[val], 1 - rh)
def w3_cut(share):
    best = None
    for q in np.linspace(0, 1 - share, 801):
        lo, hi = np.quantile(S[val], [q, q + share])
        flag = (S[val] > hi) | ((S[val] >= lo) & (S[val] <= hi) & H[val])
        gap = abs(flag.mean() - rh)
        if best is None or gap < best[0]: best = (gap, lo, hi)
    return best[1:]
flags = {"W1_human": H, "W2_AI_with_H": SH >= th, "W4_safety_net": H | (S >= t0)}
for share, name in [(.2, "W3_defer20"), (.1, "W3_defer10"), (.3, "W3_defer30")]:
    lo, hi = w3_cut(share)
    flags[name] = (S > hi) | ((S >= lo) & (S <= hi) & H)

yt, St, Ht, lt = y[test], S[test], H[test], level[test]
T = d[test].reset_index(drop=True); g = T.subject_id.values
flags = {k: v[test] for k, v in flags.items()}

# ---- H1 ----
onehot = pd.get_dummies(d.acuity.astype(int)).iloc[:, 1:].values
Z0 = logit(d[ai].values)[:, None]; Z1 = np.c_[Z0, onehot]
def recal(Z):
    return LogisticRegression(C=1e6, max_iter=5000).fit(Z[val], y[val]).predict_proba(Z[test])[:, 1]
p0, p1 = recal(Z0), recal(Z1)

edges = np.quantile(S[val], np.linspace(.1, .9, 9)); dec = np.searchsorted(edges, S)
strata = np.zeros(len(d), int)
for k in range(10):
    v = val & (dec == k)
    if not v.any(): continue
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=max(50, v.sum() // 20), random_state=0)
    tree.fit(F[v], y[v] - d[ai].values[v])
    strata[dec == k] = k * 100 + tree.apply(F[dec == k])
gaps = pd.Series(y[val] - d[ai].values[val]).groupby(strata[val]).mean()
say(f"calibration: {(gaps.abs() > .01).sum()} of {len(gaps)} validation strata outside +/-1 point")
stat, p_h1 = trend_test(yt, lt, strata[test])

odds = []
for s in np.unique(strata[test]):
    m = strata[test] == s
    if 0 < yt[m].sum() < m.sum() and len(np.unique(lt[m])) > 1:
        try:
            r = sm.Logit(yt[m], sm.add_constant(lt[m].astype(float))).fit(disp=0)
            odds.append((s, m.sum(), yt[m].sum(), np.exp(r.params[1]), r.pvalues[1]))
        except Exception: pass
odds = pd.DataFrame(odds, columns=["stratum", "n", "events", "odds_ratio", "p"])
if len(odds): odds["q"] = bh(odds.p)
odds.to_csv(f"moduleA_strata_{a.outcome}.csv", index=False)
say(f"audit strata with q<0.05: {(odds.q < .05).sum() if len(odds) else 0} of {len(odds)}")

# ---- point estimates and cluster bootstrap ----
order = np.argsort(-St, kind="stable")
def estimates(w, mask=None):
    ww = w if mask is None else w * mask
    out = {"H1_dlogloss": np.average(loss(yt, p1) - loss(yt, p0), weights=ww),
           "H1_dAUROC": roc_auc_score(yt, p1, sample_weight=ww) - roc_auc_score(yt, p0, sample_weight=ww)}
    o = order if mask is None else order[mask[order]]
    for name, fl in flags.items():
        se, sp, rate = rates(yt, fl, ww)
        se0, sp0 = matched(yt, o, rate, ww if mask is None else w)
        out.update({f"{name}_sens": se, f"{name}_spec": sp, f"{name}_flag_rate": rate,
                    f"{name}_under_triage": 1 - se, f"{name}_dsens_vs_AI": se - se0,
                    f"{name}_dspec_vs_AI": sp - sp0})
    return out

amb = T.arrival_transport.eq("AMBULANCE").values
race = T.race.fillna("UNKNOWN").str.split(r"[ /]").str[0].values
groups = {"age18-64": (T.age < 65).values, "age65-79": T.age.between(65, 79).values, "age80+": (T.age >= 80).values,
          "female": (T.gender == "F").values, "male": (T.gender == "M").values,
          "ambulance": amb, "not_ambulance": ~amb,
          **{f"race_{r}": race == r for r in ["WHITE", "BLACK", "HISPANIC", "ASIAN"]},
          "excl_LWBS_eloped": ~T.disposition.isin(["LEFT WITHOUT BEING SEEN", "ELOPED"]).values}
groups = {k: v for k, v in groups.items() if yt[v].sum() >= 20 and not v.all()}
groups = {"all": np.ones(len(yt), bool), **groups}

point = {k: estimates(np.ones(len(yt)), None if k == "all" else v) for k, v in groups.items()}
boot = {k: [] for k in groups}
for i, w in enumerate(weights(g)):
    for k, v in groups.items():
        boot[k].append(estimates(w, None if k == "all" else v))
    if i % 100 == 0: print(f"bootstrap {i}/2000", flush=True)
boot = {k: pd.DataFrame(v) for k, v in boot.items()}
for k in groups:
    for m, v in point[k].items():
        lo, hi = ci(boot[k][m]); rows.append((k, m, v, lo, hi, np.nan))
for x, ref in [("age65-79", "age18-64"), ("age80+", "age18-64"), ("male", "female"), ("not_ambulance", "ambulance"),
               ("race_BLACK", "race_WHITE"), ("race_HISPANIC", "race_WHITE"), ("race_ASIAN", "race_WHITE")]:
    if x in groups and ref in groups:
        for m in ["H1_dlogloss", "W3_defer20_dsens_vs_AI"]:
            diff = boot[x][m] - boot[ref][m]
            rows.append((f"{x} minus {ref}", m, point[x][m] - point[ref][m], *ci(diff), pboot(diff)))
res = pd.DataFrame(rows, columns=["group", "measure", "estimate", "ci_low", "ci_high", "p"])
res.loc[res.p.notna(), "q_BH"] = bh(res.p[res.p.notna()])
res.to_csv(f"moduleA_results_{a.outcome}.csv", index=False)

p_h2 = pboot(boot["all"]["W3_defer20_dsens_vs_AI"])
o = sorted([p_h1, p_h2]); first = min(1, 2 * o[0]); adj = {o[0]: first, o[1]: max(first, o[1])}
for name, m, pv in [("H1", "H1_dlogloss", p_h1), ("H2", "W3_defer20_dsens_vs_AI", p_h2)]:
    lo, hi = ci(boot["all"][m])
    say(f"{name}: {m} = {point['all'][m]:.5f} (95% CI {lo:.5f} to {hi:.5f}), p={pv:.4g}, Holm p={adj[pv]:.4g}")

# ---- descriptive ----
ai_flag = np.zeros(len(yt), bool); ai_flag[order[:int(round(Ht.mean() * len(yt)))]] = True
flags["W0_AI"] = ai_flag
for name, fl in flags.items():
    se, sp, rate = rates(yt, fl, np.ones(len(yt)))
    say(f"{name}: sens {se:.3f} spec {sp:.3f} flag {rate:.3f} | net benefit " +
        " ".join(f"{int(pt * 100)}%:{net_benefit(yt, fl, pt):.4f}" for pt in (.02, .05, .1, .2)))
right = np.where(yt == 1, Ht | ai_flag, Ht & ai_flag)
say(f"oracle: sens {right[yt == 1].mean():.3f} spec {1 - right[yt == 0].mean():.3f}")
say("error dependence:", {k: {m: round(float(v), 3) for m, v in s.items()} for k, s in error_dependence(yt, Ht, ai_flag).items()})
for name in candidates + ["A_H"]:
    q = d[name].values[test]
    r = sm.Logit(yt, sm.add_constant(logit(q))).fit(disp=0)
    say(f"{name}: AUROC {roc_auc_score(yt, q):.4f} AUPRC {average_precision_score(yt, q):.4f} "
        f"Brier {brier_score_loss(yt, q):.4f} cal. intercept {r.params[0]:.3f} slope {r.params[1]:.3f}")

# ---- decision-dependent outcomes: prevented events ----
rng = np.random.default_rng(2026)
for delta in (.1, .2, .3):
    pool = np.where(Ht & (yt == 0))[0]
    n = min(len(pool), int(round(yt[Ht].sum() * delta / (1 - delta))))
    y2 = yt.copy(); q = d[ai].values[test][pool]
    y2[rng.choice(pool, n, replace=False, p=q / q.sum())] = 1
    fl = flags["W3_defer20"]; w = np.ones(len(y2))
    diff = rates(y2, fl, w)[0] - matched(y2, order, fl.mean(), w)[0]
    say(f"delta={delta}: H1 dlogloss {np.mean(loss(y2, p1) - loss(y2, p0)):.5f}, H2 dsens {diff:.4f}")
Path(f"moduleA_results_{a.outcome}.txt").write_text("\n".join(lines))
