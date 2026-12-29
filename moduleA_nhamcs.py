"""Module A external replication on NHAMCS (plan A7).

Unzip each year's Stata file (ed2014.dta ... ed2022.dta) into one folder, then:
1) python moduleA_nhamcs.py prepare FOLDER [--test 2021 2022]
2) cd nhamcs ; python ../moduleA_test.py --registered
3) cd .. ; python moduleA_nhamcs.py after moduleA_cohort.csv.gz   (weighted and external checks)
"""
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score, average_precision_score, brier_score_loss

OUT = Path("nhamcs")
VITALS = {"temperature": ("TEMPF", 90, 110), "heartrate": ("PULSE", 0, 997), "resprate": ("RESPR", 0, 997),
          "o2sat": ("POPCT", 0, 100), "sbp": ("BPSYS", 0, 997), "dbp": ("BPDIAS", 0, 997)}
NEED = ["IMMEDR", "AGE", "SEX", "ARREMS", "PAINSCALE", "RFV1", "RFV2", "RFV3", "DIEDED", "ADMIT",
        "HDSTAT", "DOA", "HOSPCODE", "PATWT", "CSTRATM", "CPSUM"] + [v[0] for v in VITALS.values()]
BASE = dict(n_estimators=600, learning_rate=0.03, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0, random_state=2026, verbose=-1)
GRID = [dict(num_leaves=n, min_child_samples=m) for n in (31, 63) for m in (50, 200)]
SHARED = ["age", "female", "ambulance", "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"]

def load(folder):
    frames = []
    for f in sorted(Path(folder).rglob("*.dta")):
        m = re.search(r"ed(20\d\d)", f.name.lower())
        if not m: continue
        d = pd.read_stata(f, convert_categoricals=False)
        d.columns = d.columns.str.upper()
        missing = [c for c in NEED if c not in d]
        print(f"{m[1]}: {len(d):,} visits" + (f" | MISSING variables {missing}" if missing else ""))
        d = d.reindex(columns=NEED).apply(pd.to_numeric, errors="coerce")
        frames.append(d.assign(year=int(m[1])))
    if not frames: raise SystemExit("No ed20XX .dta files found")
    return pd.concat(frames, ignore_index=True)

def prepare(a):
    r = load(a.path)
    r = r[r.IMMEDR.isin([1, 2, 3, 4, 5]) & (r.DOA != 1)].reset_index(drop=True)
    d = pd.DataFrame({"stay_id": np.arange(len(r)), "year": r.year})
    d["subject_id"] = pd.factorize(r.year.astype(str) + "-" + r.HOSPCODE.astype(str))[0]   # hospital-year
    d["acuity"] = r.IMMEDR.astype(int)
    d["age"] = r.AGE.where(r.AGE >= 0)
    d["gender"] = r.SEX.map({1: "F", 2: "M"})
    d["female"] = (r.SEX == 1).astype(int)
    d["ambulance"] = r.ARREMS.map({1: 1, 2: 0})
    d["arrival_transport"] = np.where(r.ARREMS == 1, "AMBULANCE", "OTHER")
    for new, (old, lo, hi) in VITALS.items():
        v = r[old]
        if new == "temperature" and v[v > 0].median() > 200: v = v / 10       # implied decimal
        d[new] = v.where((v > 0) & (v <= (1100 if new == "temperature" else hi)))   # negative/998 = not recorded
    d["pain"] = r.PAINSCALE.where(r.PAINSCALE.between(0, 10))
    d["y_critical"] = ((r.DIEDED == 1) | (r.ADMIT == 1) | (r.HDSTAT == 2)).astype(int)
    d["race"], d["disposition"] = "UNKNOWN", "UNKNOWN"                        # race is not used
    d["PATWT"], d["CSTRATM"], d["CPSUM"] = r.PATWT, r.CSTRATM, r.CPSUM
    table = d.groupby("year").y_critical.agg(["size", "sum"])
    print("\nVisits with triage 1-5, and critical outcomes, by year:\n", table.to_string())
    test_years = a.test or sorted(table.index[table["sum"] > 0])[-2:]
    n = int(d.y_critical[d.year.isin(test_years)].sum())
    print(f"test years {test_years}: {n} events -> GATE (>=500) {'PASS' if n >= 500 else 'FAIL'}")
    dev = d.year < min(test_years)
    d["split"] = np.where(d.year.isin(test_years), "test", np.where(dev, "train", "unused"))
    hy = np.unique(d.subject_id[dev])
    val = np.random.default_rng(2026).choice(hy, int(round(.2 * len(hy))), replace=False)
    d.loc[d.subject_id.isin(val), "split"] = "validation"
    keep = d.split != "unused"
    d, r = d[keep].reset_index(drop=True), r[keep].reset_index(drop=True)

    X = d[SHARED].copy()
    for c in SHARED[1:]: X[c + "_missing"] = X[c].isna().astype(int)
    rfv = r[["RFV1", "RFV2", "RFV3"]].where(lambda v: v >= 10000) // 100      # first 3 digits
    counts = rfv[d.split == "train"].stack().value_counts()
    cats = counts[counts >= 50].index
    X = pd.concat([X, pd.DataFrame({f"rfv{int(c)}": rfv.eq(c).any(axis=1).astype(int) for c in cats})], axis=1)

    train, val = d.split == "train", d.split == "validation"
    y = d.y_critical
    preds = d[["stay_id", "subject_id", "split"]].copy()
    for name, F in {"A_S": X, "A_H": X.assign(acuity=d.acuity)}.items():
        best = None
        for params in GRID:
            oof = np.zeros(train.sum())
            for i, j in GroupKFold(5).split(F[train], y[train], d.subject_id[train]):
                m = lgb.LGBMClassifier(**BASE, **params).fit(F[train].iloc[i], y[train].iloc[i])
                oof[j] = m.predict_proba(F[train].iloc[j])[:, 1]
            l = log_loss(y[train], oof)
            if best is None or l < best[0]: best = (l, params)
        raw = lgb.LGBMClassifier(**BASE, **best[1]).fit(F[train], y[train]).predict_proba(F)[:, 1]
        iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(raw[val], y[val])
        preds[name], preds[name + "_raw"] = iso.predict(raw), raw
        print(f"{name}: validation AUROC {roc_auc_score(y[val], preds[name][val]):.4f}")
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / "moduleA_cohort.csv.gz", index=False)
    pd.concat([d[["stay_id"]], X], axis=1).to_csv(OUT / "moduleA_features.csv.gz", index=False)
    preds.to_csv(OUT / "moduleA_preds_y_critical.csv.gz", index=False)

def after(a):
    """Survey-weighted workflow sensitivity, and the MIMIC structured model applied to NHAMCS."""
    if not (OUT / "moduleA_test_log_y_critical.txt").exists(): raise SystemExit("Run the NHAMCS test first.")
    d = pd.read_csv(OUT / "moduleA_cohort.csv.gz").merge(pd.read_csv(OUT / "moduleA_preds_y_critical.csv.gz").drop(columns=["subject_id", "split"]), on="stay_id")
    val, t = d[d.split == "validation"], d[d.split == "test"]
    S = lambda x, k: x[k] + 1e-7 * x[k + "_raw"]
    Hv, H = val.acuity <= 2, t.acuity <= 2
    rh = Hv.mean(); cut = np.quantile(S(val, "A_S"), 1 - rh); cutH = np.quantile(S(val, "A_H"), 1 - rh)
    best = min(np.linspace(0, .8, 801), key=lambda q: abs((lambda lo, hi: ((S(val, "A_S") > hi) | ((S(val, "A_S") >= lo) & (S(val, "A_S") <= hi) & Hv)).mean())(*np.quantile(S(val, "A_S"), [q, q + .2])) - rh))
    lo, hi = np.quantile(S(val, "A_S"), [best, best + .2]); s = S(t, "A_S")
    flags = {"W1_human": H, "W2_AI_with_H": S(t, "A_H") >= cutH,
             "W3_defer20": (s > hi) | ((s >= lo) & (s <= hi) & H), "W4_safety_net": H | (s >= cut)}
    rows = []
    w = t.PATWT.values; y = t.y_critical.values; order = np.argsort(-s.values, kind="stable")
    strata = {k: g.CPSUM.unique() for k, g in t.groupby("CSTRATM")}
    key = list(zip(t.CSTRATM, t.CPSUM)); codes, uniq = pd.factorize(pd.Series(key))
    rng = np.random.default_rng(2026)
    def dsens(ww):
        out = {}
        for n, fl in flags.items():
            f = fl.values; rate = (ww * f).sum() / ww.sum()
            wo, yo = ww[order], y[order]
            take = np.clip(rate * ww.sum() - (np.cumsum(wo) - wo), 0, wo)
            out[n] = (ww * f * y).sum() / (ww * y).sum() - (take * yo).sum() / (wo * yo).sum()
        return out
    boot = []
    for _ in range(2000):                                    # resample sampling units within strata
        mult = {(st, p): 0 for st, ps in strata.items() for p in ps}
        for st, ps in strata.items():
            for p in rng.choice(ps, len(ps)): mult[(st, p)] += 1
        boot.append(dsens(w * np.array([mult[k] for k in uniq])[codes]))
    boot = pd.DataFrame(boot)
    for n, v in dsens(w).items():
        rows.append(("weighted sensitivity minus AI", n, v, *np.nanpercentile(boot[n], [2.5, 97.5])))
    m = pd.read_csv(a.path, low_memory=False)
    m["female"] = (m.gender == "F").astype(int); m["ambulance"] = (m.arrival_transport == "AMBULANCE").astype(int)
    tr, va = m[m.split == "train"], m[m.split == "validation"]
    model = lgb.LGBMClassifier(**BASE, num_leaves=31, min_child_samples=200).fit(tr[SHARED], tr.y_critical)
    iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(model.predict_proba(va[SHARED])[:, 1], va.y_critical)
    p = iso.predict(model.predict_proba(t[SHARED])[:, 1])
    for n, fn in [("AUROC", roc_auc_score), ("AUPRC", average_precision_score), ("Brier", brier_score_loss)]:
        rows.append(("MIMIC structured model on NHAMCS test", n, fn(y, p), np.nan, np.nan))
    res = pd.DataFrame(rows, columns=["analysis", "measure", "estimate", "ci_low", "ci_high"])
    res.to_csv(OUT / "nhamcs_extra.csv", index=False); print(res.to_string(index=False))

a = argparse.ArgumentParser(); a.add_argument("step", choices=["prepare", "after"])
a.add_argument("path"); a.add_argument("--test", type=int, nargs=2); a = a.parse_args()
{"prepare": prepare, "after": after}[a.step](a)
