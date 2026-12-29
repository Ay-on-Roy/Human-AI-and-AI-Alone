"""Module C, step 1: CTG windows, features and nested cross-validated AI (plan C3).
Usage: python moduleC_ai.py /path/to/ctu-uhb-ctgdb-1.0.0 [y_ph715|y_ph705|y_bd12]
Writes ctg_features.csv and ctg_ai_<outcome>.csv (columns: A for all windows, A_w1, A_w2, A_w3).
"""
import sys, re, warnings
from pathlib import Path
import numpy as np, pandas as pd, wfdb, lightgbm as lgb
from scipy.signal import welch, find_peaks
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score
warnings.filterwarnings("ignore")

ROOT = Path(sys.argv[1]).expanduser()
OUTCOME = sys.argv[2] if len(sys.argv) > 2 else "y_ph715"
FS, REPS, M_IMP = 4, 10, 20
HALF = 30 * 60 * FS

def header(path):
    kv = {}
    for line in path.read_text(errors="ignore").splitlines():
        m = re.match(r"#\s*([A-Za-z0-9 .()/_-]+?)\s+(-?\d+(?:\.\d+)?)\s*$", line)
        if m: kv[m.group(1)] = float(m.group(2))
    return kv

def clean(fhr):
    x = fhr.astype(float).copy(); x[(x < 50) | (x > 200) | ~np.isfinite(x)] = np.nan
    s = pd.Series(x); gap = s.isna()
    run = gap.groupby((~gap).cumsum()).transform("sum")          # gap length in samples
    filled = s.interpolate(limit_area="inside")
    return s.where(~gap, filled.where(run <= 15 * FS)).values

def runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return zip(np.where(d == 1)[0], np.where(d == -1)[0])

def features(fhr, uc):
    s = pd.Series(fhr); win = 10 * 60 * FS
    base = s.rolling(win, center=True, min_periods=FS * 60).median()
    for _ in range(2):
        base = s.where((s - base).abs() <= 15).rolling(win, center=True, min_periods=FS * 60).median().interpolate(limit_direction="both")
    dev = (s - base).values
    epoch = s.rolling(15, min_periods=8).mean()[::15]            # 3.75 s epochs
    minute = s.groupby(np.arange(len(s)) // (60 * FS))
    f = {"baseline": np.nanmedian(base), "stv": epoch.diff().abs().mean(),
         "ltv": (minute.max() - minute.min()).mean(), "sd": s.std(), "missing": s.isna().mean(),
         "p10": s.quantile(.1), "p90": s.quantile(.9)}
    u = pd.Series(uc).rolling(20 * FS, center=True, min_periods=1).median().values
    peaks = find_peaks(u, distance=90 * FS, prominence=10)[0]
    minutes = len(s) / FS / 60
    f["contractions_10min"] = len(peaks) / minutes * 10
    n = dict(accel=0, early=0, late=0, variable=0, prolonged=0); depth, area = [], 0.0
    for a, b in runs(dev > 15):
        n["accel"] += (b - a) >= 15 * FS
    for a, b in runs(dev < -15):
        if b - a < 15 * FS: continue
        nadir = a + int(np.nanargmin(dev[a:b])); depth.append(-dev[nadir]); area += -np.nansum(dev[a:b]) / FS
        if b - a >= 120 * FS: n["prolonged"] += 1
        elif nadir - a < 30 * FS or not len(peaks): n["variable"] += 1
        else:
            lag = (nadir - peaks[np.argmin(abs(peaks - nadir))]) / FS
            n["late" if lag > 15 else "early"] += 1
    f.update({f"{k}_10min": v / minutes * 10 for k, v in n.items()})
    f["decel_depth"] = max(depth, default=0); f["decel_area_min"] = area / minutes
    z = s.interpolate(limit_direction="both").values
    fr, p = welch(z - z.mean(), FS, nperseg=min(len(z), 1024))
    band = lambda lo, hi: p[(fr >= lo) & (fr < hi)].sum()
    f.update(vlf=np.log(band(0, .03) + 1e-9), lf=np.log(band(.03, .15) + 1e-9),
             mf=np.log(band(.15, .5) + 1e-9), hf=np.log(band(.5, 1) + 1e-9),
             lf_ratio=band(.03, .15) / (band(.15, 1) + 1e-9))
    y = z[::FS]; r = 0.2 * y.std() + 1e-9                          # sample entropy at 1 Hz
    def count(m):
        t = np.lib.stride_tricks.sliding_window_view(y, m)[: len(y) - 2]
        return (np.abs(t[:, None] - t[None]).max(2) <= r).sum() - len(t)
    f["sampen"] = -np.log((count(3) + 1) / (count(2) + 1))
    d = np.diff(y)
    f["sd1"] = d.std() / np.sqrt(2); f["sd2"] = np.sqrt(max(2 * y.var() - d.var() / 2, 0))
    return f

heads = sorted(h for h in ROOT.rglob("*.hea") if re.fullmatch(r"[12]\d{3}", h.stem))
rows = []
for i, h in enumerate(heads):
    kv = header(h)
    r = wfdb.rdrecord(str(h.with_suffix("")))
    fhr, uc = (r.p_signal[:, r.sig_name.index(k)] for k in ("FHR", "UC"))
    fhr, N = clean(fhr), len(fhr)
    p2 = int(kv.get("Pos. II.st.", -1))
    stage2 = p2 if 0 < p2 < N else N
    # experts' windows: two 30-min first-stage windows, then the second stage
    cuts = {"w1": (stage2 - 2 * HALF, stage2 - HALF), "w2": (stage2 - HALF, stage2), "w3": (stage2, N)}
    row = {"rec_id": int(h.stem), "pH": kv.get("pH", np.nan), "BDecf": kv.get("BDecf", np.nan),
           "has_stage2": int(stage2 < N)}
    for name, (a, b) in cuts.items():
        a, b = max(a, 0), max(b, 0)
        if b - a >= 5 * 60 * FS and np.isnan(fhr[a:b]).mean() <= .5:
            row.update({f"{name}_{k}": v for k, v in features(fhr[a:b], uc[a:b]).items()})
    rows.append(row)
    if i % 50 == 0: print(f"{i}/{len(heads)} records", flush=True)
F = pd.DataFrame(rows)
F.to_csv("ctg_features.csv", index=False)
F["y_ph715"] = np.where(F.pH.notna(), F.pH < 7.15, np.nan)
F["y_ph705"] = np.where(F.pH.notna(), F.pH < 7.05, np.nan)
F["y_bd12"] = np.where(F.BDecf.notna(), F.BDecf >= 12, np.nan)
F = F[F[OUTCOME].notna()].reset_index(drop=True)
y = F[OUTCOME].astype(int).values
print(f"records {len(F)} | events {y.sum()} | with second-stage marker {F.has_stage2.sum()}")

def lr_fit(Xtr, ytr, Xte, C, m):
    """Penalised logistic regression averaged over m imputations."""
    Xtr = np.asarray(Xtr, dtype=np.float64).copy()  # Ensure writeable array for scikit-learn 1.10+
    Xte = np.asarray(Xte, dtype=np.float64).copy()
    pred = np.zeros(len(Xte))
    for j in range(m):
        imp = IterativeImputer(sample_posterior=True, max_iter=5, n_nearest_features=10,
                               random_state=j, keep_empty_features=True).fit(Xtr)
        Xtr_imp = imp.transform(Xtr).copy()
        sc = StandardScaler().fit(Xtr_imp)
        clf = LogisticRegression(C=C, max_iter=5000).fit(sc.transform(Xtr_imp), ytr)
        Xte_imp = imp.transform(Xte).copy()
        pred += clf.predict_proba(sc.transform(Xte_imp))[:, 1] / m
    return pred

GBM = [dict(num_leaves=n, min_child_samples=k) for n in (7, 15) for k in (20, 40)]
def gbm_fit(Xtr, ytr, Xte, p):
    Xtr = np.asarray(Xtr, dtype=np.float64).copy()  # Ensure writeable for scikit-learn 1.10+
    Xte = np.asarray(Xte, dtype=np.float64).copy()
    m = lgb.LGBMClassifier(n_estimators=200, learning_rate=.02, colsample_bytree=.5, subsample=.8,
                           subsample_freq=1, reg_lambda=1.0, random_state=2026, verbose=-1, **p)
    return m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]

def nested(X):
    out = np.zeros((len(y), REPS))
    for rep in range(REPS):
        outer = StratifiedKFold(5, shuffle=True, random_state=2026 + rep)
        for k, (tr, te) in enumerate(outer.split(X, y)):
            inner = list(StratifiedKFold(5, shuffle=True, random_state=rep * 10 + k).split(tr, y[tr]))
            def score(fun):
                oof = np.zeros(len(tr))
                for a, b in inner: oof[b] = fun(X.iloc[tr[a]], y[tr[a]], X.iloc[tr[b]])
                return log_loss(y[tr], oof)
            lr = min((score(lambda a, b, c, C=C: lr_fit(a, b, c, C, 1)), C) for C in (.001, .01, .1))
            gb = min((score(lambda a, b, c, p=p: gbm_fit(a, b, c, p)), i) for i, p in enumerate(GBM))
            out[te, rep] = (lr_fit(X.iloc[tr], y[tr], X.iloc[te], lr[1], M_IMP) if lr[0] <= gb[0]
                            else gbm_fit(X.iloc[tr], y[tr], X.iloc[te], GBM[gb[1]]))
        print(f"  repeat {rep}: AUROC {roc_auc_score(y, out[:, rep]):.3f}", flush=True)
    return out

res = pd.DataFrame({"rec_id": F.rec_id, "y": y})
cols = [c for c in F if c[:3] in ("w1_", "w2_", "w3_")]
for name, use in [("A", cols)] + [(f"A_w{i}", [c for c in cols if c.startswith(f"w{i}_")]) for i in (1, 2, 3)]:
    print(name, f"({len(use)} features)")
    P = nested(F[use])
    for rep in range(REPS): res[f"{name}_rep{rep}"] = P[:, rep]
    res.to_csv(f"ctg_ai_{OUTCOME}.csv", index=False)
