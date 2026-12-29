import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss

default_files = ["circor_features.csv", "circor_folds.csv", "datasets/circor-heart-sound-1.0.3/training_data.csv"]
X, folds, info = (pd.read_csv(p) for p in (sys.argv[1:4] if len(sys.argv) > 3 else default_files))
info = info.set_index("Patient ID").loc[X.patient_id]
assert (X.patient_id.values == folds.patient_id.values).all(), "patient order differs"

y = (info.Outcome == "Abnormal").astype(int).values
strata = (info.Outcome + "_" + info.Murmur).values
groups = folds.group.values
Z = X.drop(columns="patient_id")
for c in ["Age", "Sex", "Pregnancy status"]:
    Z[c] = Z[c].astype("category")
WITH_H = "with_h" in sys.argv[4:]      # workflow W2 only, never the AI arm
if WITH_H:
    Z["H"] = info.Murmur.map({"Present": 1, "Unknown": 0.5, "Absent": 0}).values
NAME = "circor_aih_oof.csv" if WITH_H else "circor_ai_oof.csv"

# fix this grid in the registration before running on the real labels
GRID = [dict(num_leaves=n, min_child_samples=m) for n in (7, 15) for m in (20, 50)]

def fit(params, idx):
    model = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.02, colsample_bytree=0.5,
                               subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                               random_state=2026, verbose=-1, **params)
    return model.fit(Z.iloc[idx], y[idx])

out = pd.DataFrame({"patient_id": X.patient_id})
for rep in range(10):
    p = np.full(len(y), np.nan)
    for k in range(5):
        train, test = np.where(folds[f"rep{rep}"] != k)[0], np.where(folds[f"rep{rep}"] == k)[0]
        inner = list(StratifiedGroupKFold(5, shuffle=True, random_state=rep * 10 + k)
                     .split(train, strata[train], groups[train]))
        best = None
        for params in GRID:
            oof = np.zeros(len(train))
            for a, b in inner:
                oof[b] = fit(params, train[a]).predict_proba(Z.iloc[train[b]])[:, 1]
            loss = log_loss(y[train], oof)
            if best is None or loss < best[0]:
                best = (loss, params, oof)
        iso = IsotonicRegression(y_min=0.005, y_max=0.995, out_of_bounds="clip").fit(best[2], y[train])
        p[test] = iso.predict(fit(best[1], train).predict_proba(Z.iloc[test])[:, 1])
    out[f"rep{rep}"] = p
    out.to_csv(NAME, index=False)
    print(f"repeat {rep}: AUROC {roc_auc_score(y, p):.3f} | log-loss {log_loss(y, p):.3f} "
          f"| Brier {brier_score_loss(y, p):.3f}", flush=True)
