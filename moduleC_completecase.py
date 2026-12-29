"""Sensitivity analysis: logistic model on complete records vs 20 imputations.
python moduleC_completecase.py ctg_features.csv"""
import sys
import numpy as np, pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

F = pd.read_csv(sys.argv[1]); F = F[F.pH.notna()]
y = (F.pH < 7.15).astype(int).values
X = F[[c for c in F if c[:3] in ("w1_", "w2_", "w3_")]].to_numpy(dtype=float, copy=True)
full = ~np.isnan(X).any(axis=1)
print(f"records {len(y)}, complete {full.sum()}, events among complete {y[full].sum()}")

def model():
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    return GridSearchCV(pipe, {"logisticregression__C": [.001, .01, .1]}, cv=5, scoring="neg_log_loss")

cc, mi = [], []
for rep in range(10):
    pc, pm = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=2026 + rep).split(X, y):
        a, b = tr[full[tr]], te[full[te]]
        pc[b] = model().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        for j in range(20):
            imp = IterativeImputer(sample_posterior=True, max_iter=5, n_nearest_features=10,
                                   random_state=j, keep_empty_features=True).fit(X[tr])
            pm[te] += model().fit(imp.transform(X[tr]), y[tr]).predict_proba(imp.transform(X[te]))[:, 1] / 20
    cc.append(roc_auc_score(y[full], pc[full])); mi.append(roc_auc_score(y[full], pm[full]))
    print(f"repeat {rep}: complete-case {cc[-1]:.3f} | imputed (same records) {mi[-1]:.3f}", flush=True)
print(f"mean AUROC: complete-case {np.mean(cc):.3f}, imputed {np.mean(mi):.3f}")
