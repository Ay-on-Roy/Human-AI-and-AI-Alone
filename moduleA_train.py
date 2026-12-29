import sys, importlib.util
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.decomposition import PCA
from sklearn.metrics import log_loss, roc_auc_score

ENCODER = "emilyalsentzer/Bio_ClinicalBERT"
GRID = [dict(num_leaves=n, min_child_samples=m) for n in (31, 63) for m in (50, 200)]
BASE = dict(n_estimators=600, learning_rate=0.03, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0, random_state=2026, verbose=-1)
MIMIC = Path(sys.argv[1]).expanduser()
OUTCOME = sys.argv[2] if len(sys.argv) > 2 else "y_critical"

def mimic_file(name):
    return next(p for p in MIMIC.rglob(name + ".csv*") if p.name in (name + ".csv", name + ".csv.gz"))

def elixhauser(d):
    """Quan Elixhauser categories from admissions discharged before time zero."""
    spec = importlib.util.find_spec("comorbidipy")          # load the code table only
    path = Path(spec.origin).parent / "codemaps" / "mapping.py"
    s = importlib.util.spec_from_file_location("cmap", path)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    dx = pd.read_csv(mimic_file("diagnoses_icd"), usecols=["subject_id", "hadm_id", "icd_code", "icd_version"], dtype={"icd_code": str})
    dx = dx[dx.subject_id.isin(d.subject_id)]
    adm = pd.read_csv(mimic_file("admissions"), usecols=["hadm_id", "dischtime"], parse_dates=["dischtime"])
    hits = []
    for ver in (9, 10):
        sub = dx[dx.icd_version == ver]
        for cat, prefixes in m.mapping[f"elixhauser_icd{ver}_quan"].items():
            found = sub[sub.icd_code.str.startswith(tuple(prefixes))]
            hits.append(found[["subject_id", "hadm_id"]].assign(cat=cat))
    h = pd.concat(hits).drop_duplicates().merge(adm, on="hadm_id")
    first = h.groupby(["subject_id", "cat"]).dischtime.min().unstack()
    out = {}
    for cat in sorted(m.mapping["elixhauser_icd10_quan"]):
        t = d.subject_id.map(first[cat]) if cat in first else pd.Series(pd.NaT, index=d.index)
        out["elix_" + cat] = (pd.to_datetime(t) < d.intime).astype("int8")
    return pd.DataFrame(out, index=d.index)

def embed(texts, cache="moduleA_text_emb.npy"):
    if Path(cache).exists():
        return np.load(cache)
    import torch
    from transformers import AutoModel, AutoTokenizer
    # Monkeypatch to allow loading older models with PyTorch 2.6+
    _original_load = torch.load
    def _patched_load(*args, **kwargs):
        kwargs['weights_only'] = False  # Force False regardless of what's passed
        return _original_load(*args, **kwargs)
    torch.load = _patched_load
    tok, model = AutoTokenizer.from_pretrained(ENCODER), AutoModel.from_pretrained(ENCODER).eval()
    torch.load = _original_load
    dev = "cuda" if torch.cuda.is_available() else "cpu"; model.to(dev)
    uniq, inverse = np.unique(texts, return_inverse=True)
    vecs = []
    for i in range(0, len(uniq), 256):
        b = tok(list(uniq[i:i + 256]), padding=True, truncation=True, max_length=64, return_tensors="pt").to(dev)
        with torch.no_grad():
            h = model(**b).last_hidden_state
        mask = b["attention_mask"].unsqueeze(-1)
        vecs.append(((h * mask).sum(1) / mask.sum(1)).cpu().numpy())
        if i % 25600 == 0: print(f"embedding {i:,}/{len(uniq):,}", flush=True)
    E = np.vstack(vecs)[inverse]
    np.save(cache, E)
    return E

d = pd.read_csv("moduleA_cohort.csv.gz", parse_dates=["intime"], low_memory=False)
d = d[d.split != "unused"]
if OUTCOME == "y_return72": d = d[d[OUTCOME].notna()]
d = d.reset_index(drop=True)
num = ["age", "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain", "pain_text"] + \
      [c for c in d if c.startswith("prior_")]
X = d[num].copy()
for c in ["gender", "arrival_transport"]:
    X[c] = d[c].astype("category").cat.codes
for c in ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain"]:
    X[c + "_missing"] = d[c].isna().astype("int8")
X = pd.concat([X, elixhauser(d)], axis=1)

train, val = d.split == "train", d.split == "validation"
E = embed(d.chiefcomplaint.fillna("").astype(str).values, f"moduleA_text_emb_{OUTCOME}.npy")
pca = PCA(64 if E.shape[1] > 64 else E.shape[1], random_state=2026).fit(E[train])
T = pd.DataFrame(pca.transform(E), columns=[f"txt{i}" for i in range(pca.n_components_)])
arms = {"A_S": X, "A_T": pd.concat([X, T], axis=1)}
arms["A_H"] = arms["A_T"].assign(acuity=d.acuity)
y = d[OUTCOME].astype(int)

preds = d[["stay_id", "subject_id", "split"]].copy()
for name, F in arms.items():
    Ft, yt, groups = F[train], y[train], d.subject_id[train]
    best = None
    for params in GRID:
        oof = np.zeros(len(yt))
        for a, b in GroupKFold(5).split(Ft, yt, groups):
            m = lgb.LGBMClassifier(**BASE, **params).fit(Ft.iloc[a], yt.iloc[a])
            oof[b] = m.predict_proba(Ft.iloc[b])[:, 1]
        loss = log_loss(yt, oof)
        if best is None or loss < best[0]: best = (loss, params)
    model = lgb.LGBMClassifier(**BASE, **best[1]).fit(Ft, yt)
    raw = model.predict_proba(F)[:, 1]
    iso = IsotonicRegression(y_min=1e-4, y_max=1 - 1e-4, out_of_bounds="clip").fit(raw[val], y[val])
    preds[name], preds[name + "_raw"] = iso.predict(raw), raw
    print(f"{name}: {best[1]} | validation log-loss {log_loss(y[val], preds[name][val]):.4f} "
          f"AUROC {roc_auc_score(y[val], preds[name][val]):.4f}", flush=True)

pd.concat([d[["stay_id"]], X], axis=1).to_csv("moduleA_features.csv.gz", index=False)
preds.to_csv(f"moduleA_preds_{OUTCOME}.csv.gz", index=False)
