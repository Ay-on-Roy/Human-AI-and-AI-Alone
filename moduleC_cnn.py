"""Exploratory 1D-CNN on the last 60 minutes of FHR and UC. python moduleC_cnn.py /path/to/ctu-uhb"""
import sys, re
from pathlib import Path
import numpy as np, torch, torch.nn as nn, wfdb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

L = 60 * 60 * 4; X, y = [], []
for h in sorted(Path(sys.argv[1]).rglob("*.hea")):
    if not re.fullmatch(r"[12]\d{3}", h.stem): continue
    m = re.search(r"#\s*pH\s+([\d.]+)", h.read_text(errors="ignore"))
    if not m: continue
    r = wfdb.rdrecord(str(h.with_suffix("")))
    fhr, uc = (np.nan_to_num(r.p_signal[:, r.sig_name.index(k)])[-L:] for k in ("FHR", "UC"))
    valid = (fhr >= 50) & (fhr <= 200)
    sig = np.stack([np.where(valid, (fhr - 140) / 25, 0), uc / 100, valid])
    X.append(np.pad(sig, ((0, 0), (L - sig.shape[1], 0)))[:, ::4]); y.append(float(m[1]) < 7.15)
X, y = torch.tensor(np.array(X), dtype=torch.float32), np.array(y, dtype=np.float32)
dev = "cuda" if torch.cuda.is_available() else "cpu"

def net():
    block = lambda i, o: nn.Sequential(nn.Conv1d(i, o, 9, padding=4), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(4))
    return nn.Sequential(block(3, 16), block(16, 32), block(32, 32), block(32, 64),
                         nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(.5), nn.Linear(64, 1))

aucs = []
for rep in range(10):
    p = np.zeros(len(y)); torch.manual_seed(2026 + rep)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=2026 + rep).split(y, y):
        model = net().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        for epoch in range(20):
            model.train()
            for b in np.array_split(np.random.default_rng(epoch).permutation(tr), max(1, len(tr) // 32)):
                opt.zero_grad()
                loss = nn.functional.binary_cross_entropy_with_logits(model(X[b].to(dev))[:, 0], torch.tensor(y[b]).to(dev))
                loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): p[te] = torch.sigmoid(model(X[te].to(dev)))[:, 0].cpu().numpy()
    aucs.append(roc_auc_score(y, p)); print(f"repeat {rep}: AUROC {aucs[-1]:.3f}", flush=True)
print(f"1D-CNN mean AUROC {np.mean(aucs):.3f} (exploratory)")
