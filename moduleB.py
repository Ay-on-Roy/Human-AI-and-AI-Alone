"""Module B, step 1: audio features and patient folds for CirCor.
Uses no murmur labels as inputs; outcome and murmur only stratify the folds.

Usage:  pip install numpy pandas scipy scikit-learn
        python moduleB_features.py "/path/to/circor-heart-sound-1.0.3"
Writes: circor_features.csv, circor_folds.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import spectrogram, butter, sosfiltfilt, resample_poly
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "datasets/circor-heart-sound-1.0.3").expanduser()
FS, NFFT, NMEL = 4000, 512, 40

def mel_bank(fmin=20, fmax=1000):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    inv = lambda m: 700 * (10 ** (m / 2595) - 1)
    pts = inv(np.linspace(mel(fmin), mel(fmax), NMEL + 2))
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    bank = np.array([np.clip(np.minimum((f - a) / (b - a), (c - f) / (c - b)), 0, None)
                     for a, b, c in zip(pts[:-2], pts[1:-1], pts[2:])])
    return bank

BANK = mel_bank()
SOS = butter(4, [20, 1000], "bandpass", fs=FS, output="sos")

def features(path):
    fs, x = wavfile.read(path)
    x = x.astype(float)
    if x.ndim > 1: x = x.mean(axis=1)
    if fs != FS: x = resample_poly(x, FS, fs)
    x = sosfiltfilt(SOS, x)
    x /= np.percentile(np.abs(x), 99) + 1e-9          # loudness normalisation
    _, _, S = spectrogram(x, FS, nperseg=256, noverlap=128, nfft=NFFT)
    L = np.log(BANK @ S + 1e-10)
    return np.concatenate([L.mean(1), L.std(1), np.percentile(L, 90, axis=1)])

d = pd.read_csv(ROOT / "training_data.csv")
ids = d["Patient ID"].astype(int)
rows = []
for i, pid in enumerate(ids):
    wavs = sorted((ROOT / "training_data").glob(f"{pid}_*.wav"))
    sites = {}                       # average repeat recordings within a site first
    for w in wavs:
        sites.setdefault(w.stem.split("_")[1], []).append(features(w))
    F = np.array([np.mean(v, axis=0) for v in sites.values()])
    rows.append(np.concatenate([F.max(0), F.mean(0)]))
    if i % 100 == 0: print(f"{i}/{len(ids)} patients", flush=True)

names = [f"{agg}_{stat}_{m}" for agg in ("max", "mean") for stat in ("avg", "sd", "p90")
         for m in range(NMEL)]
X = pd.DataFrame(rows, columns=names)
demo = d[["Age", "Sex", "Height", "Weight", "Pregnancy status"]].reset_index(drop=True)
pd.concat([ids.rename("patient_id").reset_index(drop=True), demo, X], axis=1).to_csv("circor_features.csv", index=False)

# keep children seen in both campaigns in one fold
parent = {p: p for p in ids}
def root(p):
    while parent[p] != p: p = parent[p]
    return p
for pid, other in zip(ids, d["Additional ID"]):
    if pd.notna(other) and int(float(other)) in parent:
        parent[root(pid)] = root(int(float(other)))
groups = np.array([root(p) for p in ids])
strata = d["Outcome"] + "_" + d["Murmur"]

folds = pd.DataFrame({"patient_id": ids, "group": groups})
for rep in range(10):
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2026 + rep)
    col = np.full(len(d), -1)
    for k, (_, test) in enumerate(cv.split(d, strata, groups)):
        col[test] = k
    folds[f"rep{rep}"] = col
folds.to_csv("circor_folds.csv", index=False)
print("Done:", X.shape, "| linked groups:", len(set(groups)))