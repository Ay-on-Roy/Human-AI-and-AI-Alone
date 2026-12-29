import sys
from pathlib import Path
import numpy as np
import pandas as pd

MIMIC, ED = (Path(a).expanduser() for a in (sys.argv[1:3] if len(sys.argv) > 2 else ["datasets/mimic-iv-3.1", "datasets/MIMIC-iv-2.2"]))
VASO = [221906, 221289, 221749, 222315, 221662]
VENT = 225792

def find(root, name):
    hits = sorted(p for p in root.rglob(name + ".csv*") if p.name in (name + ".csv", name + ".csv.gz"))
    if not hits: sys.exit(f"{name} not found under {root}")
    return hits[0]

def read(root, name, cols, dates=()):
    df = pd.read_csv(find(root, name), usecols=cols, low_memory=False)
    for c in dates: df[c] = pd.to_datetime(df[c], errors="coerce")
    return df

def first_events(name, ids):
    """subject_id + start time of the listed itemids (read in chunks)."""
    parts = [c[c.itemid.isin(ids)] for c in pd.read_csv(
        find(MIMIC, name), usecols=["subject_id", "itemid", "starttime"], chunksize=1_000_000)]
    df = pd.concat(parts)
    df["t"] = pd.to_datetime(df.starttime)
    return df[["subject_id", "t"]]

ed = read(ED, "edstays", ["subject_id", "hadm_id", "stay_id", "intime", "outtime", "gender",
                          "race", "arrival_transport", "disposition"], ["intime", "outtime"])
tri = read(ED, "triage", ["stay_id", "temperature", "heartrate", "resprate", "o2sat", "sbp",
                          "dbp", "pain", "acuity", "chiefcomplaint"])
pat = read(MIMIC, "patients", ["subject_id", "anchor_age", "anchor_year", "anchor_year_group", "dod"], ["dod"])
adm = read(MIMIC, "admissions", ["subject_id", "hadm_id", "dischtime", "hospital_expire_flag"], ["dischtime"])
icu = read(MIMIC, "icustays", ["subject_id", "intime", "outtime"], ["intime", "outtime"])
d = ed.merge(tri, on="stay_id", how="left").merge(pat, on="subject_id", how="left")

def window(events, col, lo_h, hi_h):
    """True for stays with an event between intime+lo and intime+hi hours."""
    x = d[["stay_id", "subject_id", "intime"]].merge(events, on="subject_id")
    h = (x[col] - x.intime).dt.total_seconds() / 3600
    return d.stay_id.isin(x.stay_id[h.between(lo_h, hi_h)])

def prior(events, col, days):
    """Number of events that ENDED/started before intime, within the last `days`."""
    x = d[["stay_id", "subject_id", "intime"]].merge(events[["subject_id", col]], on="subject_id")
    age = (x.intime - x[col]).dt.total_seconds() / 86400
    n = x[(age > 0) & (age <= days)].groupby("stay_id").size()
    return d.stay_id.map(n).fillna(0).astype(int)

# --- inputs known at triage ---
d["age"] = d.anchor_age + d.intime.dt.year - d.anchor_year
past_ed = ed[["subject_id", "intime"]].rename(columns={"intime": "ed_time"})
for days in (30, 365):
    d[f"prior_ed_{days}d"] = prior(past_ed, "ed_time", days)
    d[f"prior_adm_{days}d"] = prior(adm, "dischtime", days)
    d[f"prior_icu_{days}d"] = prior(icu, "outtime", days)
pain = pd.to_numeric(d.pain, errors="coerce")
d["pain_text"] = (d.pain.notna() & pain.isna()).astype(int)
d["pain"] = pain.where(pain.between(0, 10))

# --- outcomes ---
dead_hadm = adm.hadm_id[adm.hospital_expire_flag == 1]
d["y_critical"] = (d.hadm_id.isin(dead_hadm) | (d.disposition == "EXPIRED") |
                   window(icu.rename(columns={"intime": "icu_in"}), "icu_in", 0, 12)).astype(int)
support = pd.concat([first_events("inputevents", VASO), first_events("procedureevents", [VENT])])
d["y_organ_support"] = window(support, "t", 0, 24).astype(int)
gap = (d.dod - d.intime.dt.normalize()).dt.days
d["y_death30"] = gap.between(0, 30).astype(int)

d = d.sort_values(["subject_id", "intime"])
g = d.groupby("subject_id")
back = (g.intime.shift(-1) - d.outtime).dt.total_seconds() / 3600
ret = back.between(0, 72) & (g.disposition.shift(-1) == "ADMITTED")
d["y_return72"] = ret.astype(float).where(d.disposition == "HOME")

# --- cohort and splits ---
d = d[d.acuity.notna()].copy()
dev = d.anchor_year_group.isin(["2011 - 2013", "2014 - 2016"])
d["split"] = np.where(d.anchor_year_group == "2017 - 2019", "test", np.where(dev, "train", "unused"))
ids = np.sort(d.subject_id[dev].unique())
val = np.random.default_rng(2026).choice(ids, int(round(0.2 * len(ids))), replace=False)
d.loc[d.subject_id.isin(val), "split"] = "validation"
d.drop(columns=["anchor_age", "anchor_year", "dod"]).to_csv("moduleA_cohort.csv.gz", index=False)

out = [f"cohort stays: {len(d):,} | patients: {d.subject_id.nunique():,}"]
for s, x in d.groupby("split"):
    line = f"{s}: stays {len(x):,}, patients {x.subject_id.nunique():,}"
    if s in ("train", "validation"):          # test outcomes are not reported again
        line += " | " + ", ".join(f"{c[2:]} {100 * x[c].mean():.2f}%" for c in d if c.startswith("y_"))
    out.append(line)
items = read(MIMIC, "d_items", ["itemid", "label"])
out.append("itemids used: " + str(dict(items[items.itemid.isin(VASO + [VENT])].values.tolist())))
Path("moduleA_summary.txt").write_text("\n".join(out))
print("\n".join(out))
