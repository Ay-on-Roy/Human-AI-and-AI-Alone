#!/usr/bin/env python3
"""
Collab-CXR H3 analysis pipeline
--------------------------------
Downloads data_public.txt.gz from OSF, prepares paired Design 2/3 observations,
runs the planned primary (no clinical history) and secondary (with history)
analyses, and writes tables, figures, and a text/JSON report.

Run from the project root:
    python run_h3_collab_cxr.py

CPU only. No chest X-ray images or GPU are required.

Important:
- The plan specifies the binary diagnostic standard from the five-reader
  Mount Sinai panel. This script defaults to gt_binary_simple_us. Verify this
  column's meaning against the downloaded data dictionary before publication.
- If the exact field is absent, the script stops rather than silently choosing
  a different outcome.
- The script follows the plan's Designs 2 and 3 and excludes Design 1.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
import argparse

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupShuffleSplit
from scipy.special import expit, logit

# ----------------------------- CONFIGURATION -----------------------------

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets" / "collab_cxr"
OUT_DIR = ROOT / "results" / "moduleD" / "h3_collab_cxr"

OSF_NODE = "z7apq"
DATA_FILENAME = "data_public.txt.gz"

# According to the H3 plan, use the binary diagnostic standard from the
# five-reader Mount Sinai panel. Confirm this exact field in the data dictionary.
GROUND_TRUTH_COLUMN = "gt_binary_simple_us"

BOOTSTRAP_REPS = 2000
RANDOM_SEED = 20261228
CHUNK_SIZE = 200_000
EPS = 1e-6

# A pathology is retained only if it has enough paired observations and both
# outcome classes in the training data. This prevents unstable model fitting.
MIN_ROWS_PER_PATHOLOGY = 30
MIN_CLASS_COUNT = 5

# -------------------------------------------------------------------------


def say(message: str) -> None:
    print(f"[H3] {message}", flush=True)


def get_json(url: str) -> dict:
    response = requests.get(url, timeout=90)
    response.raise_for_status()
    return response.json()


def find_osf_file(node_id: str, filename: str) -> str:
    """Find a file recursively through the OSF Storage API."""
    queue = [f"https://api.osf.io/v2/nodes/{node_id}/files/osfstorage/"]
    visited = set()

    while queue:
        url = queue.pop(0)
        if url in visited:
            continue
        visited.add(url)

        while url:
            payload = get_json(url)
            for item in payload.get("data", []):
                attrs = item.get("attributes", {})
                name = attrs.get("name", "")
                kind = attrs.get("kind", "")

                if name == filename and kind == "file":
                    download_url = item.get("links", {}).get("download")
                    if download_url:
                        return download_url

                if kind == "folder":
                    related = (
                        item.get("relationships", {})
                        .get("files", {})
                        .get("links", {})
                        .get("related", {})
                        .get("href")
                    )
                    if related:
                        queue.append(related)

            url = payload.get("links", {}).get("next")

    raise FileNotFoundError(
        f"Could not find {filename!r} in OSF node {node_id}. "
        "Open https://osf.io/z7apq/ and check whether the file is still available."
    )


def download_dataset(local_path: Optional[Path] = None) -> Path:
    if local_path is not None:
        local_path = local_path.expanduser().resolve()
        if not local_path.is_file():
            raise FileNotFoundError(f"Local Collab-CXR file not found: {local_path}")
        return local_path

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    target = DATA_DIR / DATA_FILENAME

    if target.exists() and target.stat().st_size > 1_000_000:
        say(f"Using existing dataset: {target}")
        return target

    say("Locating data_public.txt.gz on OSF...")
    url = find_osf_file(OSF_NODE, DATA_FILENAME)
    say(f"Downloading dataset into {DATA_DIR} ...")

    temp = target.with_suffix(target.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        with open(temp, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    if not temp.exists() or temp.stat().st_size < 1_000_000:
        raise RuntimeError("Downloaded file is unexpectedly small; download may be incomplete.")

    # Verify gzip integrity before accepting the file.
    with gzip.open(temp, "rb") as f:
        f.read(1024)

    temp.replace(target)
    say(f"Downloaded {target.stat().st_size / (1024**2):.1f} MB.")
    return target


def read_header(path: Path) -> List[str]:
    return list(pd.read_csv(path, sep="\t", compression="gzip", nrows=0).columns)


def load_relevant_rows(path: Path) -> pd.DataFrame:
    """Read only needed columns and filter each chunk to keep memory use down."""
    header = read_header(path)
    required = [
        "experiment_id", "uid_clean", "patient_id", "pathology", "design",
        "level", "probability", "alg_pred", "with_ai", "with_ch",
        GROUND_TRUTH_COLUMN,
    ]
    optional = ["group_ground_truth", "group_pilot", "treatment", "round",
                "experiment_session"]
    missing = [c for c in required if c not in header]
    if missing:
        raise KeyError(
            "Required columns are missing: " + ", ".join(missing) +
            "\nColumns actually present:\n" + ", ".join(header) +
            "\nCheck the Collab-CXR data dictionary and update the CONFIGURATION."
        )

    usecols = required + [c for c in optional if c in header]
    say(f"Using outcome column: {GROUND_TRUTH_COLUMN}")
    chunks = []
    total = 0

    say("Reading the compressed TSV in chunks (this may take a few minutes)...")
    for chunk in pd.read_csv(
        path, sep="\t", compression="gzip", usecols=usecols,
        chunksize=CHUNK_SIZE, low_memory=False
    ):
        total += len(chunk)

        for col in ["design", "level", "with_ai", "with_ch",
                    "probability", "alg_pred", GROUND_TRUTH_COLUMN]:
            chunk[col] = pd.to_numeric(chunk[col], errors="coerce")

        # H3 plan: repeated-case designs only.
        chunk = chunk[chunk["design"].isin([2, 3])]
        # Top-level pathologies only.
        chunk = chunk[chunk["level"] == 0]
        # Exclude ground-truth readers, not the ground-truth label itself.
        if "group_ground_truth" in chunk.columns:
            chunk = chunk[pd.to_numeric(
                chunk["group_ground_truth"], errors="coerce"
            ).fillna(0) != 1]
        if "group_pilot" in chunk.columns:
            chunk = chunk[pd.to_numeric(
                chunk["group_pilot"], errors="coerce"
            ).fillna(0) != 1]
        if "treatment" in chunk.columns:
            chunk = chunk[
                ~chunk["treatment"].astype(str).str.lower().str.contains("warmup", na=False)
            ]

        # Keep valid AI/human/outcome values.
        chunk = chunk[
            chunk["with_ai"].isin([0, 1]) &
            chunk["with_ch"].isin([0, 1]) &
            chunk["probability"].between(0, 1) &
            chunk["alg_pred"].between(0, 1) &
            chunk[GROUND_TRUTH_COLUMN].isin([0, 1])
        ]

        if len(chunk):
            chunks.append(chunk)

        if total and total % (CHUNK_SIZE * 5) == 0:
            say(f"Scanned {total:,} source rows...")

    if not chunks:
        raise RuntimeError("No eligible rows remained after filtering.")

    data = pd.concat(chunks, ignore_index=True)
    data["design"] = data["design"].astype(int)
    data["with_ai"] = data["with_ai"].astype(int)
    data["with_ch"] = data["with_ch"].astype(int)
    data[GROUND_TRUTH_COLUMN] = data[GROUND_TRUTH_COLUMN].astype(int)

    say(f"Scanned {total:,} source rows; retained {len(data):,} eligible rows.")
    return data


def prepare_pairs(data: pd.DataFrame, with_ch: int) -> pd.DataFrame:
    """
    Make one paired record for each reader-case-pathology-condition:
    human probability without AI, human probability with AI, AI prediction,
    and binary diagnostic standard.

    experiment_id is the reader identifier. uid_clean is session-specific,
    so it is deliberately not used as the reader key.
    """
    keys = ["design", "experiment_id", "patient_id", "pathology", "with_ch"]

    subset = data[data["with_ch"] == with_ch].copy()
    if subset.empty:
        return pd.DataFrame()

    # Collapse any accidental duplicate records within a treatment cell.
    human = subset.pivot_table(
        index=keys,
        columns="with_ai",
        values="probability",
        aggfunc="mean"
    ).reset_index()

    if 0 not in human.columns or 1 not in human.columns:
        return pd.DataFrame()

    human = human.rename(columns={0: "human_no_ai", 1: "human_with_ai"})
    human = human.dropna(subset=["human_no_ai", "human_with_ai"])

    # AI prediction and truth are case/pathology-level values; check consistency.
    ai_truth = subset.groupby(
        ["design", "patient_id", "pathology"], as_index=False
    ).agg(
        ai_prediction=("alg_pred", "mean"),
        outcome=(GROUND_TRUTH_COLUMN, "first"),
        outcome_min=(GROUND_TRUTH_COLUMN, "min"),
        outcome_max=(GROUND_TRUTH_COLUMN, "max"),
        ai_min=("alg_pred", "min"),
        ai_max=("alg_pred", "max"),
    )

    # Do not silently average conflicting labels or AI predictions.
    ai_truth = ai_truth[
        (ai_truth["outcome_min"] == ai_truth["outcome_max"]) &
        ((ai_truth["ai_max"] - ai_truth["ai_min"]) <= 1e-6)
    ].drop(columns=["outcome_min", "outcome_max", "ai_min", "ai_max"])

    paired = human.merge(
        ai_truth, on=["design", "patient_id", "pathology"], how="inner",
        validate="many_to_one"
    )

    if paired.empty:
        return paired

    # Keep only pathologies with usable outcome variation. Report agreement
    # counts so the chosen field's coding can be reviewed before modelling.
    counts = paired.groupby("pathology")["outcome"].nunique()
    say(
        f"{with_ch=}: matched pairs={len(paired):,}; "
        f"pathologies with both outcome classes={int((counts >= 2).sum())}"
    )

    paired["human_no_ai"] = paired["human_no_ai"].clip(EPS, 1 - EPS)
    paired["human_with_ai"] = paired["human_with_ai"].clip(EPS, 1 - EPS)
    paired["ai_prediction"] = paired["ai_prediction"].clip(EPS, 1 - EPS)
    paired["outcome"] = paired["outcome"].astype(int)
    paired["reader_id"] = paired["experiment_id"].astype(str)
    paired["case_id"] = paired["patient_id"].astype(str)
    paired["pathology"] = paired["pathology"].astype(str)

    return paired


def safe_metrics(y: np.ndarray, p: np.ndarray, weights=None) -> Tuple[float, float]:
    mask = np.isfinite(y) & np.isfinite(p)
    y = np.asarray(y)[mask]
    p = np.clip(np.asarray(p)[mask], EPS, 1 - EPS)
    w = None if weights is None else np.asarray(weights)[mask]

    if len(y) == 0 or len(np.unique(y)) < 2:
        auc = np.nan
    else:
        auc = roc_auc_score(y, p, sample_weight=w)

    brier = brier_score_loss(y, p, sample_weight=w)
    return float(auc), float(brier)


def fit_stack(train: pd.DataFrame, test: pd.DataFrame):
    X_train = np.column_stack([
        logit(train["human_no_ai"].to_numpy()),
        logit(train["ai_prediction"].to_numpy())
    ])
    X_test = np.column_stack([
        logit(test["human_no_ai"].to_numpy()),
        logit(test["ai_prediction"].to_numpy())
    ])
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000)
    model.fit(X_train, train["outcome"].to_numpy())
    return model.predict_proba(X_test)[:, 1], model


def fit_deferral(train: pd.DataFrame, test: pd.DataFrame):
    """
    Train-only confidence-threshold deferral:
    AI decides when AI confidence >= threshold; otherwise defer to the
    unassisted human. Threshold is selected on training Brier score.
    """
    ai_conf = np.abs(train["ai_prediction"].to_numpy() - 0.5)
    candidates = np.unique(np.quantile(ai_conf, np.linspace(0, 1, 51)))

    best_threshold = float(candidates[0])
    best_brier = np.inf

    for threshold in candidates:
        use_ai = ai_conf >= threshold
        pred = np.where(
            use_ai,
            train["ai_prediction"].to_numpy(),
            train["human_no_ai"].to_numpy()
        )
        score = brier_score_loss(train["outcome"].to_numpy(), pred)
        if score < best_brier:
            best_brier = score
            best_threshold = float(threshold)

    test_conf = np.abs(test["ai_prediction"].to_numpy() - 0.5)
    use_ai_test = test_conf >= best_threshold
    pred_test = np.where(
        use_ai_test,
        test["ai_prediction"].to_numpy(),
        test["human_no_ai"].to_numpy()
    )
    return pred_test, best_threshold


def crossfit_pathology(group: pd.DataFrame, seed: int):
    """Two-fold case-disjoint cross-fitting, with the two halves swapped."""
    cases = group["case_id"].drop_duplicates().to_numpy()
    if len(cases) < 10:
        return None, "fewer than 10 distinct cases"

    rng = np.random.default_rng(seed)
    rng.shuffle(cases)
    half = len(cases) // 2
    case_a, case_b = set(cases[:half]), set(cases[half:])

    outputs = []
    stack_coefs = []
    thresholds = []

    for train_cases, test_cases in [(case_a, case_b), (case_b, case_a)]:
        train = group[group["case_id"].isin(train_cases)].copy()
        test = group[group["case_id"].isin(test_cases)].copy()

        if (train["outcome"].nunique() < 2 or
            train["outcome"].value_counts().min() < MIN_CLASS_COUNT):
            return None, "training split lacks enough examples of both outcome classes"

        stack_pred, stack_model = fit_stack(train, test)
        defer_pred, threshold = fit_deferral(train, test)

        out = test.copy()
        out["stack_prediction"] = stack_pred
        out["deferral_prediction"] = defer_pred
        outputs.append(out)

        stack_coefs.append({
            "human_logit_coefficient": float(stack_model.coef_[0, 0]),
            "ai_logit_coefficient": float(stack_model.coef_[0, 1]),
            "intercept": float(stack_model.intercept_[0]),
        })
        thresholds.append(threshold)

    oof = pd.concat(outputs, ignore_index=True)
    return {
        "oof": oof,
        "stack_coefs": stack_coefs,
        "deferral_thresholds": thresholds,
    }, None


def two_way_bootstrap(oof: pd.DataFrame, reps: int, seed: int) -> dict:
    """
    Pigeonhole/multiway cluster bootstrap:
    independently resample readers and cases; each row receives the product
    of its reader and case multiplicities.
    """
    rng = np.random.default_rng(seed)
    readers = oof["reader_id"].astype(str).to_numpy()
    cases = oof["case_id"].astype(str).to_numpy()
    unique_readers = np.unique(readers)
    unique_cases = np.unique(cases)

    reader_codes, reader_levels = pd.factorize(readers)
    case_codes, case_levels = pd.factorize(cases)

    y = oof["outcome"].to_numpy()
    preds = {
        "assisted": oof["human_with_ai"].to_numpy(),
        "stacking": oof["stack_prediction"].to_numpy(),
        "deferral": oof["deferral_prediction"].to_numpy(),
    }

    gaps_auc = {k: [] for k in ["stacking", "deferral"]}
    gaps_brier = {k: [] for k in ["stacking", "deferral"]}

    for b in range(reps):
        r_draw = rng.integers(0, len(unique_readers), size=len(unique_readers))
        c_draw = rng.integers(0, len(unique_cases), size=len(unique_cases))
        r_counts = np.bincount(r_draw, minlength=len(unique_readers))
        c_counts = np.bincount(c_draw, minlength=len(unique_cases))
        weights = r_counts[reader_codes] * c_counts[case_codes]

        if weights.sum() == 0:
            continue

        auc_assisted, brier_assisted = safe_metrics(y, preds["assisted"], weights)
        for method in ["stacking", "deferral"]:
            auc_method, brier_method = safe_metrics(y, preds[method], weights)
            if np.isfinite(auc_assisted) and np.isfinite(auc_method):
                gaps_auc[method].append(auc_method - auc_assisted)
            # Positive means achievable Brier score is better (lower).
            gaps_brier[method].append(brier_assisted - brier_method)

        if (b + 1) % 500 == 0:
            say(f"  Bootstrap: {b + 1:,}/{reps:,}")

    result = {}
    for method in ["stacking", "deferral"]:
        auc_values = np.asarray(gaps_auc[method], dtype=float)
        brier_values = np.asarray(gaps_brier[method], dtype=float)
        result[method] = {
            "auc_gap_ci_low": float(np.nanpercentile(auc_values, 2.5)) if len(auc_values) else np.nan,
            "auc_gap_ci_high": float(np.nanpercentile(auc_values, 97.5)) if len(auc_values) else np.nan,
            "brier_improvement_ci_low": float(np.nanpercentile(brier_values, 2.5)) if len(brier_values) else np.nan,
            "brier_improvement_ci_high": float(np.nanpercentile(brier_values, 97.5)) if len(brier_values) else np.nan,
            "valid_auc_bootstraps": int(len(auc_values)),
            "valid_brier_bootstraps": int(len(brier_values)),
        }
    return result


def updating_model(paired: pd.DataFrame, label: str) -> dict:
    """
    Planned updating analysis:
    assisted log-odds ~ unassisted log-odds + AI log-odds,
    with reader-level random intercepts and random slopes.
    Bayesian-reference AI weight is from logistic regression of truth on
    unassisted and AI log-odds.
    """
    from statsmodels.regression.mixed_linear_model import MixedLM
    from sklearn.linear_model import LogisticRegression

    d = paired.copy()
    d["assisted_logit"] = logit(d["human_with_ai"].clip(EPS, 1 - EPS))
    d["human_logit"] = logit(d["human_no_ai"].clip(EPS, 1 - EPS))
    d["ai_logit"] = logit(d["ai_prediction"].clip(EPS, 1 - EPS))

    result = {"analysis": label, "n": int(len(d)), "readers": int(d["reader_id"].nunique())}

    # Correct-update reference: predict truth from both information sources.
    X = d[["human_logit", "ai_logit"]].to_numpy()
    if d["outcome"].nunique() == 2:
        reference = LogisticRegression(C=1.0, max_iter=2000)
        reference.fit(X, d["outcome"].to_numpy())
        result["truth_model_human_weight"] = float(reference.coef_[0, 0])
        result["truth_model_ai_weight"] = float(reference.coef_[0, 1])
    else:
        result["truth_model_human_weight"] = np.nan
        result["truth_model_ai_weight"] = np.nan

    # Random intercept + random slopes. Try the full planned structure first.
    try:
        model = MixedLM.from_formula(
            "assisted_logit ~ human_logit + ai_logit",
            groups="reader_id",
            re_formula="~human_logit + ai_logit",
            data=d
        )
        fitted = model.fit(reml=False, method="lbfgs", maxiter=300, disp=False)
        result["mixed_model_converged"] = bool(fitted.converged)
        result["assisted_human_weight"] = float(fitted.fe_params.get("human_logit", np.nan))
        result["assisted_ai_weight"] = float(fitted.fe_params.get("ai_logit", np.nan))
        result["mixed_model_intercept"] = float(fitted.fe_params.get("Intercept", np.nan))
        result["mixed_model_summary"] = str(fitted.summary())
    except Exception as exc:
        result["mixed_model_converged"] = False
        result["mixed_model_error"] = repr(exc)
        result["assisted_human_weight"] = np.nan
        result["assisted_ai_weight"] = np.nan

    if np.isfinite(result.get("assisted_ai_weight", np.nan)) and np.isfinite(
        result.get("truth_model_ai_weight", np.nan)
    ):
        result["ai_weight_difference_assisted_minus_truth"] = (
            result["assisted_ai_weight"] - result["truth_model_ai_weight"]
        )
    else:
        result["ai_weight_difference_assisted_minus_truth"] = np.nan

    return result


def analyse_condition(paired: pd.DataFrame, condition_name: str, seed: int):
    if paired.empty:
        say(f"No paired observations for {condition_name}; skipping.")
        return None

    say(
        f"{condition_name}: {len(paired):,} paired rows, "
        f"{paired['reader_id'].nunique():,} readers, "
        f"{paired['case_id'].nunique():,} cases."
    )

    summaries = []
    all_oof = []
    coefficient_rows = []
    skipped = []

    for i, (pathology, group) in enumerate(paired.groupby("pathology")):
        if len(group) < MIN_ROWS_PER_PATHOLOGY:
            skipped.append({"pathology": pathology, "reason": "too few paired rows"})
            continue
        if group["outcome"].nunique() < 2:
            skipped.append({"pathology": pathology, "reason": "only one outcome class"})
            continue

        fitted, reason = crossfit_pathology(group, seed + i)
        if fitted is None:
            skipped.append({"pathology": pathology, "reason": reason})
            continue

        oof = fitted["oof"]
        all_oof.append(oof)

        metrics = {}
        for name, col in [
            ("unassisted_human", "human_no_ai"),
            ("ai_alone", "ai_prediction"),
            ("realized_assisted_human", "human_with_ai"),
            ("achievable_stacking", "stack_prediction"),
            ("achievable_deferral", "deferral_prediction"),
        ]:
            auc, brier = safe_metrics(
                oof["outcome"].to_numpy(), oof[col].to_numpy()
            )
            metrics[f"{name}_auroc"] = auc
            metrics[f"{name}_brier"] = brier

        metrics.update({
            "pathology": pathology,
            "paired_rows": int(len(oof)),
            "readers": int(oof["reader_id"].nunique()),
            "cases": int(oof["case_id"].nunique()),
        })
        summaries.append(metrics)

        for fold, coef in enumerate(fitted["stack_coefs"], start=1):
            coefficient_rows.append({
                "pathology": pathology, "fold": fold, **coef
            })

    if not all_oof:
        raise RuntimeError(
            f"No pathologies could be modelled for {condition_name}. "
            "Check the selected outcome and the number of cases per pathology."
        )

    oof_all = pd.concat(all_oof, ignore_index=True)
    summary_df = pd.DataFrame(summaries)

    say(f"{condition_name}: running {BOOTSTRAP_REPS:,} two-way bootstrap replicates...")
    boot = two_way_bootstrap(oof_all, BOOTSTRAP_REPS, seed + 999)

    # Pooled metrics across the eligible pathology rows.
    pooled = {}
    for name, col in [
        ("unassisted_human", "human_no_ai"),
        ("ai_alone", "ai_prediction"),
        ("realized_assisted_human", "human_with_ai"),
        ("achievable_stacking", "stack_prediction"),
        ("achievable_deferral", "deferral_prediction"),
    ]:
        auc, brier = safe_metrics(oof_all["outcome"].to_numpy(), oof_all[col].to_numpy())
        pooled[f"{name}_auroc"] = auc
        pooled[f"{name}_brier"] = brier

    pooled["condition"] = condition_name
    pooled["pathologies_modelled"] = int(summary_df["pathology"].nunique())
    pooled["paired_rows"] = int(len(oof_all))
    pooled["readers"] = int(oof_all["reader_id"].nunique())
    pooled["cases"] = int(oof_all["case_id"].nunique())

    # Direction is explicit: positive AUROC gap = achievable > realized;
    # positive Brier improvement = realized Brier - achievable Brier.
    for method, col in [("stacking", "stack_prediction"), ("deferral", "deferral_prediction")]:
        auc, _ = safe_metrics(oof_all["outcome"], oof_all[col])
        auc_assisted, _ = safe_metrics(oof_all["outcome"], oof_all["human_with_ai"])
        _, brier = safe_metrics(oof_all["outcome"], oof_all[col])
        _, brier_assisted = safe_metrics(oof_all["outcome"], oof_all["human_with_ai"])
        pooled[f"{method}_auroc_gap_vs_assisted"] = auc - auc_assisted
        pooled[f"{method}_brier_improvement_vs_assisted"] = brier_assisted - brier
        pooled[f"{method}_bootstrap"] = boot[method]

    update = updating_model(paired, condition_name)

    return {
        "summary_by_pathology": summary_df,
        "pooled_summary": pooled,
        "oof_predictions": oof_all,
        "stacking_coefficients": pd.DataFrame(coefficient_rows),
        "skipped_pathologies": pd.DataFrame(skipped),
        "updating_model": update,
    }


def save_figures(primary: dict, out_dir: Path):
    df = primary["summary_by_pathology"].copy()
    if df.empty:
        return

    # AUROC comparison by pathology.
    cols = [
        "unassisted_human_auroc", "ai_alone_auroc",
        "realized_assisted_human_auroc", "achievable_stacking_auroc",
        "achievable_deferral_auroc"
    ]
    labels = ["Human alone", "AI alone", "Assisted human", "Stacking", "Deferral"]

    ax = df.set_index("pathology")[cols].plot(
        kind="bar", figsize=(max(10, len(df) * 0.65), 6)
    )
    ax.set_ylabel("AUROC")
    ax.set_xlabel("Top-level pathology")
    ax.set_title("H3 performance by pathology (primary: no clinical history)")
    ax.legend(labels, loc="best", fontsize=8)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "H3_AUROC_by_pathology.png", dpi=200)
    plt.close()

    # Pooled performance bars.
    pooled = primary["pooled_summary"]
    metric_names = ["unassisted_human", "ai_alone", "realized_assisted_human",
                    "achievable_stacking", "achievable_deferral"]
    auc_values = [pooled.get(f"{x}_auroc", np.nan) for x in metric_names]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(labels, auc_values)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUROC")
    ax.set_title("Pooled H3 AUROC (primary: no clinical history)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "H3_pooled_AUROC.png", dpi=200)
    plt.close()


def json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def write_outputs(results: dict, condition: str, out_dir: Path):
    prefix = "primary_no_history" if condition == "primary_no_history" else "secondary_with_history"
    results["summary_by_pathology"].to_csv(out_dir / f"{prefix}_by_pathology.csv", index=False)
    results["pooled_summary"] and pd.DataFrame([{
        k: v for k, v in results["pooled_summary"].items()
        if not isinstance(v, dict)
    }]).to_csv(out_dir / f"{prefix}_pooled_summary.csv", index=False)
    results["oof_predictions"].to_csv(
        out_dir / f"{prefix}_oof_predictions.csv.gz", index=False, compression="gzip"
    )
    results["stacking_coefficients"].to_csv(
        out_dir / f"{prefix}_stacking_coefficients.csv", index=False
    )
    results["skipped_pathologies"].to_csv(
        out_dir / f"{prefix}_skipped_pathologies.csv", index=False
    )
    with open(out_dir / f"{prefix}_updating_model.json", "w", encoding="utf-8") as f:
        json.dump(json_safe(results["updating_model"]), f, indent=2)


def main(argv: Optional[List[str]] = None):
    global BOOTSTRAP_REPS

    parser = argparse.ArgumentParser(description="Run the Collab-CXR H3 assisted-reading analysis.")
    parser.add_argument(
        "--data-file", type=Path, default=None,
        help="Use an existing data_public.txt.gz path instead of downloading it from OSF.",
    )
    parser.add_argument("--bootstrap-reps", type=int, default=BOOTSTRAP_REPS)
    args = parser.parse_args(argv)
    if args.bootstrap_reps < 1:
        parser.error("--bootstrap-reps must be at least 1")

    BOOTSTRAP_REPS = args.bootstrap_reps
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    say("Starting Collab-CXR H3 pipeline (CPU).")
    say(f"Data cache: {DATA_DIR}")
    say(f"Outputs: {OUT_DIR}")
    dataset_path = download_dataset(args.data_file)
    data = load_relevant_rows(dataset_path)

    # Save a compact data audit before modelling.
    audit = {
        "source_rows_after_filters": int(len(data)),
        "design_counts": data["design"].value_counts().sort_index().to_dict(),
        "top_level_pathologies": sorted(data["pathology"].dropna().astype(str).unique().tolist()),
        "ground_truth_column": GROUND_TRUTH_COLUMN,
        "ground_truth_counts": data[GROUND_TRUTH_COLUMN].value_counts().sort_index().to_dict(),
        "with_ai_counts": data["with_ai"].value_counts().sort_index().to_dict(),
        "with_ch_counts": data["with_ch"].value_counts().sort_index().to_dict(),
    }
    with open(OUT_DIR / "data_audit.json", "w", encoding="utf-8") as f:
        json.dump(json_safe(audit), f, indent=2)

    all_results = {}
    for with_ch, name, seed in [
        (0, "primary_no_history", RANDOM_SEED),
        (1, "secondary_with_history", RANDOM_SEED + 100),
    ]:
        paired = prepare_pairs(data, with_ch=with_ch)
        if paired.empty:
            say(f"No matched AI/no-AI pairs for {name}.")
            continue

        # Save matched analytic rows for reproducibility.
        paired.to_csv(
            OUT_DIR / f"{name}_paired_analytic_data.csv.gz",
            index=False, compression="gzip"
        )

        result = analyse_condition(paired, name, seed)
        write_outputs(result, name, OUT_DIR)
        all_results[name] = result

        if name == "primary_no_history":
            save_figures(result, OUT_DIR)

    if "primary_no_history" not in all_results:
        raise RuntimeError(
            "The primary no-clinical-history analysis did not complete. "
            "Review data_audit.json and the paired-data construction."
        )

    report = {
        "dataset": DATA_FILENAME,
        "ground_truth_column": GROUND_TRUTH_COLUMN,
        "bootstrap_replicates": BOOTSTRAP_REPS,
        "primary": all_results["primary_no_history"]["pooled_summary"],
        "primary_updating_model": all_results["primary_no_history"]["updating_model"],
        "secondary": (
            all_results["secondary_with_history"]["pooled_summary"]
            if "secondary_with_history" in all_results else None
        ),
        "secondary_updating_model": (
            all_results["secondary_with_history"]["updating_model"]
            if "secondary_with_history" in all_results else None
        ),
        "notes": [
            "Primary analysis uses with_ch=0; secondary uses with_ch=1.",
            "Only Designs 2 and 3 and top-level pathologies are included.",
            "Pairs are matched by design, experiment_id, patient_id, pathology, and clinical-history condition.",
            "Case-disjoint two-fold cross-fitting is used for stacking and deferral.",
            "Deferral uses an AI-confidence threshold selected on the training half by Brier score.",
            "Positive AUROC gap means achievable AUROC exceeds realized assisted AUROC.",
            "Positive Brier improvement means realized assisted Brier minus achievable Brier.",
            "Two-way bootstrap independently resamples readers and cases; bootstrap intervals are for pooled gaps.",
            "Verify the selected binary ground-truth field against the Collab-CXR data dictionary before publication."
        ],
    }
    with open(OUT_DIR / "H3_complete_summary.json", "w", encoding="utf-8") as f:
        json.dump(json_safe(report), f, indent=2)

    # Human-readable run summary.
    primary = report["primary"]
    lines = [
        "COLLAB-CXR H3 ANALYSIS",
        "======================",
        f"Ground-truth column: {GROUND_TRUTH_COLUMN}",
        f"Bootstrap replicates: {BOOTSTRAP_REPS}",
        "",
        "PRIMARY ANALYSIS: NO CLINICAL HISTORY",
        f"Paired rows: {primary['paired_rows']}",
        f"Readers: {primary['readers']}",
        f"Cases: {primary['cases']}",
        f"Pathologies modelled: {primary['pathologies_modelled']}",
        "",
        "Performance (AUROC / Brier):",
    ]
    for name in ["unassisted_human", "ai_alone", "realized_assisted_human",
                 "achievable_stacking", "achievable_deferral"]:
        lines.append(
            f"  {name}: {primary.get(name + '_auroc', np.nan):.4f} / "
            f"{primary.get(name + '_brier', np.nan):.4f}"
        )
    for method in ["stacking", "deferral"]:
        boot = primary[f"{method}_bootstrap"]
        lines += [
            "",
            f"{method.upper()} vs realized assisted:",
            f"  AUROC gap: {primary[f'{method}_auroc_gap_vs_assisted']:.4f} "
            f"(95% CI {boot['auc_gap_ci_low']:.4f}, {boot['auc_gap_ci_high']:.4f})",
            f"  Brier improvement: {primary[f'{method}_brier_improvement_vs_assisted']:.4f} "
            f"(95% CI {boot['brier_improvement_ci_low']:.4f}, "
            f"{boot['brier_improvement_ci_high']:.4f})",
        ]
    lines += [
        "",
        "UPDATING MODEL",
        f"Mixed model converged: {report['primary_updating_model'].get('mixed_model_converged')}",
        f"Assisted AI weight: {report['primary_updating_model'].get('assisted_ai_weight')}",
        f"Truth-model AI weight: {report['primary_updating_model'].get('truth_model_ai_weight')}",
        "",
        f"All tables, predictions, figures, audit files, and model summaries are in {OUT_DIR}.",
        "Review the data audit and ground-truth definition before using results in the paper.",
    ]
    (OUT_DIR / "H3_run_report.txt").write_text("\n".join(lines), encoding="utf-8")

    say("H3 pipeline finished.")
    say(f"Outputs saved in: {OUT_DIR}")
    say(f"Read {OUT_DIR / 'H3_run_report.txt'} first.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        say(f"FAILED: {exc}")
        raise
