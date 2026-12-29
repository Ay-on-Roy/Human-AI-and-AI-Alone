import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load data
print("Loading data...")
cohort = pd.read_csv("moduleA_cohort.csv.gz")
preds = pd.read_csv("moduleA_preds_y_critical.csv.gz")
llm = pd.read_csv("moduleA_llm_tinyllama_p0_validation.csv")

# Merge - keep split column explicit
d = cohort.merge(preds, on="stay_id")
d = d.merge(llm, on="stay_id")

# Filter validation only
val = d[d.split_x == "validation"].copy()
y_val = val["y_critical"].astype(int).values
pred_model = val["A_H"].values
pred_llm = val["score"].fillna(0.5).values

print("\n" + "="*60)
print(f"VALIDATION COMPARISON ({len(val):,} samples)")
print("="*60 + "\n")

# Performance scores
auroc_model = roc_auc_score(y_val, pred_model)
auroc_llm = roc_auc_score(y_val, pred_llm)
logloss_model = log_loss(y_val, pred_model)
logloss_llm = log_loss(y_val, pred_llm)
brier_model = brier_score_loss(y_val, pred_model)
brier_llm = brier_score_loss(y_val, pred_llm)

print("AUROC (Higher is Better):")
print(f"  Trained Model (A_H):  {auroc_model:.4f}")
print(f"  TinyLlama LLM:        {auroc_llm:.4f}")
print(f"  Difference:           {auroc_model - auroc_llm:+.4f} {'✓ Model wins' if auroc_model > auroc_llm else '✗ LLM wins'}")
print()

print("Log Loss (Lower is Better):")
print(f"  Trained Model:        {logloss_model:.4f}")
print(f"  TinyLlama LLM:        {logloss_llm:.4f}")
print(f"  Difference:           {logloss_model - logloss_llm:+.4f}")
print()

print("Brier Score (Lower is Better - Calibration):")
print(f"  Trained Model:        {brier_model:.4f}")
print(f"  TinyLlama LLM:        {brier_llm:.4f}")
print(f"  Difference:           {brier_model - brier_llm:+.4f}")
print()

# Binary performance
pred_model_bin = (pred_model >= 0.5).astype(int)
pred_llm_bin = (pred_llm >= 0.5).astype(int)

acc_model = accuracy_score(y_val, pred_model_bin)
acc_llm = accuracy_score(y_val, pred_llm_bin)
sens_model = recall_score(y_val, pred_model_bin)
sens_llm = recall_score(y_val, pred_llm_bin)
prec_model = precision_score(y_val, pred_model_bin)
prec_llm = precision_score(y_val, pred_llm_bin)
f1_model = f1_score(y_val, pred_model_bin)
f1_llm = f1_score(y_val, pred_llm_bin)

print("At Threshold = 0.5:")
print(f"{'Metric':<20} {'Trained Model':<20} {'LLM':<20}")
print("-" * 60)
print(f"{'Accuracy':<20} {acc_model:<20.4f} {acc_llm:<20.4f}")
print(f"{'Sensitivity (TPR)':<20} {sens_model:<20.4f} {sens_llm:<20.4f}")
print(f"{'Precision':<20} {prec_model:<20.4f} {prec_llm:<20.4f}")
print(f"{'F1 Score':<20} {f1_model:<20.4f} {f1_llm:<20.4f}")
print()

# Summary
print("="*60)
print("SUMMARY:")
print("="*60)
if auroc_model > auroc_llm:
    print(f"✓ TRAINED MODEL is better (AUROC: {auroc_model:.4f} vs {auroc_llm:.4f})")
else:
    print(f"✓ LLM approach is better (AUROC: {auroc_llm:.4f} vs {auroc_model:.4f})")
print()
print("Note: This is VALIDATION ONLY comparison.")
print("Full conclusion requires test set evaluation.")
