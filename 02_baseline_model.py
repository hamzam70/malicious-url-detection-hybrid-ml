import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    classification_report
)

# =========================================================
# 0. CONFIGURATION
# =========================================================

OUTPUT_DIR       = r"C:\Users\Hamzam\Desktop\dissertaion\New folder\New folder\phiusiil_outputs"
BASELINE_OUT_DIR = os.path.join(OUTPUT_DIR, "step8_baseline_model")

os.makedirs(BASELINE_OUT_DIR, exist_ok=True)

# =========================================================
# 1. LOAD PREPROCESSED DATA
# =========================================================

print("=" * 70)
print("STEP 8: BASELINE MODEL (URL-Only Features)")
print("=" * 70)

print("\n[1] Loading preprocessed data ...")

Xb_train = joblib.load(os.path.join(OUTPUT_DIR, "Xb_train_scaled.pkl"))
Xb_test  = joblib.load(os.path.join(OUTPUT_DIR, "Xb_test_scaled.pkl"))
y_train  = joblib.load(os.path.join(OUTPUT_DIR, "y_train.pkl"))
y_test   = joblib.load(os.path.join(OUTPUT_DIR, "y_test.pkl"))

print(f"    Train shape : {Xb_train.shape}")
print(f"    Test  shape : {Xb_test.shape}")
print(f"    y_train     : {y_train.shape}  — classes {y_train.value_counts().to_dict()}")
print(f"    y_test      : {y_test.shape}   — classes {y_test.value_counts().to_dict()}")

# =========================================================
# 2. TRAIN BASELINE RANDOM FOREST (Constrained)
# =========================================================

print("\n[2] Training Baseline Random Forest (URL-only, constrained hyperparameters) ...")
print("    Hyperparameters:")
print("      n_estimators = 100   (fewer trees)")
print("      max_depth    = 10    (limits tree depth → prevents memorisation)")
print("      min_samples_leaf = 10 (requires more samples per leaf → generalises better)")
print("      max_features = sqrt  (default — uses subset of features per split)")

baseline_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,           # KEY: prevents trees from growing too deep
    min_samples_leaf=10,    # KEY: requires at least 10 samples per leaf
    max_features="sqrt",    # standard for classification
    n_jobs=-1,
    random_state=42
)

baseline_model.fit(Xb_train, y_train)
print("    Training complete.")

model_path = os.path.join(BASELINE_OUT_DIR, "baseline_rf_model.pkl")
joblib.dump(baseline_model, model_path)
print(f"    Model saved → {model_path}")

# =========================================================
# 3. PREDICTIONS
# =========================================================

print("\n[3] Generating predictions ...")

y_pred  = baseline_model.predict(Xb_test)
y_proba = baseline_model.predict_proba(Xb_test)[:, 1]

pred_df = pd.DataFrame({
    "Actual":         y_test.values,
    "Predicted":      y_pred,
    "Prob_Malicious": y_proba
})
pred_df.to_csv(os.path.join(BASELINE_OUT_DIR, "baseline_predictions.csv"), index=False)
print(f"    Predictions saved ({len(pred_df)} rows)")

# =========================================================
# 4. EVALUATION METRICS
# =========================================================

print("\n[4] Computing evaluation metrics ...")

cm             = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
fpr_score      = fp / (fp + tn) if (fp + tn) > 0 else 0.0

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)
roc_auc   = roc_auc_score(y_test, y_proba)

print(f"\n    {'Metric':<25} {'Score':>10}")
print(f"    {'-'*37}")
print(f"    {'Accuracy':<25} {accuracy:>10.4f}")
print(f"    {'Precision':<25} {precision:>10.4f}")
print(f"    {'Recall':<25} {recall:>10.4f}")
print(f"    {'F1 Score':<25} {f1:>10.4f}")
print(f"    {'ROC-AUC':<25} {roc_auc:>10.4f}")
print(f"    {'False Positive Rate (FPR)':<25} {fpr_score:>10.4f}")
print(f"\n    Confusion Matrix → TP={tp}  FP={fp}  TN={tn}  FN={fn}")

print("\n    Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Benign (0)", "Malicious (1)"]))

# Save metrics
metrics_df = pd.DataFrame([{
    "Model":        "Random Forest",
    "Feature_Set":  "Baseline (URL-only)",
    "Num_Features": 22,
    "Accuracy":     round(accuracy,  4),
    "Precision":    round(precision, 4),
    "Recall":       round(recall,    4),
    "F1_Score":     round(f1,        4),
    "ROC_AUC":      round(roc_auc,   4),
    "FPR":          round(fpr_score, 4),
    "TP": tp, "FP": fp, "TN": tn, "FN": fn
}])
metrics_df.to_csv(os.path.join(BASELINE_OUT_DIR, "baseline_metrics.csv"), index=False)
print(f"    Metrics saved → baseline_metrics.csv")

with open(os.path.join(BASELINE_OUT_DIR, "baseline_classification_report.txt"), "w") as f:
    f.write(classification_report(y_test, y_pred,
                                  target_names=["Benign (0)", "Malicious (1)"]))

# =========================================================
# 5. CONFUSION MATRIX PLOT
# =========================================================

print("\n[5] Plotting confusion matrix ...")

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(confusion_matrix=cm,
                       display_labels=["Benign", "Malicious"]).plot(
    cmap="Blues", ax=ax, colorbar=False)
ax.set_title("Baseline Model — Confusion Matrix\n"
             "(Random Forest, URL-only, max_depth=10)", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(BASELINE_OUT_DIR, "baseline_confusion_matrix.png"), dpi=300)
plt.show()
print("    Saved → baseline_confusion_matrix.png")

# =========================================================
# 6. ROC CURVE PLOT
# =========================================================

print("\n[6] Plotting ROC curve ...")

fpr_vals, tpr_vals, _ = roc_curve(y_test, y_proba)

plt.figure(figsize=(7, 5))
plt.plot(fpr_vals, tpr_vals, color="steelblue", lw=2,
         label=f"Baseline RF  (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1,
         label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("Baseline Model — ROC Curve\n(Random Forest, URL-only, max_depth=10)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(BASELINE_OUT_DIR, "baseline_roc_curve.png"), dpi=300)
plt.show()
print("    Saved → baseline_roc_curve.png")

# =========================================================
# 7. METRICS BAR CHART
# =========================================================

print("\n[7] Plotting metrics bar chart ...")

metric_names  = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
metric_values = [accuracy, precision, recall, f1, roc_auc]
colors        = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974"]

plt.figure(figsize=(8, 5))
bars = plt.bar(metric_names, metric_values, color=colors, width=0.5)
plt.ylim(0, 1.1)
plt.ylabel("Score")
plt.title("Baseline Model — Evaluation Metrics\n"
          "(Random Forest, URL-only, max_depth=10)")
for bar, val in zip(bars, metric_values):
    plt.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.01,
             f"{val:.4f}", ha="center", va="bottom", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(BASELINE_OUT_DIR, "baseline_metrics_bar.png"), dpi=300)
plt.show()
print("    Saved → baseline_metrics_bar.png")

# =========================================================
# 8. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("STEP 8 COMPLETE — BASELINE MODEL SUMMARY")
print("=" * 70)
print(f"  Model          : Random Forest")
print(f"  Hyperparameters: n_estimators=100, max_depth=10, min_samples_leaf=10")
print(f"  Feature Set    : Baseline — URL-only (22 features)")
print(f"  Accuracy       : {accuracy:.4f}")
print(f"  Precision      : {precision:.4f}")
print(f"  Recall         : {recall:.4f}")
print(f"  F1 Score       : {f1:.4f}")
print(f"  ROC-AUC        : {roc_auc:.4f}")
print(f"  FPR            : {fpr_score:.4f}")
print(f"\n  Outputs saved to: {BASELINE_OUT_DIR}")
print("=" * 70)