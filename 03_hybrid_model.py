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

OUTPUT_DIR     = r"C:\Users\Hamzam\Desktop\dissertaion\New folder\New folder\phiusiil_outputs"
HYBRID_OUT_DIR = os.path.join(OUTPUT_DIR, "step9_hybrid_model")

os.makedirs(HYBRID_OUT_DIR, exist_ok=True)

# =========================================================
# 1. LOAD PREPROCESSED DATA
# =========================================================

print("=" * 70)
print("STEP 9: HYBRID MODEL (URL + Content + Behavioral Features)")
print("=" * 70)

print("\n[1] Loading preprocessed data ...")

Xh_train = joblib.load(os.path.join(OUTPUT_DIR, "Xh_train_scaled.pkl"))
Xh_test  = joblib.load(os.path.join(OUTPUT_DIR, "Xh_test_scaled.pkl"))
y_train  = joblib.load(os.path.join(OUTPUT_DIR, "y_train.pkl"))
y_test   = joblib.load(os.path.join(OUTPUT_DIR, "y_test.pkl"))

print(f"    Train shape : {Xh_train.shape}")
print(f"    Test  shape : {Xh_test.shape}")
print(f"    y_train     : {y_train.shape}  — classes {y_train.value_counts().to_dict()}")
print(f"    y_test      : {y_test.shape}   — classes {y_test.value_counts().to_dict()}")

# =========================================================
# 2. TRAIN HYBRID RANDOM FOREST (Constrained)
# =========================================================

print("\n[2] Training Hybrid Random Forest (URL + Content + Behavioral, constrained) ...")
print("    Hyperparameters:")
print("      n_estimators     = 100")
print("      max_depth        = 15   (slightly deeper — more features to work with)")
print("      min_samples_leaf = 10   (prevents memorisation)")
print("      max_features     = sqrt")

# NOTE: Hybrid gets max_depth=15 (vs baseline's 10) because it has 50 features
# vs 22 — giving it slightly more capacity is fair and reflects the richer
# feature set, while still preventing the perfect-score overfitting.
hybrid_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,           # slightly deeper than baseline (more features)
    min_samples_leaf=10,    # same regularisation as baseline
    max_features="sqrt",
    n_jobs=-1,
    random_state=42
)

hybrid_model.fit(Xh_train, y_train)
print("    Training complete.")

model_path = os.path.join(HYBRID_OUT_DIR, "hybrid_rf_model.pkl")
joblib.dump(hybrid_model, model_path)
print(f"    Model saved → {model_path}")

# =========================================================
# 3. PREDICTIONS
# =========================================================

print("\n[3] Generating predictions ...")

y_pred  = hybrid_model.predict(Xh_test)
y_proba = hybrid_model.predict_proba(Xh_test)[:, 1]

pred_df = pd.DataFrame({
    "Actual":         y_test.values,
    "Predicted":      y_pred,
    "Prob_Malicious": y_proba
})
pred_df.to_csv(os.path.join(HYBRID_OUT_DIR, "hybrid_predictions.csv"), index=False)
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
    "Feature_Set":  "Hybrid (URL + Content + Behavioral)",
    "Num_Features": 50,
    "Accuracy":     round(accuracy,  4),
    "Precision":    round(precision, 4),
    "Recall":       round(recall,    4),
    "F1_Score":     round(f1,        4),
    "ROC_AUC":      round(roc_auc,   4),
    "FPR":          round(fpr_score, 4),
    "TP": tp, "FP": fp, "TN": tn, "FN": fn
}])
metrics_df.to_csv(os.path.join(HYBRID_OUT_DIR, "hybrid_metrics.csv"), index=False)
print(f"    Metrics saved → hybrid_metrics.csv")

with open(os.path.join(HYBRID_OUT_DIR, "hybrid_classification_report.txt"), "w") as f:
    f.write(classification_report(y_test, y_pred,
                                  target_names=["Benign (0)", "Malicious (1)"]))

# =========================================================
# 5. CONFUSION MATRIX PLOT
# =========================================================

print("\n[5] Plotting confusion matrix ...")

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay(confusion_matrix=cm,
                       display_labels=["Benign", "Malicious"]).plot(
    cmap="Greens", ax=ax, colorbar=False)
ax.set_title("Hybrid Model — Confusion Matrix\n"
             "(Random Forest, URL+Content+Behavioral, max_depth=15)", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(HYBRID_OUT_DIR, "hybrid_confusion_matrix.png"), dpi=300)
plt.show()
print("    Saved → hybrid_confusion_matrix.png")

# =========================================================
# 6. ROC CURVE PLOT
# =========================================================

print("\n[6] Plotting ROC curve ...")

fpr_vals, tpr_vals, _ = roc_curve(y_test, y_proba)

plt.figure(figsize=(7, 5))
plt.plot(fpr_vals, tpr_vals, color="seagreen", lw=2,
         label=f"Hybrid RF  (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1,
         label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate (Recall)")
plt.title("Hybrid Model — ROC Curve\n"
          "(Random Forest, URL+Content+Behavioral, max_depth=15)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(HYBRID_OUT_DIR, "hybrid_roc_curve.png"), dpi=300)
plt.show()
print("    Saved → hybrid_roc_curve.png")

# =========================================================
# 7. METRICS BAR CHART
# =========================================================

print("\n[7] Plotting metrics bar chart ...")

metric_names  = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
metric_values = [accuracy, precision, recall, f1, roc_auc]
colors        = ["#2ca02c", "#98df8a", "#d62728", "#ff9896", "#9467bd"]

plt.figure(figsize=(8, 5))
bars = plt.bar(metric_names, metric_values, color=colors, width=0.5)
plt.ylim(0, 1.1)
plt.ylabel("Score")
plt.title("Hybrid Model — Evaluation Metrics\n"
          "(Random Forest, URL+Content+Behavioral, max_depth=15)")
for bar, val in zip(bars, metric_values):
    plt.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 0.01,
             f"{val:.4f}", ha="center", va="bottom", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(HYBRID_OUT_DIR, "hybrid_metrics_bar.png"), dpi=300)
plt.show()
print("    Saved → hybrid_metrics_bar.png")

# =========================================================
# 8. SIDE-BY-SIDE CONFUSION MATRICES
# =========================================================

print("\n[8] Plotting side-by-side confusion matrices (Baseline vs Hybrid) ...")

try:
    cm_baseline = confusion_matrix(
        joblib.load(os.path.join(OUTPUT_DIR, "y_test.pkl")),
        pd.read_csv(os.path.join(OUTPUT_DIR, "step8_baseline_model",
                                 "baseline_predictions.csv"))["Predicted"]
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ConfusionMatrixDisplay(cm_baseline,
                           display_labels=["Benign", "Malicious"]).plot(
        cmap="Blues", ax=axes[0], colorbar=False)
    axes[0].set_title("Baseline Model\n(URL-only, 22 features, max_depth=10)")

    ConfusionMatrixDisplay(cm,
                           display_labels=["Benign", "Malicious"]).plot(
        cmap="Greens", ax=axes[1], colorbar=False)
    axes[1].set_title("Hybrid Model\n(URL+Content+Behavioral, 50 features, max_depth=15)")

    plt.suptitle("Confusion Matrix Comparison: Baseline vs Hybrid",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(HYBRID_OUT_DIR, "comparison_confusion_matrices.png"), dpi=300)
    plt.show()
    print("    Saved → comparison_confusion_matrices.png")

except FileNotFoundError:
    print("    Baseline predictions not found — run step8_baseline_model.py first.")

# =========================================================
# 9. SAVE HYBRID FINAL SUMMARY
# =========================================================

print("\n[9] Saving hybrid final summary ...")

final_summary_df = pd.DataFrame([{
    "Model":        "Random Forest",
    "Feature_Set":  "Hybrid (URL + Content + Behavioral)",
    "Num_Features": 50,
    "max_depth":    15,
    "Accuracy":     round(accuracy,  4),
    "Precision":    round(precision, 4),
    "Recall":       round(recall,    4),
    "F1_Score":     round(f1,        4),
    "ROC_AUC":      round(roc_auc,   4),
    "FPR":          round(fpr_score, 4),
    "TP": tp, "FP": fp, "TN": tn, "FN": fn
}])

final_summary_df.to_csv(
    os.path.join(HYBRID_OUT_DIR, "hybrid_final_summary.csv"), index=False)
print("    Saved → hybrid_final_summary.csv")

# =========================================================
# 10. BASELINE vs HYBRID COMPARISON TABLE + CHARTS
# =========================================================

print("\n[10] Generating Baseline vs Hybrid comparison ...")

try:
    baseline_metrics = pd.read_csv(
        os.path.join(OUTPUT_DIR, "step8_baseline_model", "baseline_metrics.csv")
    ).iloc[0]

    comparison_df = pd.DataFrame([
        {
            "Model":       "Baseline RF (max_depth=10)",
            "Feature_Set": "URL-only (22 features)",
            "Accuracy":    baseline_metrics["Accuracy"],
            "Precision":   baseline_metrics["Precision"],
            "Recall":      baseline_metrics["Recall"],
            "F1_Score":    baseline_metrics["F1_Score"],
            "ROC_AUC":     baseline_metrics["ROC_AUC"],
            "FPR":         baseline_metrics["FPR"]
        },
        {
            "Model":       "Hybrid RF (max_depth=15)",
            "Feature_Set": "URL + Content + Behavioral (50 features)",
            "Accuracy":    round(accuracy,  4),
            "Precision":   round(precision, 4),
            "Recall":      round(recall,    4),
            "F1_Score":    round(f1,        4),
            "ROC_AUC":     round(roc_auc,   4),
            "FPR":         round(fpr_score, 4)
        }
    ])

    comparison_df.to_csv(
        os.path.join(HYBRID_OUT_DIR, "baseline_vs_hybrid_comparison.csv"),
        index=False)

    print("\n    Baseline vs Hybrid Comparison:")
    print(comparison_df.to_string(index=False))

    # --- Grouped bar chart: all metrics ---
    metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
    x     = np.arange(len(metrics_to_plot))
    width = 0.35

    b_vals = [comparison_df.iloc[0][m] for m in metrics_to_plot]
    h_vals = [comparison_df.iloc[1][m] for m in metrics_to_plot]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, b_vals, width,
                   label="Baseline RF (URL-only, max_depth=10)", color="#4C72B0")
    bars2 = ax.bar(x + width/2, h_vals, width,
                   label="Hybrid RF (URL+Content+Behavioral, max_depth=15)",
                   color="#2ca02c")

    ax.set_ylabel("Score")
    ax.set_title("Baseline vs Hybrid — All Metrics Comparison",
                 fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"])
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(HYBRID_OUT_DIR,
                             "baseline_vs_hybrid_all_metrics.png"), dpi=300)
    plt.show()
    print("    Saved → baseline_vs_hybrid_all_metrics.png")

    # --- FPR comparison ---
    fig, ax = plt.subplots(figsize=(6, 5))
    fpr_plot   = [comparison_df.iloc[0]["FPR"], comparison_df.iloc[1]["FPR"]]
    fpr_colors = ["#4C72B0", "#2ca02c"]
    bars = ax.bar(["Baseline RF\n(URL-only, max_depth=10)",
                   "Hybrid RF\n(URL+Content+Behavioral, max_depth=15)"],
                  fpr_plot, color=fpr_colors, width=0.4)
    ax.set_ylabel("False Positive Rate (FPR)")
    ax.set_title("False Positive Rate: Baseline vs Hybrid\n(Lower is better)",
                 fontweight="bold")
    max_fpr = max(fpr_plot) if max(fpr_plot) > 0 else 0.1
    ax.set_ylim(0, max_fpr * 1.5)
    for bar, val in zip(bars, fpr_plot):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max_fpr * 0.02,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(HYBRID_OUT_DIR,
                             "baseline_vs_hybrid_fpr.png"), dpi=300)
    plt.show()
    print("    Saved → baseline_vs_hybrid_fpr.png")

    # --- Overlaid ROC curves ---
    try:
        b_proba = pd.read_csv(
            os.path.join(OUTPUT_DIR, "step8_baseline_model",
                         "baseline_predictions.csv"))["Prob_Malicious"]
        b_fpr_vals, b_tpr_vals, _ = roc_curve(
            joblib.load(os.path.join(OUTPUT_DIR, "y_test.pkl")), b_proba)
        b_auc = baseline_metrics["ROC_AUC"]

        plt.figure(figsize=(7, 5))
        plt.plot(b_fpr_vals, b_tpr_vals, color="steelblue", lw=2,
                 label=f"Baseline RF  (AUC = {b_auc:.4f})")
        plt.plot(fpr_vals, tpr_vals, color="seagreen", lw=2,
                 label=f"Hybrid RF    (AUC = {roc_auc:.4f})")
        plt.plot([0, 1], [0, 1], color="grey", linestyle="--", lw=1,
                 label="Random Classifier")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate (Recall)")
        plt.title("ROC Curve Comparison: Baseline vs Hybrid",
                  fontweight="bold")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(HYBRID_OUT_DIR,
                                 "baseline_vs_hybrid_roc_overlay.png"), dpi=300)
        plt.show()
        print("    Saved → baseline_vs_hybrid_roc_overlay.png")

    except Exception as e:
        print(f"    Could not plot overlaid ROC: {e}")

except FileNotFoundError:
    print("    baseline_metrics.csv not found — run step8_baseline_model.py first.")

# =========================================================
# 11. FINAL SUMMARY PRINT
# =========================================================

print("\n" + "=" * 70)
print("STEP 9 COMPLETE — HYBRID MODEL SUMMARY")
print("=" * 70)
print(f"  Model          : Random Forest")
print(f"  Hyperparameters: n_estimators=100, max_depth=15, min_samples_leaf=10")
print(f"  Feature Set    : Hybrid — URL + Content + Behavioral (50 features)")
print(f"  Accuracy       : {accuracy:.4f}")
print(f"  Precision      : {precision:.4f}")
print(f"  Recall         : {recall:.4f}")
print(f"  F1 Score       : {f1:.4f}")
print(f"  ROC-AUC        : {roc_auc:.4f}")
print(f"  FPR            : {fpr_score:.4f}")
print(f"\n  Outputs saved to: {HYBRID_OUT_DIR}")
print("=" * 70)