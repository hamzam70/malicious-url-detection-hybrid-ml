import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

# =========================================================
# 0. CONFIGURATION
# =========================================================

OUTPUT_DIR      = r"C:\Users\Hamzam\Desktop\dissertaion\New folder\New folder\phiusiil_outputs"
COMPARE_OUT_DIR = os.path.join(OUTPUT_DIR, "step10_comparison")

os.makedirs(COMPARE_OUT_DIR, exist_ok=True)

# =========================================================
# 1. LOAD SAVED METRICS
# =========================================================

print("=" * 70)
print("STEP 10: BASELINE vs HYBRID — FULL COMPARISON")
print("=" * 70)

print("\n[1] Loading saved metrics ...")

baseline_metrics = pd.read_csv(
    os.path.join(OUTPUT_DIR, "step8_baseline_model", "baseline_metrics.csv")
).iloc[0]

hybrid_metrics = pd.read_csv(
    os.path.join(OUTPUT_DIR, "step9_hybrid_model", "hybrid_metrics.csv")
).iloc[0]

y_test       = joblib.load(os.path.join(OUTPUT_DIR, "y_test.pkl"))

baseline_preds = pd.read_csv(
    os.path.join(OUTPUT_DIR, "step8_baseline_model", "baseline_predictions.csv"))
hybrid_preds   = pd.read_csv(
    os.path.join(OUTPUT_DIR, "step9_hybrid_model",   "hybrid_predictions.csv"))

print(f"    Baseline metrics loaded.")
print(f"    Hybrid   metrics loaded.")

# =========================================================
# 2. MASTER COMPARISON TABLE
# =========================================================

print("\n[2] Building master comparison table ...")

comparison_df = pd.DataFrame([
    {
        "Model":        "Baseline RF",
        "Feature_Set":  "URL-only",
        "Num_Features": 22,
        "max_depth":    10,
        "Accuracy":     baseline_metrics["Accuracy"],
        "Precision":    baseline_metrics["Precision"],
        "Recall":       baseline_metrics["Recall"],
        "F1_Score":     baseline_metrics["F1_Score"],
        "ROC_AUC":      baseline_metrics["ROC_AUC"],
        "FPR":          baseline_metrics["FPR"],
        "TP":           int(baseline_metrics["TP"]),
        "FP":           int(baseline_metrics["FP"]),
        "TN":           int(baseline_metrics["TN"]),
        "FN":           int(baseline_metrics["FN"]),
    },
    {
        "Model":        "Hybrid RF",
        "Feature_Set":  "URL + Content + Behavioral",
        "Num_Features": 50,
        "max_depth":    15,
        "Accuracy":     hybrid_metrics["Accuracy"],
        "Precision":    hybrid_metrics["Precision"],
        "Recall":       hybrid_metrics["Recall"],
        "F1_Score":     hybrid_metrics["F1_Score"],
        "ROC_AUC":      hybrid_metrics["ROC_AUC"],
        "FPR":          hybrid_metrics["FPR"],
        "TP":           int(hybrid_metrics["TP"]),
        "FP":           int(hybrid_metrics["FP"]),
        "TN":           int(hybrid_metrics["TN"]),
        "FN":           int(hybrid_metrics["FN"]),
    }
])

# Compute improvement row
improvement = {
    "Model":        "Improvement (Hybrid - Baseline)",
    "Feature_Set":  "—",
    "Num_Features": 28,
    "max_depth":    "—",
    "Accuracy":     round(hybrid_metrics["Accuracy"]  - baseline_metrics["Accuracy"],  4),
    "Precision":    round(hybrid_metrics["Precision"] - baseline_metrics["Precision"], 4),
    "Recall":       round(hybrid_metrics["Recall"]    - baseline_metrics["Recall"],    4),
    "F1_Score":     round(hybrid_metrics["F1_Score"]  - baseline_metrics["F1_Score"],  4),
    "ROC_AUC":      round(hybrid_metrics["ROC_AUC"]   - baseline_metrics["ROC_AUC"],   4),
    "FPR":          round(baseline_metrics["FPR"]     - hybrid_metrics["FPR"],         4),
    "TP": "—", "FP": "—", "TN": "—", "FN": "—"
}

print("\n    MASTER COMPARISON TABLE")
print(comparison_df[["Model","Feature_Set","Num_Features",
                      "Accuracy","Precision","Recall",
                      "F1_Score","ROC_AUC","FPR"]].to_string(index=False))

print(f"\n    FPR Reduction  : {improvement['FPR']:+.4f}  (positive = hybrid is better)")
print(f"    F1 Improvement : {improvement['F1_Score']:+.4f}")
print(f"    AUC Improvement: {improvement['ROC_AUC']:+.4f}")

comparison_df.to_csv(os.path.join(COMPARE_OUT_DIR, "master_comparison_table.csv"),
                     index=False)
print("\n    Saved → master_comparison_table.csv")

# =========================================================
# 3. GROUPED BAR CHART — ALL METRICS
# =========================================================

print("\n[3] Plotting grouped bar chart (all metrics) ...")

metrics_to_plot  = ["Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
labels           = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
x     = np.arange(len(metrics_to_plot))
width = 0.35

b_vals = [comparison_df.iloc[0][m] for m in metrics_to_plot]
h_vals = [comparison_df.iloc[1][m] for m in metrics_to_plot]

fig, ax = plt.subplots(figsize=(11, 6))
bars1 = ax.bar(x - width/2, b_vals, width,
               label="Baseline RF (URL-only, 22 features)",
               color="#4C72B0", edgecolor="white")
bars2 = ax.bar(x + width/2, h_vals, width,
               label="Hybrid RF (URL + Content + Behavioral, 50 features)",
               color="#2ca02c", edgecolor="white")

ax.set_ylabel("Score", fontsize=12)
ax.set_title("Baseline vs Hybrid Model — Performance Comparison",
             fontsize=14, fontweight="bold", pad=15)
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11)
ax.set_ylim(0.98, 1.005)          # zoom in — scores are very close to 1.0
ax.legend(fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.4f}"))

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0001,
            f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.0001,
            f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(COMPARE_OUT_DIR, "comparison_grouped_bar.png"), dpi=300)
plt.show()
print("    Saved → comparison_grouped_bar.png")

# =========================================================
# 4. FPR COMPARISON BAR CHART
# =========================================================

print("\n[4] Plotting FPR comparison ...")

fpr_vals   = [baseline_metrics["FPR"], hybrid_metrics["FPR"]]
fpr_labels = ["Baseline RF\n(URL-only, 22 features)",
              "Hybrid RF\n(URL+Content+Behavioral, 50 features)"]
fpr_colors = ["#4C72B0", "#2ca02c"]

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(fpr_labels, fpr_vals, color=fpr_colors, width=0.4, edgecolor="white")
ax.set_ylabel("False Positive Rate (FPR)", fontsize=12)
ax.set_title("False Positive Rate: Baseline vs Hybrid\n(Lower is better — key metric for research question)",
             fontsize=12, fontweight="bold")

max_fpr = max(fpr_vals) if max(fpr_vals) > 0 else 0.001
ax.set_ylim(0, max_fpr * 2.0)

for bar, val in zip(bars, fpr_vals):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max_fpr * 0.05,
            f"{val:.4f}", ha="center", va="bottom", fontsize=13, fontweight="bold")

# Annotate improvement
fpr_drop = baseline_metrics["FPR"] - hybrid_metrics["FPR"]
fpr_pct  = (fpr_drop / baseline_metrics["FPR"] * 100) if baseline_metrics["FPR"] > 0 else 0
ax.annotate(f"▼ {fpr_pct:.0f}% reduction\nin false positives",
            xy=(1, hybrid_metrics["FPR"]),
            xytext=(0.5, max_fpr * 1.4),
            fontsize=10, color="darkgreen", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="darkgreen"))

plt.tight_layout()
plt.savefig(os.path.join(COMPARE_OUT_DIR, "comparison_fpr.png"), dpi=300)
plt.show()
print("    Saved → comparison_fpr.png")

# =========================================================
# 5. OVERLAID ROC CURVES
# =========================================================

print("\n[5] Plotting overlaid ROC curves ...")

b_fpr_vals, b_tpr_vals, _ = roc_curve(y_test, baseline_preds["Prob_Malicious"])
h_fpr_vals, h_tpr_vals, _ = roc_curve(y_test, hybrid_preds["Prob_Malicious"])

b_auc = baseline_metrics["ROC_AUC"]
h_auc = hybrid_metrics["ROC_AUC"]

plt.figure(figsize=(7, 6))
plt.plot(b_fpr_vals, b_tpr_vals, color="#4C72B0", lw=2,
         label=f"Baseline RF   (AUC = {b_auc:.4f})")
plt.plot(h_fpr_vals, h_tpr_vals, color="#2ca02c", lw=2, linestyle="--",
         label=f"Hybrid RF     (AUC = {h_auc:.4f})")
plt.plot([0, 1], [0, 1], color="grey", linestyle=":", lw=1,
         label="Random Classifier (AUC = 0.5000)")
plt.xlabel("False Positive Rate", fontsize=12)
plt.ylabel("True Positive Rate (Recall)", fontsize=12)
plt.title("ROC Curve Comparison: Baseline vs Hybrid",
          fontsize=13, fontweight="bold")
plt.legend(loc="lower right", fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(COMPARE_OUT_DIR, "comparison_roc_overlay.png"), dpi=300)
plt.show()
print("    Saved → comparison_roc_overlay.png")

# =========================================================
# 6. SIDE-BY-SIDE CONFUSION MATRICES
# =========================================================

print("\n[6] Plotting side-by-side confusion matrices ...")

cm_baseline = confusion_matrix(y_test, baseline_preds["Predicted"])
cm_hybrid   = confusion_matrix(y_test, hybrid_preds["Predicted"])

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ConfusionMatrixDisplay(cm_baseline,
                       display_labels=["Benign", "Malicious"]).plot(
    cmap="Blues", ax=axes[0], colorbar=False)
axes[0].set_title(
    f"Baseline RF — URL-only (22 features)\n"
    f"FPR={baseline_metrics['FPR']:.4f}  "
    f"FP={int(baseline_metrics['FP'])}  "
    f"FN={int(baseline_metrics['FN'])}",
    fontsize=10)

ConfusionMatrixDisplay(cm_hybrid,
                       display_labels=["Benign", "Malicious"]).plot(
    cmap="Greens", ax=axes[1], colorbar=False)
axes[1].set_title(
    f"Hybrid RF — URL+Content+Behavioral (50 features)\n"
    f"FPR={hybrid_metrics['FPR']:.4f}  "
    f"FP={int(hybrid_metrics['FP'])}  "
    f"FN={int(hybrid_metrics['FN'])}",
    fontsize=10)

plt.suptitle("Confusion Matrix Comparison: Baseline vs Hybrid",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(COMPARE_OUT_DIR, "comparison_confusion_matrices.png"),
            dpi=300, bbox_inches="tight")
plt.show()
print("    Saved → comparison_confusion_matrices.png")

# =========================================================
# 7. SUMMARY DASHBOARD (4-panel figure)
# =========================================================

print("\n[7] Generating 4-panel summary dashboard ...")

fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

# Panel 1 — Grouped bar: all metrics
ax1 = fig.add_subplot(gs[0, 0])
bars1 = ax1.bar(x - width/2, b_vals, width, label="Baseline RF", color="#4C72B0")
bars2 = ax1.bar(x + width/2, h_vals, width, label="Hybrid RF",   color="#2ca02c")
ax1.set_title("All Metrics Comparison", fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=8)
ax1.set_ylim(0.97, 1.005)
ax1.legend(fontsize=8)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.3f}"))
for bar in bars1:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001,
             f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=6)
for bar in bars2:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0001,
             f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=6)

# Panel 2 — FPR comparison
ax2 = fig.add_subplot(gs[0, 1])
fpr_bars = ax2.bar(["Baseline RF", "Hybrid RF"], fpr_vals,
                   color=["#4C72B0", "#2ca02c"], width=0.4)
ax2.set_title("False Positive Rate (Lower = Better)", fontweight="bold")
ax2.set_ylabel("FPR")
max_fpr2 = max(fpr_vals) if max(fpr_vals) > 0 else 0.001
ax2.set_ylim(0, max_fpr2 * 2.2)
for bar, val in zip(fpr_bars, fpr_vals):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max_fpr2 * 0.08,
             f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")

# Panel 3 — ROC overlay
ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(b_fpr_vals, b_tpr_vals, color="#4C72B0", lw=2,
         label=f"Baseline (AUC={b_auc:.4f})")
ax3.plot(h_fpr_vals, h_tpr_vals, color="#2ca02c", lw=2, linestyle="--",
         label=f"Hybrid   (AUC={h_auc:.4f})")
ax3.plot([0, 1], [0, 1], color="grey", linestyle=":", lw=1)
ax3.set_xlabel("False Positive Rate")
ax3.set_ylabel("True Positive Rate")
ax3.set_title("ROC Curve Overlay", fontweight="bold")
ax3.legend(fontsize=8, loc="lower right")
ax3.grid(alpha=0.3)

# Panel 4 — Confusion matrices side by side (text summary)
ax4 = fig.add_subplot(gs[1, 1])
ax4.axis("off")

table_data = [
    ["Metric",       "Baseline RF", "Hybrid RF",  "Change"],
    ["Accuracy",
     f"{baseline_metrics['Accuracy']:.4f}",
     f"{hybrid_metrics['Accuracy']:.4f}",
     f"{hybrid_metrics['Accuracy']-baseline_metrics['Accuracy']:+.4f}"],
    ["Precision",
     f"{baseline_metrics['Precision']:.4f}",
     f"{hybrid_metrics['Precision']:.4f}",
     f"{hybrid_metrics['Precision']-baseline_metrics['Precision']:+.4f}"],
    ["Recall",
     f"{baseline_metrics['Recall']:.4f}",
     f"{hybrid_metrics['Recall']:.4f}",
     f"{hybrid_metrics['Recall']-baseline_metrics['Recall']:+.4f}"],
    ["F1 Score",
     f"{baseline_metrics['F1_Score']:.4f}",
     f"{hybrid_metrics['F1_Score']:.4f}",
     f"{hybrid_metrics['F1_Score']-baseline_metrics['F1_Score']:+.4f}"],
    ["ROC-AUC",
     f"{baseline_metrics['ROC_AUC']:.4f}",
     f"{hybrid_metrics['ROC_AUC']:.4f}",
     f"{hybrid_metrics['ROC_AUC']-baseline_metrics['ROC_AUC']:+.4f}"],
    ["FPR ↓",
     f"{baseline_metrics['FPR']:.4f}",
     f"{hybrid_metrics['FPR']:.4f}",
     f"{baseline_metrics['FPR']-hybrid_metrics['FPR']:+.4f}  ✓"],
    ["False Positives",
     f"{int(baseline_metrics['FP'])}",
     f"{int(hybrid_metrics['FP'])}",
     f"{int(baseline_metrics['FP'])-int(hybrid_metrics['FP'])} fewer"],
]

tbl = ax4.table(cellText=table_data[1:], colLabels=table_data[0],
                cellLoc="center", loc="center", bbox=[0, 0, 1, 1])
tbl.auto_set_font_size(False)
tbl.set_fontsize(9)

# Style header row
for j in range(4):
    tbl[0, j].set_facecolor("#2c3e50")
    tbl[0, j].set_text_props(color="white", fontweight="bold")

# Highlight FPR row (row 6, 0-indexed)
for j in range(4):
    tbl[6, j].set_facecolor("#d5f5e3")

ax4.set_title("Summary Table", fontweight="bold", pad=10)

plt.suptitle("Step 10 — Full Model Comparison Dashboard\nBaseline vs Hybrid Random Forest",
             fontsize=15, fontweight="bold", y=1.01)

plt.savefig(os.path.join(COMPARE_OUT_DIR, "comparison_dashboard.png"),
            dpi=300, bbox_inches="tight")
plt.show()
print("    Saved → comparison_dashboard.png")

# =========================================================
# 8. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("STEP 10 COMPLETE — COMPARISON SUMMARY")
print("=" * 70)
print(f"\n  {'Metric':<20} {'Baseline':>12} {'Hybrid':>12} {'Change':>12}")
print(f"  {'-'*56}")
for m, label in zip(metrics_to_plot, labels):
    b_val = comparison_df.iloc[0][m]
    h_val = comparison_df.iloc[1][m]
    print(f"  {label:<20} {b_val:>12.4f} {h_val:>12.4f} {h_val-b_val:>+12.4f}")

b_fpr = baseline_metrics["FPR"]
h_fpr = hybrid_metrics["FPR"]
print(f"  {'FPR (lower=better)':<20} {b_fpr:>12.4f} {h_fpr:>12.4f} {b_fpr-h_fpr:>+12.4f}")
print(f"  {'False Positives':<20} {int(baseline_metrics['FP']):>12} {int(hybrid_metrics['FP']):>12}")

print(f"\n  Key finding: Hybrid model reduced FPR by "
      f"{(b_fpr - h_fpr) / b_fpr * 100:.0f}% compared to baseline.")
print(f"\n  Outputs saved to: {COMPARE_OUT_DIR}")
print("=" * 70)
