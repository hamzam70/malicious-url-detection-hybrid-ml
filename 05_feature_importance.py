import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# 0. CONFIGURATION
# =========================================================

OUTPUT_DIR  = r"C:\Users\Hamzam\Desktop\dissertaion\New folder\New folder\phiusiil_outputs"
FI_OUT_DIR  = os.path.join(OUTPUT_DIR, "step11_feature_importance")

os.makedirs(FI_OUT_DIR, exist_ok=True)

# =========================================================
# 1. FEATURE NAMES (must match preprocessing script)
# =========================================================

baseline_features = [
    "URLLength", "DomainLength", "TLDLength", "NoOfSubDomain",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL",
    "DegitRatioInURL", "NoOfEqualsInURL", "NoOfQMarkInURL",
    "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL", "IsHTTPS", "IsDomainIP",
    "HasObfuscation", "NoOfObfuscatedChar", "ObfuscationRatio",
    "URLSimilarityIndex", "CharContinuationRate",
    "TLDLegitimateProb", "URLCharProb"
]

hybrid_features = baseline_features + [
    "LineOfCode", "LargestLineLength", "HasTitle",
    "DomainTitleMatchScore", "URLTitleMatchScore", "HasDescription",
    "HasFavicon", "HasCopyrightInfo", "NoOfPopup", "NoOfiFrame",
    "HasExternalFormSubmit", "HasSubmitButton", "HasHiddenFields",
    "HasPasswordField", "NoOfURLRedirect", "NoOfSelfRedirect",
    "IsResponsive", "HasSocialNet", "Robots", "NoOfImage",
    "NoOfCSS", "NoOfJS", "NoOfSelfRef", "NoOfEmptyRef",
    "NoOfExternalRef", "Bank", "Pay", "Crypto"
]

# Feature category labels for hybrid (used in colour coding)
url_features  = set(baseline_features)
content_features = {
    "LineOfCode", "LargestLineLength", "HasTitle",
    "DomainTitleMatchScore", "URLTitleMatchScore", "HasDescription",
    "HasFavicon", "HasCopyrightInfo", "NoOfPopup", "NoOfiFrame",
    "HasExternalFormSubmit", "HasSubmitButton", "HasHiddenFields",
    "HasPasswordField", "NoOfImage", "NoOfCSS", "NoOfJS",
    "NoOfSelfRef", "NoOfEmptyRef", "NoOfExternalRef", "Bank", "Pay", "Crypto"
}
behavioral_features = {
    "NoOfURLRedirect", "NoOfSelfRedirect", "IsResponsive",
    "HasSocialNet", "Robots"
}

# =========================================================
# 2. LOAD TRAINED MODELS
# =========================================================

print("=" * 70)
print("STEP 11: FEATURE IMPORTANCE")
print("=" * 70)

print("\n[1] Loading trained models ...")

baseline_model = joblib.load(
    os.path.join(OUTPUT_DIR, "step8_baseline_model", "baseline_rf_model.pkl"))
hybrid_model   = joblib.load(
    os.path.join(OUTPUT_DIR, "step9_hybrid_model",   "hybrid_rf_model.pkl"))

print("    Baseline model loaded.")
print("    Hybrid   model loaded.")

# =========================================================
# 3. EXTRACT IMPORTANCES
# =========================================================

print("\n[2] Extracting feature importances ...")

# Baseline
b_importances = baseline_model.feature_importances_
b_fi_df = pd.DataFrame({
    "Feature":    baseline_features,
    "Importance": b_importances,
    "Category":   "URL Structure"
}).sort_values("Importance", ascending=False).reset_index(drop=True)
b_fi_df["Rank"] = b_fi_df.index + 1

# Hybrid
h_importances = hybrid_model.feature_importances_
h_categories  = []
for f in hybrid_features:
    if f in url_features:
        h_categories.append("URL Structure")
    elif f in content_features:
        h_categories.append("Webpage Content")
    else:
        h_categories.append("Behavioral")

h_fi_df = pd.DataFrame({
    "Feature":    hybrid_features,
    "Importance": h_importances,
    "Category":   h_categories
}).sort_values("Importance", ascending=False).reset_index(drop=True)
h_fi_df["Rank"] = h_fi_df.index + 1

print(f"    Baseline: top feature = '{b_fi_df.iloc[0]['Feature']}' "
      f"({b_fi_df.iloc[0]['Importance']:.4f})")
print(f"    Hybrid:   top feature = '{h_fi_df.iloc[0]['Feature']}' "
      f"({h_fi_df.iloc[0]['Importance']:.4f})")

# Save full tables
b_fi_df.to_csv(os.path.join(FI_OUT_DIR, "baseline_feature_importance.csv"), index=False)
h_fi_df.to_csv(os.path.join(FI_OUT_DIR, "hybrid_feature_importance.csv"),   index=False)
print("    Saved → baseline_feature_importance.csv")
print("    Saved → hybrid_feature_importance.csv")

# =========================================================
# 4. BASELINE — TOP 15 FEATURE IMPORTANCE BAR CHART
# =========================================================

print("\n[3] Plotting baseline top-15 feature importance ...")

top15_b = b_fi_df.head(15)

plt.figure(figsize=(10, 6))
bars = plt.barh(top15_b["Feature"][::-1],
                top15_b["Importance"][::-1],
                color="#4C72B0", edgecolor="white")
plt.xlabel("Feature Importance (Mean Decrease in Impurity)", fontsize=11)
plt.title("Baseline Model — Top 15 Feature Importances\n"
          "(Random Forest, URL-only features)", fontsize=13, fontweight="bold")
for bar, val in zip(bars, top15_b["Importance"][::-1]):
    plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
             f"{val:.4f}", va="center", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(FI_OUT_DIR, "baseline_feature_importance_top15.png"), dpi=300)
plt.show()
print("    Saved → baseline_feature_importance_top15.png")

# =========================================================
# 5. HYBRID — TOP 20 FEATURE IMPORTANCE (colour-coded by category)
# =========================================================

print("\n[4] Plotting hybrid top-20 feature importance (colour-coded) ...")

top20_h = h_fi_df.head(20)

category_colors = {
    "URL Structure":   "#4C72B0",
    "Webpage Content": "#2ca02c",
    "Behavioral":      "#d62728"
}
bar_colors = [category_colors[c] for c in top20_h["Category"][::-1]]

fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.barh(top20_h["Feature"][::-1],
               top20_h["Importance"][::-1],
               color=bar_colors, edgecolor="white")
ax.set_xlabel("Feature Importance (Mean Decrease in Impurity)", fontsize=11)
ax.set_title("Hybrid Model — Top 20 Feature Importances\n"
             "(Random Forest, URL + Content + Behavioral features)",
             fontsize=13, fontweight="bold")

for bar, val in zip(bars, top20_h["Importance"][::-1]):
    ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", fontsize=8)

# Legend
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=c, label=cat)
                   for cat, c in category_colors.items()]
ax.legend(handles=legend_elements, loc="lower right", fontsize=10,
          title="Feature Category", title_fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(FI_OUT_DIR, "hybrid_feature_importance_top20.png"), dpi=300)
plt.show()
print("    Saved → hybrid_feature_importance_top20.png")

# =========================================================
# 6. HYBRID — IMPORTANCE BY CATEGORY (grouped summary)
# =========================================================

print("\n[5] Plotting importance by feature category ...")

category_summary = h_fi_df.groupby("Category")["Importance"].sum().reset_index()
category_summary = category_summary.sort_values("Importance", ascending=False)
category_summary["Percentage"] = (
    category_summary["Importance"] / category_summary["Importance"].sum() * 100
)

print("\n    Feature Category Importance Summary:")
print(category_summary.to_string(index=False))

cat_colors = [category_colors[c] for c in category_summary["Category"]]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Bar chart
bars = axes[0].bar(category_summary["Category"],
                   category_summary["Importance"],
                   color=cat_colors, edgecolor="white", width=0.5)
axes[0].set_ylabel("Total Feature Importance", fontsize=11)
axes[0].set_title("Total Importance by Feature Category", fontweight="bold")
for bar, val in zip(bars, category_summary["Importance"]):
    axes[0].text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.002,
                 f"{val:.4f}", ha="center", va="bottom", fontsize=10)

# Pie chart
axes[1].pie(
    category_summary["Importance"],
    labels=[f"{c}\n({p:.1f}%)"
            for c, p in zip(category_summary["Category"],
                            category_summary["Percentage"])],
    colors=cat_colors,
    autopct="%1.1f%%",
    startangle=140,
    textprops={"fontsize": 10}
)
axes[1].set_title("Feature Category Importance Share (%)", fontweight="bold")

plt.suptitle("Hybrid Model — Feature Importance by Category",
             fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(FI_OUT_DIR, "hybrid_importance_by_category.png"),
            dpi=300, bbox_inches="tight")
plt.show()
print("    Saved → hybrid_importance_by_category.png")

# =========================================================
# 7. BASELINE vs HYBRID — COMMON FEATURES COMPARISON
# =========================================================

print("\n[6] Comparing shared URL features: Baseline vs Hybrid ...")

# Importances for the same 22 URL features in both models
h_url_fi = h_fi_df[h_fi_df["Category"] == "URL Structure"].set_index("Feature")

common_df = pd.DataFrame({
    "Feature":    b_fi_df["Feature"],
    "Baseline":   b_fi_df["Importance"].values,
    "Hybrid":     [h_url_fi.loc[f, "Importance"]
                   if f in h_url_fi.index else 0
                   for f in b_fi_df["Feature"]]
}).sort_values("Baseline", ascending=False).head(15)

x     = np.arange(len(common_df))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(x - width/2, common_df["Baseline"], width,
       label="Baseline RF (URL-only)",            color="#4C72B0")
ax.bar(x + width/2, common_df["Hybrid"],   width,
       label="Hybrid RF (URL+Content+Behavioral)", color="#2ca02c")
ax.set_xticks(x)
ax.set_xticklabels(common_df["Feature"], rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Feature Importance", fontsize=11)
ax.set_title("URL Feature Importances: Baseline vs Hybrid\n"
             "(How the same features rank differently across models)",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(FI_OUT_DIR, "url_features_baseline_vs_hybrid.png"), dpi=300)
plt.show()
print("    Saved → url_features_baseline_vs_hybrid.png")

# =========================================================
# 8. PRINT TOP 10 FEATURES — BOTH MODELS
# =========================================================

print("\n" + "=" * 70)
print("STEP 11 COMPLETE — FEATURE IMPORTANCE SUMMARY")
print("=" * 70)

print("\n  TOP 10 — BASELINE MODEL (URL-only):")
print(f"  {'Rank':<6} {'Feature':<30} {'Importance':>12}")
print(f"  {'-'*50}")
for _, row in b_fi_df.head(10).iterrows():
    print(f"  {int(row['Rank']):<6} {row['Feature']:<30} {row['Importance']:>12.4f}")

print("\n  TOP 10 — HYBRID MODEL (URL + Content + Behavioral):")
print(f"  {'Rank':<6} {'Feature':<30} {'Category':<20} {'Importance':>12}")
print(f"  {'-'*70}")
for _, row in h_fi_df.head(10).iterrows():
    print(f"  {int(row['Rank']):<6} {row['Feature']:<30} "
          f"{row['Category']:<20} {row['Importance']:>12.4f}")

print(f"\n  Outputs saved to: {FI_OUT_DIR}")
print("=" * 70)
print("\nNext → Run step12_shap.py")