import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

# =========================================================
# 0. CONFIGURATION
# =========================================================

OUTPUT_DIR   = r"C:\Users\Hamzam\Desktop\dissertaion\New folder\New folder\phiusiil_outputs"
SHAP_OUT_DIR = os.path.join(OUTPUT_DIR, "step12_shap")

os.makedirs(SHAP_OUT_DIR, exist_ok=True)

SHAP_SAMPLE_SIZE = 500

# =========================================================
# 1. FEATURE NAMES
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

# =========================================================
# HELPER: extract class-1 SHAP values robustly
# =========================================================

def extract_class1_shap(shap_vals):
    """
    TreeExplainer can return SHAP values in several formats:
      - list of 2 arrays  → [class0_array, class1_array]
      - 3-D array         → shape (n_samples, n_features, n_classes)
      - 2-D array         → shape (n_samples, n_features)  [already class 1]
    This function always returns a 2-D (n_samples, n_features) array for class 1.
    """
    if isinstance(shap_vals, list):
        # list format: index 1 = malicious class
        sv = np.array(shap_vals[1])
    else:
        sv = np.array(shap_vals)

    if sv.ndim == 3:
        # shape (n_samples, n_features, n_classes) → take class 1
        sv = sv[:, :, 1]

    # Now must be 2-D
    assert sv.ndim == 2, f"Unexpected SHAP shape after extraction: {sv.shape}"
    return sv


def get_expected_value(explainer):
    """Return the scalar expected value for class 1."""
    ev = explainer.expected_value
    if isinstance(ev, (list, np.ndarray)):
        return float(ev[1])
    return float(ev)


# =========================================================
# 2. LOAD MODELS & DATA
# =========================================================

print("=" * 70)
print("STEP 12: SHAP EXPLAINABILITY")
print("=" * 70)

print("\n[1] Loading models and data ...")

baseline_model = joblib.load(
    os.path.join(OUTPUT_DIR, "step8_baseline_model", "baseline_rf_model.pkl"))
hybrid_model   = joblib.load(
    os.path.join(OUTPUT_DIR, "step9_hybrid_model",   "hybrid_rf_model.pkl"))

Xb_test = joblib.load(os.path.join(OUTPUT_DIR, "Xb_test_scaled.pkl"))
Xh_test = joblib.load(os.path.join(OUTPUT_DIR, "Xh_test_scaled.pkl"))
y_test  = joblib.load(os.path.join(OUTPUT_DIR, "y_test.pkl"))

Xb_test_df = pd.DataFrame(Xb_test, columns=baseline_features)
Xh_test_df = pd.DataFrame(Xh_test, columns=hybrid_features)

print(f"    Models and data loaded. Full test set: {len(Xb_test_df)} rows")

# Stratified sample
np.random.seed(42)
y_arr   = y_test.values
mal_idx = np.where(y_arr == 1)[0]
ben_idx = np.where(y_arr == 0)[0]
half    = SHAP_SAMPLE_SIZE // 2
sampled = np.concatenate([
    np.random.choice(mal_idx, half, replace=False),
    np.random.choice(ben_idx, half, replace=False)
])
np.random.shuffle(sampled)

Xb_sample = Xb_test_df.iloc[sampled].reset_index(drop=True)
Xh_sample = Xh_test_df.iloc[sampled].reset_index(drop=True)
y_sample  = y_arr[sampled]

print(f"    SHAP sample: {SHAP_SAMPLE_SIZE} rows "
      f"({half} malicious + {half} benign)")

# =========================================================
# 3. SHAP — BASELINE MODEL
# =========================================================

print("\n[2] Computing SHAP values — Baseline model ...")
print("    (May take 1–3 minutes) ...")

explainer_b    = shap.TreeExplainer(baseline_model)
shap_raw_b     = explainer_b.shap_values(Xb_sample)
sv_b           = extract_class1_shap(shap_raw_b)
expected_val_b = get_expected_value(explainer_b)

print(f"    Raw SHAP shape : {np.array(shap_raw_b).shape}")
print(f"    Extracted shape: {sv_b.shape}  (class 1 / Malicious)")

pd.DataFrame(sv_b, columns=baseline_features).to_csv(
    os.path.join(SHAP_OUT_DIR, "shap_values_baseline.csv"), index=False)
print("    Saved → shap_values_baseline.csv")

# --- 3a. Summary Bar ---
print("\n    Plotting baseline SHAP summary bar ...")
plt.figure(figsize=(9, 6))
shap.summary_plot(sv_b, Xb_sample, plot_type="bar",
                  feature_names=baseline_features,
                  max_display=15, show=False)
plt.title("Baseline Model — SHAP Feature Importance\n"
          "(Mean |SHAP Value|, URL-only features)",
          fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(SHAP_OUT_DIR, "shap_baseline_bar.png"),
            dpi=300, bbox_inches="tight")
plt.show()
print("    Saved → shap_baseline_bar.png")

# --- 3b. Beeswarm ---
print("    Plotting baseline SHAP beeswarm ...")
plt.figure(figsize=(10, 7))
shap.summary_plot(sv_b, Xb_sample, feature_names=baseline_features,
                  max_display=15, show=False)
plt.title("Baseline Model — SHAP Beeswarm Plot\n"
          "(Feature impact on malicious classification, URL-only)",
          fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(SHAP_OUT_DIR, "shap_baseline_beeswarm.png"),
            dpi=300, bbox_inches="tight")
plt.show()
print("    Saved → shap_baseline_beeswarm.png")

# =========================================================
# 4. SHAP — HYBRID MODEL
# =========================================================

print("\n[3] Computing SHAP values — Hybrid model ...")
print("    (May take 2–5 minutes) ...")

explainer_h    = shap.TreeExplainer(hybrid_model)
shap_raw_h     = explainer_h.shap_values(Xh_sample)
sv_h           = extract_class1_shap(shap_raw_h)
expected_val_h = get_expected_value(explainer_h)

print(f"    Raw SHAP shape : {np.array(shap_raw_h).shape}")
print(f"    Extracted shape: {sv_h.shape}  (class 1 / Malicious)")

pd.DataFrame(sv_h, columns=hybrid_features).to_csv(
    os.path.join(SHAP_OUT_DIR, "shap_values_hybrid.csv"), index=False)
print("    Saved → shap_values_hybrid.csv")

# --- 4a. Summary Bar ---
print("\n    Plotting hybrid SHAP summary bar ...")
plt.figure(figsize=(9, 7))
shap.summary_plot(sv_h, Xh_sample, plot_type="bar",
                  feature_names=hybrid_features,
                  max_display=20, show=False)
plt.title("Hybrid Model — SHAP Feature Importance\n"
          "(Mean |SHAP Value|, URL + Content + Behavioral)",
          fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(SHAP_OUT_DIR, "shap_hybrid_bar.png"),
            dpi=300, bbox_inches="tight")
plt.show()
print("    Saved → shap_hybrid_bar.png")

# --- 4b. Beeswarm ---
print("    Plotting hybrid SHAP beeswarm ...")
plt.figure(figsize=(10, 8))
shap.summary_plot(sv_h, Xh_sample, feature_names=hybrid_features,
                  max_display=20, show=False)
plt.title("Hybrid Model — SHAP Beeswarm Plot\n"
          "(Feature impact on malicious classification, URL+Content+Behavioral)",
          fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(SHAP_OUT_DIR, "shap_hybrid_beeswarm.png"),
            dpi=300, bbox_inches="tight")
plt.show()
print("    Saved → shap_hybrid_beeswarm.png")

# =========================================================
# 5. WATERFALL PLOTS — SINGLE PREDICTION EXPLANATIONS
# =========================================================

print("\n[4] Generating waterfall plots (single prediction explanations) ...")

mal_local_idx = int(np.where(y_sample == 1)[0][0])
ben_local_idx = int(np.where(y_sample == 0)[0][0])

cases = [
    ("Malicious", mal_local_idx, "Hybrid",   sv_h, Xh_sample, hybrid_features,   expected_val_h),
    ("Benign",    ben_local_idx, "Hybrid",   sv_h, Xh_sample, hybrid_features,   expected_val_h),
    ("Malicious", mal_local_idx, "Baseline", sv_b, Xb_sample, baseline_features, expected_val_b),
]

for label, idx, model_name, sv, Xsample, features, ev in cases:
    try:
        explanation = shap.Explanation(
            values        = sv[idx],
            base_values   = ev,
            data          = Xsample.iloc[idx].values,
            feature_names = features
        )
        plt.figure(figsize=(10, 6))
        shap.plots.waterfall(explanation, max_display=15, show=False)
        plt.title(f"{model_name} Model — SHAP Waterfall\n"
                  f"Single {label} URL Explanation",
                  fontsize=12, fontweight="bold")
        plt.tight_layout()
        fname = f"shap_{model_name.lower()}_waterfall_{label.lower()}.png"
        plt.savefig(os.path.join(SHAP_OUT_DIR, fname),
                    dpi=300, bbox_inches="tight")
        plt.show()
        print(f"    Saved → {fname}")
    except Exception as e:
        print(f"    Waterfall {model_name}/{label} skipped: {e}")

# =========================================================
# 6. MEAN |SHAP| SUMMARY TABLES
# =========================================================

print("\n[5] Building mean |SHAP| summary tables ...")

mean_shap_b = pd.DataFrame({
    "Feature":       baseline_features,
    "Mean_Abs_SHAP": np.abs(sv_b).mean(axis=0)
}).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
mean_shap_b["Rank"] = mean_shap_b.index + 1

mean_shap_h = pd.DataFrame({
    "Feature":       hybrid_features,
    "Mean_Abs_SHAP": np.abs(sv_h).mean(axis=0)
}).sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
mean_shap_h["Rank"] = mean_shap_h.index + 1

mean_shap_b.to_csv(os.path.join(SHAP_OUT_DIR, "shap_mean_abs_baseline.csv"), index=False)
mean_shap_h.to_csv(os.path.join(SHAP_OUT_DIR, "shap_mean_abs_hybrid.csv"),   index=False)

print("\n    TOP 10 SHAP — BASELINE:")
print(f"    {'Rank':<6} {'Feature':<30} {'Mean |SHAP|':>12}")
print(f"    {'-'*50}")
for _, row in mean_shap_b.head(10).iterrows():
    print(f"    {int(row['Rank']):<6} {row['Feature']:<30} {row['Mean_Abs_SHAP']:>12.4f}")

print("\n    TOP 10 SHAP — HYBRID:")
print(f"    {'Rank':<6} {'Feature':<30} {'Mean |SHAP|':>12}")
print(f"    {'-'*50}")
for _, row in mean_shap_h.head(10).iterrows():
    print(f"    {int(row['Rank']):<6} {row['Feature']:<30} {row['Mean_Abs_SHAP']:>12.4f}")

# =========================================================
# 7. SHAP URL FEATURES COMPARISON — BASELINE vs HYBRID
# =========================================================

print("\n[6] Plotting SHAP comparison: shared URL features ...")

h_shap_url = mean_shap_h[mean_shap_h["Feature"].isin(baseline_features)].set_index("Feature")
b_shap_url = mean_shap_b.set_index("Feature")

common_shap = pd.DataFrame({
    "Feature":  baseline_features,
    "Baseline": [b_shap_url.loc[f, "Mean_Abs_SHAP"] for f in baseline_features],
    "Hybrid":   [h_shap_url.loc[f, "Mean_Abs_SHAP"]
                 if f in h_shap_url.index else 0
                 for f in baseline_features]
}).sort_values("Baseline", ascending=False).head(15)

x     = np.arange(len(common_shap))
width = 0.35

fig, ax = plt.subplots(figsize=(13, 6))
ax.bar(x - width/2, common_shap["Baseline"], width,
       label="Baseline RF (URL-only)",            color="#4C72B0")
ax.bar(x + width/2, common_shap["Hybrid"],   width,
       label="Hybrid RF (URL+Content+Behavioral)", color="#2ca02c")
ax.set_xticks(x)
ax.set_xticklabels(common_shap["Feature"], rotation=45, ha="right", fontsize=9)
ax.set_ylabel("Mean |SHAP Value|", fontsize=11)
ax.set_title("SHAP: URL Feature Importance — Baseline vs Hybrid\n"
             "(How URL feature contributions shift when content/behavioral features are added)",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(SHAP_OUT_DIR, "shap_url_comparison_baseline_vs_hybrid.png"), dpi=300)
plt.show()
print("    Saved → shap_url_comparison_baseline_vs_hybrid.png")

# =========================================================
# 8. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("STEP 12 COMPLETE — SHAP EXPLAINABILITY SUMMARY")
print("=" * 70)
print(f"\n  SHAP sample size : {SHAP_SAMPLE_SIZE} ({half} malicious + {half} benign)")
print(f"\n  Baseline top SHAP feature : {mean_shap_b.iloc[0]['Feature']} "
      f"({mean_shap_b.iloc[0]['Mean_Abs_SHAP']:.4f})")
print(f"  Hybrid   top SHAP feature : {mean_shap_h.iloc[0]['Feature']} "
      f"({mean_shap_h.iloc[0]['Mean_Abs_SHAP']:.4f})")
print(f"\n  All outputs saved to: {SHAP_OUT_DIR}")
print("=" * 70)
print("\n🎉 ALL 12 STEPS COMPLETE — YOUR DISSERTATION IMPLEMENTATION IS DONE!")
print("\n  Output folders:")
for f in ["step8_baseline_model", "step9_hybrid_model",
          "step10_comparison", "step11_feature_importance", "step12_shap"]:
    print(f"    → phiusiil_outputs/{f}/")