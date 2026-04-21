import os
import re
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from urllib.parse import urlparse
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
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

BASE_DIR = r"C:\Users\Hamzam\Desktop\dissertaion\New folder\New folder"
OUTPUT_DIR = os.path.join(BASE_DIR, "phiusiil_outputs", "step13_external_validation")

DATA_PATH = os.path.join(OUTPUT_DIR, "external_validation_dataset.csv")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "external_lexical_model_results")

os.makedirs(RESULTS_DIR, exist_ok=True)

# =========================================================
# 1. LOAD DATA
# =========================================================

print("=" * 70)
print("STEP 13C: EXTERNAL LEXICAL VALIDATION")
print("=" * 70)

print("\n[1] Loading external validation dataset ...")
df = pd.read_csv(DATA_PATH)

print(f"    Dataset shape: {df.shape}")
print("\n    Label distribution:")
print(df["label"].value_counts())

# =========================================================
# 2. FEATURE ENGINEERING FROM RAW URL
# =========================================================

print("\n[2] Extracting lexical URL features ...")

def safe_domain(url):
    try:
        return urlparse(url).netloc.lower()
    except:
        return ""

def safe_path(url):
    try:
        return urlparse(url).path
    except:
        return ""

def has_https(url):
    try:
        return 1 if urlparse(url).scheme.lower() == "https" else 0
    except:
        return 0

def count_digits(s):
    return sum(c.isdigit() for c in str(s))

def count_letters(s):
    return sum(c.isalpha() for c in str(s))

def count_special_chars(s):
    return len(re.findall(r"[^A-Za-z0-9]", str(s)))

def count_subdomains(domain):
    parts = str(domain).split(".")
    return max(len(parts) - 2, 0) if len(parts) >= 2 else 0

def is_ip(domain):
    return 1 if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", str(domain)) else 0

def has_obfuscation(url):
    url = str(url).lower()
    patterns = ["%", "@", "//", "\\\\", "0x"]
    return 1 if any(p in url for p in patterns) else 0

feature_df = pd.DataFrame()
feature_df["URL"] = df["URL"]
feature_df["label"] = df["label"]

feature_df["Domain"] = feature_df["URL"].apply(safe_domain)
feature_df["Path"] = feature_df["URL"].apply(safe_path)

feature_df["URLLength"] = feature_df["URL"].astype(str).apply(len)
feature_df["DomainLength"] = feature_df["Domain"].astype(str).apply(len)
feature_df["PathLength"] = feature_df["Path"].astype(str).apply(len)
feature_df["NoOfSubDomain"] = feature_df["Domain"].apply(count_subdomains)
feature_df["IsHTTPS"] = feature_df["URL"].apply(has_https)
feature_df["IsDomainIP"] = feature_df["Domain"].apply(is_ip)

feature_df["NoOfDigitsInURL"] = feature_df["URL"].apply(count_digits)
feature_df["NoOfLettersInURL"] = feature_df["URL"].apply(count_letters)
feature_df["NoOfSpecialCharsInURL"] = feature_df["URL"].apply(count_special_chars)

feature_df["DigitRatioInURL"] = feature_df["NoOfDigitsInURL"] / feature_df["URLLength"].replace(0, 1)
feature_df["LetterRatioInURL"] = feature_df["NoOfLettersInURL"] / feature_df["URLLength"].replace(0, 1)
feature_df["SpecialCharRatioInURL"] = feature_df["NoOfSpecialCharsInURL"] / feature_df["URLLength"].replace(0, 1)

feature_df["NoOfEqualsInURL"] = feature_df["URL"].astype(str).str.count("=")
feature_df["NoOfQMarkInURL"] = feature_df["URL"].astype(str).str.count(r"\?")
feature_df["NoOfAmpersandInURL"] = feature_df["URL"].astype(str).str.count("&")
feature_df["NoOfSlashInURL"] = feature_df["URL"].astype(str).str.count("/")
feature_df["NoOfDotsInURL"] = feature_df["URL"].astype(str).str.count(r"\.")
feature_df["HasObfuscation"] = feature_df["URL"].apply(has_obfuscation)

feature_df["HasAtSymbol"] = feature_df["URL"].astype(str).str.contains("@", regex=False).astype(int)
feature_df["HasHyphenInDomain"] = feature_df["Domain"].astype(str).str.contains("-", regex=False).astype(int)

print(f"    Feature dataset shape: {feature_df.shape}")

# =========================================================
# 3. SELECT FEATURES
# =========================================================

print("\n[3] Preparing model features ...")

lexical_features = [
    "URLLength",
    "DomainLength",
    "PathLength",
    "NoOfSubDomain",
    "IsHTTPS",
    "IsDomainIP",
    "NoOfDigitsInURL",
    "NoOfLettersInURL",
    "NoOfSpecialCharsInURL",
    "DigitRatioInURL",
    "LetterRatioInURL",
    "SpecialCharRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfSlashInURL",
    "NoOfDotsInURL",
    "HasObfuscation",
    "HasAtSymbol",
    "HasHyphenInDomain"
]

X = feature_df[lexical_features]
y = feature_df["label"]

print(f"    Number of lexical features: {len(lexical_features)}")

# =========================================================
# 4. TRAIN TEST SPLIT
# =========================================================

print("\n[4] Splitting dataset ...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"    Train shape: {X_train.shape}")
print(f"    Test shape : {X_test.shape}")

# =========================================================
# 5. SCALING
# =========================================================

print("\n[5] Scaling features ...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, os.path.join(RESULTS_DIR, "external_scaler.pkl"))

# =========================================================
# 6. TRAIN MODEL
# =========================================================

print("\n[6] Training external lexical Random Forest ...")

model = RandomForestClassifier(
    n_estimators=200,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)

joblib.dump(model, os.path.join(RESULTS_DIR, "external_lexical_rf_model.pkl"))
print("    Model trained and saved.")

# =========================================================
# 7. PREDICTIONS
# =========================================================

print("\n[7] Generating predictions ...")

y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

pred_df = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": y_pred,
    "Prob_Malicious": y_proba
})
pred_df.to_csv(os.path.join(RESULTS_DIR, "external_predictions.csv"), index=False)

# =========================================================
# 8. EVALUATION
# =========================================================

print("\n[8] Computing evaluation metrics ...")

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
fpr_score = fp / (fp + tn) if (fp + tn) > 0 else 0.0

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print(f"\n    {'Metric':<25} {'Score':>10}")
print(f"    {'-'*37}")
print(f"    {'Accuracy':<25} {accuracy:>10.4f}")
print(f"    {'Precision':<25} {precision:>10.4f}")
print(f"    {'Recall':<25} {recall:>10.4f}")
print(f"    {'F1 Score':<25} {f1:>10.4f}")
print(f"    {'ROC-AUC':<25} {roc_auc:>10.4f}")
print(f"    {'False Positive Rate':<25} {fpr_score:>10.4f}")

print(f"\n    Confusion Matrix → TP={tp}  FP={fp}  TN={tn}  FN={fn}")

report_text = classification_report(
    y_test, y_pred,
    target_names=["Benign (0)", "Malicious (1)"]
)
print("\n    Classification Report:")
print(report_text)

metrics_df = pd.DataFrame([{
    "Model": "Random Forest",
    "Feature_Set": "External Lexical Validation",
    "Num_Features": len(lexical_features),
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1_Score": f1,
    "ROC_AUC": roc_auc,
    "FPR": fpr_score,
    "TP": tp,
    "FP": fp,
    "TN": tn,
    "FN": fn
}])

metrics_df.to_csv(os.path.join(RESULTS_DIR, "external_validation_metrics.csv"), index=False)

with open(os.path.join(RESULTS_DIR, "external_validation_classification_report.txt"), "w") as f:
    f.write(report_text)

# =========================================================
# 9. CONFUSION MATRIX
# =========================================================

print("\n[9] Plotting confusion matrix ...")

fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign", "Malicious"])
disp.plot(cmap="Purples", ax=ax, colorbar=False)
ax.set_title("External Validation — Confusion Matrix\n(Random Forest, Lexical URL Features)")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "external_confusion_matrix.png"), dpi=300)
plt.show()

# =========================================================
# 10. ROC CURVE
# =========================================================

print("\n[10] Plotting ROC curve ...")

fpr_vals, tpr_vals, _ = roc_curve(y_test, y_proba)

plt.figure(figsize=(7, 5))
plt.plot(fpr_vals, tpr_vals, lw=2, label=f"External RF (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", lw=1, label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("External Validation — ROC Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "external_roc_curve.png"), dpi=300)
plt.show()

# =========================================================
# 11. FEATURE IMPORTANCE
# =========================================================

print("\n[11] Saving lexical feature importance ...")

importance_df = pd.DataFrame({
    "Feature": lexical_features,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False).reset_index(drop=True)

importance_df.to_csv(os.path.join(RESULTS_DIR, "external_feature_importance.csv"), index=False)

top15 = importance_df.head(15).sort_values("Importance", ascending=True)

plt.figure(figsize=(10, 7))
plt.barh(top15["Feature"], top15["Importance"])
plt.xlabel("Feature Importance")
plt.title("External Validation — Top 15 Lexical Features")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "external_feature_importance_top15.png"), dpi=300)
plt.show()

# =========================================================
# 12. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("STEP 13C COMPLETE — EXTERNAL VALIDATION SUMMARY")
print("=" * 70)
print(f"  Model          : Random Forest")
print(f"  Feature Set    : External lexical URL features ({len(lexical_features)} features)")
print(f"  Accuracy       : {accuracy:.4f}")
print(f"  Precision      : {precision:.4f}")
print(f"  Recall         : {recall:.4f}")
print(f"  F1 Score       : {f1:.4f}")
print(f"  ROC-AUC        : {roc_auc:.4f}")
print(f"  FPR            : {fpr_score:.4f}")
print(f"\n  Outputs saved to: {RESULTS_DIR}")
print("=" * 70)