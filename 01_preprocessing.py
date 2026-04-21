import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# =========================================================
# 0. CONFIGURATION
# =========================================================

DATA_PATH = r"C:\Users\Hamzam\Desktop\dissertaion\New folder\New folder\PhiUSIIL_Phishing_URL_Dataset.csv"
OUTPUT_DIR = r"C:\Users\Hamzam\Desktop\dissertaion\New folder\New folder\phiusiil_outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================================================
# 1. LOAD DATASET
# =========================================================

print("=" * 70)
print("STEP 1: LOAD DATASET")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
original_shape = df.shape

print(f"Dataset loaded successfully.")
print(f"Original dataset shape: {original_shape}")
print("\nColumn names:")
print(df.columns.tolist())

# Save column names to CSV for report/reference
pd.DataFrame({"Column_Names": df.columns.tolist()}).to_csv(
    os.path.join(OUTPUT_DIR, "phiusiil_column_names.csv"),
    index=False
)

# =========================================================
# 2. BASIC INSPECTION
# =========================================================

print("\n" + "=" * 70)
print("STEP 2: BASIC INSPECTION")
print("=" * 70)

print("\nData types:")
print(df.dtypes)

print("\nFirst 5 rows:")
print(df.head())

missing_per_column = df.isnull().sum()
total_missing = missing_per_column.sum()

print("\nMissing values per column:")
print(missing_per_column)
print(f"\nTotal missing values: {total_missing}")

# Save missing values report
missing_per_column.to_csv(
    os.path.join(OUTPUT_DIR, "phiusiil_missing_values_report.csv"),
    header=["Missing_Count"]
)

# =========================================================
# 3. CLASS DISTRIBUTION
# =========================================================

print("\n" + "=" * 70)
print("STEP 3: CLASS DISTRIBUTION")
print("=" * 70)

label_counts_before = df["label"].value_counts().sort_index()
print(label_counts_before)

total_rows_before = len(df)
benign_before = label_counts_before.get(0, 0)
malicious_before = label_counts_before.get(1, 0)

print(f"\nBenign (0): {benign_before} ({benign_before / total_rows_before:.2%})")
print(f"Malicious (1): {malicious_before} ({malicious_before / total_rows_before:.2%})")

# Plot class distribution before deduplication
plt.figure(figsize=(8, 5))
label_counts_before.plot(kind="bar")
plt.title("Class Distribution Before URL Deduplication")
plt.xlabel("Class Label (0 = Benign, 1 = Malicious)")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution_before_dedup.png"), dpi=300)
plt.show()

# =========================================================
# 4. DUPLICATE CHECK
# =========================================================

print("\n" + "=" * 70)
print("STEP 4: DUPLICATE CHECK")
print("=" * 70)

exact_duplicate_rows = df.duplicated().sum()
duplicate_urls = df["URL"].duplicated().sum()

print(f"Exact duplicate rows: {exact_duplicate_rows}")
print(f"Duplicate URLs: {duplicate_urls}")
print(f"Total missing values: {total_missing}")

if duplicate_urls > 0:
    duplicate_url_examples = df[df["URL"].duplicated(keep=False)].sort_values("URL")
    print("\nSample duplicate URLs:")
    print(duplicate_url_examples[["URL", "label"]].head(20))

    duplicate_url_examples[["URL", "label"]].head(100).to_csv(
        os.path.join(OUTPUT_DIR, "duplicate_url_examples.csv"),
        index=False
    )

# =========================================================
# 5. REMOVE DUPLICATE URLS
# =========================================================

print("\n" + "=" * 70)
print("STEP 5: REMOVE DUPLICATE URLS")
print("=" * 70)

df = df.drop_duplicates(subset="URL").reset_index(drop=True)
deduplicated_shape = df.shape

print(f"Dataset shape after URL deduplication: {deduplicated_shape}")

label_counts_after = df["label"].value_counts().sort_index()
print("\nLabel distribution after URL deduplication:")
print(label_counts_after)

# Plot class distribution after deduplication
plt.figure(figsize=(8, 5))
label_counts_after.plot(kind="bar")
plt.title("Class Distribution After URL Deduplication")
plt.xlabel("Class Label (0 = Benign, 1 = Malicious)")
plt.ylabel("Count")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "class_distribution_after_dedup.png"), dpi=300)
plt.show()

# Save cleaned dataset
df.to_csv(os.path.join(OUTPUT_DIR, "phiusiil_deduplicated.csv"), index=False)

# =========================================================
# 6. REMOVE NON-FEATURE COLUMNS
# =========================================================

print("\n" + "=" * 70)
print("STEP 6: REMOVE NON-FEATURE COLUMNS")
print("=" * 70)

drop_cols = ["FILENAME", "URL", "Domain", "TLD", "Title"]
df_model = df.drop(columns=drop_cols)

print(f"Modeling dataset shape: {df_model.shape}")
print("\nRemaining columns:")
print(df_model.columns.tolist())

# Save modeling dataset
df_model.to_csv(os.path.join(OUTPUT_DIR, "phiusiil_model_dataset.csv"), index=False)

# =========================================================
# 7. DEFINE FEATURE SETS
# =========================================================

print("\n" + "=" * 70)
print("STEP 7: DEFINE FEATURE SETS")
print("=" * 70)

baseline_features = [
    "URLLength",
    "DomainLength",
    "TLDLength",
    "NoOfSubDomain",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
    "IsDomainIP",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "URLSimilarityIndex",
    "CharContinuationRate",
    "TLDLegitimateProb",
    "URLCharProb"
]

hybrid_features = baseline_features + [
    "LineOfCode",
    "LargestLineLength",
    "HasTitle",
    "DomainTitleMatchScore",
    "URLTitleMatchScore",
    "HasDescription",
    "HasFavicon",
    "HasCopyrightInfo",
    "NoOfPopup",
    "NoOfiFrame",
    "HasExternalFormSubmit",
    "HasSubmitButton",
    "HasHiddenFields",
    "HasPasswordField",
    "NoOfURLRedirect",
    "NoOfSelfRedirect",
    "IsResponsive",
    "HasSocialNet",
    "Robots",
    "NoOfImage",
    "NoOfCSS",
    "NoOfJS",
    "NoOfSelfRef",
    "NoOfEmptyRef",
    "NoOfExternalRef",
    "Bank",
    "Pay",
    "Crypto"
]

target = "label"

print(f"Baseline feature count: {len(baseline_features)}")
print(f"Hybrid feature count: {len(hybrid_features)}")
print(f"Target column: {target}")

# Save feature lists
pd.DataFrame({"Baseline_Features": baseline_features}).to_csv(
    os.path.join(OUTPUT_DIR, "baseline_features.csv"),
    index=False
)

pd.DataFrame({"Hybrid_Features": hybrid_features}).to_csv(
    os.path.join(OUTPUT_DIR, "hybrid_features.csv"),
    index=False
)

# =========================================================
# 8. CREATE X AND y
# =========================================================

print("\n" + "=" * 70)
print("STEP 8: CREATE FEATURE MATRICES")
print("=" * 70)

X_baseline = df_model[baseline_features]
X_hybrid = df_model[hybrid_features]
y = df_model[target]

print(f"Baseline feature matrix shape: {X_baseline.shape}")
print(f"Hybrid feature matrix shape: {X_hybrid.shape}")
print(f"Target vector shape: {y.shape}")

# =========================================================
# 9. TRAIN-TEST SPLIT
# =========================================================

print("\n" + "=" * 70)
print("STEP 9: TRAIN-TEST SPLIT")
print("=" * 70)

Xb_train, Xb_test, y_train, y_test = train_test_split(
    X_baseline,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

Xh_train, Xh_test, _, _ = train_test_split(
    X_hybrid,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Baseline training shape: {Xb_train.shape}")
print(f"Baseline testing shape: {Xb_test.shape}")
print(f"Hybrid training shape: {Xh_train.shape}")
print(f"Hybrid testing shape: {Xh_test.shape}")

print("\nTraining label distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting label distribution:")
print(y_test.value_counts().sort_index())

# =========================================================
# 10. FEATURE SCALING
# =========================================================

print("\n" + "=" * 70)
print("STEP 10: FEATURE SCALING")
print("=" * 70)

scaler_b = StandardScaler()
Xb_train_scaled = scaler_b.fit_transform(Xb_train)
Xb_test_scaled = scaler_b.transform(Xb_test)

scaler_h = StandardScaler()
Xh_train_scaled = scaler_h.fit_transform(Xh_train)
Xh_test_scaled = scaler_h.transform(Xh_test)

print(f"Scaled baseline train shape: {Xb_train_scaled.shape}")
print(f"Scaled baseline test shape: {Xb_test_scaled.shape}")
print(f"Scaled hybrid train shape: {Xh_train_scaled.shape}")
print(f"Scaled hybrid test shape: {Xh_test_scaled.shape}")

# =========================================================
# 11. SAVE PROCESSED OUTPUTS
# =========================================================

print("\n" + "=" * 70)
print("STEP 11: SAVE PROCESSED FILES")
print("=" * 70)

joblib.dump(Xb_train_scaled, os.path.join(OUTPUT_DIR, "Xb_train_scaled.pkl"))
joblib.dump(Xb_test_scaled, os.path.join(OUTPUT_DIR, "Xb_test_scaled.pkl"))
joblib.dump(Xh_train_scaled, os.path.join(OUTPUT_DIR, "Xh_train_scaled.pkl"))
joblib.dump(Xh_test_scaled, os.path.join(OUTPUT_DIR, "Xh_test_scaled.pkl"))
joblib.dump(y_train, os.path.join(OUTPUT_DIR, "y_train.pkl"))
joblib.dump(y_test, os.path.join(OUTPUT_DIR, "y_test.pkl"))
joblib.dump(scaler_b, os.path.join(OUTPUT_DIR, "scaler_baseline.pkl"))
joblib.dump(scaler_h, os.path.join(OUTPUT_DIR, "scaler_hybrid.pkl"))

print("Processed arrays and scalers saved successfully.")

# =========================================================
# 12. FINAL SUMMARY TABLE
# =========================================================

print("\n" + "=" * 70)
print("STEP 12: FINAL SUMMARY")
print("=" * 70)

summary_table = pd.DataFrame({
    "Stage": [
        "Original dataset",
        "After URL deduplication",
        "Modeling dataset",
        "Baseline features",
        "Hybrid features",
        "Baseline train set",
        "Baseline test set",
        "Hybrid train set",
        "Hybrid test set"
    ],
    "Shape / Count": [
        str(original_shape),
        str(deduplicated_shape),
        str(df_model.shape),
        len(baseline_features),
        len(hybrid_features),
        str(Xb_train.shape),
        str(Xb_test.shape),
        str(Xh_train.shape),
        str(Xh_test.shape)
    ]
})

print(summary_table.to_string(index=False))

summary_table.to_csv(
    os.path.join(OUTPUT_DIR, "preprocessing_summary_table.csv"),
    index=False
)

print("\nAll preprocessing outputs saved to:")
print(OUTPUT_DIR)