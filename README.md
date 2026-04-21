# Malicious URL Detection using Explainable Hybrid Machine Learning

## Overview
This repository contains the implementation for an MSc Cyber Security dissertation on malicious URL detection using an explainable hybrid machine learning approach.

The project compares two models:

- **Baseline model:** uses URL-only structural features
- **Hybrid model:** combines URL structural, webpage content, and behavioural features

The aim is to test whether adding content and behavioural information improves detection performance and reduces false positives compared with a traditional URL-only approach.

## Research Objective
To develop and evaluate an explainable hybrid machine learning framework for malicious URL detection, and to compare its performance against a baseline URL-only model.

## Methodology
The workflow consists of the following stages:

1. **Preprocessing**
   - Load the PhiUSIIL phishing URL dataset
   - remove duplicate URLs
   - define baseline and hybrid feature sets
   - split data into training and testing sets
   - apply feature scaling

2. **Baseline Model**
   - Train a constrained Random Forest classifier using URL-only features
   - evaluate using Accuracy, Precision, Recall, F1-score, ROC-AUC, and False Positive Rate

3. **Hybrid Model**
   - Train a constrained Random Forest classifier using URL, content, and behavioural features
   - compare against the baseline model using the same evaluation metrics

4. **Model Comparison**
   - generate comparison tables
   - plot ROC curves
   - compare confusion matrices
   - analyse false positive reduction

5. **Interpretability**
   - compute feature importance
   - apply SHAP for global and local explanations

6. **External Validation**
   - test generalisation on an external validation workflow

## Project Structure
- `01_preprocessing.py` — data cleaning, feature engineering, train-test split, and scaling
- `02_baseline_model.py` — baseline Random Forest using URL-only features
- `03_hybrid_model.py` — hybrid Random Forest using URL, content, and behavioural features
- `04_model_comparison.py` — performance comparison between baseline and hybrid models
- `05_feature_importance.py` — feature importance analysis
- `06_shap_analysis.py` — SHAP explainability analysis
- `07_external_validation.py` — external validation workflow
- `07b_external_lexical_validation.py` — lexical validation workflow

## Key Findings
- The hybrid model was designed to improve malicious URL detection beyond URL-only analysis.
- The project focuses especially on reducing **false positives**, which is important in real-world security systems.
- Explainability was included through **SHAP**, so model decisions can be interpreted rather than treated as a black box.
- External validation was included to strengthen the credibility of the approach.

## Requirements
Install dependencies using:

```bash
pip install -r requirements.txt
