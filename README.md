# Malicious URL Detection using Explainable Hybrid Machine Learning

## Overview
This project implements a hybrid machine learning system for detecting malicious URLs.
It compares a baseline model (URL-only features) with a hybrid model that integrates:

- URL structural features
- Webpage content features
- Behavioural features

The system also includes explainability using SHAP and external validation.

## Project Structure
- 01_preprocessing.py → Data cleaning, feature engineering, scaling
- 02_baseline_model.py → Baseline Random Forest (URL-only)
- 03_hybrid_model.py → Hybrid Random Forest (URL + Content + Behavioural)
- 04_model_comparison.py → Performance comparison
- 05_feature_importance.py → Feature importance analysis
- 06_shap_analysis.py → SHAP explainability (global + local)
- 07_external_validation.py → External dataset validation
- 07b_external_lexical_validation.py → Lexical feature validation

## Workflow
1. Run preprocessing
2. Train baseline model
3. Train hybrid model
4. Compare results
5. Analyse features
6. Apply SHAP explainability
7. Validate externally

## Requirements
Install dependencies using:
pip install -r requirements.txt

## Notes
- Update file paths before running
- Dataset and outputs are not included

## Author
MSc Cyber Security Dissertation Project
