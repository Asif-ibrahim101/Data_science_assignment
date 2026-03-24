# Credit Risk Prediction Pipeline

This repository contains a full end-to-end machine learning pipeline for the Kaggle **Give Me Some Credit** dataset. The project investigates whether historical credit usage, delinquency patterns, income, and demographic variables can predict severe financial distress within two years.

## Project Overview

The pipeline performs:

- data loading and initial inspection
- missing value analysis and median imputation
- outlier treatment using winsorization
- exploratory data analysis with 15 saved figures
- model training with Logistic Regression, Random Forest, and XGBoost
- evaluation using train/test AUC, 5-fold cross-validation, ROC curves, confusion matrices, and precision-recall curves
- feature importance analysis using XGBoost and SHAP
- a fairness-oriented age group performance review

## Repository Structure

```text
.
├── pipeline.py
├── requirements.txt
├── .gitignore
├── data/
│   └── cs-training.csv   # add manually
└── outputs/              # generated when the pipeline runs
```

## Dataset

This project uses the Kaggle dataset **Give Me Some Credit**:

- Source: [https://www.kaggle.com/c/GiveMeSomeCredit](https://www.kaggle.com/c/GiveMeSomeCredit)
- Expected file: `cs-training.csv`

The dataset is not committed to this repository. Download it from Kaggle and place it in `data/cs-training.csv`, or pass a custom path with `--data-path`.

## Setup

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Default run:

```bash
python pipeline.py
```

Run with custom dataset and output locations:

```bash
python pipeline.py --data-path /path/to/cs-training.csv --output-dir /path/to/outputs
```

## Outputs

The script writes visualizations into `outputs/`, including:

- target distribution
- missing value chart
- outlier plots before cleaning
- post-cleaning feature distributions
- correlation heatmap
- model ROC comparison
- cross-validation comparison
- XGBoost confusion matrix
- model comparison chart
- feature importance and SHAP plots
- fairness analysis by age group
- precision-recall curves

It also prints model metrics and summary tables to the terminal.

## Models Used

- Logistic Regression with class balancing and standardized inputs
- Random Forest with balanced class weights
- XGBoost with imbalance-aware `scale_pos_weight`

## Notes

- The original assignment script used hard-coded local paths. This repo version makes the dataset and output paths configurable so the project can run on any machine.
- SHAP generation can take noticeably longer than the earlier pipeline stages.
- The pipeline assumes the Kaggle training file format and column names remain unchanged.

## Author

Asif Ibrahim
