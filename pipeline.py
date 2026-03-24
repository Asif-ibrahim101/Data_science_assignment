"""
Credit Risk Prediction Pipeline
Dataset: Give Me Some Credit (Kaggle, 2011)
Business Question: To what extent can historical credit usage and demographic
information predict the likelihood of severe financial distress?
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import warnings

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

plt.rcParams.update(
    {
        "figure.figsize": (10, 6),
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    }
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the credit risk prediction pipeline.")
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path("data/cs-training.csv"),
        help="Path to the Kaggle training dataset CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where plots will be written.",
    )
    return parser.parse_args()


def save_figure(output_dir: Path, filename: str) -> None:
    plt.tight_layout()
    plt.savefig(output_dir / filename, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    args = parse_args()
    data_path = args.data_path.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Download cs-training.csv and pass --data-path."
        )

    print("=" * 60)
    print("PHASE 1: DATA LOADING AND INITIAL EXPLORATION")
    print("=" * 60)

    df = pd.read_csv(data_path, index_col=0)
    print(f"\nDataset Shape: {df.shape}")
    print(f"Rows: {df.shape[0]:,}, Columns: {df.shape[1]}")
    print(f"\nColumn Names:\n{list(df.columns)}")
    print(f"\nData Types:\n{df.dtypes}")
    print(f"\nFirst 5 Rows:\n{df.head()}")

    print("\n--- Descriptive Statistics ---")
    print(df.describe().round(3))

    fig, ax = plt.subplots(figsize=(8, 6))
    counts = df["SeriousDlqin2yrs"].value_counts().sort_index()
    colors = ["#2E86AB", "#E74C3C"]
    ax.pie(
        counts.values,
        labels=["Repaid (Class 0)", "Defaulted (Class 1)"],
        autopct="%1.2f%%",
        colors=colors,
        startangle=90,
        explode=(0, 0.08),
        shadow=True,
        textprops={"fontsize": 13},
    )
    ax.set_title(
        "Distribution of Target Variable (SeriousDlqin2yrs)",
        fontsize=15,
        fontweight="bold",
    )
    save_figure(output_dir, "fig1_target_distribution.png")
    print(f"\nTarget Distribution:\n{counts}")
    print(f"Default Rate: {counts[1] / len(df) * 100:.2f}%")

    print("\n" + "=" * 60)
    print("PHASE 2: DATA CLEANING AND PRE-PROCESSING")
    print("=" * 60)

    missing = df.isnull().sum()
    missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
    missing_df = pd.DataFrame({"Count": missing, "Percentage": missing_pct})
    missing_df = missing_df[missing_df["Count"] > 0]
    print(f"\nMissing Values:\n{missing_df}")

    fig, ax = plt.subplots(figsize=(10, 6))
    all_missing_pct = (df.isnull().sum() / len(df) * 100).sort_values(ascending=False)
    bars = ax.bar(
        range(len(all_missing_pct)),
        all_missing_pct.values,
        color="#2E86AB",
        edgecolor="black",
    )
    ax.set_xticks(range(len(all_missing_pct)))
    ax.set_xticklabels(all_missing_pct.index, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Missing Data (%)")
    ax.set_title("Percentage of Missing Values by Feature", fontsize=15, fontweight="bold")
    for bar, val in zip(bars, all_missing_pct.values):
        if val > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.3,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
            )
    save_figure(output_dir, "fig2_missing_values.png")

    print("\n--- Outlier Detection (Before Cleaning) ---")
    print(
        "RevolvingUtilization max: "
        f"{df['RevolvingUtilizationOfUnsecuredLines'].max():,.2f}"
    )
    print(
        "RevolvingUtilization 99th percentile: "
        f"{df['RevolvingUtilizationOfUnsecuredLines'].quantile(0.99):.4f}"
    )
    print(f"Age min: {df['age'].min()}, Age max: {df['age'].max()}")
    print(f"DebtRatio max: {df['DebtRatio'].max():,.2f}")
    print(f"DebtRatio 99th percentile: {df['DebtRatio'].quantile(0.99):.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    features_to_check = [
        "RevolvingUtilizationOfUnsecuredLines",
        "DebtRatio",
        "age",
    ]
    for i, feat in enumerate(features_to_check):
        axes[i].boxplot(df[feat].dropna(), vert=True)
        axes[i].set_title(f"{feat}\n(Before Cleaning)", fontsize=10, fontweight="bold")
        axes[i].set_ylabel("Value")
    fig.suptitle("Outlier Detection Before Cleaning", fontsize=15, fontweight="bold", y=1.02)
    save_figure(output_dir, "fig3_outliers_before.png")

    df_clean = df.copy()
    median_income = df_clean["MonthlyIncome"].median()
    median_deps = df_clean["NumberOfDependents"].median()
    print(f"\nMedian MonthlyIncome (for imputation): {median_income:,.0f}")
    print(f"Median NumberOfDependents (for imputation): {median_deps:.0f}")

    df_clean["MonthlyIncome"] = df_clean["MonthlyIncome"].fillna(median_income)
    df_clean["NumberOfDependents"] = df_clean["NumberOfDependents"].fillna(median_deps)

    remaining_nan = df_clean.isnull().sum().sum()
    print(f"Remaining NaN after imputation: {remaining_nan}")

    for col in ["RevolvingUtilizationOfUnsecuredLines", "DebtRatio"]:
        cap = df_clean[col].quantile(0.99)
        n_capped = (df_clean[col] > cap).sum()
        df_clean[col] = df_clean[col].clip(upper=cap)
        print(f"Winsorized {col}: capped {n_capped:,} values at {cap:.4f}")

    n_age_removed = (df_clean["age"] < 18).sum()
    df_clean = df_clean[df_clean["age"] >= 18]
    print(f"Removed {n_age_removed} rows with age < 18")

    print(f"\nAfter cleaning - Missing values: {df_clean.isnull().sum().sum()}")
    print(f"After cleaning - Shape: {df_clean.shape}")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    features_to_plot = [
        "RevolvingUtilizationOfUnsecuredLines",
        "age",
        "DebtRatio",
        "MonthlyIncome",
        "NumberOfOpenCreditLinesAndLoans",
        "NumberOfDependents",
    ]
    for i, feat in enumerate(features_to_plot):
        row, col = divmod(i, 3)
        axes[row][col].hist(
            df_clean[feat],
            bins=50,
            color="#2E86AB",
            edgecolor="black",
            alpha=0.7,
        )
        axes[row][col].set_title(feat, fontsize=11, fontweight="bold")
        axes[row][col].set_ylabel("Frequency")
        mean_val = df_clean[feat].mean()
        med_val = df_clean[feat].median()
        axes[row][col].axvline(mean_val, color="red", linestyle="--", label=f"Mean: {mean_val:.2f}")
        axes[row][col].axvline(med_val, color="green", linestyle="-", label=f"Median: {med_val:.2f}")
        axes[row][col].legend(fontsize=8)
    fig.suptitle("Feature Distributions After Cleaning", fontsize=16, fontweight="bold")
    save_figure(output_dir, "fig4_distributions_after_cleaning.png")

    print("\n" + "=" * 60)
    print("PHASE 3: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)

    print("\n--- Descriptive Statistics After Cleaning ---")
    print(df_clean.describe().round(3))

    fig, ax = plt.subplots(figsize=(14, 10))
    corr_matrix = df_clean.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 9},
    )
    ax.set_title("Correlation Heatmap of All Features", fontsize=15, fontweight="bold")
    save_figure(output_dir, "fig5_correlation_heatmap.png")
    print("\nCorrelations with Target (SeriousDlqin2yrs):")
    target_corr = corr_matrix["SeriousDlqin2yrs"].drop("SeriousDlqin2yrs").sort_values(ascending=False)
    print(target_corr.round(4))

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    key_features = [
        "RevolvingUtilizationOfUnsecuredLines",
        "age",
        "DebtRatio",
        "MonthlyIncome",
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
    ]
    for i, feat in enumerate(key_features):
        row, col = divmod(i, 3)
        for cls, color, label in [(0, "#2E86AB", "Repaid"), (1, "#E74C3C", "Defaulted")]:
            data = df_clean[df_clean["SeriousDlqin2yrs"] == cls][feat]
            axes[row][col].hist(data, bins=50, alpha=0.6, color=color, label=label, density=True)
        axes[row][col].set_title(feat, fontsize=10, fontweight="bold")
        axes[row][col].legend()
        axes[row][col].set_ylabel("Density")
    fig.suptitle("Feature Distributions by Default Status", fontsize=16, fontweight="bold")
    save_figure(output_dir, "fig6_features_by_default.png")

    print("\n" + "=" * 60)
    print("PHASE 4: MODEL BUILDING AND EXPERIMENTATION")
    print("=" * 60)

    X = df_clean.drop("SeriousDlqin2yrs", axis=1)
    y = df_clean["SeriousDlqin2yrs"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain set: {X_train.shape[0]:,} samples")
    print(f"Test set: {X_test.shape[0]:,} samples")
    print(f"Train default rate: {y_train.mean() * 100:.2f}%")
    print(f"Test default rate: {y_test.mean() * 100:.2f}%")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("\n--- Model 1: Logistic Regression ---")
    lr_model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced",
        C=1.0,
    )
    lr_model.fit(X_train_scaled, y_train)
    lr_train_pred = lr_model.predict_proba(X_train_scaled)[:, 1]
    lr_test_pred = lr_model.predict_proba(X_test_scaled)[:, 1]
    lr_train_auc = roc_auc_score(y_train, lr_train_pred)
    lr_test_auc = roc_auc_score(y_test, lr_test_pred)
    print(f"Train AUC: {lr_train_auc:.4f}")
    print(f"Test AUC:  {lr_test_auc:.4f}")
    print(f"Overfitting gap: {lr_train_auc - lr_test_auc:.4f}")

    lr_coefs = pd.DataFrame(
        {
            "Feature": X.columns,
            "Coefficient": lr_model.coef_[0],
        }
    ).sort_values("Coefficient", key=abs, ascending=False)
    print(f"\nLogistic Regression Coefficients:\n{lr_coefs.to_string(index=False)}")

    print("\n--- Model 2: Random Forest ---")
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_train_pred = rf_model.predict_proba(X_train)[:, 1]
    rf_test_pred = rf_model.predict_proba(X_test)[:, 1]
    rf_train_auc = roc_auc_score(y_train, rf_train_pred)
    rf_test_auc = roc_auc_score(y_test, rf_test_pred)
    print(f"Train AUC: {rf_train_auc:.4f}")
    print(f"Test AUC:  {rf_test_auc:.4f}")
    print(f"Overfitting gap: {rf_train_auc - rf_test_auc:.4f}")

    print("\n--- Model 3: XGBoost ---")
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count
    print(f"Scale pos weight: {scale_pos_weight:.2f}")

    xgb_model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric="auc",
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
    )
    xgb_model.fit(X_train, y_train, verbose=False)
    xgb_train_pred = xgb_model.predict_proba(X_train)[:, 1]
    xgb_test_pred = xgb_model.predict_proba(X_test)[:, 1]
    xgb_train_auc = roc_auc_score(y_train, xgb_train_pred)
    xgb_test_auc = roc_auc_score(y_test, xgb_test_pred)
    print(f"Train AUC: {xgb_train_auc:.4f}")
    print(f"Test AUC:  {xgb_test_auc:.4f}")
    print(f"Overfitting gap: {xgb_train_auc - xgb_test_auc:.4f}")

    print("\n" + "=" * 60)
    print("PHASE 5: MODEL COMPARISON AND EVALUATION")
    print("=" * 60)

    print("\n--- 5-Fold Stratified Cross-Validation ---")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_cv = cross_val_score(lr_model, X_train_scaled, y_train, cv=cv, scoring="roc_auc")
    rf_cv = cross_val_score(rf_model, X_train, y_train, cv=cv, scoring="roc_auc")
    xgb_cv = cross_val_score(xgb_model, X_train, y_train, cv=cv, scoring="roc_auc")

    print(f"Logistic Regression CV AUC: {lr_cv.mean():.4f} (+/- {lr_cv.std():.4f})")
    print(f"Random Forest CV AUC:       {rf_cv.mean():.4f} (+/- {rf_cv.std():.4f})")
    print(f"XGBoost CV AUC:             {xgb_cv.mean():.4f} (+/- {xgb_cv.std():.4f})")

    fig, ax = plt.subplots(figsize=(10, 8))
    for name, y_pred, color, ls in [
        ("Logistic Regression", lr_test_pred, "#2E86AB", "-"),
        ("Random Forest", rf_test_pred, "#27AE60", "--"),
        ("XGBoost", xgb_test_pred, "#E74C3C", "-."),
    ]:
        fpr, tpr, _ = roc_curve(y_test, y_pred)
        auc_val = roc_auc_score(y_test, y_pred)
        ax.plot(
            fpr,
            tpr,
            color=color,
            linestyle=ls,
            linewidth=2.5,
            label=f"{name} (AUC = {auc_val:.4f})",
        )
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Guess (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curve Comparison: All Models", fontsize=15, fontweight="bold")
    ax.legend(loc="lower right", fontsize=12)
    ax.grid(True, alpha=0.3)
    save_figure(output_dir, "fig7_roc_comparison.png")

    fig, ax = plt.subplots(figsize=(10, 6))
    cv_data = [lr_cv, rf_cv, xgb_cv]
    cv_labels = ["Logistic\nRegression", "Random\nForest", "XGBoost"]
    bp = ax.boxplot(
        cv_data,
        labels=cv_labels,
        patch_artist=True,
        boxprops=dict(linewidth=2),
        medianprops=dict(color="black", linewidth=2),
    )
    colors_box = ["#2E86AB", "#27AE60", "#E74C3C"]
    for patch, color in zip(bp["boxes"], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel("AUC Score")
    ax.set_title("5-Fold Cross-Validation AUC Comparison", fontsize=15, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    for i, cv_scores in enumerate(cv_data):
        ax.text(
            i + 1,
            cv_scores.mean() + 0.002,
            f"Mean: {cv_scores.mean():.4f}",
            ha="center",
            fontweight="bold",
            fontsize=10,
        )
    save_figure(output_dir, "fig8_cv_comparison.png")

    best_pred_binary = (xgb_test_pred >= 0.5).astype(int)
    cm = confusion_matrix(y_test, best_pred_binary)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    disp1 = ConfusionMatrixDisplay(cm, display_labels=["Repaid", "Defaulted"])
    disp1.plot(ax=axes[0], cmap="Blues", values_format="d")
    axes[0].set_title("XGBoost Confusion Matrix (Counts)", fontsize=13, fontweight="bold")

    cm_norm = confusion_matrix(y_test, best_pred_binary, normalize="true")
    disp2 = ConfusionMatrixDisplay(cm_norm, display_labels=["Repaid", "Defaulted"])
    disp2.plot(ax=axes[1], cmap="Blues", values_format=".3f")
    axes[1].set_title("XGBoost Confusion Matrix (Normalised)", fontsize=13, fontweight="bold")
    save_figure(output_dir, "fig9_confusion_matrix_xgb.png")

    print("\n--- XGBoost Classification Report (threshold=0.5) ---")
    print(classification_report(y_test, best_pred_binary, target_names=["Repaid", "Defaulted"]))

    precision, recall, thresholds_pr = precision_recall_curve(y_test, xgb_test_pred)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    optimal_idx = np.argmax(f1_scores[:-1])
    optimal_threshold = thresholds_pr[optimal_idx]
    print(f"Optimal threshold (maximising F1): {optimal_threshold:.4f}")
    best_pred_optimal = (xgb_test_pred >= optimal_threshold).astype(int)
    print(f"\n--- XGBoost Classification Report (threshold={optimal_threshold:.4f}) ---")
    print(classification_report(y_test, best_pred_optimal, target_names=["Repaid", "Defaulted"]))

    print("\n" + "=" * 60)
    print("PHASE 6: MODEL COMPARISON SUMMARY")
    print("=" * 60)

    summary = pd.DataFrame(
        {
            "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
            "Train AUC": [lr_train_auc, rf_train_auc, xgb_train_auc],
            "Test AUC": [lr_test_auc, rf_test_auc, xgb_test_auc],
            "CV Mean AUC": [lr_cv.mean(), rf_cv.mean(), xgb_cv.mean()],
            "CV Std": [lr_cv.std(), rf_cv.std(), xgb_cv.std()],
            "Overfit Gap": [
                lr_train_auc - lr_test_auc,
                rf_train_auc - rf_test_auc,
                xgb_train_auc - xgb_test_auc,
            ],
        }
    )
    print(f"\n{summary.round(4).to_string(index=False)}")

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(3)
    width = 0.25
    bars1 = ax.bar(x - width, summary["Train AUC"], width, label="Train AUC", color="#2E86AB", alpha=0.8)
    bars2 = ax.bar(x, summary["Test AUC"], width, label="Test AUC", color="#E74C3C", alpha=0.8)
    bars3 = ax.bar(
        x + width,
        summary["CV Mean AUC"],
        width,
        label="CV Mean AUC",
        color="#27AE60",
        alpha=0.8,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(summary["Model"])
    ax.set_ylabel("AUC Score")
    ax.set_title("Model Performance Comparison", fontsize=15, fontweight="bold")
    ax.legend()
    ax.set_ylim(0.5, 1.0)
    ax.grid(True, alpha=0.3, axis="y")
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.005,
                f"{bar.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    save_figure(output_dir, "fig10_model_comparison.png")

    print("\n" + "=" * 60)
    print("PHASE 7: FEATURE IMPORTANCE AND SHAP ANALYSIS")
    print("=" * 60)

    importances = pd.DataFrame(
        {
            "Feature": X.columns,
            "Importance": xgb_model.feature_importances_,
        }
    ).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(importances["Feature"], importances["Importance"], color="#2E86AB", edgecolor="black")
    ax.set_xlabel("Feature Importance (Gain)")
    ax.set_title("XGBoost Feature Importance", fontsize=15, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="x")
    save_figure(output_dir, "fig11_feature_importance.png")
    print(f"\nFeature Importances:\n{importances.to_string(index=False)}")

    print("\nComputing SHAP values (this may take a moment)...")
    explainer = shap.TreeExplainer(xgb_model)
    sample_size = min(2000, len(X_test))
    X_sample = X_test.sample(n=sample_size, random_state=42)
    shap_values = explainer.shap_values(X_sample)

    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_sample, show=False, plot_size=(12, 8))
    plt.title("SHAP Value Summary (Impact on Default Prediction)", fontsize=14, fontweight="bold")
    save_figure(output_dir, "fig12_shap_summary.png")

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_sample, plot_type="bar", show=False, plot_size=(10, 8))
    plt.title("Mean Absolute SHAP Values by Feature", fontsize=14, fontweight="bold")
    save_figure(output_dir, "fig13_shap_bar.png")

    print("\n" + "=" * 60)
    print("PHASE 8: ETHICAL ANALYSIS - AGE BIAS INVESTIGATION")
    print("=" * 60)

    df_test_analysis = X_test.copy()
    df_test_analysis["y_true"] = y_test.values
    df_test_analysis["y_pred_prob"] = xgb_test_pred
    df_test_analysis["age_group"] = pd.cut(
        df_test_analysis["age"],
        bins=[18, 30, 40, 50, 60, 70, 100],
        labels=["18-30", "31-40", "41-50", "51-60", "61-70", "70+"],
    )

    print("\n--- AUC by Age Group ---")
    age_metrics = []
    for group in df_test_analysis["age_group"].dropna().unique():
        subset = df_test_analysis[df_test_analysis["age_group"] == group]
        if subset["y_true"].nunique() > 1 and len(subset) > 50:
            auc = roc_auc_score(subset["y_true"], subset["y_pred_prob"])
            default_rate = subset["y_true"].mean() * 100
            age_metrics.append(
                {
                    "Age Group": group,
                    "N": len(subset),
                    "Default Rate (%)": round(default_rate, 2),
                    "AUC": round(auc, 4),
                }
            )
            print(f"  {group}: N={len(subset):,}, Default Rate={default_rate:.2f}%, AUC={auc:.4f}")

    age_df = pd.DataFrame(age_metrics).sort_values("Age Group")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].bar(
        age_df["Age Group"],
        age_df["Default Rate (%)"],
        color="#E74C3C",
        edgecolor="black",
        alpha=0.8,
    )
    axes[0].set_ylabel("Default Rate (%)")
    axes[0].set_title("Default Rate by Age Group", fontsize=13, fontweight="bold")
    axes[0].grid(True, alpha=0.3, axis="y")

    axes[1].bar(age_df["Age Group"], age_df["AUC"], color="#2E86AB", edgecolor="black", alpha=0.8)
    axes[1].set_ylabel("AUC Score")
    axes[1].set_title("Model AUC by Age Group", fontsize=13, fontweight="bold")
    axes[1].axhline(y=0.8, color="red", linestyle="--", alpha=0.5, label="AUC = 0.80 threshold")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis="y")
    axes[1].set_ylim(0.5, 1.0)
    fig.suptitle("Fairness Analysis: Model Performance Across Age Groups", fontsize=15, fontweight="bold")
    save_figure(output_dir, "fig14_fairness_analysis.png")

    print("\n" + "=" * 60)
    print("PHASE 9: PRECISION-RECALL ANALYSIS")
    print("=" * 60)

    fig, ax = plt.subplots(figsize=(10, 8))
    for name, y_pred, color in [
        ("Logistic Regression", lr_test_pred, "#2E86AB"),
        ("Random Forest", rf_test_pred, "#27AE60"),
        ("XGBoost", xgb_test_pred, "#E74C3C"),
    ]:
        prec, rec, _ = precision_recall_curve(y_test, y_pred)
        ax.plot(rec, prec, color=color, linewidth=2, label=name)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves", fontsize=15, fontweight="bold")
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    save_figure(output_dir, "fig15_precision_recall.png")

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"\nAll {len(os.listdir(output_dir))} figures saved to {output_dir}/")
    print("Files:")
    for file_name in sorted(os.listdir(output_dir)):
        print(f"  - {file_name}")


if __name__ == "__main__":
    main()
