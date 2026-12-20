"""
Diabetes Prediction Using Logistic Regression
=============================================
Dataset : Pima Indians Diabetes Database (Kaggle: uciml/pima-indians-diabetes-database)
Model   : Median Imputation + StandardScaler + Balanced Logistic Regression (scikit-learn)
Author  : Varun D Sawalkar (Unlox AI Minor Project 3)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
TARGET = "Outcome"
INVALID_ZERO_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Visual styling (clean medical/analytical palette)
PRIMARY = "#0f4c5c"
ACCENT = "#e36414"
SECONDARY = "#2a9d8f"
MUTED = "#64748b"
BG_LIGHT = "#f8fafc"

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "axes.edgecolor": "#cbd5e1",
        "grid.color": "#e2e8f0",
        "figure.dpi": 220,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    }
)


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the Pima Indians Diabetes CSV dataset."""
    df = pd.read_csv(csv_path)
    expected = set(FEATURES + [TARGET])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing expected columns: {sorted(missing)}")
    return df


def analyze_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """Inspect missing values, invalid zeros, duplicates, and IQR outliers."""
    null_counts = {col: int(df[col].isna().sum()) for col in df.columns}
    zero_counts = {col: int((df[col] == 0).sum()) for col in FEATURES}
    invalid_zero_pct = {
        col: round(float((df[col] == 0).mean() * 100), 2) for col in INVALID_ZERO_COLS
    }
    duplicates = int(df.duplicated().sum())

    # IQR-based outlier counts (computed after replacing invalid zeros with NaN)
    df_clean = df.copy()
    df_clean[INVALID_ZERO_COLS] = df_clean[INVALID_ZERO_COLS].replace(0, np.nan)
    iqr_outliers: Dict[str, Dict[str, Any]] = {}
    for col in FEATURES:
        s = df_clean[col].dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((s < lower) | (s > upper)).sum())
        iqr_outliers[col] = {
            "q1": round(q1, 3),
            "median": round(float(s.median()), 3),
            "q3": round(q3, 3),
            "iqr": round(iqr, 3),
            "lower_fence": round(lower, 3),
            "upper_fence": round(upper, 3),
            "outlier_count": count,
            "outlier_pct": round(count / len(s) * 100, 2),
        }

    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "outcome_counts": {int(k): int(v) for k, v in df[TARGET].value_counts().sort_index().items()},
        "outcome_pct": {
            int(k): round(float(v * 100), 2)
            for k, v in df[TARGET].value_counts(normalize=True).sort_index().items()
        },
        "null_counts": null_counts,
        "zero_counts": zero_counts,
        "invalid_zero_pct": invalid_zero_pct,
        "duplicates": duplicates,
        "iqr_outliers": iqr_outliers,
    }


def build_pipeline() -> Pipeline:
    """Construct leakage-free preprocessing + balanced Logistic Regression pipeline."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=1000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def train_and_evaluate(df: pd.DataFrame) -> Dict[str, Any]:
    """Run complete preprocessing, stratified split, training, and evaluation."""
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    # Step 1: Replace biologically invalid zeros with NaN (leaving Pregnancies intact)
    X[INVALID_ZERO_COLS] = X[INVALID_ZERO_COLS].replace(0, np.nan)

    # Step 2: Stratified train-test split (80/20) BEFORE fitting imputer & scaler
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    # Step 3: Fit pipeline strictly on training data
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # Step 4: Predict classes and probabilities on unseen test set
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    # Step 5: Compute evaluation metrics
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred))
    rec = float(recall_score(y_test, y_pred))
    f1 = float(f1_score(y_test, y_pred))
    roc_auc = float(roc_auc_score(y_test, y_prob))
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    cls_report_dict = classification_report(y_test, y_pred, output_dict=True)
    cls_report_text = classification_report(y_test, y_pred, target_names=["Non-Diabetic (0)", "Diabetic (1)"], digits=4)

    # 5-fold stratified cross-validation on training set (for robustness check)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_auc = cross_val_score(build_pipeline(), X_train, y_train, cv=cv, scoring="roc_auc")
    cv_recall = cross_val_score(build_pipeline(), X_train, y_train, cv=cv, scoring="recall")

    # Extract fitted parameters for interpretation and Vercel web deployment
    imputer = pipeline.named_steps["imputer"]
    scaler = pipeline.named_steps["scaler"]
    model = pipeline.named_steps["model"]
    coefs = model.coef_[0]
    odds_ratios = np.exp(coefs)

    coef_table = []
    for feat, coef, odds in zip(FEATURES, coefs, odds_ratios):
        coef_table.append(
            {
                "feature": feat,
                "coefficient": round(float(coef), 4),
                "abs_coefficient": round(float(abs(coef)), 4),
                "odds_ratio_per_sd": round(float(odds), 4),
                "direction": "Positive (Increases Predicted Risk)" if coef >= 0 else "Negative (Decreases Predicted Risk)",
            }
        )
    coef_table.sort(key=lambda r: r["coefficient"], reverse=True)

    return {
        "pipeline": pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "metrics": {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "specificity": round(tn / (tn + fp), 4),
            "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
            "cv_recall_mean": round(float(cv_recall.mean()), 4),
            "cv_recall_std": round(float(cv_recall.std()), 4),
        },
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report_dict": cls_report_dict,
        "classification_report_text": cls_report_text,
        "coef_table": coef_table,
        "model_params": {
            "features": FEATURES,
            "invalid_zero_cols": INVALID_ZERO_COLS,
            "medians": [float(v) for v in imputer.statistics_],
            "means": [float(v) for v in scaler.mean_],
            "scales": [float(v) for v in scaler.scale_],
            "coefficients": [float(v) for v in coefs],
            "intercept": float(model.intercept_[0]),
            "threshold": 0.5,
        },
    }


def generate_visualizations(df: pd.DataFrame, results: Dict[str, Any], out_dir: str | Path) -> Dict[str, str]:
    """Generate all 10 academic-quality visualizations and save as high-DPI PNGs."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    df_clean = df.copy()
    df_clean[INVALID_ZERO_COLS] = df_clean[INVALID_ZERO_COLS].replace(0, np.nan)
    df_clean["OutcomeLabel"] = df_clean[TARGET].map({0: "Non-Diabetic (0)", 1: "Diabetic (1)"})

    # 1. Diabetes Outcome Distribution
    fig, ax = plt.subplots(figsize=(6.8, 3.9), constrained_layout=True)
    counts = df[TARGET].value_counts().sort_index()
    bars = ax.bar(
        ["Non-Diabetic (0)", "Diabetic (1)"],
        [counts[0], counts[1]],
        color=[PRIMARY, ACCENT],
        width=0.52,
        edgecolor="white",
        linewidth=1.2,
    )
    total = len(df)
    for bar, cnt in zip(bars, [counts[0], counts[1]]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 14,
            f"{cnt} ({cnt / total * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10.5,
            color="#1e293b",
        )
    ax.set_title("Diabetes Outcome Distribution (n = 768)")
    ax.set_xlabel("Diagnostic Outcome Class")
    ax.set_ylabel("Number of Patients")
    ax.set_ylim(0, max(counts) * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    p = out_path / "01_outcome_distribution.png"
    fig.savefig(p)
    plt.close(fig)
    saved["outcome_distribution"] = str(p)

    # 2. Glucose Distribution
    fig, ax = plt.subplots(figsize=(6.8, 3.9), constrained_layout=True)
    g_vals = df_clean["Glucose"].dropna()
    sns.histplot(g_vals, bins=24, kde=True, color=PRIMARY, alpha=0.72, ax=ax, edgecolor="white")
    ax.axvline(g_vals.median(), color=ACCENT, linestyle="--", linewidth=2, label=f"Median: {g_vals.median():.1f} mg/dL")
    ax.axvline(g_vals.mean(), color=SECONDARY, linestyle=":", linewidth=2, label=f"Mean: {g_vals.mean():.1f} mg/dL")
    ax.set_title("Plasma Glucose Concentration Distribution (Valid Measurements)")
    ax.set_xlabel("Plasma Glucose Concentration (mg/dL)")
    ax.set_ylabel("Patient Count")
    ax.legend(frameon=True, facecolor="white")
    ax.spines[["top", "right"]].set_visible(False)
    p = out_path / "02_glucose_distribution.png"
    fig.savefig(p)
    plt.close(fig)
    saved["glucose_distribution"] = str(p)

    # 3. BMI Distribution
    fig, ax = plt.subplots(figsize=(6.8, 3.9), constrained_layout=True)
    b_vals = df_clean["BMI"].dropna()
    sns.histplot(b_vals, bins=24, kde=True, color=SECONDARY, alpha=0.72, ax=ax, edgecolor="white")
    ax.axvline(b_vals.median(), color=ACCENT, linestyle="--", linewidth=2, label=f"Median: {b_vals.median():.1f} kg/m²")
    ax.axvline(30.0, color="#dc2626", linestyle="-.", linewidth=1.6, label="Obesity Threshold (30.0)")
    ax.set_title("Body Mass Index (BMI) Distribution (Valid Measurements)")
    ax.set_xlabel("Body Mass Index (kg/m²)")
    ax.set_ylabel("Patient Count")
    ax.legend(frameon=True, facecolor="white")
    ax.spines[["top", "right"]].set_visible(False)
    p = out_path / "03_bmi_distribution.png"
    fig.savefig(p)
    plt.close(fig)
    saved["bmi_distribution"] = str(p)

    # 4. Age Distribution
    fig, ax = plt.subplots(figsize=(6.8, 3.9), constrained_layout=True)
    a_vals = df_clean["Age"]
    sns.histplot(a_vals, bins=22, kde=True, color="#3b82f6", alpha=0.72, ax=ax, edgecolor="white")
    ax.axvline(a_vals.median(), color=ACCENT, linestyle="--", linewidth=2, label=f"Median: {a_vals.median():.0f} years")
    ax.axvline(a_vals.mean(), color=PRIMARY, linestyle=":", linewidth=2, label=f"Mean: {a_vals.mean():.1f} years")
    ax.set_title("Patient Age Distribution (Pima Indians Cohort, Age >= 21)")
    ax.set_xlabel("Age (Years)")
    ax.set_ylabel("Patient Count")
    ax.legend(frameon=True, facecolor="white")
    ax.spines[["top", "right"]].set_visible(False)
    p = out_path / "04_age_distribution.png"
    fig.savefig(p)
    plt.close(fig)
    saved["age_distribution"] = str(p)

    # 5. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(7.2, 5.4), constrained_layout=True)
    corr = df_clean[FEATURES + [TARGET]].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation (r)"},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (Invalid Zeros Replaced with NaN)")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    p = out_path / "05_correlation_heatmap.png"
    fig.savefig(p)
    plt.close(fig)
    saved["correlation_heatmap"] = str(p)

    # 6. Glucose versus Diabetes Outcome
    fig, ax = plt.subplots(figsize=(6.8, 4.0), constrained_layout=True)
    sns.boxplot(
        data=df_clean,
        x="OutcomeLabel",
        y="Glucose",
        order=["Non-Diabetic (0)", "Diabetic (1)"],
        hue="OutcomeLabel",
        palette={"Non-Diabetic (0)": PRIMARY, "Diabetic (1)": ACCENT},
        legend=False,
        width=0.48,
        ax=ax,
    )
    med0 = df_clean.loc[df_clean[TARGET] == 0, "Glucose"].median()
    med1 = df_clean.loc[df_clean[TARGET] == 1, "Glucose"].median()
    ax.text(0, med0 + 3, f"Median: {med0:.0f}", ha="center", va="bottom", color="white", fontweight="bold", fontsize=9.5)
    ax.text(1, med1 + 3, f"Median: {med1:.0f}", ha="center", va="bottom", color="white", fontweight="bold", fontsize=9.5)
    ax.set_title("Plasma Glucose Concentration vs. Diabetes Outcome")
    ax.set_xlabel("Diabetes Outcome")
    ax.set_ylabel("Plasma Glucose Concentration (mg/dL)")
    ax.spines[["top", "right"]].set_visible(False)
    p = out_path / "06_glucose_vs_outcome.png"
    fig.savefig(p)
    plt.close(fig)
    saved["glucose_vs_outcome"] = str(p)

    # 7. BMI versus Diabetes Outcome
    fig, ax = plt.subplots(figsize=(6.8, 4.0), constrained_layout=True)
    sns.boxplot(
        data=df_clean,
        x="OutcomeLabel",
        y="BMI",
        order=["Non-Diabetic (0)", "Diabetic (1)"],
        hue="OutcomeLabel",
        palette={"Non-Diabetic (0)": SECONDARY, "Diabetic (1)": ACCENT},
        legend=False,
        width=0.48,
        ax=ax,
    )
    bmed0 = df_clean.loc[df_clean[TARGET] == 0, "BMI"].median()
    bmed1 = df_clean.loc[df_clean[TARGET] == 1, "BMI"].median()
    ax.text(0, bmed0 + 0.8, f"Median: {bmed0:.1f}", ha="center", va="bottom", color="white", fontweight="bold", fontsize=9.5)
    ax.text(1, bmed1 + 0.8, f"Median: {bmed1:.1f}", ha="center", va="bottom", color="white", fontweight="bold", fontsize=9.5)
    ax.set_title("Body Mass Index (BMI) vs. Diabetes Outcome")
    ax.set_xlabel("Diabetes Outcome")
    ax.set_ylabel("Body Mass Index (kg/m²)")
    ax.spines[["top", "right"]].set_visible(False)
    p = out_path / "07_bmi_vs_outcome.png"
    fig.savefig(p)
    plt.close(fig)
    saved["bmi_vs_outcome"] = str(p)

    # 8. Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(6.4, 4.6), constrained_layout=True)
    cm_dict = results["confusion_matrix"]
    cm_arr = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    labels = np.array(
        [
            [f"TN = {cm_dict['tn']}\n({cm_dict['tn']/154*100:.1f}%)", f"FP = {cm_dict['fp']}\n({cm_dict['fp']/154*100:.1f}%)"],
            [f"FN = {cm_dict['fn']}\n({cm_dict['fn']/154*100:.1f}%)", f"TP = {cm_dict['tp']}\n({cm_dict['tp']/154*100:.1f}%)"],
        ]
    )
    sns.heatmap(
        cm_arr,
        annot=labels,
        fmt="",
        cmap="Blues",
        cbar=True,
        linewidths=1.2,
        linecolor="white",
        annot_kws={"size": 11.5, "weight": "bold"},
        xticklabels=["Predicted: Non-Diabetic (0)", "Predicted: Diabetic (1)"],
        yticklabels=["Actual: Non-Diabetic (0)", "Actual: Diabetic (1)"],
        ax=ax,
    )
    ax.set_title("Confusion Matrix on Held-Out Test Set (n = 154)")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    p = out_path / "08_confusion_matrix.png"
    fig.savefig(p)
    plt.close(fig)
    saved["confusion_matrix"] = str(p)

    # 9. ROC Curve
    fig, ax = plt.subplots(figsize=(6.6, 4.4), constrained_layout=True)
    fpr, tpr, _ = roc_curve(results["y_test"], results["y_prob"])
    roc_auc = results["metrics"]["roc_auc"]
    ax.plot(fpr, tpr, color=PRIMARY, linewidth=2.5, label=f"Balanced Logistic Regression (AUC = {roc_auc:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.12, color=PRIMARY)
    ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", linewidth=1.4, label="Random Classifier (AUC = 0.500)")
    # Highlight operating point at threshold 0.5
    op_fpr = cm_dict["fp"] / (cm_dict["tn"] + cm_dict["fp"])
    op_tpr = cm_dict["tp"] / (cm_dict["tp"] + cm_dict["fn"])
    ax.scatter([op_fpr], [op_tpr], color=ACCENT, s=70, zorder=5, label=f"Threshold 0.50 (TPR={op_tpr:.3f}, FPR={op_fpr:.3f})")
    ax.set_title("Receiver Operating Characteristic (ROC) Curve")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.legend(loc="lower right", frameon=True, facecolor="white")
    ax.spines[["top", "right"]].set_visible(False)
    p = out_path / "09_roc_curve.png"
    fig.savefig(p)
    plt.close(fig)
    saved["roc_curve"] = str(p)

    # 10. Feature Coefficient Importance Plot
    fig, ax = plt.subplots(figsize=(6.8, 4.3), constrained_layout=True)
    coef_df = pd.DataFrame(results["coef_table"]).sort_values("coefficient", ascending=True)
    colors = [ACCENT if c >= 0 else "#3b82f6" for c in coef_df["coefficient"]]
    bars = ax.barh(coef_df["feature"], coef_df["coefficient"], color=colors, height=0.62, edgecolor="white")
    ax.axvline(0, color="#1e293b", linewidth=1.0)
    for bar, val in zip(bars, coef_df["coefficient"]):
        offset = 0.03 if val >= 0 else -0.03
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=9.5,
            fontweight="bold",
            color="#1e293b",
        )
    ax.set_title("Standardized Logistic Regression Feature Coefficients")
    ax.set_xlabel("Log-Odds Coefficient (per +1 Standard Deviation)")
    ax.set_ylabel("Input Feature")
    ax.set_xlim(min(coef_df["coefficient"]) - 0.25, max(coef_df["coefficient"]) + 0.28)
    ax.spines[["top", "right"]].set_visible(False)
    p = out_path / "10_feature_coefficients.png"
    fig.savefig(p)
    plt.close(fig)
    saved["feature_coefficients"] = str(p)

    return saved


def predict_patient(model_params: Dict[str, Any], inputs: Dict[str, float]) -> Dict[str, Any]:
    """Run deterministic inference using exported scaler + Logistic Regression parameters."""
    z = model_params["intercept"]
    contributions = {}
    for i, feat in enumerate(model_params["features"]):
        val = float(inputs[feat])
        if feat in model_params["invalid_zero_cols"] and val == 0.0:
            val = model_params["medians"][i]
        scaled = (val - model_params["means"][i]) / model_params["scales"][i]
        contrib = scaled * model_params["coefficients"][i]
        contributions[feat] = round(contrib, 4)
        z += contrib
    prob = 1.0 / (1.0 + np.exp(-z))
    pred = 1 if prob >= model_params["threshold"] else 0
    return {
        "prediction": pred,
        "label": "Diabetic" if pred == 1 else "Non-Diabetic",
        "probability": round(float(prob), 4),
        "log_odds": round(float(z), 4),
        "contributions": contributions,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    csv_path = base_dir / "data" / "diabetes.csv"
    fig_dir = base_dir / "figures"

    print("=" * 72)
    print("DIABETES PREDICTION USING LOGISTIC REGRESSION (PIMA INDIANS DATASET)")
    print("=" * 72)

    df = load_dataset(csv_path)
    quality = analyze_data_quality(df)
    print(f"Dataset shape      : {quality['rows']} rows x {quality['cols']} columns")
    print(f"Duplicate records  : {quality['duplicates']}")
    print(f"Outcome counts     : {quality['outcome_counts']} ({quality['outcome_pct']})")
    print(f"Invalid zero counts: { {k: quality['zero_counts'][k] for k in INVALID_ZERO_COLS} }")

    results = train_and_evaluate(df)
    print("\n--- Held-Out Test Set Evaluation (n = 154) ---")
    for k, v in results["metrics"].items():
        print(f"  {k:<18}: {v:.4f}")
    print("\nConfusion Matrix:", results["confusion_matrix"])
    print("\nClassification Report:\n" + results["classification_report_text"])

    print("--- Standardized Logistic Regression Coefficients ---")
    for row in results["coef_table"]:
        print(f"  {row['feature']:<26}: {row['coefficient']:+.4f}  (Odds Ratio/SD = {row['odds_ratio_per_sd']:.3f})")

    saved_figs = generate_visualizations(df, results, fig_dir)
    print(f"\nGenerated {len(saved_figs)} visualizations in {fig_dir}")

    # Export JSON artifacts for web app and reporting
    web_dir = base_dir / "web"
    web_dir.mkdir(parents=True, exist_ok=True)
    with open(web_dir / "model_params.json", "w", encoding="utf-8") as f:
        json.dump(results["model_params"], f, indent=2)

    # Save summary stats for report generation
    summary = {
        "quality": quality,
        "describe": df.describe().round(3).to_dict(),
        "metrics": results["metrics"],
        "confusion_matrix": results["confusion_matrix"],
        "classification_report": results["classification_report_dict"],
        "coef_table": results["coef_table"],
        "model_params": results["model_params"],
        "sample_predictions": [
            {
                "index": int(idx),
                "glucose": float(results["X_test"].loc[idx, "Glucose"]) if pd.notna(results["X_test"].loc[idx, "Glucose"]) else None,
                "bmi": float(results["X_test"].loc[idx, "BMI"]) if pd.notna(results["X_test"].loc[idx, "BMI"]) else None,
                "age": int(results["X_test"].loc[idx, "Age"]),
                "actual": int(act),
                "predicted": int(prd),
                "probability": round(float(prb), 4),
            }
            for idx, act, prd, prb in list(
                zip(results["X_test"].index, results["y_test"], results["y_pred"], results["y_prob"])
            )[:12]
        ],
    }
    with open(base_dir / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Verify mathematical parity between sklearn pipeline and exported model_params
    max_diff = 0.0
    for idx, prob_sk in zip(results["X_test"].index, results["y_prob"]):
        raw_row = df.loc[idx, FEATURES].to_dict()
        pred_js = predict_patient(results["model_params"], raw_row)
        max_diff = max(max_diff, abs(pred_js["probability"] - round(float(prob_sk), 4)))
    print(f"Max parity error (sklearn vs exported params): {max_diff:.6f}")


if __name__ == "__main__":
    main()
