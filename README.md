# Diabetes Prediction Using Logistic Regression

An end-to-end, reproducible machine learning classification project built on the **Pima Indians Diabetes Database (Kaggle)** using a leakage-free `scikit-learn` pipeline (`SimpleImputer` + `StandardScaler` + balanced `LogisticRegression`).

> **Academic Project:** Unlox Academy — AI Minor Project 3  
> **Author:** Varun D Sawalkar  
> **Disclaimer:** This model is built strictly for educational machine learning demonstration and is **not** intended for clinical or medical diagnosis.

---

## 1. Project Overview & Objectives

This project demonstrates a complete supervised binary classification workflow to predict whether a patient record is classified as **Non-Diabetic (`0`)** or **Diabetic (`1`)** based on eight health-related attributes:

- Inspect and audit raw medical tabular data for missingness, biologically invalid zeros, duplicates, and outliers.
- Implement a **leakage-free preprocessing pipeline** (invalid zero replacement, stratified 80/20 split, training-only median imputation, and `StandardScaler`).
- Train a **balanced Logistic Regression** classifier (`class_weight='balanced'`) to handle the 65.1% / 34.9% class imbalance and prioritize **Recall** (minimizing missed diabetic cases).
- Evaluate performance using Accuracy, Precision, Recall, F1-score, ROC-AUC, Classification Report, Confusion Matrix, and ROC Curve.
- Interpret standardized log-odds coefficients while strictly distinguishing statistical association from medical causation.

---

## 2. Dataset Source

- **Dataset:** Pima Indians Diabetes Database (NIDDK / UCI)
- **Kaggle URL:** [https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database)
- **File:** `data/diabetes.csv` (768 rows × 9 columns, 0 duplicate rows)
- **Target Variable (`Outcome`):** `0` = Non-Diabetic (500 cases, 65.1%), `1` = Diabetic (268 cases, 34.9%)
- **Input Features:** `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`
- **Data Quality Note:** Biologically invalid zeros appear in `Insulin` (374 / 48.7%), `SkinThickness` (227 / 29.6%), `BloodPressure` (35 / 4.6%), `BMI` (11 / 1.4%), and `Glucose` (5 / 0.7%). Legitimate zeros in `Pregnancies` (111) are preserved.

See `data/DATASET_INSTRUCTIONS.md` for manual and Kaggle CLI download steps.

---

## 3. Repository Structure

```text
.
├── README.md
├── requirements.txt
├── diabetes_prediction.py                            # Modular Python pipeline & plot generator
├── Varun_D_Sawalkar_Diabetes_Logistic_Regression.ipynb  # Executed Jupyter Notebook (outputs + 10 charts)
├── Varun_D_Sawalkar_Diabetes_Prediction_Report.pdf   # 14-section Academic Project Report
├── VIVA_QA_AND_COLAB_GUIDE.md                        # Viva Q&A + Google Colab step-by-step guide
├── data/
│   ├── diabetes.csv
│   └── DATASET_INSTRUCTIONS.md
├── figures/                                          # 10 high-DPI (220 DPI) PNG visualizations
│   ├── 01_outcome_distribution.png
│   ├── ...
│   └── 10_feature_coefficients.png
└── web/                                              # Vercel-ready interactive prediction web app
    ├── index.html
    ├── model_params.json
    └── vercel.json
```

---

## 4. Technologies Used

- **Language:** Python 3.11+
- **Data Analysis:** `pandas`, `numpy`
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn` (`Pipeline`, `SimpleImputer`, `StandardScaler`, `LogisticRegression`, `train_test_split`, `StratifiedKFold`)
- **Notebook & Web:** Jupyter Notebook / Google Colab, HTML5 / CSS3 / Vanilla JS (Vercel static deployment)

---

## 5. Machine Learning Workflow

```text
Load diabetes.csv (768 × 9)
  → Inspect data & audit invalid zeros / IQR outliers
  → Replace invalid zeros in [Glucose, BloodPressure, SkinThickness, Insulin, BMI] with NaN
  → Stratified Train-Test Split (80% train = 614, 20% test = 154, random_state=42)
  → Pipeline (fit on X_train ONLY to prevent data leakage):
       1. SimpleImputer(strategy='median')
       2. StandardScaler()
       3. LogisticRegression(class_weight='balanced', solver='lbfgs', max_iter=1000, random_state=42)
  → Evaluate on held-out X_test & interpret standardized coefficients
```

---

## 6. Installation & How to Run

### Run Locally
```bash
# 1. Clone repository and navigate into folder
git clone <your-repo-url>
cd diabetes-prediction-logistic-regression

# 2. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Execute Python pipeline (generates metrics, model_params.json, and all 10 PNG figures)
python diabetes_prediction.py

# 4. Launch Jupyter Notebook
jupyter notebook Varun_D_Sawalkar_Diabetes_Logistic_Regression.ipynb
```

### Run in Google Colab
See `VIVA_QA_AND_COLAB_GUIDE.md` for step-by-step Google Colab instructions (the notebook automatically loads `diabetes.csv` from local disk or a verified public fallback URL).

---

## 7. Actual Evaluation Results (Held-Out Test Set, n = 154)

| Metric | Score | Interpretation |
| :--- | :---: | :--- |
| **Accuracy** | **0.7338 (73.4%)** | Overall proportion of correct predictions |
| **Precision (Diabetic)** | **0.6032 (60.3%)** | Reliability of positive predictions |
| **Recall (Diabetic)** | **0.7037 (70.4%)** | Actual diabetic cases detected (38 / 54) |
| **F1-Score (Diabetic)** | **0.6496 (65.0%)** | Harmonic mean of Precision and Recall |
| **ROC-AUC** | **0.8126 (0.813)** | Overall threshold-independent class separation |

**Confusion Matrix (`n = 154`):** `TN = 75`, `FP = 25`, `FN = 16`, `TP = 38`  
**5-Fold Stratified CV (Train Set):** ROC-AUC = `0.8444 ± 0.0161`, Recall = `0.7010 ± 0.0395`

**Top Standardized Logistic Regression Coefficients:**
- `Glucose`: **+1.1835** (Odds Ratio per +1 SD = 3.266)
- `BMI`: **+0.7096** (Odds Ratio per +1 SD = 2.033)
- `Pregnancies`: **+0.3729** (Odds Ratio per +1 SD = 1.452)
- `DiabetesPedigreeFunction`: **+0.2877** (Odds Ratio per +1 SD = 1.333)
- `Age`: **+0.1864** (Odds Ratio per +1 SD = 1.205)

---

## 8. Vercel Deployment Instructions

Because Logistic Regression inference is a closed-form linear combination followed by the sigmoid function ($\sigma(z) = 1 / (1 + e^{-z})$), the `web/` directory exports the exact fitted `SimpleImputer` medians, `StandardScaler` means/scales, and `LogisticRegression` coefficients/intercept (`max parity error = 0.000000` vs. scikit-learn across all 154 test samples). This allows **instant, zero-cold-start static deployment on Vercel** without Python serverless bundle-size limits:

1. Push this repository to GitHub.
2. Go to [vercel.com/new](https://vercel.com/new) and import your GitHub repository.
3. Under **Configure Project**, set **Root Directory** to `web` and **Framework Preset** to `Other`.
4. Click **Deploy** (or run `cd web && npx vercel --prod` from your terminal).

*(Note: Deployment is ready to run on your Vercel account and has been verified locally; it has not been published to a live Vercel URL automatically.)*

---

## 9. Limitations

- **Small Sample Size:** Only 768 records (154 in the test split), limiting statistical power.
- **Historical & Population-Specific:** Collected in 1988 exclusively from female patients aged 21+ of Pima Indian heritage; results do not generalize across sexes, ages, or other populations.
- **Heavy Missingness in Two Features:** `Insulin` (48.7%) and `SkinThickness` (29.6%) required extensive median imputation.
- **Not for Clinical Use:** Predictions reflect statistical associations in a limited 8-feature dataset, not causal mechanisms or clinical diagnoses.
