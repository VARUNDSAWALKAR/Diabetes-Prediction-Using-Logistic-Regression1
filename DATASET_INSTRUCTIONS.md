# Dataset Source & Download Instructions

- **Dataset Name:** Pima Indians Diabetes Database
- **Original Source:** National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK) / UCI Machine Learning Repository
- **Kaggle Link:** https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
- **File Name:** `diabetes.csv`
- **Dimensions:** 768 rows × 9 columns (8 numerical input features + 1 binary `Outcome` column)

## Option 1: Download Manually from Kaggle
1. Visit https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
2. Click **Download** (free Kaggle account required).
3. Extract `diabetes.csv` and place it inside the `data/` folder.

## Option 2: Download via Kaggle CLI
```bash
pip install kaggle
kaggle datasets download -d uciml/pima-indians-diabetes-database -p data/ --unzip
```

## Option 3: Included Copy
A verified copy of `diabetes.csv` (768 rows, 0 duplicates, matching the Kaggle/UCI file) is included in `data/diabetes.csv` for immediate reproducibility.
