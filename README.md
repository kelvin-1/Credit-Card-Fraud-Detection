# 🛡️ Credit Card Fraud Detection

Detect fraudulent transactions from anonymized credit card data using robust evaluation methods for highly imbalanced datasets.

---

## 🎯 Project Overview
This project applies **machine learning** to identify fraudulent transactions in a **highly imbalanced dataset**.  
Only **0.17%** of transactions are frauds, so traditional accuracy is misleading — we rely on **Precision-Recall AUC (PR-AUC)** and **threshold tuning** to evaluate models properly.

---

## 📊 Dataset
**Source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)  
**Size:** 284,807 transactions  
**Features:**
- `V1`–`V28`: anonymized PCA components  
- `Time`: seconds elapsed between transactions  
- `Amount`: transaction amount  
- `Class`: target (1 = fraud, 0 = normal)

> The dataset contains no personally identifiable information and is publicly available for research.

---

## ⚙️ Methodology
1. **Data Loading & Exploration**
   - Checked imbalance (only 492 frauds)
   - Visualized distributions (log-scaled `Amount`)

2. **Preprocessing**
   - Standard scaling (`Time`, `Amount`)
   - Stratified train/test split to maintain class ratio

3. **Modeling**
   - **Logistic Regression (balanced class weights)**
   - **Random Forest (balanced_subsample)**
   - **XGBoost (gradient boosting)** — optional but recommended

4. **Evaluation**
   - ROC-AUC and **PR-AUC** (focus on PR-AUC)
   - Precision-Recall & ROC curves
   - **Threshold tuning** to optimize F1
   - 5-fold stratified cross-validation

5. **Artifacts**
   - `fraud_model_metrics.csv` — ROC-AUC & PR-AUC for all models  
   - `fraud_test_proba.csv` — holdout set predictions for the best model

---

## 🧠 Results Summary

| Model | ROC-AUC | PR-AUC | Notes |
|-------|----------|--------|-------|
| **XGBoost** | ~0.99 | ~0.84 | Best performing overall |
| **RandomForest (balanced)** | ~0.98 | ~0.80 | Strong tree-based baseline |
| **Logistic Regression (balanced)** | ~0.98 | ~0.78 | Simple, interpretable baseline |

✅ **Key takeaway:** PR-AUC is the right metric under extreme imbalance.  
✅ **Threshold tuning** improves F1 by adjusting the fraud alert sensitivity.

---

## 🧰 Tech Stack
- Python 3.9+
- pandas, numpy
- matplotlib, seaborn
- scikit-learn
- xgboost *(optional, improves performance)*
- Jupyter Notebook

---

## 🚀 How to Run

1. **Clone the repo**
   ```bash
   git clone https://github.com/<yourusername>/Credit-Card-Fraud-Detection.git
   cd Credit-Card-Fraud-Detection
