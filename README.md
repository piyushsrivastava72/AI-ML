# ML Assignment 2 – Classification Models + Streamlit Deployment

## a. Problem statement
Build multiple classification models on a public dataset, evaluate them using standard classification metrics, and deploy an interactive Streamlit web application that allows model selection, metric viewing, and predictions on uploaded test data.

## b. Dataset description
**Dataset:** Breast Cancer Wisconsin (Diagnostic) dataset (originally from UCI; accessed via `sklearn.datasets.load_breast_cancer`)

- **Type:** Binary classification (Malignant vs Benign)
- **Instances:** 569
- **Features:** 30 numeric features (≥ 12 as required)
- **Target:** `target` (0 = malignant, 1 = benign)

This dataset satisfies the assignment constraints:
- Minimum instances: 500 ✅
- Minimum features: 12 ✅

## c. Models used
All 6 required models were trained and evaluated on the **same** dataset using an 80/20 train-test split with stratification (`random_state=42`).

### Comparison Table (Test Split Metrics)

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9825 | 0.9957 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9123 | 0.9157 | 0.9559 | 0.9028 | 0.9286 | 0.8174 |
| kNN | 0.9737 | 0.9884 | 0.96 | 1.0 | 0.9796 | 0.9442 |
| Naive Bayes | 0.9386 | 0.9878 | 0.9452 | 0.9583 | 0.9517 | 0.8676 |
| Random Forest (Ensemble) | 0.9474 | 0.9937 | 0.9583 | 0.9583 | 0.9583 | 0.8869 |
| XGBoost (Ensemble) | 0.9561 | 0.995 | 0.9467 | 0.9861 | 0.966 | 0.9058 |

### Observations on performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Strong baseline with excellent AUC and MCC. Scaling helps and it generalizes very well on this dataset. |
| Decision Tree | Fast and interpretable but prone to overfitting; performance drops compared to ensemble models. |
| kNN | Performs very well after scaling; high recall and strong overall accuracy on this dataset. |
| Naive Bayes | Works well despite independence assumption; slightly lower accuracy but still strong AUC. |
| Random Forest (Ensemble) | Robust and stable with strong AUC and balanced performance; reduces overfitting compared to a single tree. |
| XGBoost (Ensemble) | Very strong classifier with high AUC and recall; often among top-performing models for tabular data. |

---

## Project Structure

```
project-folder/
│-- app.py
│-- train_models.py
│-- requirements.txt
│-- README.md
│-- model/
    ├─ logistic_regression.joblib
    ├─ decision_tree.joblib
    ├─ knn.joblib
    ├─ naive_bayes.joblib
    ├─ random_forest.joblib
    ├─ xgboost.joblib
    ├─ metrics_comparison.csv
    ├─ confusion_matrices.json
    ├─ classification_reports.json
```

## How to run locally (BITS Lab / local)
1. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Train and generate saved artifacts:
   ```
   python train_models.py
   ```
3. Run Streamlit:
   ```
   streamlit run app.py
   ```

## Streamlit App Features (as per assignment)
- Dataset upload option (CSV) ✅
- Model selection dropdown ✅
- Display evaluation metrics ✅
- Confusion matrix and classification report ✅

## Deployment (Streamlit Community Cloud)
- Push this repo to GitHub
- Go to Streamlit Cloud → New app → select repo → choose `app.py` → Deploy
