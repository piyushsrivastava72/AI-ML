"""
Train all 6 models on Breast Cancer Wisconsin dataset and save:
- model/*.joblib for each model
- metrics_comparison.csv
- confusion_matrices.json
- classification_reports.json

Run:
python train_models.py
"""
import json
import joblib
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def main():
    data = load_breast_cancer(as_frame=True)
    df = data.frame

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=5000, solver="liblinear"))
        ]),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "kNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7))
        ]),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_lambda=1.0,
            random_state=42,
            eval_metric="logloss",
            n_jobs=2
        ),
    }

    metrics_rows = []
    conf_mats = {}
    reports = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = y_pred

        row = {
            "ML Model Name": name,
            "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            "Precision": round(float(precision_score(y_test, y_pred)), 4),
            "Recall": round(float(recall_score(y_test, y_pred)), 4),
            "F1": round(float(f1_score(y_test, y_pred)), 4),
            "MCC": round(float(matthews_corrcoef(y_test, y_pred)), 4),
        }
        metrics_rows.append(row)

        conf_mats[name] = confusion_matrix(y_test, y_pred).tolist()
        reports[name] = classification_report(y_test, y_pred, target_names=data.target_names, digits=4)

    # Save outputs
    import os
    os.makedirs("model", exist_ok=True)

    # Save models
    file_map = {
        "Logistic Regression": "logistic_regression.joblib",
        "Decision Tree": "decision_tree.joblib",
        "kNN": "knn.joblib",
        "Naive Bayes": "naive_bayes.joblib",
        "Random Forest": "random_forest.joblib",
        "XGBoost": "xgboost.joblib",
    }
    for name, filename in file_map.items():
        joblib.dump(models[name], f"model/{filename}")

    pd.DataFrame(metrics_rows).to_csv("model/metrics_comparison.csv", index=False)

    with open("model/confusion_matrices.json", "w") as f:
        json.dump(conf_mats, f, indent=2)

    with open("model/classification_reports.json", "w") as f:
        json.dump(reports, f, indent=2)

    print("Done. Models and metrics saved in ./model/")


if __name__ == "__main__":
    main()
