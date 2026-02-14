import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, classification_report
)

st.set_page_config(page_title="ML Assignment 2 - Breast Cancer Classification", layout="wide")

@st.cache_resource
def load_assets():
    data = load_breast_cancer(as_frame=True)
    feature_cols = list(data.feature_names)

    # Load models
    model_files = {
        "Logistic Regression": "model/logistic_regression.joblib",
        "Decision Tree": "model/decision_tree.joblib",
        "kNN": "model/knn.joblib",
        "Naive Bayes": "model/naive_bayes.joblib",
        "Random Forest": "model/random_forest.joblib",
        "XGBoost": "model/xgboost.joblib",
    }
    models = {name: joblib.load(path) for name, path in model_files.items()}

    metrics_df = pd.read_csv("model/metrics_comparison.csv")
    with open("model/confusion_matrices.json", "r") as f:
        conf_mats = json.load(f)
    with open("model/classification_reports.json", "r") as f:
        reports = json.load(f)

    # Holdout test split used in training (recreated for demo visuals)
    full_df = data.frame
    X = full_df.drop(columns=["target"])
    y = full_df["target"]
    # Recreate same split as training script
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return data, feature_cols, models, metrics_df, conf_mats, reports, X_test, y_test

data, feature_cols, models, metrics_df, conf_mats, reports, X_test, y_test = load_assets()

st.title("Machine Learning Assignment 2 – Breast Cancer Classification")
st.caption("Dataset: UCI Breast Cancer Wisconsin (Diagnostic) via scikit-learn | 569 rows, 30 features, binary target")

# Sidebar
st.sidebar.header("Controls")
selected_model_name = st.sidebar.selectbox("Select Model", list(models.keys()), index=0)

st.sidebar.markdown("---")
st.sidebar.subheader("Upload Test CSV")
st.sidebar.caption("Upload a CSV containing the same 30 feature columns. Optional: include a 'target' column (0/1) to evaluate.")

uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])

# Main layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Model Performance (Holdout Test Split)")
    st.dataframe(metrics_df, use_container_width=True)

with col2:
    st.subheader(f"Selected Model: {selected_model_name}")

    # Confusion matrix from precomputed JSON
    cm = np.array(conf_mats[selected_model_name])
    fig, ax = plt.subplots()
    im = ax.imshow(cm)
    ax.set_title("Confusion Matrix (Holdout Test)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center")
    st.pyplot(fig, clear_figure=True)

    st.markdown("**Classification Report (Holdout Test)**")
    st.code(reports[selected_model_name])

st.markdown("---")
st.subheader("Try Your Own Test Data (CSV Upload)")

# Provide template download
template_df = pd.DataFrame(columns=feature_cols)
st.download_button(
    label="Download Blank CSV Template",
    data=template_df.to_csv(index=False).encode("utf-8"),
    file_name="breast_cancer_template.csv",
    mime="text/csv"
)

if uploaded is None:
    st.info("Upload a CSV from the sidebar to get predictions (and optional evaluation if 'target' column is included).")
else:
    try:
        user_df = pd.read_csv(uploaded)
        st.write("Preview:")
        st.dataframe(user_df.head(20), use_container_width=True)

        has_target = "target" in user_df.columns
        missing_cols = [c for c in feature_cols if c not in user_df.columns]

        if missing_cols:
            st.error(f"Missing required feature columns: {missing_cols}")
        else:
            X_user = user_df[feature_cols].copy()
            model = models[selected_model_name]

            y_pred = model.predict(X_user)
            out_df = user_df.copy()
            out_df["prediction"] = y_pred

            # probability for AUC if possible
            y_prob = None
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_user)[:, 1]

            st.success("Predictions generated.")
            st.dataframe(out_df.head(50), use_container_width=True)

            st.download_button(
                label="Download Predictions CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name=f"predictions_{selected_model_name.replace(' ','_').lower()}.csv",
                mime="text/csv"
            )

            if has_target:
                y_true = user_df["target"].astype(int).values
                st.markdown("### Evaluation on Uploaded Data (because 'target' column is present)")
                acc = accuracy_score(y_true, y_pred)
                prec = precision_score(y_true, y_pred, zero_division=0)
                rec = recall_score(y_true, y_pred, zero_division=0)
                f1 = f1_score(y_true, y_pred, zero_division=0)
                mcc = matthews_corrcoef(y_true, y_pred)

                auc = None
                if y_prob is not None and len(np.unique(y_true)) == 2:
                    auc = roc_auc_score(y_true, y_prob)

                mcol1, mcol2, mcol3 = st.columns(3)
                mcol1.metric("Accuracy", f"{acc:.4f}")
                mcol1.metric("AUC", f"{auc:.4f}" if auc is not None else "N/A")
                mcol2.metric("Precision", f"{prec:.4f}")
                mcol2.metric("Recall", f"{rec:.4f}")
                mcol3.metric("F1", f"{f1:.4f}")
                mcol3.metric("MCC", f"{mcc:.4f}")

                cm2 = confusion_matrix(y_true, y_pred)
                fig2, ax2 = plt.subplots()
                ax2.imshow(cm2)
                ax2.set_title("Confusion Matrix (Uploaded Data)")
                ax2.set_xlabel("Predicted")
                ax2.set_ylabel("Actual")
                ax2.set_xticks([0, 1])
                ax2.set_yticks([0, 1])
                for (i, j), v in np.ndenumerate(cm2):
                    ax2.text(j, i, str(v), ha="center", va="center")
                st.pyplot(fig2, clear_figure=True)

                st.markdown("**Classification Report (Uploaded Data)**")
                st.code(classification_report(y_true, y_pred, digits=4))
            else:
                st.info("Tip: If you include a 'target' column (0/1) in your CSV, the app will compute metrics and show confusion matrix.")

    except Exception as e:
        st.exception(e)
