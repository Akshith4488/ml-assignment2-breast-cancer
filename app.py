"""
Streamlit App — Breast Cancer Classification Model Comparison
Assignment 2 | Machine Learning | BITS Pilani WILP

Features:
  a. CSV upload of test data
  b. Model selection dropdown
  c. Evaluation metrics display (Accuracy, AUC, Precision, Recall, F1, MCC)
  d. Confusion matrix + classification report
"""

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, classification_report
)

st.set_page_config(page_title="Breast Cancer Classifier Comparison", layout="wide")

MODEL_FILES = {
    "Logistic Regression": "model/logistic_regression.pkl",
    "Decision Tree": "model/decision_tree.pkl",
    "kNN": "model/knn.pkl",
    "Naive Bayes": "model/naive_bayes.pkl",
    "Random Forest (Ensemble)": "model/random_forest_ensemble.pkl",
}

@st.cache_resource
def load_artifacts():
    scaler = joblib.load("model/scaler.pkl")
    with open("model/feature_names.json") as f:
        feature_names = json.load(f)
    models = {name: joblib.load(path) for name, path in MODEL_FILES.items()}
    return scaler, feature_names, models

scaler, feature_names, models = load_artifacts()

st.title("🔬 Breast Cancer Classification — Model Comparison Dashboard")
st.caption(
    "Dataset: Breast Cancer Wisconsin (Diagnostic) — 30 features, 569 instances, "
    "binary classification (0 = malignant, 1 = benign)."
)

# ---------------- Sidebar ----------------
st.sidebar.header("⚙️ Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload test data (CSV)", type=["csv"],
    help="Upload test_data.csv (features + 'target' column)."
)

selected_model_name = st.sidebar.selectbox(
    "Select a model", list(MODEL_FILES.keys())
)

show_all = st.sidebar.checkbox("Compare ALL models on this data", value=False)

# ---------------- Main logic ----------------
if uploaded_file is None:
    st.info("👈 Upload a test CSV file from the sidebar to get started. "
            "It should contain the 30 feature columns plus a 'target' column.")
    st.subheader("Expected columns")
    st.code(", ".join(feature_names + ["target"]), language="text")
else:
    df = pd.read_csv(uploaded_file)

    missing_cols = [c for c in feature_names if c not in df.columns]
    if missing_cols:
        st.error(f"Uploaded CSV is missing required feature columns: {missing_cols}")
        st.stop()

    has_labels = "target" in df.columns
    X = df[feature_names]
    X_scaled = scaler.transform(X)

    def evaluate(model_name):
        model = models[model_name]
        y_pred = model.predict(X_scaled)
        y_proba = model.predict_proba(X_scaled)[:, 1]
        row = {"Model": model_name}
        if has_labels:
            y_true = df["target"]
            row.update({
                "Accuracy": accuracy_score(y_true, y_pred),
                "AUC": roc_auc_score(y_true, y_proba),
                "Precision": precision_score(y_true, y_pred),
                "Recall": recall_score(y_true, y_pred),
                "F1": f1_score(y_true, y_pred),
                "MCC": matthews_corrcoef(y_true, y_pred),
            })
        return row, y_pred, y_proba

    st.subheader(f"📊 Data preview ({df.shape[0]} rows, {df.shape[1]} columns)")
    st.dataframe(df.head(), use_container_width=True)

    if show_all:
        st.subheader("📈 Metrics — All Models")
        rows = []
        for name in MODEL_FILES:
            row, _, _ = evaluate(name)
            rows.append(row)
        results_df = pd.DataFrame(rows)
        if has_labels:
            st.dataframe(
                results_df.style.highlight_max(
                    subset=[c for c in results_df.columns if c != "Model"],
                    color="lightgreen", axis=0
                ),
                use_container_width=True,
            )
        else:
            st.warning("No 'target' column found — showing predictions only, not metrics.")
    else:
        row, y_pred, y_proba = evaluate(selected_model_name)
        st.subheader(f"📈 Results — {selected_model_name}")

        if has_labels:
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Accuracy", f"{row['Accuracy']:.4f}")
            m2.metric("AUC", f"{row['AUC']:.4f}")
            m3.metric("Precision", f"{row['Precision']:.4f}")
            m4.metric("Recall", f"{row['Recall']:.4f}")
            m5.metric("F1", f"{row['F1']:.4f}")
            m6.metric("MCC", f"{row['MCC']:.4f}")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Confusion Matrix**")
                cm = confusion_matrix(df["target"], y_pred)
                fig, ax = plt.subplots(figsize=(4, 3.5))
                sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                            xticklabels=["Malignant", "Benign"],
                            yticklabels=["Malignant", "Benign"])
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                st.pyplot(fig)
            with col2:
                st.markdown("**Classification Report**")
                report = classification_report(
                    df["target"], y_pred,
                    target_names=["Malignant", "Benign"], output_dict=True
                )
                st.dataframe(pd.DataFrame(report).transpose().round(3),
                             use_container_width=True)
        else:
            st.warning("No 'target' column found in the uploaded CSV — "
                       "showing raw predictions only (metrics require true labels).")
            st.dataframe(pd.DataFrame({
                "Prediction": y_pred,
                "Probability (Benign)": y_proba.round(4)
            }), use_container_width=True)

st.divider()
st.caption("Assignment 2 — Machine Learning | BITS Pilani WILP M.Tech (AIML/DSE)")
