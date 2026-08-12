"""
train_models.py
----------------
Trains 5 classification models on the Breast Cancer Wisconsin (Diagnostic)
dataset, evaluates them on a held-out test split, and saves:
  - trained model objects (model/*.pkl)
  - the fitted StandardScaler (model/scaler.pkl)
  - the held-out test data as CSV (test_data.csv) at project root
  - a metrics comparison table (model/metrics_comparison.csv)

Run with: python model/train_models.py   (run from project-folder root)
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, matthews_corrcoef
)
import joblib

RANDOM_STATE = 42
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)

def main():
    # ---- 1. Load dataset ----
    data = load_breast_cancer(as_frame=True)
    X = data.data
    y = data.target  # 0 = malignant, 1 = benign
    feature_names = list(X.columns)

    print(f"Dataset shape: {X.shape}, classes: {np.unique(y)}")
    assert X.shape[1] >= 12, "Feature count must be >= 12"
    assert X.shape[0] >= 500, "Instance count must be >= 500"

    # ---- 2. Train/test split (stratified) ----
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # ---- 3. Scale features (fit on train only) ----
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ---- 4. Define models ----
    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "kNN": KNeighborsClassifier(n_neighbors=7),
        "Naive Bayes": GaussianNB(),
        "Random Forest (Ensemble)": RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE
        ),
    }

    results = []
    os.makedirs(os.path.join(ROOT_DIR, "model"), exist_ok=True)

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        mcc = matthews_corrcoef(y_test, y_pred)

        results.append({
            "ML Model Name": name,
            "Accuracy": round(acc, 4),
            "AUC": round(auc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "MCC": round(mcc, 4),
        })

        # Save model
        fname = name.lower().replace(" ", "_").replace("(", "").replace(")", "") + ".pkl"
        joblib.dump(model, os.path.join(THIS_DIR, fname))
        print(f"Saved {fname}")

    # ---- 5. Save scaler ----
    joblib.dump(scaler, os.path.join(THIS_DIR, "scaler.pkl"))

    # ---- 6. Save feature name list (needed by the app) ----
    with open(os.path.join(THIS_DIR, "feature_names.json"), "w") as f:
        json.dump(feature_names, f)

    # ---- 7. Save metrics comparison table ----
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(THIS_DIR, "metrics_comparison.csv"), index=False)
    print("\n=== Metrics Comparison ===")
    print(results_df.to_string(index=False))

    # ---- 8. Save held-out TEST DATA as CSV (features + true label) ----
    # This is the file that gets uploaded to the CSV upload area of the
    # Streamlit app (Assignment requirement: "upload only test data").
    test_df = X_test.copy()
    test_df["target"] = y_test.values
    test_df.to_csv(os.path.join(ROOT_DIR, "test_data.csv"), index=False)
    print(f"\nSaved test_data.csv with shape {test_df.shape}")

if __name__ == "__main__":
    main()
