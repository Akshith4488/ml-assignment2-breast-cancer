# ML Assignment 2 — Breast Cancer Classification Model Comparison

## a. Problem Statement

The goal of this project is to build, evaluate, and deploy multiple supervised
classification models that predict whether a breast tumor is **malignant** or
**benign** based on cell-nuclei measurements computed from a digitized image of
a fine needle aspirate (FNA) of a breast mass. This is a binary classification
problem with direct relevance to early cancer diagnosis support systems. Five
classification algorithms are trained on the same dataset, compared using six
standard evaluation metrics, and the results are demonstrated through an
interactive Streamlit web application.

## b. Dataset Description

- **Name:** Breast Cancer Wisconsin (Diagnostic) Data Set
- **Source:** UCI Machine Learning Repository (also available via
  `sklearn.datasets.load_breast_cancer`, which mirrors the original UCI data)
- **Instances:** 569 (≥ 500 requirement met)
- **Features:** 30 numeric features (≥ 12 requirement met) — computed from
  digitized images: mean, standard error, and "worst" (largest) value of 10
  real-valued properties of cell nuclei, e.g. `radius`, `texture`,
  `perimeter`, `area`, `smoothness`, `compactness`, `concavity`,
  `concave points`, `symmetry`, `fractal dimension`.
- **Target variable:** Binary — `0 = malignant`, `1 = benign`
- **Class balance:** 212 malignant / 357 benign
- **Train/test split:** 80% / 20%, stratified by class, `random_state = 42`
- **Preprocessing:** Features scaled with `StandardScaler` (fit on train
  split only, then applied to test split, to avoid data leakage).

## c. GitHub Repository Link

> **[REPLACE WITH YOUR GITHUB REPO URL, e.g. https://github.com/<your-username>/ml-assignment2-breast-cancer]**

## d. Models Used

All 5 models below were trained on the **same** train/test split of the same
dataset, using the same preprocessing pipeline, so results are directly comparable.

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9123 | 0.9157 | 0.9559 | 0.9028 | 0.9286 | 0.8174 |
| kNN | 0.9737 | 0.9884 | 0.9600 | 1.0000 | 0.9796 | 0.9442 |
| Naive Bayes | 0.9298 | 0.9868 | 0.9444 | 0.9444 | 0.9444 | 0.8492 |
| Random Forest (Ensemble) | 0.9474 | 0.9937 | 0.9583 | 0.9583 | 0.9583 | 0.8869 |

*(Metrics computed on the held-out 20% test split — see `model/metrics_comparison.csv`
and `model/train_models.py` for the exact reproducible computation.)*

### Observations

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Best performer across nearly every metric (Accuracy 0.9825, AUC 0.9954, MCC 0.9623). The dataset's classes are close to linearly separable after scaling, which favors a linear decision boundary and explains why this simple model outperforms more complex ones. |
| Decision Tree | Weakest performer (Accuracy 0.9123, MCC 0.8174). A single unpruned tree overfits the training data and is sensitive to small variations, which hurts generalization — recall in particular drops to 0.9028, meaning it misses more malignant cases than the other models. |
| kNN | Very strong performer (Accuracy 0.9737, Recall 1.0000). Because the feature space was standardized, distance-based classification works well; perfect recall means it caught every malignant case in the test set, which is clinically desirable, though this comes with a slightly lower precision (0.9600). |
| Naive Bayes | Solid but middling performer (Accuracy 0.9298, MCC 0.8492). The Gaussian Naive Bayes assumption of feature independence is violated here (many of the 30 features are correlated, e.g. radius/perimeter/area), which caps its ceiling compared to models that can model feature interactions. |
| Random Forest (Ensemble) | Strong and well-balanced performer (Accuracy 0.9474, AUC 0.9937). Averaging across 300 trees reduces the overfitting seen in the single Decision Tree and gives one of the best AUC scores, though it still trails Logistic Regression and kNN on this particular dataset. |
| **Overall Winner for this dataset** | **Logistic Regression** — it achieves the highest score on 5 of the 6 metrics (Accuracy, AUC, Precision, F1, MCC) and ties for Recall, making it the most reliable model here. This is a reminder that simpler, well-regularized linear models can outperform more complex ones when the underlying classes are close to linearly separable. |

## e. Repository Structure

```
project-folder/
│-- app.py                    # Streamlit application
│-- requirements.txt          # Python dependencies
│-- README.md                 # This file
│-- test_data.csv             # Held-out test data (features + target)
│-- model/
│   │-- train_models.py       # Reproducible training + evaluation script
│   │-- logistic_regression.pkl
│   │-- decision_tree.pkl
│   │-- knn.pkl
│   │-- naive_bayes.pkl
│   │-- random_forest_ensemble.pkl
│   │-- scaler.pkl            # Fitted StandardScaler
│   │-- feature_names.json    # Ordered list of the 30 feature columns
│   │-- metrics_comparison.csv
```

## f. How to Run Locally

```bash
pip install -r requirements.txt
python model/train_models.py   # optional: re-trains models and regenerates test_data.csv
streamlit run app.py
```

## g. Live Streamlit App

> **[REPLACE WITH YOUR DEPLOYED STREAMLIT CLOUD URL]**

## h. BITS Virtual Lab Execution

> **[Insert a note here confirming this was run on BITS Virtual Lab, and attach the required screenshot separately per assignment instructions.]**
