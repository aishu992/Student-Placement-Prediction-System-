"""Train and evaluate placement models using a fixed stratified holdout set."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "synthetic_placement.csv"
MODEL_DIR = ROOT / "model"
REPORT_DIR = ROOT / "report"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# Load and clean without using the target to fill feature values.
df = pd.read_csv(DATA).drop_duplicates().copy()
df["extracurricular"] = df["extracurricular"].map({"Yes": 1, "No": 0})
df["placed"] = df["placed"].map({"Yes": 1, "No": 0})
X = df.drop(columns="placed")
y = df["placed"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

models = {
    "Logistic Regression": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1500, C=0.5)
    ),
    "Decision Tree": make_pipeline(
        SimpleImputer(strategy="median"), DecisionTreeClassifier(max_depth=5, random_state=42)
    ),
    "Random Forest": make_pipeline(
        SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=160, random_state=42, n_jobs=1)
    ),
    "SVM": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), SVC(probability=True, random_state=42)
    ),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
comparison_rows = []
cv_rows = []
for name, estimator in models.items():
    cv_scores = cross_validate(estimator, X_train, y_train, cv=cv,
                               scoring={"f1": "f1", "accuracy": "accuracy"}, n_jobs=1)
    cv_f1 = cv_scores["test_f1"]
    cv_accuracy = cv_scores["test_accuracy"]
    estimator.fit(X_train, y_train)
    predicted = estimator.predict(X_test)
    probabilities = estimator.predict_proba(X_test)[:, 1]
    comparison_rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predicted),
        "Precision": precision_score(y_test, predicted, zero_division=0),
        "Recall": recall_score(y_test, predicted, zero_division=0),
        "Recall (Not placed)": recall_score(y_test, predicted, pos_label=0, zero_division=0),
        "F1": f1_score(y_test, predicted, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
    })
    cv_rows.append({"Model": name, "CV mean F1": cv_f1.mean(), "CV std F1": cv_f1.std(), "CV mean accuracy": cv_accuracy.mean()})
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, predicted, display_labels=["Not placed", "Placed"], ax=ax, cmap="Purples", colorbar=False)
    ax.set_title(name)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / f"cm_{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close(fig)

comparison = pd.DataFrame(comparison_rows).sort_values("Model")
cv_report = pd.DataFrame(cv_rows).sort_values("CV mean F1", ascending=False)
comparison.to_csv(REPORT_DIR / "model_comparison.csv", index=False, float_format="%.4f")
cv_report.to_csv(REPORT_DIR / "cross_validation.csv", index=False, float_format="%.4f")

# Select by mean cross-validation F1, not by training accuracy or the test set.
best_name = cv_report.iloc[0]["Model"]
best_model = models[best_name]
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

importance = permutation_importance(best_model, X_test, y_test, n_repeats=15, random_state=42, scoring="f1")
importance_series = pd.Series(importance.importances_mean, index=X.columns).sort_values(ascending=False)
importance_series.rename("importance").to_csv(REPORT_DIR / "feature_importance.csv")

# Benchmarks are descriptive medians among placed rows; they are not model labels.
benchmarks = df[df["placed"] == 1].drop(columns="placed").median(numeric_only=True).to_dict()
with open(MODEL_DIR / "benchmarks.json", "w", encoding="utf-8") as f:
    json.dump(benchmarks, f, indent=2)

model_info = {
    "model": best_name,
    "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
    "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
    "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
    "recall_not_placed": round(float(recall_score(y_test, y_pred, pos_label=0, zero_division=0)), 4),
    "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
    "top5": importance_series.head(5).index.tolist(),
    "importance_order": importance_series.index.tolist(),
    "dataset_rows": int(len(df)),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "split": "80/20 stratified; random_state=42",
    "selection_metric": "highest mean 5-fold cross-validation F1 on training split",
    "data_source": "Synthetic data generated by generate_data.py",
}

# Save the selected model trained on the training split. Do not fit on the holdout test set.
joblib.dump(best_model, MODEL_DIR / "model.pkl")
with open(MODEL_DIR / "model_info.json", "w", encoding="utf-8") as f:
    json.dump(model_info, f, indent=2)

print("Model comparison (held-out test set):")
print(comparison.round(3).to_string(index=False))
print("\nCross-validation selection:")
print(cv_report.round(3).to_string(index=False))
print("\nSelected model:", best_name)
print("Test accuracy:", f"{model_info['accuracy'] * 100:.1f}%")
print("Saved model and metrics. Test data was not used for model selection.")
