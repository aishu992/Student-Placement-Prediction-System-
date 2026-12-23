
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier
)
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# Project paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    ROOT, "dataset", "student_placement_cleaned.csv"
)

MODEL_DIR = os.path.join(ROOT, "models")
REPORT_DIR = os.path.join(ROOT, "report")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)


# Load dataset
df = pd.read_csv(DATA_PATH)

df.columns = df.columns.str.strip().str.lower()

TARGET = "placement_status"

if TARGET not in df.columns:
    raise ValueError("Target column placement_status not found.")

df = df.dropna(subset=[TARGET])

# Convert target into binary values
def convert_target(value):
    value = str(value).strip().lower()

    if value in ["placed", "yes", "1", "true"]:
        return 1

    if value in ["not placed", "not_placed", "no", "0", "false"]:
        return 0

    raise ValueError(f"Unknown placement status: {value}")


y = df[TARGET].apply(convert_target)
X = df.drop(columns=[TARGET])

if y.nunique() != 2:
    raise ValueError("The target must contain two classes.")

# Identify categorical and numerical columns
categorical_columns = X.select_dtypes(
    include=["object", "category", "bool"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

if not numerical_columns and not categorical_columns:
    raise ValueError("No usable feature columns found.")

# Preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# 70:30 split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\nDataset Information")
print("-------------------")
print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Algorithms
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        max_depth=8
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    ),
    "Extra Trees": ExtraTreesClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced"
    ),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        random_state=42
    ),
    "SVM": SVC(
        probability=True,
        random_state=42,
        class_weight="balanced"
    )
}

# Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []
trained_models = {}

print("\nModel Comparison")
print("----------------")

for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", algorithm)
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probabilities)
    else:
        auc = None

    results.append({
        "Model": name,
        "CV Accuracy": round(scores.mean() * 100, 2),
        "Test Accuracy": round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall": round(recall * 100, 2),
        "F1 Score": round(f1 * 100, 2),
        "ROC AUC": round(auc, 4) if auc is not None else None
    })

    trained_models[name] = pipeline

    print(
        f"{name}: "
        f"CV={scores.mean() * 100:.2f}% | "
        f"Test={accuracy * 100:.2f}%"
    )

# Select best model using cross-validation
best_result = max(
    results,
    key=lambda item: item["CV Accuracy"]
)

best_name = best_result["Model"]
best_model = trained_models[best_name]

# Save best model
joblib.dump(
    best_model,
    os.path.join(MODEL_DIR, "placement_model.pkl")
)

# Save comparison report
comparison = pd.DataFrame(results)
comparison = comparison.sort_values(
    by="CV Accuracy",
    ascending=False
)

comparison.to_csv(
    os.path.join(REPORT_DIR, "model_comparison.csv"),
    index=False
)

# Best model evaluation
final_predictions = best_model.predict(X_test)

print("\nBest Model")
print("----------")
print("Algorithm:", best_name)
print("CV Accuracy:", best_result["CV Accuracy"], "%")
print("Test Accuracy:", best_result["Test Accuracy"], "%")
print("Precision:", best_result["Precision"], "%")
print("Recall:", best_result["Recall"], "%")
print("F1 Score:", best_result["F1 Score"], "%")
print("ROC AUC:", best_result["ROC AUC"])

print("\nConfusion Matrix")
print(confusion_matrix(y_test, final_predictions))

print("\nClassification Report")
print(
    classification_report(
        y_test,
        final_predictions,
        target_names=["Not Placed", "Placed"],
        zero_division=0
    )
)

# Save metrics
metrics = {
    "best_model": best_name,
    "train_test_split": "70:30",
    "training_records": len(X_train),
    "testing_records": len(X_test),
    "accuracy": best_result["Test Accuracy"],
    "cv_accuracy": best_result["CV Accuracy"],
    "precision": best_result["Precision"],
    "recall": best_result["Recall"],
    "f1_score": best_result["F1 Score"],
    "roc_auc": best_result["ROC AUC"],
    "features": X.columns.tolist()
}

with open(
    os.path.join(MODEL_DIR, "model_metrics.json"),
    "w"
) as file:
    json.dump(metrics, file, indent=4)

print("\nTraining completed successfully!")
print("Best model saved in models/placement_model.pkl")
print("Comparison saved in report/model_comparison.csv")
print("Metrics saved in models/model_metrics.json")
