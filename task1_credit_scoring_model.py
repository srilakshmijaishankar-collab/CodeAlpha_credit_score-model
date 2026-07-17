"""
TASK 1: Credit Scoring Model
Objective : Predict an individual's creditworthiness (Good / Bad credit risk)
            using past financial data.
Dataset   : German Credit Data (UCI Statlog - German Credit Data)
Models    : Logistic Regression, Decision Tree, Random Forest
Metrics   : Accuracy, Precision, Recall, F1-Score, ROC-AUC
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report
)

# ----------------------------------------------------------------------
# 1. LOAD DATA
# ----------------------------------------------------------------------
# The UCI "German Credit Data" (statlog format) has 20 attributes + 1 label.
# Column names based on the official documentation (german.doc).
COLUMN_NAMES = [
    "checking_status", "duration", "credit_history", "purpose", "credit_amount",
    "savings_status", "employment", "installment_rate", "personal_status",
    "other_parties", "residence_since", "property_magnitude", "age",
    "other_payment_plans", "housing", "existing_credits", "job",
    "num_dependents", "own_telephone", "foreign_worker", "target"
]

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"

def load_data(path_or_url=DATA_URL):
    """
    Loads the raw whitespace-separated German Credit dataset.
    If the URL doesn't work on your machine (firewall / offline), download
    'german.data' manually from the UCI repository and pass the local path
    instead, e.g. load_data("german.data").
    """
    df = pd.read_csv(path_or_url, sep=r"\s+", header=None, names=COLUMN_NAMES)
    # Original target: 1 = Good credit, 2 = Bad credit -> convert to 0/1
    # We map so that 1 = Bad (the risk we want to predict/catch)
    df["target"] = df["target"].map({1: 0, 2: 1})
    return df


# ----------------------------------------------------------------------
# 2. FEATURE ENGINEERING
# ----------------------------------------------------------------------
def engineer_features(df):
    df = df.copy()

    # A couple of derived features often used with this dataset
    df["credit_per_month"] = df["credit_amount"] / df["duration"].replace(0, 1)
    df["age_group"] = pd.cut(
        df["age"], bins=[0, 25, 35, 45, 60, 100],
        labels=["<25", "25-35", "35-45", "45-60", "60+"]
    )

    # Encode categorical columns (the dataset uses coded strings like 'A11')
    categorical_cols = df.select_dtypes(include="object").columns.tolist()
    categorical_cols += ["age_group"]

    encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    return df, encoders


# ----------------------------------------------------------------------
# 3. TRAIN & EVALUATE MODELS
# ----------------------------------------------------------------------
def train_and_evaluate(df):
    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Scale features (mainly benefits Logistic Regression)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42),
    }

    results = {}
    for name, model in models.items():
        if name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            preds = model.predict(X_test_scaled)
            proba = model.predict_proba(X_test_scaled)[:, 1]
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            proba = model.predict_proba(X_test)[:, 1]

        results[name] = {
            "model": model,
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
            "f1": f1_score(y_test, preds),
            "roc_auc": roc_auc_score(y_test, proba),
            "confusion_matrix": confusion_matrix(y_test, preds),
            "report": classification_report(y_test, preds),
        }

    return results, (X_train, X_test, y_train, y_test)


def print_results(results):
    print("\n=== MODEL COMPARISON ===")
    summary = pd.DataFrame({
        name: {
            "Accuracy": r["accuracy"],
            "Precision": r["precision"],
            "Recall": r["recall"],
            "F1-Score": r["f1"],
            "ROC-AUC": r["roc_auc"],
        }
        for name, r in results.items()
    }).T.round(3)
    print(summary)

    best_model = summary["ROC-AUC"].idxmax()
    print(f"\nBest model by ROC-AUC: {best_model}")

    for name, r in results.items():
        print(f"\n--- {name} ---")
        print("Confusion Matrix:\n", r["confusion_matrix"])
        print(r["report"])


# ----------------------------------------------------------------------
# 4. MAIN
# ----------------------------------------------------------------------
if __name__ == "__main__":
    print("Loading data...")
    raw_df = load_data()  # swap in a local path here if the URL is blocked

    print("Engineering features...")
    processed_df, _ = engineer_features(raw_df)

    print("Training models...")
    results, split_data = train_and_evaluate(processed_df)

    print_results(results)
