"""
train_model.py
Trains the leakage-safe LightGBM predictive-maintenance model
(same features/logic as the original notebook) and saves it to model/model.pkl

Run once locally:
    python train_model.py
"""

import pandas as pd
import joblib
from lightgbm import LGBMClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report

DATA_PATH = "data/smart_manufacturing_data.csv"
MODEL_PATH = "model/model.pkl"

FEATURES = [
    "temperature",
    "vibration",
    "humidity",
    "pressure",
    "predicted_remaining_life",
]
TARGET = "maintenance_required"
SPLIT_DATE = "2025-03-01"


def load_and_split(path: str):
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    train = df[df["timestamp"] < SPLIT_DATE].copy()
    test = df[df["timestamp"] >= SPLIT_DATE].copy()

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    return X_train, X_test, y_train, y_test


def train():
    X_train, X_test, y_train, y_test = load_and_split(DATA_PATH)

    param_dist = {
        "n_estimators": [200, 300, 500, 700],
        "learning_rate": [0.01, 0.05, 0.1, 0.15],
        "num_leaves": [15, 31, 63, 127],
        "max_depth": [4, 6, 8, -1],
        "min_child_samples": [10, 20, 30],
    }

    tscv = TimeSeriesSplit(n_splits=3)

    search = RandomizedSearchCV(
        LGBMClassifier(class_weight="balanced", random_state=42, verbosity=-1),
        param_distributions=param_dist,
        n_iter=15,
        cv=tscv,
        scoring="f1",
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )

    search.fit(X_train, y_train)
    model = search.best_estimator_
    print("Best params:", search.best_params_)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    print("Accuracy:", round(accuracy_score(y_test, pred), 4))
    print("F1:", round(f1_score(y_test, pred), 4))
    print("ROC-AUC:", round(roc_auc_score(y_test, proba), 4))
    print(classification_report(y_test, pred))

    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "metrics": {
                "accuracy": accuracy_score(y_test, pred),
                "f1": f1_score(y_test, pred),
                "roc_auc": roc_auc_score(y_test, proba),
            },
        },
        MODEL_PATH,
    )
    print(f"\nSaved model to {MODEL_PATH}")


if __name__ == "__main__":
    train()
