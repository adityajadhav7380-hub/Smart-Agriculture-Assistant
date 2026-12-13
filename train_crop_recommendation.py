"""
Module 2: Crop Recommendation
------------------------------
Trains a multi-class XGBoost classifier on soil + environmental
parameters to recommend the best crop to plant.

Expected input CSV columns (matches the common "Crop Recommendation
Dataset" on Kaggle):

    N, P, K, temperature, humidity, ph, rainfall, label

  - N, P, K        : soil Nitrogen, Phosphorus, Potassium ratios
  - temperature     : deg C
  - humidity        : relative humidity %
  - ph              : soil pH
  - rainfall        : mm
  - label           : crop name (target)

Usage:
    python train_crop_recommendation.py \
        --data data/crop_recommendation.csv \
        --output_dir models/crop_model
"""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb


FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COL = "label"


def load_data(path):
    df = pd.read_csv(path)
    missing = set(FEATURE_COLS + [TARGET_COL]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to crop recommendation CSV")
    parser.add_argument("--output_dir", default="models/crop_model")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--search_iters", type=int, default=30,
                        help="Number of RandomizedSearchCV iterations")
    parser.add_argument("--top_k", type=int, default=3,
                        help="Report top-k accuracy alongside standard metrics")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    df = load_data(args.data)

    X = df[FEATURE_COLS].values
    y_raw = df[TARGET_COL].values

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )

    base_model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(encoder.classes_),
        eval_metric="mlogloss",
        random_state=42,
        tree_method="hist",
    )

    param_dist = {
        "n_estimators": [100, 200, 300, 400, 500],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight": [1, 2, 3, 5],
        "gamma": [0, 0.1, 0.2, 0.5],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    search = RandomizedSearchCV(
        base_model,
        param_distributions=param_dist,
        n_iter=args.search_iters,
        scoring="accuracy",
        cv=cv,
        verbose=1,
        random_state=42,
        n_jobs=-1,
    )

    print("=== Running hyperparameter search ===")
    search.fit(X_train, y_train)

    print(f"\nBest CV accuracy: {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")

    best_model = search.best_estimator_

    # --- Evaluation ---
    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)

    print("\n=== Test set performance ===")
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))

    top_k_acc = top_k_accuracy(y_test, y_proba, k=args.top_k)
    print(f"Top-{args.top_k} accuracy: {top_k_acc:.4f}")

    # --- Feature importance (useful for explaining recommendations) ---
    importances = dict(zip(FEATURE_COLS, best_model.feature_importances_.tolist()))
    print("\nFeature importances:")
    for feat, score in sorted(importances.items(), key=lambda x: -x[1]):
        print(f"  {feat:12s} {score:.4f}")

    # --- Save artifacts ---
    joblib.dump(best_model, os.path.join(args.output_dir, "crop_model.joblib"))
    joblib.dump(encoder, os.path.join(args.output_dir, "label_encoder.joblib"))

    with open(os.path.join(args.output_dir, "feature_importances.json"), "w") as f:
        json.dump(importances, f, indent=2)

    with open(os.path.join(args.output_dir, "metadata.json"), "w") as f:
        json.dump({
            "feature_cols": FEATURE_COLS,
            "classes": encoder.classes_.tolist(),
            "best_params": search.best_params_,
            "cv_accuracy": search.best_score_,
            "test_accuracy": float((y_pred == y_test).mean()),
            f"top_{args.top_k}_accuracy": top_k_acc,
        }, f, indent=2)

    print(f"\nSaved model + encoder + metadata to {args.output_dir}/")


def top_k_accuracy(y_true, y_proba, k=3):
    top_k_preds = np.argsort(y_proba, axis=1)[:, -k:]
    hits = [y_true[i] in top_k_preds[i] for i in range(len(y_true))]
    return float(np.mean(hits))


if __name__ == "__main__":
    main()
