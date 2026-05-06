from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config import (
    DATA_PATH,
    DEFAULT_DECISION_THRESHOLD,
    METADATA_PATH,
    MODEL_PATH,
    MODEL_PLOTS_DIR,
    NUMERIC_FEATURES,
    SAMPLE_PREDICTIONS_PATH,
    TARGET_COL,
)


def load_data(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    missing_cols = set(NUMERIC_FEATURES + [TARGET_COL]) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing columns: {missing_cols}")
    return df.dropna(subset=[TARGET_COL])


def find_optimal_threshold(y_true: np.ndarray, y_scores: np.ndarray) -> dict:
    best_threshold = DEFAULT_DECISION_THRESHOLD
    best_f1 = 0.0
    for threshold in np.linspace(0.05, 0.95, 181):
        preds = (y_scores >= threshold).astype(int)
        score = f1_score(y_true, preds)
        if score > best_f1:
            best_threshold = float(threshold)
            best_f1 = float(score)
    return {"threshold": best_threshold, "f1": best_f1}


def train() -> None:
    df = load_data(DATA_PATH)
    X = df[NUMERIC_FEATURES]
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )

    clf = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )

    clf.fit(X_train, y_train)

    y_proba = clf.predict_proba(X_test)[:, 1]
    threshold_info = find_optimal_threshold(y_test, y_proba)
    y_pred = (y_proba >= threshold_info["threshold"]).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

    print("Model evaluation metrics:")
    for name, value in metrics.items():
        print(f"  {name.capitalize():<10}: {value:.4f}")

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    # Save trained model
    with MODEL_PATH.open("wb") as f:
        pickle.dump(clf, f)
    print(f"\nSaved trained pipeline to {MODEL_PATH.resolve()}")

    # Feature importance
    model_step = clf.named_steps["model"]
    importances = model_step.feature_importances_

    top_features = sorted(
        (
            {"feature": NUMERIC_FEATURES[idx], "importance": float(score)}
            for idx, score in enumerate(importances)
        ),
        key=lambda item: item["importance"],
        reverse=True,
    )

    feature_stats = {
        feature: {
            "mean": float(df[feature].mean()),
            "min": float(df[feature].min()),
            "max": float(df[feature].max()),
        }
        for feature in NUMERIC_FEATURES
    }

    # Dataset insights
    income_counts, income_edges = np.histogram(df["Income"], bins=8)
    credit_bins = [300, 500, 600, 700, 800, 900]
    credit_rate = (
        df.assign(
            CreditBucket=pd.cut(
                df["CreditScore"],
                bins=credit_bins,
                right=False,
                include_lowest=True,
                duplicates="drop",
            )
        )
        .groupby("CreditBucket")[TARGET_COL]
        .mean()
        .fillna(0)
    )
    credit_labels = [
        f"{int(interval.left)}-{int(interval.right)}" for interval in credit_rate.index
    ]

    metadata = {
        "metrics": metrics,
        "feature_importance": top_features,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": [],
        "roc_auc": roc_auc_score(y_test, y_proba),
        "decision_threshold": threshold_info["threshold"],
        "threshold_f1": threshold_info["f1"],
        "feature_stats": feature_stats,
        "dataset_insights": {
            "income_hist": {
                "bins": income_edges.tolist(),
                "counts": income_counts.tolist(),
            },
            "credit_default_rate": {
                "bins": credit_labels,
                "rates": [float(rate) for rate in credit_rate.values],
            },
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"Saved model metadata to {METADATA_PATH.resolve()}")

    # SAMPLE PREDICTIONS
    SAMPLE_PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    sample_records = X_test.copy()
    sample_records["ActualDefault"] = y_test.values
    sample_records["PredictedDefault"] = y_pred
    sample_records["DefaultProbability"] = y_proba
    sample_records.head(10).to_csv(SAMPLE_PREDICTIONS_PATH, index=False)
    print(f"Saved 10 sample predictions to {SAMPLE_PREDICTIONS_PATH}")

    # Create plots directory
    MODEL_PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------
    # CONFUSION MATRIX (Matplotlib + Seaborn)
    # ---------------------------------------------------
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
                xticklabels=["No Default", "Default"],
                yticklabels=["No Default", "Default"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    confusion_path = MODEL_PLOTS_DIR / "confusion_matrix.png"
    plt.savefig(confusion_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix to {confusion_path}")

    # ---------------------------------------------------
    # ROC CURVE (Matplotlib)
    # ---------------------------------------------------
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()

    roc_path = MODEL_PLOTS_DIR / "roc_curve.png"
    plt.savefig(roc_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved ROC curve to {roc_path}")


if __name__ == "__main__":
    train()
