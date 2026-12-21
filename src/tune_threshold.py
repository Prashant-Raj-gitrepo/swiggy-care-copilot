
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
)

from src.data import load_data
from src.features import prepare_features


SEED = 2604

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"


def main():

    orders, _ = load_data()

    X, y, _, _ = prepare_features(orders)

    # Reproduce the original training split.
    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )

    # Load and clone the selected model pipeline.
    saved_model = joblib.load(
        MODELS_DIR / "refund_model.joblib"
    )

    model = clone(saved_model)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    print("Generating out-of-fold predictions...")

    probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    results = []

    # Evaluate thresholds from 0.05 to 0.95.
    for threshold in np.arange(0.05, 1.0, 0.05):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "threshold": round(float(threshold), 2),

            "precision": precision_score(
                y_train,
                predictions,
                zero_division=0,
            ),

            "recall": recall_score(
                y_train,
                predictions,
                zero_division=0,
            ),

            "f1": f1_score(
                y_train,
                predictions,
                zero_division=0,
            ),
        })

    results_df = pd.DataFrame(results)

    best = results_df.sort_values(
        ["f1", "recall"],
        ascending=False,
    ).iloc[0]

    print("\n========== THRESHOLD COMPARISON ==========")

    print(
        results_df.round(4).to_string(index=False)
    )

    print("\n========== SELECTED THRESHOLD ==========")

    print(f"Threshold: {best['threshold']:.2f}")
    print(f"Precision: {best['precision']:.4f}")
    print(f"Recall: {best['recall']:.4f}")
    print(f"F1-score: {best['f1']:.4f}")

    # Update model metadata.
    metadata_path = (
        MODELS_DIR / "refund_metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    metadata["decision_threshold"] = float(
        best["threshold"]
    )

    metadata["threshold_selection"] = {
        "method": "5-fold out-of-fold predictions",
        "selection_metric": "f1",
        "precision": float(best["precision"]),
        "recall": float(best["recall"]),
        "f1": float(best["f1"]),
    }

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    # Save threshold comparison report.
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    report_path = DOCS_DIR / "threshold_report.md"

    report = (
        "# Refund Risk Threshold Optimisation\n\n"
        "Threshold selected using training-set "
        "out-of-fold predictions.\n\n"
        "```text\n"
        + results_df.round(4).to_string(index=False)
        + "\n```\n\n"
        + f"Selected threshold: {best['threshold']:.2f}\n"
        + f"Precision: {best['precision']:.4f}\n"
        + f"Recall: {best['recall']:.4f}\n"
        + f"F1-score: {best['f1']:.4f}\n"
    )

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    print("\nThreshold optimisation completed.")


if __name__ == "__main__":
    main()
