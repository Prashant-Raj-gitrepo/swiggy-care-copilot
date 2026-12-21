
import json
from pathlib import Path

import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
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

    # Reproduce the original test split.
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )

    model = joblib.load(
        MODELS_DIR / "refund_model.joblib"
    )

    metadata_path = (
        MODELS_DIR / "refund_metadata.json"
    )

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    threshold = metadata["decision_threshold"]

    # Generate positive-class scores.
    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    # Apply the optimised threshold.
    predictions = (
        probabilities >= threshold
    ).astype(int)

    results = {
        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "precision": float(
            precision_score(
                y_test, predictions, zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test, predictions, zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_test, predictions, zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_test, probabilities)
        ),

        "average_precision": float(
            average_precision_score(
                y_test, probabilities
            )
        ),

        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),

        "classification_report": classification_report(
            y_test, predictions, zero_division=0
        ),
    }

    print("========== OPTIMISED TEST RESULTS ==========")

    for metric in [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
    ]:
        print(f"{metric}: {results[metric]:.4f}")

    print("\nConfusion matrix:")
    print(results["confusion_matrix"])

    print("\nClassification report:")
    print(results["classification_report"])

    # Preserve original results and save new results.
    metadata["optimised_test_results"] = results

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    # Generate final threshold evaluation report.
    report = [
        "# Optimised Refund Risk Evaluation",
        "",
        f"Model: {metadata['model_name']}",
        f"Decision threshold: {threshold}",
        f"Test records: {len(X_test)}",
        "",
        "## Performance comparison",
        "",
        "| Metric | Original | Optimised |",
        "|---|---:|---:|",
    ]

    original = metadata["test_results"]

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
    ]:
        report.append(
            f"| {metric} | "
            f"{original[metric]:.4f} | "
            f"{results[metric]:.4f} |"
        )

    report.extend([
        "",
        "## Confusion matrix",
        "",
        "```text",
        str(results["confusion_matrix"]),
        "```",
        "",
        "## Classification report",
        "",
        "```text",
        results["classification_report"],
        "```",
        "",
        "## Limitations",
        "",
        "- Dataset is entirely synthetic.",
        "- Threshold selected using training-set "
        "out-of-fold predictions.",
        "- Test set was previously evaluated at "
        "the default threshold.",
        "- Model scores are not calibrated probabilities.",
        "- Predictions require actual delivery time.",
        "- Model is intended for risk screening, "
        "not automatic refund approval.",
    ])

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    report_path = (
        DOCS_DIR / "refund_final_evaluation.md"
    )

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nEvaluation report saved:")
    print(report_path)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
