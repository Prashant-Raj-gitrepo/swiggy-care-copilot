
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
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
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

from src.data import load_data
from src.features import prepare_features


SEED = 2604

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"


def build_preprocessor(numerical, categorical):
    """Build preprocessing pipelines."""

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        ),
    ])

    return ColumnTransformer([
        ("numerical", numerical_pipeline, numerical),
        ("categorical", categorical_pipeline, categorical),
    ])


def evaluate_model(model, X_test, y_test):
    """Evaluate the fitted model on unseen test data."""

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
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


def main():

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    # Load and prepare data.
    orders, _ = load_data()

    X, y, numerical, categorical = prepare_features(
        orders
    )

    # Split before fitting any preprocessing.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=y,
    )

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts().to_string())

    print("\nTesting target distribution:")
    print(y_test.value_counts().to_string())

    # Define candidate models.
    models = {
        "Dummy Baseline": DummyClassifier(
            strategy="prior"
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            min_samples_leaf=5,
            random_state=SEED,
            n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    results = []
    pipelines = {}

    # Compare models using training data only.
    for name, model in models.items():

        print(f"\nTraining and validating: {name}")

        pipeline = Pipeline([
            (
                "preprocessor",
                build_preprocessor(
                    numerical, categorical
                )
            ),
            ("model", model),
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )

        result = {"model": name}

        for metric in scoring:
            result[metric] = float(
                scores[f"test_{metric}"].mean()
            )

        result["ap_std"] = float(
            scores["test_average_precision"].std()
        )

        results.append(result)
        pipelines[name] = pipeline

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "average_precision",
        ascending=False,
    )

    print("\n========== CROSS-VALIDATION RESULTS ==========")
    print(results_df.round(4).to_string(index=False))

    # Select the best non-baseline model.
    candidates = results_df[
        results_df["model"] != "Dummy Baseline"
    ]

    best_name = candidates.iloc[0]["model"]
    best_pipeline = pipelines[best_name]

    print("\nSelected model:", best_name)

    # Fit selected pipeline on all training data.
    best_pipeline.fit(X_train, y_train)

    # Evaluate on untouched test data.
    test_results = evaluate_model(
        best_pipeline,
        X_test,
        y_test,
    )

    print("\n========== FINAL TEST RESULTS ==========")

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
    ]:
        print(f"{metric}: {test_results[metric]:.4f}")

    print("\nConfusion matrix:")
    print(test_results["confusion_matrix"])

    print("\nClassification report:")
    print(test_results["classification_report"])

    # Save the fitted model and preprocessing pipeline.
    model_path = MODELS_DIR / "refund_model.joblib"

    joblib.dump(best_pipeline, model_path)

    # Save model metadata and evaluation results.
    metadata = {
        "model_name": best_name,
        "random_seed": SEED,
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "feature_columns": X.columns.tolist(),
        "numerical_features": numerical,
        "categorical_features": categorical,
        "decision_threshold": 0.5,
        "selection_metric": "average_precision",
        "cross_validation_results": (
            results_df.to_dict(orient="records")
        ),
        "test_results": test_results,
    }

    metadata_path = MODELS_DIR / "refund_metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    # Save a readable evaluation report.
    report = [
        "# Refund Risk Model Evaluation",
        "",
        f"Selected model: {best_name}",
        f"Training records: {len(X_train)}",
        f"Testing records: {len(X_test)}",
        f"Input features: {X.shape[1]}",
        "",
        "## Cross-validation results",
        "",
        "```text",
        results_df.round(4).to_string(index=False),
        "```",
        "",
        "## Final test results",
    ]

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
    ]:
        report.append(
            f"- {metric}: {test_results[metric]:.4f}"
        )

    report.extend([
        "",
        "## Confusion matrix",
        "",
        "```text",
        str(test_results["confusion_matrix"]),
        "```",
        "",
        "## Classification report",
        "",
        "```text",
        test_results["classification_report"],
        "```",
        "",
        "## Limitations",
        "",
        "- Training data is synthetic.",
        "- Refund relationships are generator assumptions.",
        "- Predictions assume actual delivery time is known.",
        "- Results do not establish real-world performance.",
    ])

    report_path = DOCS_DIR / "refund_model_report.md"

    report_path.write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n========== SAVED ARTIFACTS ==========")
    print(model_path)
    print(metadata_path)
    print(report_path)

    print("\nModel training completed successfully.")


if __name__ == "__main__":
    main()
