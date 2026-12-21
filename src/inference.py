import math
from pathlib import Path

import pandas as pd

from src.predict import load_model


ROOT = Path(__file__).resolve().parent.parent


# 1. FEATURE VALIDATION

def validate_features(order_dict):

    if not isinstance(order_dict, dict):
        raise ValueError("Order must be a dictionary.")

    _, metadata = load_model()

    expected = metadata["feature_columns"]
    numerical = metadata["numerical_features"]
    categorical = metadata["categorical_features"]

    missing = [
        col for col in expected
        if col not in order_dict
    ]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    cleaned = {}

    for col in numerical:

        value = order_dict[col]

        if value is None:

            if col in ["restaurant_rating", "customer_age"]:
                cleaned[col] = float("nan")
                continue

            raise ValueError(f"{col} cannot be null.")

        if isinstance(value, bool):
            raise ValueError(f"{col} must be numerical.")

        try:
            value = float(value)

        except (ValueError, TypeError):
            raise ValueError(f"{col} must be numerical.")

        if not math.isfinite(value):

            if (
                math.isnan(value)
                and col in ["restaurant_rating", "customer_age"]
            ):
                cleaned[col] = value
                continue

            raise ValueError(f"Invalid numerical value: {col}")

        cleaned[col] = value

    for col in categorical:

        value = order_dict[col]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{col} must be a non-empty string."
            )

        cleaned[col] = value.strip()

    return cleaned


# 2. SINGLE-ORDER INFERENCE

def predict_one(order_dict):

    model, metadata = load_model()

    cleaned = validate_features(order_dict)

    X = pd.DataFrame(
        [cleaned],
        columns=metadata["feature_columns"]
    )

    probability = float(
        model.predict_proba(X)[0, 1]
    )

    threshold = float(metadata["risk_threshold"])

    return {
        "customer_id": str(
            order_dict.get("customer_id", "")
        ),
        "risk_probability": round(probability, 6),
        "RISK_THRESHOLD": threshold,
        "flag": bool(probability >= threshold),
        "model_version": "v2"
    }


# 3. BATCH INFERENCE

def predict_batch(input_csv, output_csv):

    model, metadata = load_model()

    orders = pd.read_csv(
        input_csv,
        dtype={
            col: str
            for col in metadata["categorical_features"]
        }
    )

    if orders.empty:
        raise ValueError("Input CSV is empty.")

    cleaned_records = []

    for index, order in enumerate(
        orders.to_dict(orient="records")
    ):

        try:
            cleaned_records.append(
                validate_features(order)
            )

        except ValueError as error:
            raise ValueError(
                f"CSV row {index + 2}: {error}"
            ) from error

    X = pd.DataFrame(
        cleaned_records,
        columns=metadata["feature_columns"]
    )

    probabilities = model.predict_proba(X)[:, 1]

    threshold = float(metadata["risk_threshold"])

    results = orders.copy()

    results["risk_probability"] = probabilities.round(6)
    results["RISK_THRESHOLD"] = threshold
    results["flag"] = probabilities >= threshold

    output_csv = Path(output_csv)

    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(output_csv, index=False)

    return results