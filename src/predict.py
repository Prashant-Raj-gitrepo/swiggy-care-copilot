
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.features import prepare_features


ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT / "models"

DATA_PATH = (
    ROOT / "data" / "processed" / "orders_model.csv"
)

SEGMENT_NAMES = {
    0: "Loyal Regulars",
    1: "Emerging Premium",
    2: "Occasional Budget",
    3: "High-Value Frequent",
    4: "Established Premium",
    5: "Newer Active",
}


@lru_cache(maxsize=1)
def load_model():

    model = joblib.load(
        MODELS_DIR / "model_v2.pkl"
    )

    metadata = json.loads(
        (MODELS_DIR / "model_metadata.json")
        .read_text(encoding="utf-8")
    )

    return model, metadata


@lru_cache(maxsize=1)
def load_orders():

    return pd.read_csv(DATA_PATH)


def predict_refund(order_id):

    """Predict refund risk for an existing order."""

    order_id = str(order_id).strip()

    orders = load_orders()

    order = orders.loc[
        orders["order_id"].astype(str) == order_id
    ].copy()

    if order.empty:

        raise ValueError(
            f"Order ID not found: {order_id}"
        )

    if len(order) != 1:

        raise ValueError(
            f"Multiple records found for: {order_id}"
        )

    model, metadata = load_model()

    # Remove the actual target before inference.
    order = order.drop(
        columns=["refund_requested"],
        errors="ignore",
    )

    # Temporary placeholder required by the existing
    # prepare_features() function. Never used as input.
    order["refund_requested"] = 0

    X, _, _, _ = prepare_features(order)

    # Validate and preserve the training feature order.
    expected_columns = metadata["feature_columns"]

    missing_columns = [
        col for col in expected_columns
        if col not in X.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing features: {missing_columns}"
        )

    X = X[expected_columns]

    risk_score = float(
        model.predict_proba(X)[0, 1]
    )

    threshold = float(
        metadata["risk_threshold"]
    )

    risk_flag = risk_score >= threshold

    segment = int(
        order["customer_segment"].iloc[0]
    )

    delay_minutes = int(
        X["delay_minutes"].iloc[0]
    )

    return {
        "order_id": order_id,

        "customer_id": str(
            order["customer_id"].iloc[0]
        ),

        "refund_risk_score": round(
            risk_score, 6
        ),

        "decision_threshold": threshold,

        "refund_risk_flag": bool(risk_flag),

        "risk_level": (
            "High" if risk_flag else "Low"
        ),

        "customer_segment": segment,

        "segment_name": SEGMENT_NAMES.get(
            segment, "Unknown"
        ),

        "delivery_delay_minutes": delay_minutes,

        "model_name": metadata["champion"],

        "model_version": "v2",

        "recommended_action": (
            "Prioritise for customer-care review"
            if risk_flag
            else "Standard customer-care workflow"
        ),
    }


def main():

    orders = load_orders()

    # Test using the first three existing orders.
    sample_ids = (
        orders["order_id"].head(3).tolist()
    )

    print("========== REFUND PREDICTIONS ==========")

    for order_id in sample_ids:

        result = predict_refund(order_id)

        print(
            json.dumps(result, indent=4)
        )

    # Verify invalid order handling.
    print("\n========== INVALID ORDER TEST ==========")

    try:

        predict_refund("INVALID_ORDER_ID")

    except ValueError as error:

        print(error)

    print("\nPrediction testing completed.")


if __name__ == "__main__":
    main()
