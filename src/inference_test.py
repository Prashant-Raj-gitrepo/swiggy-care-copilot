from pathlib import Path

import pandas as pd

from src.features import prepare_features
from src.inference import predict_one, predict_batch


ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT / "data" / "processed"

INPUT_PATH = PROCESSED_DIR / "orders_model.csv"

CLEANED_PATH = PROCESSED_DIR / "inference_input.csv"

OUTPUT_PATH = PROCESSED_DIR / "batch_predictions.csv"


def main():

    orders = pd.read_csv(INPUT_PATH)

    orders = orders.drop_duplicates()

    X, _, _, _ = prepare_features(orders)

    X = X.copy()

    X["order_id"] = orders.loc[X.index, "order_id"]

    X["customer_id"] = orders.loc[X.index, "customer_id"]

    X.to_csv(CLEANED_PATH, index=False)

    print("\n========== INFERENCE INPUT ==========")

    print("Orders:", len(X))
    print("Columns:", len(X.columns))

    print("\n========== SINGLE PREDICTION ==========")

    single = predict_one(X.iloc[0].to_dict())

    print(single)

    print("\n========== BATCH PREDICTION ==========")

    batch = predict_batch(
        CLEANED_PATH,
        OUTPUT_PATH
    )

    print("Predictions:", len(batch))

    print(
        batch[
            [
                "order_id",
                "risk_probability",
                "flag"
            ]
        ].head(5).to_string(index=False)
    )

    print("\n========== CONSISTENCY CHECK ==========")

    same_probability = abs(
        single["risk_probability"]
        - batch.iloc[0]["risk_probability"]
    ) < 0.000001

    same_flag = (
        single["flag"] == bool(batch.iloc[0]["flag"])
    )

    assert same_probability, "Probability mismatch."
    assert same_flag, "Flag mismatch."
    assert len(batch) == len(X), "Row count mismatch."

    print("Probability consistency: PASS")
    print("Flag consistency: PASS")
    print("Row count consistency: PASS")

    print("\nBatch predictions saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()