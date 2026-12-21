import json
from pathlib import Path

import pandas as pd

from src.api_tests import send_request
from src.inference import predict_one
from src.predict import load_model


ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    ROOT / "data" / "processed" / "inference_input.csv"
)

REPORT_PATH = (
    ROOT / "docs" / "feature_api_evaluation.json"
)


def main():

    _, metadata = load_model()

    orders = pd.read_csv(
        INPUT_PATH,
        dtype={"customer_segment": str}
    )

    results = []

    print("\n========== FEATURE API TESTS ==========")

    # Test three valid orders.

    for index in range(3):

        order = orders.iloc[index].to_dict()

        features = {
            col: (
                None if pd.isna(order[col])
                else order[col]
            )
            for col in metadata["feature_columns"]
        }

        payload = {
            "customer_id": order["customer_id"],
            "features": features
        }

        expected = predict_one(order)

        result = send_request(
            "/predict-risk",
            payload
        )

        response = result["response"]

        passed = (
            result["status_code"] == 200
            and response.get("prediction_mode")
            == "features"
            and response.get("risk_probability")
            == expected["risk_probability"]
            and response.get("flag")
            == expected["flag"]
            and response.get("customer_id")
            == order["customer_id"]
        )

        result["test"] = f"Valid features {index + 1}"
        result["passed"] = passed

        results.append(result)

        print(
            f"Valid features {index + 1}:",
            "PASS" if passed else "FAIL"
        )

        print(
            "Risk:",
            response.get("risk_probability"),
            "| Latency:",
            response.get("latency_ms"),
            "ms"
        )

    # Invalid payloads.

    invalid_cases = [
        (
            "Missing features",
            {
                "customer_id": "CUST0852",
                "features": {}
            }
        ),
        (
            "Invalid numerical value",
            {
                "customer_id": payload["customer_id"],
                "features": {
                    **payload["features"],
                    "order_value_inr": "invalid"
                }
            }
        ),
        (
            "Missing customer ID",
            {
                "features": payload["features"]
            }
        )
    ]

    for name, invalid_payload in invalid_cases:

        result = send_request(
            "/predict-risk",
            invalid_payload
        )

        passed = result["status_code"] == 422

        result["test"] = name
        result["passed"] = passed

        results.append(result)

        print(
            f"{name}:",
            "PASS" if passed else "FAIL"
        )

    passed_count = sum(
        r["passed"] for r in results
    )

    report = {
        "total_tests": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "results": results
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n========== FINAL SUMMARY ==========")

    print("Total tests:", len(results))
    print("Passed:", passed_count)
    print("Failed:", len(results) - passed_count)

    print("Report saved:", REPORT_PATH)

    assert passed_count == len(results), (
        "Feature API tests failed."
    )


if __name__ == "__main__":
    main()