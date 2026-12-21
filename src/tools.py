import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.predict import predict_refund
from src.llm import answer_question


ROOT = Path(__file__).resolve().parent.parent

ORDERS_PATH = (
    ROOT / "data" / "processed" / "orders_model.csv"
)

ORDER_ID_PATTERN = r"ORD[0-9]{6}"


# 1. ORDER ID VALIDATION

def validate_order_id(order_id):

    return (
        isinstance(order_id, str)
        and re.fullmatch(
            ORDER_ID_PATTERN, order_id
        ) is not None
    )


def internal_order_id(order_id):

    if not validate_order_id(order_id):
        raise ValueError(
            "Order ID must contain ORD "
            "followed by exactly six digits."
        )

    number = int(order_id[3:])

    return f"ORD{number:05d}"


# 2. LOAD ORDER DATA

@lru_cache(maxsize=1)
def load_orders():

    return pd.read_csv(ORDERS_PATH)


# 3. TOOL: GET ORDER DETAILS

def get_order_details(order_id):

    if not validate_order_id(order_id):

        return {
            "status": "error",
            "error": "Invalid order ID format.",
        }

    orders = load_orders()

    internal_id = internal_order_id(order_id)

    matching = orders.loc[
        orders["order_id"] == internal_id
    ]

    if matching.empty:

        return {
            "status": "error",
            "order_id": order_id,
            "error": "Order not found.",
        }

    row = matching.iloc[0]

    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])

    return {
        "status": "success",
        "order_id": order_id,
        "customer_id": str(row["customer_id"]),
        "city": str(row["city"]),
        "order_date": str(row["order_date"]),
        "order_value_inr": float(
            row["order_value_inr"]
        ),
        "payment_mode": str(row["payment_mode"]),
        "membership_level": str(
            row["membership_level"]
        ),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_minutes": max(actual - promised, 0),
        "customer_segment": int(
            row["customer_segment"]
        ),
    }


# 4. TOOL: CHECK DELAY COMPENSATION

def check_delay_compensation(order_id):

    details = get_order_details(order_id)

    if details["status"] == "error":
        return details

    delay = details["delay_minutes"]

    if delay >= 60:
        compensation = 100

    elif delay >= 30:
        compensation = 50

    else:
        compensation = 0

    return {
        "status": "success",
        "order_id": order_id,
        "delay_minutes": delay,
        "eligible": compensation > 0,
        "compensation_inr": compensation,
        "policy_id": "P01",
    }


# 5. TOOL: PREDICT REFUND RISK

def predict_refund_risk(order_id):

    if not validate_order_id(order_id):

        return {
            "status": "error",
            "error": "Invalid order ID format.",
        }

    try:

        result = predict_refund(
            internal_order_id(order_id)
        )

        result["order_id"] = order_id
        result["status"] = "success"

        return result

    except ValueError as error:

        return {
            "status": "error",
            "order_id": order_id,
            "error": str(error),
        }


# 6. TOOL: SEARCH POLICY

def search_policy(query):

    return answer_question(query)


# 7. TOOL REGISTRY

TOOLS = {
    "get_order_details": get_order_details,
    "check_delay_compensation":
        check_delay_compensation,
    "predict_refund_risk": predict_refund_risk,
    "search_policy": search_policy,
}


# 8. TOOL TESTING

def main():

    import json

    order_id = "ORD000266"

    tests = [
        (
            "ORDER DETAILS",
            get_order_details(order_id),
        ),
        (
            "DELAY COMPENSATION",
            check_delay_compensation(order_id),
        ),
        (
            "REFUND RISK",
            predict_refund_risk(order_id),
        ),
        (
            "POLICY SEARCH",
            search_policy(
                "How will my approved refund be returned?"
            ),
        ),
        (
            "UNKNOWN ORDER",
            get_order_details("ORD999999"),
        ),
        (
            "MALFORMED ORDER",
            get_order_details("ORD00026"),
        ),
    ]

    for name, result in tests:

        print(f"\n========== {name} ==========")

        print(json.dumps(result, indent=2))

    print("\n========== VALIDATION TESTS ==========")

    assert validate_order_id("ORD000266")
    assert not validate_order_id("ORD00026")
    assert not validate_order_id("ORDABCDEF")

    assert (
        get_order_details("ORD999999")["status"]
        == "error"
    )

    assert (
        get_order_details("ORD00026")["status"]
        == "error"
    )

    print("All validation tests passed.")


if __name__ == "__main__":
    main()