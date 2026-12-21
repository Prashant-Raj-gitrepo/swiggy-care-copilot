
"""
Swiggy Care Copilot - Synthetic Data Generator
Fixed random seed: 2604

Run from the repository root:
    python src/generate_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd


SEED = 2604
N_CUST = 1048
N_ORD = 4000

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

RNG = np.random.default_rng(SEED)

def generate_orders():
    """Generate 4,000 unique orders and append 80 exact duplicates."""

    customer_ids = [f"CUST{i:04d}" for i in range(1, N_CUST + 1)]

    customer = np.concatenate([
        np.array(customer_ids),
        RNG.choice(customer_ids, N_ORD - N_CUST)
    ])
    RNG.shuffle(customer)

    start = pd.Timestamp("2025-01-01")
    dates = start + pd.to_timedelta(
        RNG.integers(0, 365, N_ORD), unit="D"
    )

    order_hour = RNG.integers(8, 24, N_ORD)

    promised_eta = RNG.integers(20, 61, N_ORD)
    delivery_delay = RNG.normal(5, 14, N_ORD)
    actual_delivery = np.maximum(
        10, promised_eta + delivery_delay.astype(int)
    )

    order_value = np.round(
        RNG.lognormal(mean=5.0, sigma=0.65, size=N_ORD), 2
    )
    order_value = np.clip(order_value, 80, 2500)

    # Eight deliberately extreme order-value observations.
    outlier_indices = RNG.choice(N_ORD, 8, replace=False)
    order_value[outlier_indices] *= 8

    ages = RNG.integers(18, 66, N_ORD).astype(float)

    # Introduce missing values for the data-cleaning exercise.
    ages[RNG.choice(N_ORD, 120, replace=False)] = np.nan
    

    cities = RNG.choice(
        ["Ahmedabad", "Mumbai", "Delhi", "Pune",
         "Bengaluru", "Jaipur", "Lucknow", "Kolkata"],
        N_ORD
    )

    city_tier = np.where(
        np.isin(cities, ["Mumbai", "Delhi", "Bengaluru"]),
        "Metro",
        "Tier-2"
    )

    cuisine = RNG.choice(
        ["North Indian", "South Indian", "Chinese",
         "Italian", "Fast Food", "Biryani", "Desserts"],
        N_ORD
    )

    membership = RNG.choice(
        ["Regular", "Silver", "Gold", "Platinum"],
        N_ORD,
        p=[0.45, 0.25, 0.20, 0.10]
    )

    payment = RNG.choice(
        ["UPI", "Credit Card", "Debit Card", "Cash", "Wallet"],
        N_ORD
    )

    weather = RNG.choice(
        ["Clear", "Rainy", "Cloudy", "Hot"],
        N_ORD,
        p=[0.55, 0.18, 0.17, 0.10]
    )

    distance = np.round(RNG.uniform(0.5, 15, N_ORD), 2)
    items = RNG.integers(1, 9, N_ORD)

    restaurant_rating = np.round(
        RNG.uniform(2.5, 5.0, N_ORD), 1
    )
    # Introduce exactly 100 missing restaurant ratings.
    missing_rating_indices = RNG.choice(
        N_ORD, 100, replace=False
    )

    restaurant_rating[missing_rating_indices] = np.nan

    tenure = RNG.integers(1, 1500, N_ORD)
    orders_90d = RNG.integers(1, 35, N_ORD)

    avg_order_value = np.round(
        RNG.uniform(150, 900, N_ORD), 2
    )

    # Generate synthetic refund risk.
    delay_minutes = np.maximum(
        actual_delivery - promised_eta, 0
    )

    rating_for_risk = np.where(
        np.isnan(restaurant_rating),
        3.75,
        restaurant_rating
    )

    risk_score = (
        -3.5
        + 0.09 * delay_minutes
        + 0.65 * (5.0 - rating_for_risk)
        + 0.04 * distance
        + 0.001 * order_value
        + 0.30 * (weather == "Rainy")
    )

    refund_probability = 1 / (
        1 + np.exp(-risk_score)
    )

    sampling_weights = (
        refund_probability / refund_probability.sum()
    )

    refund_indices = RNG.choice(
        N_ORD,
        size=427,
        replace=False,
        p=sampling_weights
    )

    refund_requested = np.zeros(N_ORD, dtype=bool)
    refund_requested[refund_indices] = True

    orders = pd.DataFrame({
        "order_id": [f"ORD{i:05d}" for i in range(1, N_ORD + 1)],
        "customer_id": customer,
        "order_date": dates.strftime("%Y-%m-%d"),
        "order_hour": order_hour,
        "city": cities,
        "city_tier": city_tier,
        "cuisine_category": cuisine,
        "membership_level": membership,
        "payment_mode": payment,
        "weather": weather,
        "items_count": items,
        "order_value_inr": order_value,
        "delivery_distance_km": distance,
        "promised_eta_min": promised_eta,
        "actual_delivery_min": actual_delivery,
        "restaurant_rating": restaurant_rating,
        "customer_age": ages,
        "customer_tenure_days": tenure,
        "orders_last_90d": orders_90d,
        "avg_order_value_inr": avg_order_value,
        "refund_requested": refund_requested
    })

    # Append exactly 80 exact duplicate rows.
    duplicate_rows = orders.sample(
        n=80, random_state=SEED
    )

    orders = pd.concat(
        [orders, duplicate_rows],
        ignore_index=True
    )

    return orders


def generate_tickets():
    """Generate 900 tickets, equally distributed across six categories."""

    categories = [
        "Late Delivery",
        "Missing Item",
        "Wrong Item",
        "Food Quality",
        "Payment Issue",
        "Cancellation"
    ]

    templates = {
        "Late Delivery": [
            "My order is late and has not arrived yet.",
            "The delivery partner is taking too long.",
            "My food has not arrived within the promised time.",
            "Please check the delay in my delivery."
        ],
        "Missing Item": [
            "One item is missing from my order.",
            "I received the package but an item is missing.",
            "The restaurant forgot to include one item.",
            "Please help me with the missing food item."
        ],
        "Wrong Item": [
            "I received a different item than I ordered.",
            "The delivered food does not match my order.",
            "My order contains the wrong dish.",
            "Please resolve this incorrect item issue."
        ],
        "Food Quality": [
            "The food arrived cold and its quality was poor.",
            "The food was not fresh.",
            "I am unhappy with the quality of the food.",
            "The food was damaged when it arrived."
        ],
        "Payment Issue": [
            "My payment was deducted but the order failed.",
            "I was charged twice for the same order.",
            "The refund for my payment has not arrived.",
            "There is an issue with my transaction."
        ],
        "Cancellation": [
            "I want to cancel my order.",
            "Please cancel the order I just placed.",
            "My order was cancelled unexpectedly.",
            "I need help with an order cancellation."
        ]
    }

    rows = []

    for category in categories:
        for _ in range(150):
            rows.append({
                "ticket_text": RNG.choice(templates[category]),
                "category": category
            })

    tickets = pd.DataFrame(rows)

    tickets.insert(
        0,
        "ticket_id",
        [f"TKT{i:04d}" for i in range(1, len(tickets) + 1)]
    )

    # Link tickets to synthetic orders.
    tickets.insert(
        1,
        "order_id",
        RNG.choice(
            [f"ORD{i:05d}" for i in range(1, N_ORD + 1)],
            len(tickets)
        )
    )

    return tickets


def generate_policies():
    """Create 12 synthetic customer-support policy sections."""

    sections = [
        ("P01 - Late Delivery",
         "Customers may request support when an order exceeds its promised ETA. "
         "Agents should verify the delivery status before offering compensation."),

        ("P02 - Missing Items",
         "Customers reporting missing items should provide the order details. "
         "Eligible missing items may receive a partial refund."),

        ("P03 - Wrong Items",
         "Wrong-item complaints must be checked against the restaurant order. "
         "Eligible cases may receive a replacement or refund."),

        ("P04 - Food Quality",
         "Food quality complaints should be documented with a description. "
         "A support agent may request photographs for verification."),

        ("P05 - Payment Failure",
         "If payment is deducted but the order fails, the transaction must be "
         "verified before a refund is initiated."),

        ("P06 - Order Cancellation",
         "Cancellation eligibility depends on order preparation and dispatch "
         "status. Charges may apply after preparation begins."),

        ("P07 - Refund Processing",
         "Approved refunds are returned through the original payment method "
         "where possible. Processing time depends on the payment provider."),

        ("P08 - Customer Compensation",
         "Compensation must follow the applicable issue policy and eligibility "
         "checks. Agents must not promise unapproved amounts."),

        ("P09 - Membership Benefits",
         "Membership benefits depend on the customer's active membership level "
         "and the applicable offer terms."),

        ("P10 - Delivery Issues",
         "Delivery-related complaints should be checked against delivery "
         "partner status and order tracking information."),

        ("P11 - Escalation",
         "Cases involving repeated failures, unresolved disputes or suspected "
         "fraud should be escalated to the appropriate support team."),

        ("P12 - Fraud Prevention",
         "Repeated or inconsistent refund requests may require additional "
         "verification. Suspicious cases must be escalated for review.")
    ]

    content = [
        "# Swiggy Care Copilot - Customer Support Policies",
        "",
        "Synthetic policy document created for academic project use.",
        ""
    ]

    for heading, description in sections:
        content.extend([
            f"## {heading}",
            "",
            description,
            ""
        ])

    return "\n".join(content)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    orders = generate_orders()
    tickets = generate_tickets()
    policies = generate_policies()

    orders.to_csv(RAW_DIR / "orders.csv", index=False)
    tickets.to_csv(RAW_DIR / "tickets.csv", index=False)

    with open(
        RAW_DIR / "policies.md",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(policies)

    print("\nSynthetic data generation completed.")
    print(f"Orders shape: {orders.shape}")
    print(f"Tickets shape: {tickets.shape}")
    print(f"Orders exact duplicate rows: {orders.duplicated().sum()}")
    print("\nTicket category distribution:")
    print(tickets["category"].value_counts().to_string())
    print(f"\nFiles saved in: {RAW_DIR}")


if __name__ == "__main__":
    main()
