
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

SEED = 2604
BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "data" / "raw"

rng = np.random.default_rng(SEED)


def random_dates(start, end, size):
    """Generate random dates between two dates."""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)

    days = (end - start).days
    offsets = rng.integers(0, days + 1, size=size)

    return start + pd.to_timedelta(offsets, unit="D")


# --------------------------------------------------
# 1. Generate orders
# --------------------------------------------------

def generate_orders():
    n = 4000

    customer_ids = [
        f"CUST{i:04d}" for i in range(1, 1049)
    ]

    order_dates = random_dates(
        "2025-01-01", "2026-11-30", n
    )

    is_refunded = np.zeros(n, dtype=int)
    is_refunded[rng.choice(n, size=427, replace=False)] = 1

    order_values = np.round(
        rng.lognormal(mean=5.0, sigma=0.55, size=n), 2
    )

    distances = np.round(
        rng.gamma(shape=2.2, scale=2.0, size=n), 2
    )

    # Eight intentionally extreme records for EDA.
    outlier_indices = rng.choice(n, size=8, replace=False)
    order_values[outlier_indices[:4]] *= 15
    distances[outlier_indices[4:]] *= 12

    refund_amounts = np.where(
        is_refunded == 1,
        np.round(order_values * rng.uniform(0.25, 1.0, n), 2),
        0
    )

    promised_delivery = (
        order_dates
        + pd.to_timedelta(rng.integers(20, 65, n), unit="m")
    )

    delivery_delays = rng.normal(8, 18, n).astype(int)
    actual_delivery = (
        promised_delivery
        + pd.to_timedelta(delivery_delays, unit="m")
    )

    customer_ages = rng.integers(18, 66, n).astype(float)
    customer_ratings = rng.choice(
        [1, 2, 3, 4, 5], size=n,
        p=[0.04, 0.08, 0.16, 0.32, 0.40]
    ).astype(float)

    # Introduce missing values.
    customer_ages[rng.choice(n, 100, replace=False)] = np.nan
    customer_ratings[rng.choice(n, 120, replace=False)] = np.nan

    payment_methods = rng.choice(
        ["UPI", "Credit Card", "Debit Card", "Cash", "Wallet"],
        n
    )

    restaurant_categories = rng.choice(
        ["Indian", "Chinese", "Fast Food", "South Indian",
         "Continental", "Desserts"],
        n
    )

    city_tiers = rng.choice(
        ["Metro", "Tier-2"], n, p=[0.65, 0.35]
    )

    membership_tiers = rng.choice(
        ["Regular", "Silver", "Gold", "Platinum"],
        n, p=[0.45, 0.25, 0.20, 0.10]
    )

    issue_types = rng.choice(
        ["No Issue", "Late Delivery", "Missing Item",
         "Wrong Item", "Food Quality", "Payment Issue"],
        n
    )

    delivery_partner_ratings = rng.choice(
        [1, 2, 3, 4, 5], n,
        p=[0.03, 0.07, 0.15, 0.35, 0.40]
    ).astype(float)

    prep_times = rng.integers(5, 50, n)

    weather = rng.choice(
        ["Clear", "Rainy", "Cloudy", "Hot"], n
    )

    traffic = rng.choice(
        ["Low", "Medium", "High"], n,
        p=[0.30, 0.45, 0.25]
    )

    support_contacted = rng.choice(
        [0, 1], n, p=[0.75, 0.25]
    )

    orders = pd.DataFrame({
        "order_id": [f"ORD{i:05d}" for i in range(1, n + 1)],
        "customer_id": rng.choice(customer_ids, n),
        "order_date": order_dates,
        "promised_delivery_time": promised_delivery,
        "actual_delivery_time": actual_delivery,
        "order_value": order_values,
        "distance_km": distances,
        "payment_method": payment_methods,
        "restaurant_category": restaurant_categories,
        "city_tier": city_tiers,
        "membership_tier": membership_tiers,
        "customer_age": customer_ages,
        "customer_rating": customer_ratings,
        "is_refunded": is_refunded,
        "refund_amount": refund_amounts,
        "issue_type": issue_types,
        "delivery_partner_rating": delivery_partner_ratings,
        "prep_time_minutes": prep_times,
        "weather": weather,
        "traffic_level": traffic,
        "support_contacted": support_contacted
    })

    # Add exactly 80 duplicate rows.
    duplicates = orders.sample(
        n=80, random_state=SEED
    )

    raw_orders = pd.concat(
        [orders, duplicates], ignore_index=True
    )

    raw_orders = raw_orders.sample(
        frac=1, random_state=SEED
    ).reset_index(drop=True)

    raw_orders.to_csv(
        RAW_DIR / "orders.csv", index=False
    )

    print("Orders generated successfully.")
    print(f"Total rows: {len(raw_orders)}")
    print(f"Unique order IDs: {raw_orders['order_id'].nunique()}")
    print(f"Refunded unique orders: {orders['is_refunded'].sum()}")
    print(f"Duplicate rows: {len(raw_orders) - raw_orders['order_id'].nunique()}")


# --------------------------------------------------
# 2. Generate support tickets
# --------------------------------------------------

def generate_tickets():
    categories = {
        "Late Delivery": [
            "My order arrived much later than promised.",
            "The delivery partner is taking too long.",
            "My food has not arrived yet."
        ],
        "Missing Item": [
            "One item is missing from my order.",
            "I did not receive the drink I ordered.",
            "Part of my order was not delivered."
        ],
        "Wrong Item": [
            "I received a different item.",
            "The restaurant sent the wrong food.",
            "This is not what I ordered."
        ],
        "Food Quality": [
            "The food arrived cold.",
            "The food quality was disappointing.",
            "The food was spilled inside the package."
        ],
        "Payment Issue": [
            "My payment was deducted twice.",
            "The payment failed but money was deducted.",
            "I need help with my refund transaction."
        ],
        "Cancellation": [
            "I want to cancel my order.",
            "My order was cancelled unexpectedly.",
            "Please help me with cancellation charges."
        ]
    }

    records = []
    ticket_number = 1

    for category, templates in categories.items():
        for _ in range(150):
            customer_number = int(rng.integers(1, 1049))
            order_number = int(rng.integers(1, 4001))

            text = rng.choice(templates)

            records.append({
                "ticket_id": f"TKT{ticket_number:05d}",
                "customer_id": f"CUST{customer_number:04d}",
                "order_id": f"ORD{order_number:05d}",
                "ticket_text": text,
                "category": category,
                "created_at": random_dates(
                    "2025-01-01", "2026-11-30", 1
                )[0],
                "priority": rng.choice(
                    ["Low", "Medium", "High"]
                )
            })

            ticket_number += 1

    tickets = pd.DataFrame(records)
    tickets = tickets.sample(
        frac=1, random_state=SEED
    ).reset_index(drop=True)

    tickets.to_csv(
        RAW_DIR / "tickets.csv", index=False
    )

    print("\nTickets generated successfully.")
    print(f"Total tickets: {len(tickets)}")
    print(tickets["category"].value_counts())


# --------------------------------------------------
# 3. Generate policy document
# --------------------------------------------------

def generate_policies():
    policies = [
        ("P01", "Late Delivery",
         "Customers may be eligible for compensation when delivery exceeds the promised time. Eligibility depends on the delay and order circumstances."),

        ("P02", "Missing Items",
         "Customers should report missing items through support. Verified missing items may qualify for a partial refund."),

        ("P03", "Wrong Items",
         "When an incorrect item is delivered, support may arrange a replacement or an eligible refund."),

        ("P04", "Food Quality",
         "Food quality complaints require a description of the issue. Evidence may be requested before compensation."),

        ("P05", "Order Cancellation",
         "Cancellation eligibility depends on the preparation and dispatch status of the order."),

        ("P06", "Refund Processing",
         "Approved refunds are returned through the applicable payment method. Processing time may vary by payment provider."),

        ("P07", "Payment Failures",
         "If payment is deducted but the order is not confirmed, the transaction should be investigated before another payment is requested."),

        ("P08", "Membership Benefits",
         "Membership benefits depend on the active membership tier and the conditions applicable to each benefit."),

        ("P09", "Delivery Partner Conduct",
         "Complaints about delivery partner conduct should be recorded and reviewed by the appropriate operations team."),

        ("P10", "Duplicate Orders",
         "Customers reporting duplicate orders should provide the relevant order details so that transactions can be verified."),

        ("P11", "Compensation Limits",
         "Compensation must follow the applicable order-level eligibility rules and authorised limits. Support agents must not promise unapproved amounts."),

        ("P12", "Escalation",
         "Cases involving safety, repeated service failures, unresolved payment disputes or exceptional circumstances should be escalated.")
    ]

    with open(RAW_DIR / "policies.md", "w", encoding="utf-8") as file:
        file.write("# Swiggy Care Copilot - Support Policies\n\n")
        file.write(
            "> Synthetic policies created for this academic project. "
            "They are not official Swiggy policies.\n\n"
        )

        for policy_id, title, content in policies:
            file.write(f"## {policy_id}: {title}\n\n")
            file.write(content + "\n\n")


# --------------------------------------------------
# Main execution
# --------------------------------------------------

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating synthetic Swiggy Care Copilot data...")
    print(f"Random seed: {SEED}\n")

    generate_orders()
    generate_tickets()
    generate_policies()

    print("\nAll synthetic data files generated.")
    print(f"Output directory: {RAW_DIR}")


if __name__ == "__main__":
    main()
