
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DOCS_DIR = ROOT / "docs"


def load_data():
    """Load the generated raw datasets."""

    orders = pd.read_csv(RAW_DIR / "orders.csv")
    tickets = pd.read_csv(RAW_DIR / "tickets.csv")

    return orders, tickets


def audit_orders(orders):
    """Generate an audit report for orders."""

    print("\n========== ORDERS DATA AUDIT ==========")

    print("\nDataset shape:")
    print(orders.shape)

    print("\nColumn names:")
    print(orders.columns.tolist())

    print("\nData types:")
    print(orders.dtypes.to_string())

    print("\nMissing values:")
    print(orders.isnull().sum().to_string())

    print("\nDuplicate rows:")
    print(orders.duplicated().sum())

    print("\nUnique orders:")
    print(orders["order_id"].nunique())

    print("\nUnique customers:")
    print(orders["customer_id"].nunique())

    print("\nRefund distribution:")
    print(orders["refund_requested"].value_counts().to_string())

    print("\nNumerical summary:")
    print(orders.describe().round(2).to_string())


def audit_tickets(tickets):
    """Generate an audit report for tickets."""

    print("\n========== TICKETS DATA AUDIT ==========")

    print("\nDataset shape:")
    print(tickets.shape)

    print("\nMissing values:")
    print(tickets.isnull().sum().to_string())

    print("\nDuplicate rows:")
    print(tickets.duplicated().sum())

    print("\nCategory distribution:")
    print(tickets["category"].value_counts().to_string())


def main():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    orders, tickets = load_data()

    audit_orders(orders)
    audit_tickets(tickets)

    print("\nData audit completed successfully.")


if __name__ == "__main__":
    main()
