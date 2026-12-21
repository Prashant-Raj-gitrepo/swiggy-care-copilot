
import pandas as pd


TARGET_COLUMN = "refund_requested"

# Columns that should not be used as model features.
# IDs are identifiers, not meaningful predictive features.
EXCLUDED_COLUMNS = [
    "order_id",
    "customer_id",
    TARGET_COLUMN,
]


def prepare_features(orders):
    """Prepare features and target for refund-risk prediction."""

    data = orders.copy()

    # Remove exact duplicate records before model training.
    data = data.drop_duplicates().copy()

    # Separate target from input features.
    y = data[TARGET_COLUMN].astype(int)

    X = data.drop(columns=EXCLUDED_COLUMNS)
    # Treat customer segment as a categorical feature.
    if "customer_segment" in X.columns:
        X["customer_segment"] = (
            X["customer_segment"].astype(str)
        )
    
    # Calculate delivery delay.
    X["delay_minutes"] = (
        X["actual_delivery_min"]
        - X["promised_eta_min"]
    )

    # Identify whether the order was delivered late.
    X["is_late"] = (
        X["delay_minutes"] > 0
    ).astype(int)

    # Calculate average value per item.
    X["value_per_item"] = (
        X["order_value_inr"]
        / X["items_count"].clip(lower=1)
    )

    # Convert date into useful numerical features.
    X["order_date"] = pd.to_datetime(
        X["order_date"],
        errors="coerce"
    )

    X["order_year"] = X["order_date"].dt.year
    X["order_month"] = X["order_date"].dt.month
    X["order_day"] = X["order_date"].dt.day
    X["order_weekday"] = X["order_date"].dt.dayofweek

    X = X.drop(columns=["order_date"])

    # Identify numerical and categorical columns.
    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    return X, y, numerical_features, categorical_features


if __name__ == "__main__":

    from src.data import load_data

    orders, _ = load_data()

    X, y, numerical, categorical = prepare_features(orders)

    print("Feature preparation completed.")
    print("Feature matrix shape:", X.shape)
    print("Target shape:", y.shape)
    print("Numerical features:", len(numerical))
    print("Categorical features:", len(categorical))
    print("Missing values in features:", X.isnull().sum().sum())
    print("Refund target distribution:")
    print(y.value_counts().to_string())
