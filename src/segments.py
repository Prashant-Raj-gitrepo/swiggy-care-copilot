
from pathlib import Path

import joblib
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

from src.data import load_data


ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
DOCS_DIR = ROOT / "docs"

SEED = 42

SEGMENT_FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]


def main():

    PROCESSED_DIR.mkdir(
        parents=True, exist_ok=True
    )

    MODELS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    DOCS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    # Load and remove duplicate orders.
    orders, _ = load_data()

    orders = orders.drop_duplicates().copy()

    # Create one record per customer.
    customers = (
        orders.groupby("customer_id")[SEGMENT_FEATURES]
        .mean()
        .reset_index()
    )

    print("Unique orders:", len(orders))
    print("Unique customers:", len(customers))

    X = customers[SEGMENT_FEATURES]

    # Standardise customer features.
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    results = []

    # Compare different numbers of clusters.
    for k in range(2, 7):

        model = KMeans(
            n_clusters=k,
            random_state=SEED,
            n_init=10,
        )

        labels = model.fit_predict(X_scaled)

        results.append({
            "k": k,
            "inertia": model.inertia_,
            "silhouette": silhouette_score(
                X_scaled, labels
            ),
        })

    results_df = pd.DataFrame(results)

    print("\n========== K-MEANS COMPARISON ==========")

    print(
        results_df.round(4).to_string(index=False)
    )

    # Select K with the highest silhouette score.
    best_k = int(
        results_df.loc[
            results_df["silhouette"].idxmax(),
            "k"
        ]
    )

    print("\nSelected K:", best_k)

    # Fit the final segmentation pipeline.
    segmenter = Pipeline([
        ("scaler", StandardScaler()),
        (
            "kmeans",
            KMeans(
                n_clusters=best_k,
                random_state=SEED,
                n_init=10,
            ),
        ),
    ])

    customers["customer_segment"] = (
        segmenter.fit_predict(X)
    )

    # Summarise customer segments.
    profiles = customers.groupby(
        "customer_segment"
    ).agg(
        customers=("customer_id", "count"),
        avg_orders_90d=("orders_last_90d", "mean"),
        avg_order_value=("avg_order_value_inr", "mean"),
        avg_tenure_days=("customer_tenure_days", "mean"),
    )

    print("\n========== SEGMENT PROFILES ==========")

    print(profiles.round(2).to_string())

    # Attach customer segments to orders.
    orders_model = orders.merge(
        customers[
            ["customer_id", "customer_segment"]
        ],
        on="customer_id",
        how="left",
        validate="many_to_one",
    )

    print("\nFinal orders shape:", orders_model.shape)

    print(
        "Missing segments:",
        orders_model["customer_segment"].isna().sum()
    )

    # Save processed datasets.
    customers.to_csv(
        PROCESSED_DIR / "customer_segments.csv",
        index=False,
    )

    orders_model.to_csv(
        PROCESSED_DIR / "orders_model.csv",
        index=False,
    )

    # Save scaler and K-Means together.
    joblib.dump(
        segmenter,
        MODELS_DIR / "segmenter.pkl",
    )

    # Generate segmentation report.
    report = [
        "# Customer Segmentation",
        "",
        f"Unique customers: {len(customers)}",
        f"Selected K: {best_k}",
        "Random state: 42",
        "",
        "## Clustering features",
        "",
        *[f"- {f}" for f in SEGMENT_FEATURES],
        "",
        "## K-Means comparison",
        "",
        "```text",
        results_df.round(4).to_string(index=False),
        "```",
        "",
        "## Segment profiles",
        "",
        "```text",
        profiles.round(2).to_string(),
        "```",
        "",
        "## Methodology",
        "",
        "- Removed exact duplicate orders.",
        "- Aggregated features using customer-level means.",
        "- Standardised features before clustering.",
        "- Selected K using maximum silhouette score.",
        "",
        "## Limitations",
        "",
        "- Customer data is synthetic.",
        "- Segment IDs are arbitrary cluster labels.",
        "- Clusters are descriptive, not causal.",
        "- Full-dataset clustering is exploratory;",
        "  predictive evaluation requires train-only fitting.",
    ]

    (DOCS_DIR / "segmentation_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\nCustomer segmentation completed successfully.")


if __name__ == "__main__":
    main()
