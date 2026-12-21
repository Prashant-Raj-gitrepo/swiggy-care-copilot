import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.inference import predict_one, predict_batch
from src.predict import load_model


ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT / "data" / "processed"
DOCS_DIR = ROOT / "docs"

INPUT_PATH = PROCESSED_DIR / "inference_input.csv"
OUTPUT_PATH = PROCESSED_DIR / "batch_predictions.csv"


def main():

    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    orders = pd.read_csv(
        INPUT_PATH,
        dtype={"customer_segment": str}
    )

    sample = orders.sample(
        n=100,
        random_state=42
    )

    records = sample.to_dict(orient="records")

    # Warm up the model before timing.

    load_model()
    predict_one(records[0])

    # 1. Individual inference benchmark

    latencies = []
    individual_results = []

    for order in records:

        start = perf_counter()

        result = predict_one(order)

        elapsed = (perf_counter() - start) * 1000

        latencies.append(elapsed)
        individual_results.append(result)

    total_single_ms = sum(latencies)
    mean_single_ms = float(np.mean(latencies))
    median_single_ms = float(np.median(latencies))
    p95_single_ms = float(np.percentile(latencies, 95))

    # 2. Batch inference benchmark

    start = perf_counter()

    batch = predict_batch(
        INPUT_PATH,
        OUTPUT_PATH
    )

    batch_seconds = perf_counter() - start

    batch_ms_per_order = (
        batch_seconds * 1000 / len(batch)
    )

    throughput = len(batch) / batch_seconds

    speedup = mean_single_ms / batch_ms_per_order

    # 3. Consistency across 100 sampled orders

    batch_lookup = batch.set_index("order_id")

    matches = 0

    for order, result in zip(
        records,
        individual_results
    ):

        batch_result = batch_lookup.loc[
            order["order_id"]
        ]

        same_probability = abs(
            result["risk_probability"]
            - batch_result["risk_probability"]
        ) < 0.000001

        same_flag = (
            result["flag"]
            == bool(batch_result["flag"])
        )

        if same_probability and same_flag:
            matches += 1

    # 4. Evaluation summary

    report = {
        "individual_predictions": 100,
        "individual_total_ms": round(total_single_ms, 3),
        "individual_mean_ms": round(mean_single_ms, 3),
        "individual_median_ms": round(median_single_ms, 3),
        "individual_p95_ms": round(p95_single_ms, 3),
        "batch_predictions": len(batch),
        "batch_total_seconds": round(batch_seconds, 3),
        "batch_ms_per_order": round(batch_ms_per_order, 3),
        "batch_orders_per_second": round(throughput, 2),
        "per_order_speedup": round(speedup, 2),
        "consistency_matches": matches,
        "consistency_tests": 100
    }

    report_path = DOCS_DIR / "inference_benchmark.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n========== INDIVIDUAL INFERENCE ==========")

    print("Predictions: 100")
    print(f"Total time: {total_single_ms:.2f} ms")
    print(f"Mean latency: {mean_single_ms:.2f} ms")
    print(f"Median latency: {median_single_ms:.2f} ms")
    print(f"P95 latency: {p95_single_ms:.2f} ms")

    print("\n========== BATCH INFERENCE ==========")

    print("Predictions:", len(batch))
    print(f"Total time: {batch_seconds:.3f} seconds")
    print(f"Time per order: {batch_ms_per_order:.3f} ms")
    print(f"Throughput: {throughput:.2f} orders/sec")

    print("\n========== COMPARISON ==========")

    print(f"Per-order speedup: {speedup:.2f}x")
    print(f"Consistency: {matches}/100")

    print("\nReport saved:", report_path)

    assert matches == 100, "Consistency check failed."


if __name__ == "__main__":
    main()