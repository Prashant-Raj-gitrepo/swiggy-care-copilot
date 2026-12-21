import json
from pathlib import Path
from uuid import uuid4

from src.api_tests import send_request


ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"


def load_report(filename):

    return json.loads(
        (DOCS_DIR / filename).read_text(
            encoding="utf-8"
        )
    )


def main():

    api = load_report("api_evaluation.json")

    feature_api = load_report(
        "feature_api_evaluation.json"
    )

    benchmark = load_report(
        "inference_benchmark.json"
    )

    results = (
        api["results"]
        + feature_api["results"]
    )

    # Additional valid triage examples.

    additional_tests = [
        (
            "Missing item triage",
            "/triage",
            {
                "text": "One of the items I ordered was missing."
            }
        ),
        (
            "Wrong item triage",
            "/triage",
            {
                "text": "I received a different meal from the one I ordered."
            }
        )
    ]

    for name, endpoint, payload in additional_tests:

        result = send_request(endpoint, payload)

        result["test"] = name

        result["passed"] = (
            result["status_code"] == 200
        )

        results.append(result)

    # Report heading.

    lines = [
        "# Swiggy Care Copilot — API Evaluation Log",
        "",
        "## 1. Environment and server startup",
        "",
        "- Execution: Local CPU",
        "- Framework: FastAPI",
        "- Server: Uvicorn",
        "- Model version: v2",
        "- Refund decision threshold: 0.40",
        "",
        "Server startup command:",
        "",
        "```powershell",
        "python -m uvicorn app:app --host 127.0.0.1 --port 8000",
        "```",
        "",
        "Base URL: `http://127.0.0.1:8000`",
        "",
        "## 2. Automated evaluation results",
        "",
        f"- Existing API tests: {api['passed']}/{api['total_tests']}",
        f"- Feature API tests: {feature_api['passed']}/{feature_api['total_tests']}",
        "",
        "## 3. Actual request-response logs",
        ""
    ]

    # Group logs by endpoint.

    endpoints = [
        "/health",
        "/predict-risk",
        "/triage",
        "/ask"
    ]

    for endpoint in endpoints:

        lines.extend([
            f"### Endpoint: `{endpoint}`",
            ""
        ])

        endpoint_results = [
            r for r in results
            if r["endpoint"] == endpoint
        ]

        for index, result in enumerate(
            endpoint_results, start=1
        ):

            response = result["response"]

            server_latency = (
                response.get("latency_ms", "N/A")
                if isinstance(response, dict)
                else "N/A"
            )

            lines.extend([
                f"#### Example {index}: {result.get('test', endpoint)}",
                "",
                f"- Method: {result['method']}",
                f"- HTTP status: {result['status_code']}",
                f"- Test result: {'PASS' if result['passed'] else 'FAIL'}",
                f"- Round-trip latency: {result['round_trip_latency_ms']:.3f} ms",
                f"- Server-reported latency: {server_latency} ms",
                "",
                "**Request JSON**",
                "",
                "```json",
                json.dumps(
                    result["request"],
                    indent=2,
                    ensure_ascii=False
                ),
                "```",
                "",
                "**Response JSON**",
                "",
                "```json",
                json.dumps(
                    response,
                    indent=2,
                    ensure_ascii=False
                ),
                "```",
                ""
            ])

    # Batch vs real-time timing table.

    lines.extend([
        "## 4. Inference performance benchmark",
        "",
        "| Metric | Individual inference | Batch inference |",
        "|---|---:|---:|",
        f"| Orders | {benchmark['individual_predictions']} | {benchmark['batch_predictions']} |",
        f"| Total time (ms) | {benchmark['individual_total_ms']} | {benchmark['batch_total_seconds'] * 1000:.3f} |",
        f"| Mean time per order (ms) | {benchmark['individual_mean_ms']} | {benchmark['batch_ms_per_order']} |",
        f"| Median latency (ms) | {benchmark['individual_median_ms']} | N/A |",
        f"| P95 latency (ms) | {benchmark['individual_p95_ms']} | N/A |",
        "",
        f"- Batch throughput: {benchmark['batch_orders_per_second']} orders/second.",
        f"- Per-order speedup: {benchmark['per_order_speedup']}x.",
        f"- Prediction consistency: {benchmark['consistency_matches']}/{benchmark['consistency_tests']}.",
        "",
        "The model was warmed up before benchmarking.",
        "Batch timing includes CSV reading, validation, prediction and CSV writing.",
        "These are local inference timings, not production HTTP latency guarantees.",
        "",
        "## 5. Error handling",
        "",
        "- HTTP 200: Successful request.",
        "- HTTP 404: Order not found.",
        "- HTTP 422: Invalid request or missing required fields.",
        "",
        "Invalid requests are rejected without returning fabricated predictions.",
        "",
        "## 6. Limitations",
        "",
        "- Evaluation uses synthetic academic data.",
        "- Session memory is stored in process and is not persistent.",
        "- Production authentication and rate limiting are not implemented.",
        "- Refund-risk predictions support human review rather than automatic refund approval.",
        "- The policy-answering component uses a local mock LLM.",
        ""
    ])

    report_path = DOCS_DIR / "api_log.md"

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    # Verify endpoint coverage.

    print("\n========== API LOG COVERAGE ==========")

    coverage_passed = True

    for endpoint in endpoints:

        records = [
            r for r in results
            if r["endpoint"] == endpoint
        ]

        valid = sum(
            r["status_code"] == 200
            for r in records
        )

        invalid = sum(
            400 <= r["status_code"] < 500
            for r in records
        )

        print(
            f"{endpoint}: "
            f"{valid} valid, {invalid} invalid"
        )

        if endpoint != "/health":

            if valid < 3 or invalid < 1:
                coverage_passed = False

    all_passed = all(
        r["passed"] for r in results
    )

    print("\n========== FINAL SUMMARY ==========")

    print("Total logged requests:", len(results))

    print(
        "Endpoint coverage:",
        "PASS" if coverage_passed else "FAIL"
    )

    print(
        "Request validation:",
        "PASS" if all_passed else "FAIL"
    )

    print("Report saved:", report_path)

    print(
        "Report size:",
        report_path.stat().st_size,
        "bytes"
    )

    assert coverage_passed, "Insufficient API examples."
    assert all_passed, "Some API tests failed."


if __name__ == "__main__":
    main()