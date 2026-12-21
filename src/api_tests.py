import json
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError
from uuid import uuid4


ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"

BASE_URL = "http://127.0.0.1:8000"


# 1. SEND HTTP REQUEST

def send_request(endpoint, payload=None):

    method = "GET" if payload is None else "POST"

    data = (
        None
        if payload is None
        else json.dumps(payload).encode("utf-8")
    )

    request = Request(
        BASE_URL + endpoint,
        data=data,
        headers={
            "Content-Type": "application/json"
        },
        method=method,
    )

    start = perf_counter()

    try:

        with urlopen(request, timeout=120) as response:

            status = response.status

            body = json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as error:

        status = error.code

        body = json.loads(
            error.read().decode("utf-8")
        )

    except URLError as error:

        raise RuntimeError(
            "Cannot connect to FastAPI. "
            "Ensure Uvicorn is running."
        ) from error

    latency = (
        perf_counter() - start
    ) * 1000

    return {
        "endpoint": endpoint,
        "method": method,
        "request": payload,
        "status_code": status,
        "response": body,
        "round_trip_latency_ms": round(
            latency, 3
        ),
    }


# 2. EXECUTE AND VALIDATE TEST

def run_test(
    name,
    endpoint,
    payload,
    expected_status,
    validator=None,
):

    result = send_request(
        endpoint,
        payload,
    )

    status_passed = (
        result["status_code"]
        == expected_status
    )

    content_passed = True

    if status_passed and validator:

        try:

            content_passed = bool(
                validator(result["response"])
            )

        except (KeyError, TypeError, ValueError):

            content_passed = False

    passed = (
        status_passed and content_passed
    )

    result.update({
        "test": name,
        "expected_status": expected_status,
        "status_passed": status_passed,
        "content_passed": content_passed,
        "passed": passed,
    })

    print(
        f"{name}: "
        f"{'PASS' if passed else 'FAIL'}"
        f" | HTTP {result['status_code']}"
        f" | {result['round_trip_latency_ms']:.2f} ms"
    )

    if not passed:

        print(
            json.dumps(
                result["response"],
                indent=2,
            )
        )

    return result


# 3. TEST SUITE

def main():

    DOCS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    session_id = str(uuid4())
    fresh_session = str(uuid4())

    tests = [

        (
            "Health check",
            "/health",
            None,
            200,
            lambda r:
                r["status"] == "healthy",
        ),

        (
            "Valid refund prediction",
            "/predict-risk",
            {"order_id": "ORD000266"},
            200,
            lambda r:
                r["status"] == "success"
                and abs(
                    r["refund_risk_score"] - 0.48803
                ) < 0.00001
                and r["refund_risk_flag"] is True,
        ),

        (
            "Unknown order",
            "/predict-risk",
            {"order_id": "ORD999999"},
            404,
            None,
        ),

        (
            "Malformed order ID",
            "/predict-risk",
            {"order_id": "ORD00026"},
            422,
            None,
        ),

        (
            "Missing prediction payload",
            "/predict-risk",
            {},
            422,
            None,
        ),

        (
            "Food quality triage",
            "/triage",
            {
                "text":
                    "The food arrived cold "
                    "and smelled terrible."
            },
            200,
            lambda r:
                r["category"] == "Food Quality"
                and 0 <= r["confidence"] <= 1,
        ),

        (
            "Empty ticket",
            "/triage",
            {"text": ""},
            422,
            None,
        ),

        (
            "Agent order lookup",
            "/ask",
            {
                "message":
                    "My order ORD000266 arrived late.",
                "session_id": session_id,
            },
            200,
            lambda r:
                r["memory"]["key_facts"]["order_id"]
                == "ORD000266"
                and r["memory"]["key_facts"][
                    "delay_minutes"
                ] == 16,
        ),

        (
            "Agent compensation follow-up",
            "/ask",
            {
                "message":
                    "Am I eligible for compensation?",
                "session_id": session_id,
            },
            200,
            lambda r:
                r["memory"]["key_facts"][
                    "compensation_inr"
                ] == 0
                and r["trace"][0]["action"]
                == "check_delay_compensation",
        ),

        (
            "Agent refund risk follow-up",
            "/ask",
            {
                "message":
                    "What is my refund risk?",
                "session_id": session_id,
            },
            200,
            lambda r:
                r["memory"]["key_facts"][
                    "risk_level"
                ] == "High",
        ),

        (
            "Agent policy retrieval",
            "/ask",
            {
                "message":
                    "How will my approved refund be returned?",
                "session_id": session_id,
            },
            200,
            lambda r:
                "[P07]" in r["answer"],
        ),

        (
            "Session isolation",
            "/ask",
            {
                "message":
                    "Am I eligible for compensation?",
                "session_id": fresh_session,
            },
            200,
            lambda r:
                "order ID" in r["answer"]
                and "order_id" not in
                r["memory"]["key_facts"]
                and r["trace"] == [],
        ),

        (
            "Empty agent message",
            "/ask",
            {
                "message": "",
                "session_id": session_id,
            },
            422,
            None,
        ),

        (
            "Out-of-domain question",
            "/ask",
            {
                "message":
                    "Can I receive a refund for a train ticket?",
                "session_id": fresh_session,
            },
            200,
            lambda r:
                r["intent"] == "refused"
                and r["trace"] == [],
        ),
    ]

    print("\n========== API EVALUATION ==========\n")

    results = []

    for test in tests:

        result = run_test(*test)
        results.append(result)

    passed = sum(
        result["passed"]
        for result in results
    )

    summary = {
        "total_tests": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": round(
            passed / len(results), 4
        ),
        "results": results,
    }

    report_path = (
        DOCS_DIR / "api_evaluation.json"
    )

    report_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n========== FINAL SUMMARY ==========")

    print("Total tests:", len(results))
    print("Passed:", passed)
    print("Failed:", len(results) - passed)

    print(
        "Pass rate:",
        f"{summary['pass_rate']:.2%}",
    )

    print(
        "Report saved:",
        report_path,
    )


if __name__ == "__main__":
    main()