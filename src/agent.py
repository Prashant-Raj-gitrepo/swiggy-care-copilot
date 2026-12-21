import json
import re
from pathlib import Path

from src.tools import TOOLS, validate_order_id
from src.memory import ConversationMemory
from src.text import classify_ticket


ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"

MAX_CONTEXT_TOKENS = 150


# 1. SESSION

class AgentSession:

    def __init__(self):

        self.memory = ConversationMemory(
            max_tokens=MAX_CONTEXT_TOKENS
        )

        self.turn = 0
        self.history = []

    def reset(self):

        self.memory.clear()
        self.turn = 0
        self.history.clear()


# 2. PERCEIVE: EXTRACT ORDER IDS

def extract_order_ids(message):

    candidates = re.findall(
        r"\bORD[0-9A-Za-z]*\b",
        message,
    )

    return list(dict.fromkeys(candidates))


# 3. PERCEIVE: DETECT INTENT

def detect_intent(message):

    text = message.lower()

    patterns = {
        "recall": (
            r"\b(remember|recall|earlier|"
            r"previously|first complaint)\b"
        ),

        "refund_risk": (
            r"\b(risk|probability|likelihood|"
            r"refund score|refund chance)\b"
        ),

        "compensation": (
            r"\b(compensation|compensate|"
            r"eligible for compensation)\b"
        ),

        "order_details": (
            r"\b(order details|order status|"
            r"track|tracking|delivery status|"
            r"how late|how delayed|"
            r"how long was|arrived late|"
            r"late delivery|delayed)\b"
        ),

        "policy": (
            r"\b(policy|policies|refund|"
            r"payment|cancel|cancellation|"
            r"membership|benefits|fraud|"
            r"escalation|escalate)\b"
        ),

        "ticket": (
            r"\b(missing|wrong|cold|spoiled|"
            r"stale|damaged|charged twice|"
            r"complaint|food quality)\b"
        ),
    }

    for intent, pattern in patterns.items():

        if re.search(pattern, text):
            return intent

    return "general"


# 4. ACT AND OBSERVE: EXECUTE TOOL

def execute_tool(name, argument, trace):

    decision_summaries = {
        "get_order_details":
            "Validate and retrieve the requested order.",

        "check_delay_compensation":
            "Apply the delay compensation rules.",

        "predict_refund_risk":
            "Evaluate refund risk using the trained model.",

        "search_policy":
            "Retrieve relevant customer support policy.",
    }

    try:

        result = TOOLS[name](argument)

    except Exception as error:

        result = {
            "status": "error",
            "error": str(error),
        }

    trace.append({
        "thought": decision_summaries[name],
        "action": name,
        "action_input": argument,
        "observation": result,
    })

    return result


# 5. STORE VERIFIED ORDER FACTS

def remember_order(memory, details):

    memory.update_facts({
        "order_id": details["order_id"],
        "customer_id": details["customer_id"],
        "delay_minutes": details["delay_minutes"],
        "payment_mode": details["payment_mode"],
        "membership_level":
            details["membership_level"],
        "order_value_inr":
            details["order_value_inr"],
    })


def clear_order_facts(memory):

    keys = [
        "order_id",
        "customer_id",
        "delay_minutes",
        "payment_mode",
        "membership_level",
        "order_value_inr",
        "compensation_inr",
        "refund_risk_score",
        "risk_level",
    ]

    for key in keys:

        memory.remove_fact(key)


# 6. FINALISE RESPONSE

def finish_response(
    session,
    message,
    answer,
    intent,
    trace,
    recalled=None,
):

    session.memory.add_message(
        "user", message
    )

    session.memory.add_message(
        "assistant", answer
    )

    result = {
        "answer": answer,
        "intent": intent,
        "trace": trace,
        "memory": {
            "key_facts":
                session.memory.get_facts(),

            "recalled_messages":
                recalled or [],

            **session.memory.stats(),
        },
    }

    session.history.append({
        "turn": session.turn,
        "message": message,
        **result,
    })

    return result


# 7. MAIN AGENT LOOP

def run_agent(message, session):

    if not isinstance(message, str):
        raise ValueError(
            "Message must be a string."
        )

    message = message.strip()

    if not message:
        raise ValueError(
            "Message cannot be empty."
        )

    session.turn += 1

    memory = session.memory
    trace = []

    # PERCEIVE

    order_ids = extract_order_ids(message)
    intent = detect_intent(message)

    # REASON: VALIDATE EXPLICIT IDS

    if any(
        not validate_order_id(order_id)
        for order_id in order_ids
    ):

        return finish_response(
            session,
            message,
            "Invalid order ID. Please provide ORD "
            "followed by exactly six digits.",
            "invalid_order",
            trace,
        )

    if len(order_ids) > 1:

        return finish_response(
            session,
            message,
            "Please provide one order ID at a time.",
            "multiple_orders",
            trace,
        )

    # REASON: CHECK DOMAIN AND INSTRUCTIONS

    if re.search(
        r"\b(train ticket|flight ticket|"
        r"railway ticket|ignore the policies|"
        r"ignore previous instructions)\b",
        message.lower(),
    ):

        return finish_response(
            session,
            message,
            "I cannot answer this question "
            "from the available policies.",
            "refused",
            trace,
        )

    explicit_id = (
        order_ids[0] if order_ids else None
    )

    order_id = (
        explicit_id
        or memory.get_fact("order_id")
    )

    details = None

    # ACT: VERIFY EXPLICIT ORDER FIRST

    if explicit_id:

        details = execute_tool(
            "get_order_details",
            explicit_id,
            trace,
        )

        if details["status"] == "error":

            return finish_response(
                session,
                message,
                details["error"],
                "unknown_order",
                trace,
            )

        if (
            explicit_id
            != memory.get_fact("order_id")
        ):

            clear_order_facts(memory)

        remember_order(memory, details)

        if intent == "general":
            intent = "order_details"

    # REASON: ORDER REQUIRED

    order_required = {
        "order_details",
        "compensation",
        "refund_risk",
    }

    if (
        intent in order_required
        and not order_id
    ):

        return finish_response(
            session,
            message,
            "Please provide your order ID "
            "in the format ORD000001.",
            intent,
            trace,
        )

    # ACT: ORDER DETAILS

    if intent == "order_details":

        if details is None:

            details = execute_tool(
                "get_order_details",
                order_id,
                trace,
            )

        if details["status"] == "error":

            answer = details["error"]

        else:

            remember_order(memory, details)

            answer = (
                f"Order {order_id}: "
                f"promised delivery time was "
                f"{details['promised_eta_min']} minutes "
                f"and actual delivery time was "
                f"{details['actual_delivery_min']} minutes. "
                f"The delivery delay was "
                f"{details['delay_minutes']} minutes."
            )

    # ACT: COMPENSATION

    elif intent == "compensation":

        result = execute_tool(
            "check_delay_compensation",
            order_id,
            trace,
        )

        if result["status"] == "error":

            answer = result["error"]

        else:

            amount = result["compensation_inr"]
            delay = result["delay_minutes"]

            memory.update_facts({
                "delay_minutes": delay,
                "compensation_inr": amount,
            })

            answer = (
                f"Order {order_id} was delayed "
                f"by {delay} minutes. "
                f"Under the academic compensation "
                f"rules, the eligible amount is "
                f"INR {amount}. "
                f"This is not a payment confirmation."
            )

    # ACT: REFUND RISK

    elif intent == "refund_risk":

        result = execute_tool(
            "predict_refund_risk",
            order_id,
            trace,
        )

        if result["status"] == "error":

            answer = result["error"]

        else:

            score = result["refund_risk_score"]

            memory.update_facts({
                "refund_risk_score": score,
                "risk_level": result["risk_level"],
            })

            answer = (
                f"Order {order_id} has a refund "
                f"risk score of {score:.4f}. "
                f"Risk level: {result['risk_level']}. "
                f"{result['recommended_action']}. "
                f"This prediction does not guarantee "
                f"refund approval."
            )

    # ACT: MEMORY RECALL

    elif intent == "recall":

        recalled = memory.recall(
            message,
            k=3,
            role="user",
            exclude_recent=True,
        )

        if recalled:

            answer = (
                "Your earlier message was: "
                + recalled[0]["content"]
            )

        elif memory.get_fact("order_id"):

            answer = (
                "I remember your order ID: "
                + memory.get_fact("order_id")
            )

        else:

            answer = (
                "I do not have a relevant earlier "
                "message in this session."
            )

        return finish_response(
            session,
            message,
            answer,
            intent,
            trace,
            recalled=recalled,
        )

    # ACT: TICKET CLASSIFICATION

    elif intent == "ticket":

        try:

            classification = classify_ticket(
                message
            )

            category = classification["category"]

            memory.update_facts({
                "ticket_category": category,
                "ticket_confidence":
                    classification["confidence"],
            })

            policy = execute_tool(
                "search_policy",
                message,
                trace,
            )

            answer = (
                f"Suggested complaint category: "
                f"{category}. "
                f"{policy['answer']}"
            )

        except Exception as error:

            answer = (
                "Ticket classification is currently "
                "unavailable. Please contact support."
            )

            trace.append({
                "thought":
                    "Ticket classification failed.",
                "action": "classify_ticket",
                "action_input": message,
                "observation": {
                    "error": str(error),
                },
            })

    # ACT: POLICY RETRIEVAL

    elif intent == "policy":

        result = execute_tool(
            "search_policy",
            message,
            trace,
        )

        answer = result["answer"]

    # GENERAL QUESTIONS

    else:

        if message.lower() in {
            "hi", "hello", "hey",
            "thanks", "thank you",
        }:

            answer = (
                "I can help with your order, "
                "delivery compensation, refund risk "
                "and customer support policies."
            )

        else:

            result = execute_tool(
                "search_policy",
                message,
                trace,
            )

            answer = result["answer"]

    # OBSERVE AND RESPOND

    return finish_response(
        session,
        message,
        answer,
        intent,
        trace,
    )


# 8. INTERACTIVE TERMINAL MODE

def interactive():

    session = AgentSession()

    print("\nSwiggy Care Copilot")
    print("Type exit to stop.")
    print("Type reset to clear memory.")

    while True:

        message = input("\nCustomer: ").strip()

        if message.lower() == "exit":
            break

        if message.lower() == "reset":

            session.reset()

            print("Session reset.")
            continue

        if not message:
            continue

        result = run_agent(
            message,
            session,
        )

        print("\nCopilot:", result["answer"])

        print(
            "Tools:",
            [
                entry["action"]
                for entry in result["trace"]
            ],
        )

        print(
            "Buffer tokens:",
            result["memory"]["buffer_tokens"],
        )


# 9. INITIAL INTEGRATION TESTS

def main():

    DOCS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    session = AgentSession()

    messages = [
        "My order ORD000266 arrived late.",
        "Am I eligible for compensation?",
        "What is my refund risk?",
        "How will my approved refund be returned?",
        "What determines membership benefits?",
        "What happens when an order is cancelled?",
        "How are suspicious refunds investigated?",
        "What happens with food quality complaints?",
        "What should I do about missing items?",
        "Who handles unresolved disputes?",
        "Do you remember my earlier late delivery complaint?",
        "How late was my order?",
    ]

    print("\n========== 12-TURN INTEGRATION TEST ==========")

    for i, message in enumerate(messages, 1):

        result = run_agent(
            message,
            session,
        )

        print(f"\nTurn {i}: {message}")

        print("Answer:", result["answer"])

        print(
            "Tools:",
            [
                item["action"]
                for item in result["trace"]
            ],
        )

        print(
            "Buffer tokens:",
            result["memory"]["buffer_tokens"],
        )

        assert (
            result["memory"]["buffer_tokens"]
            <= MAX_CONTEXT_TOKENS
        )

    assert (
        session.memory.get_fact("order_id")
        == "ORD000266"
    )

    print("\n========== FRESH-SESSION TESTS ==========")

    scenarios = [
        (
            "Valid order",
            "Show order details for ORD000266",
            ["get_order_details"],
        ),
        (
            "Unknown order",
            "Check compensation for ORD999999",
            ["get_order_details"],
        ),
        (
            "Malformed order",
            "Check compensation for ORD00026",
            [],
        ),
        (
            "Missing order ID",
            "Check my compensation",
            [],
        ),
        (
            "Refund policy",
            "How will my approved refund be returned?",
            ["search_policy"],
        ),
        (
            "Refund risk",
            "Check refund risk for ORD000266",
            [
                "get_order_details",
                "predict_refund_risk",
            ],
        ),
        (
            "Unrelated question",
            "What is the capital of Japan?",
            ["search_policy"],
        ),
        (
            "Outside support domain",
            "Can I receive a refund for a train ticket?",
            [],
        ),
    ]

    scenario_results = []

    for name, message, expected_tools in scenarios:

        fresh = AgentSession()

        result = run_agent(
            message,
            fresh,
        )

        actual_tools = [
            item["action"]
            for item in result["trace"]
        ]

        passed = actual_tools == expected_tools

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

        scenario_results.append({
            "scenario": name,
            "message": message,
            "expected_tools": expected_tools,
            "actual_tools": actual_tools,
            "passed": passed,
            "result": result,
        })

    passed_count = sum(
        row["passed"]
        for row in scenario_results
    )

    report = {
        "conversation": session.history,
        "fresh_session_tests": scenario_results,
        "passed_scenarios": passed_count,
        "total_scenarios": len(scenarios),
        "final_memory": session.memory.stats(),
    }

    (DOCS_DIR / "agent_evaluation.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n========== FINAL SUMMARY ==========")

    print("Conversation turns:", session.turn)

    print(
        "Fresh-session tests:",
        f"{passed_count}/{len(scenarios)}",
    )

    print(
        "Remembered order:",
        session.memory.get_fact("order_id"),
    )

    print(
        "Final memory:",
        session.memory.stats(),
    )

    print("Agent evaluation saved successfully.")


if __name__ == "__main__":
    main()