from typing import Any
from pydantic import ConfigDict
from src.inference import predict_one
from threading import RLock
from time import perf_counter

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.agent import AgentSession, run_agent
from src.text import classify_ticket
from src.tools import (
    validate_order_id,
    predict_refund_risk,
)


# 1. APPLICATION CONFIGURATION

app = FastAPI(
    title="Swiggy Care Copilot",
    description=(
        "Academic AI-powered customer support "
        "and refund-risk prediction system."
    ),
    version="1.0.0",
)


# 2. SESSION STORAGE

SESSIONS = {}
SESSION_LOCK = RLock()


# 3. REQUEST SCHEMAS
class RiskRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    order_id: str = Field(
        pattern=r"^ORD[0-9]{6}$"
    )


class FeatureRiskRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)

    features: dict[str, Any]


class TriageRequest(BaseModel):

    text: str = Field(
        min_length=1,
        max_length=5000,
    )


class AskRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=5000,
    )

    session_id: str = Field(
        min_length=1,
        max_length=100,
    )


# 4. HEALTH ENDPOINT

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "application": "Swiggy Care Copilot",
        "version": "1.0.0",
    }


# 5. REFUND RISK ENDPOINT

@app.post("/predict-risk")
def predict_risk(
    request: RiskRequest | FeatureRiskRequest
):

    start = perf_counter()

    # Mode 1: Direct feature-based prediction

    if isinstance(request, FeatureRiskRequest):

        order = {
            **request.features,
            "customer_id": request.customer_id
        }

        try:

            result = predict_one(order)

        except ValueError as error:

            raise HTTPException(
                status_code=422,
                detail=str(error)
            ) from error

        return {
            "status": "success",
            "prediction_mode": "features",
            **result,
            "latency_ms": round(
                (perf_counter() - start) * 1000,
                3
            )
        }

    # Mode 2: Existing order-ID prediction

    if not validate_order_id(request.order_id):

        raise HTTPException(
            status_code=422,
            detail="Invalid order ID format."
        )

    result = predict_refund_risk(
        request.order_id
    )

    if result["status"] == "error":

        raise HTTPException(
            status_code=404,
            detail=result["error"]
        )

    return {
        **result,
        "prediction_mode": "order_id",
        "latency_ms": round(
            (perf_counter() - start) * 1000,
            3
        )
    }


# 6. TICKET TRIAGE ENDPOINT

@app.post("/triage")
def triage(request: TriageRequest):

    start = perf_counter()

    try:

        result = classify_ticket(
            request.text
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        )

    elapsed = (
        perf_counter() - start
    ) * 1000

    return {
        **result,
        "latency_ms": round(elapsed, 3),
    }


# 7. CONVERSATIONAL AGENT ENDPOINT

@app.post("/ask")
def ask(request: AskRequest):

    start = perf_counter()

    session_id = request.session_id.strip()
    message = request.message.strip()

    if not session_id or not message:

        raise HTTPException(
            status_code=422,
            detail=(
                "Message and session ID "
                "cannot be empty."
            ),
        )

    with SESSION_LOCK:

        if session_id not in SESSIONS:

            SESSIONS[session_id] = AgentSession()

        session = SESSIONS[session_id]

        result = run_agent(
            message,
            session,
        )

    elapsed = (
        perf_counter() - start
    ) * 1000

    return {
        "session_id": session_id,
        **result,
        "latency_ms": round(elapsed, 3),
    }