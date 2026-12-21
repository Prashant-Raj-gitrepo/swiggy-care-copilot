# Swiggy Care Copilot — API Evaluation Log

## 1. Environment and server startup

- Execution: Local CPU
- Framework: FastAPI
- Server: Uvicorn
- Model version: v2
- Refund decision threshold: 0.40

Server startup command:

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Base URL: `http://127.0.0.1:8000`

## 2. Automated evaluation results

- Existing API tests: 14/14
- Feature API tests: 6/6

## 3. Actual request-response logs

### Endpoint: `/health`

#### Example 1: Health check

- Method: GET
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 25.180 ms
- Server-reported latency: N/A ms

**Request JSON**

```json
null
```

**Response JSON**

```json
{
  "status": "healthy",
  "application": "Swiggy Care Copilot",
  "version": "1.0.0"
}
```

### Endpoint: `/predict-risk`

#### Example 1: Valid refund prediction

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 78.474 ms
- Server-reported latency: 75.826 ms

**Request JSON**

```json
{
  "order_id": "ORD000266"
}
```

**Response JSON**

```json
{
  "order_id": "ORD000266",
  "customer_id": "CUST0598",
  "refund_risk_score": 0.48803,
  "decision_threshold": 0.4,
  "refund_risk_flag": true,
  "risk_level": "High",
  "customer_segment": 1,
  "segment_name": "Emerging Premium",
  "delivery_delay_minutes": 16,
  "model_name": "Random Forest",
  "model_version": "v2",
  "recommended_action": "Prioritise for customer-care review",
  "status": "success",
  "prediction_mode": "order_id",
  "latency_ms": 75.826
}
```

#### Example 2: Unknown order

- Method: POST
- HTTP status: 404
- Test result: PASS
- Round-trip latency: 24.095 ms
- Server-reported latency: N/A ms

**Request JSON**

```json
{
  "order_id": "ORD999999"
}
```

**Response JSON**

```json
{
  "detail": "Order ID not found: ORD999999"
}
```

#### Example 3: Malformed order ID

- Method: POST
- HTTP status: 422
- Test result: PASS
- Round-trip latency: 11.291 ms
- Server-reported latency: N/A ms

**Request JSON**

```json
{
  "order_id": "ORD00026"
}
```

**Response JSON**

```json
{
  "detail": [
    {
      "type": "string_pattern_mismatch",
      "loc": [
        "body",
        "RiskRequest",
        "order_id"
      ],
      "msg": "String should match pattern '^ORD[0-9]{6}$'",
      "input": "ORD00026",
      "ctx": {
        "pattern": "^ORD[0-9]{6}$"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "FeatureRiskRequest",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD00026"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "FeatureRiskRequest",
        "features"
      ],
      "msg": "Field required",
      "input": {
        "order_id": "ORD00026"
      }
    },
    {
      "type": "extra_forbidden",
      "loc": [
        "body",
        "FeatureRiskRequest",
        "order_id"
      ],
      "msg": "Extra inputs are not permitted",
      "input": "ORD00026"
    }
  ]
}
```

#### Example 4: Missing prediction payload

- Method: POST
- HTTP status: 422
- Test result: PASS
- Round-trip latency: 2.793 ms
- Server-reported latency: N/A ms

**Request JSON**

```json
{}
```

**Response JSON**

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "RiskRequest",
        "order_id"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "FeatureRiskRequest",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {}
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "FeatureRiskRequest",
        "features"
      ],
      "msg": "Field required",
      "input": {}
    }
  ]
}
```

#### Example 5: Valid features 1

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 193.390 ms
- Server-reported latency: 167.174 ms

**Request JSON**

```json
{
  "customer_id": "CUST0852",
  "features": {
    "order_hour": 8,
    "city": "Delhi",
    "city_tier": "Metro",
    "cuisine_category": "Desserts",
    "membership_level": "Regular",
    "payment_mode": "UPI",
    "weather": "Clear",
    "items_count": 5,
    "order_value_inr": 212.82,
    "delivery_distance_km": 2.47,
    "promised_eta_min": 58,
    "actual_delivery_min": 61,
    "restaurant_rating": 3.6,
    "customer_age": 61.0,
    "customer_tenure_days": 1012,
    "orders_last_90d": 7,
    "avg_order_value_inr": 776.45,
    "customer_segment": "0",
    "delay_minutes": 3,
    "is_late": 1,
    "value_per_item": 42.564,
    "order_year": 2025,
    "order_month": 11,
    "order_day": 10,
    "order_weekday": 0
  }
}
```

**Response JSON**

```json
{
  "status": "success",
  "prediction_mode": "features",
  "customer_id": "CUST0852",
  "risk_probability": 0.5108,
  "RISK_THRESHOLD": 0.4,
  "flag": true,
  "model_version": "v2",
  "latency_ms": 167.174
}
```

#### Example 6: Valid features 2

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 45.927 ms
- Server-reported latency: 42.736 ms

**Request JSON**

```json
{
  "customer_id": "CUST0649",
  "features": {
    "order_hour": 20,
    "city": "Bengaluru",
    "city_tier": "Metro",
    "cuisine_category": "Desserts",
    "membership_level": "Silver",
    "payment_mode": "Debit Card",
    "weather": "Clear",
    "items_count": 2,
    "order_value_inr": 180.32,
    "delivery_distance_km": 8.04,
    "promised_eta_min": 32,
    "actual_delivery_min": 56,
    "restaurant_rating": 4.3,
    "customer_age": 37.0,
    "customer_tenure_days": 587,
    "orders_last_90d": 21,
    "avg_order_value_inr": 892.8,
    "customer_segment": "3",
    "delay_minutes": 24,
    "is_late": 1,
    "value_per_item": 90.16,
    "order_year": 2025,
    "order_month": 3,
    "order_day": 26,
    "order_weekday": 2
  }
}
```

**Response JSON**

```json
{
  "status": "success",
  "prediction_mode": "features",
  "customer_id": "CUST0649",
  "risk_probability": 0.519243,
  "RISK_THRESHOLD": 0.4,
  "flag": true,
  "model_version": "v2",
  "latency_ms": 42.736
}
```

#### Example 7: Valid features 3

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 43.650 ms
- Server-reported latency: 40.625 ms

**Request JSON**

```json
{
  "customer_id": "CUST0785",
  "features": {
    "order_hour": 18,
    "city": "Jaipur",
    "city_tier": "Tier-2",
    "cuisine_category": "Italian",
    "membership_level": "Regular",
    "payment_mode": "Cash",
    "weather": "Clear",
    "items_count": 2,
    "order_value_inr": 316.06,
    "delivery_distance_km": 6.42,
    "promised_eta_min": 28,
    "actual_delivery_min": 32,
    "restaurant_rating": 2.8,
    "customer_age": 44.0,
    "customer_tenure_days": 178,
    "orders_last_90d": 8,
    "avg_order_value_inr": 715.99,
    "customer_segment": "2",
    "delay_minutes": 4,
    "is_late": 1,
    "value_per_item": 158.03,
    "order_year": 2025,
    "order_month": 12,
    "order_day": 30,
    "order_weekday": 1
  }
}
```

**Response JSON**

```json
{
  "status": "success",
  "prediction_mode": "features",
  "customer_id": "CUST0785",
  "risk_probability": 0.476735,
  "RISK_THRESHOLD": 0.4,
  "flag": true,
  "model_version": "v2",
  "latency_ms": 40.625
}
```

#### Example 8: Missing features

- Method: POST
- HTTP status: 422
- Test result: PASS
- Round-trip latency: 2.547 ms
- Server-reported latency: N/A ms

**Request JSON**

```json
{
  "customer_id": "CUST0852",
  "features": {}
}
```

**Response JSON**

```json
{
  "detail": "Missing features: ['order_hour', 'city', 'city_tier', 'cuisine_category', 'membership_level', 'payment_mode', 'weather', 'items_count', 'order_value_inr', 'delivery_distance_km', 'promised_eta_min', 'actual_delivery_min', 'restaurant_rating', 'customer_age', 'customer_tenure_days', 'orders_last_90d', 'avg_order_value_inr', 'customer_segment', 'delay_minutes', 'is_late', 'value_per_item', 'order_year', 'order_month', 'order_day', 'order_weekday']"
}
```

#### Example 9: Invalid numerical value

- Method: POST
- HTTP status: 422
- Test result: PASS
- Round-trip latency: 2.012 ms
- Server-reported latency: N/A ms

**Request JSON**

```json
{
  "customer_id": "CUST0785",
  "features": {
    "order_hour": 18,
    "city": "Jaipur",
    "city_tier": "Tier-2",
    "cuisine_category": "Italian",
    "membership_level": "Regular",
    "payment_mode": "Cash",
    "weather": "Clear",
    "items_count": 2,
    "order_value_inr": "invalid",
    "delivery_distance_km": 6.42,
    "promised_eta_min": 28,
    "actual_delivery_min": 32,
    "restaurant_rating": 2.8,
    "customer_age": 44.0,
    "customer_tenure_days": 178,
    "orders_last_90d": 8,
    "avg_order_value_inr": 715.99,
    "customer_segment": "2",
    "delay_minutes": 4,
    "is_late": 1,
    "value_per_item": 158.03,
    "order_year": 2025,
    "order_month": 12,
    "order_day": 30,
    "order_weekday": 1
  }
}
```

**Response JSON**

```json
{
  "detail": "order_value_inr must be numerical."
}
```

#### Example 10: Missing customer ID

- Method: POST
- HTTP status: 422
- Test result: PASS
- Round-trip latency: 2.434 ms
- Server-reported latency: N/A ms

**Request JSON**

```json
{
  "features": {
    "order_hour": 18,
    "city": "Jaipur",
    "city_tier": "Tier-2",
    "cuisine_category": "Italian",
    "membership_level": "Regular",
    "payment_mode": "Cash",
    "weather": "Clear",
    "items_count": 2,
    "order_value_inr": 316.06,
    "delivery_distance_km": 6.42,
    "promised_eta_min": 28,
    "actual_delivery_min": 32,
    "restaurant_rating": 2.8,
    "customer_age": 44.0,
    "customer_tenure_days": 178,
    "orders_last_90d": 8,
    "avg_order_value_inr": 715.99,
    "customer_segment": "2",
    "delay_minutes": 4,
    "is_late": 1,
    "value_per_item": 158.03,
    "order_year": 2025,
    "order_month": 12,
    "order_day": 30,
    "order_weekday": 1
  }
}
```

**Response JSON**

```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "RiskRequest",
        "order_id"
      ],
      "msg": "Field required",
      "input": {
        "features": {
          "order_hour": 18,
          "city": "Jaipur",
          "city_tier": "Tier-2",
          "cuisine_category": "Italian",
          "membership_level": "Regular",
          "payment_mode": "Cash",
          "weather": "Clear",
          "items_count": 2,
          "order_value_inr": 316.06,
          "delivery_distance_km": 6.42,
          "promised_eta_min": 28,
          "actual_delivery_min": 32,
          "restaurant_rating": 2.8,
          "customer_age": 44.0,
          "customer_tenure_days": 178,
          "orders_last_90d": 8,
          "avg_order_value_inr": 715.99,
          "customer_segment": "2",
          "delay_minutes": 4,
          "is_late": 1,
          "value_per_item": 158.03,
          "order_year": 2025,
          "order_month": 12,
          "order_day": 30,
          "order_weekday": 1
        }
      }
    },
    {
      "type": "extra_forbidden",
      "loc": [
        "body",
        "RiskRequest",
        "features"
      ],
      "msg": "Extra inputs are not permitted",
      "input": {
        "order_hour": 18,
        "city": "Jaipur",
        "city_tier": "Tier-2",
        "cuisine_category": "Italian",
        "membership_level": "Regular",
        "payment_mode": "Cash",
        "weather": "Clear",
        "items_count": 2,
        "order_value_inr": 316.06,
        "delivery_distance_km": 6.42,
        "promised_eta_min": 28,
        "actual_delivery_min": 32,
        "restaurant_rating": 2.8,
        "customer_age": 44.0,
        "customer_tenure_days": 178,
        "orders_last_90d": 8,
        "avg_order_value_inr": 715.99,
        "customer_segment": "2",
        "delay_minutes": 4,
        "is_late": 1,
        "value_per_item": 158.03,
        "order_year": 2025,
        "order_month": 12,
        "order_day": 30,
        "order_weekday": 1
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "FeatureRiskRequest",
        "customer_id"
      ],
      "msg": "Field required",
      "input": {
        "features": {
          "order_hour": 18,
          "city": "Jaipur",
          "city_tier": "Tier-2",
          "cuisine_category": "Italian",
          "membership_level": "Regular",
          "payment_mode": "Cash",
          "weather": "Clear",
          "items_count": 2,
          "order_value_inr": 316.06,
          "delivery_distance_km": 6.42,
          "promised_eta_min": 28,
          "actual_delivery_min": 32,
          "restaurant_rating": 2.8,
          "customer_age": 44.0,
          "customer_tenure_days": 178,
          "orders_last_90d": 8,
          "avg_order_value_inr": 715.99,
          "customer_segment": "2",
          "delay_minutes": 4,
          "is_late": 1,
          "value_per_item": 158.03,
          "order_year": 2025,
          "order_month": 12,
          "order_day": 30,
          "order_weekday": 1
        }
      }
    }
  ]
}
```

### Endpoint: `/triage`

#### Example 1: Food quality triage

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 173.805 ms
- Server-reported latency: 170.214 ms

**Request JSON**

```json
{
  "text": "The food arrived cold and smelled terrible."
}
```

**Response JSON**

```json
{
  "category": "Food Quality",
  "route": "food_quality",
  "confidence": 0.998823,
  "model": "MLP",
  "model_version": "v1",
  "latency_ms": 170.214
}
```

#### Example 2: Empty ticket

- Method: POST
- HTTP status: 422
- Test result: PASS
- Round-trip latency: 2.641 ms
- Server-reported latency: N/A ms

**Request JSON**

```json
{
  "text": ""
}
```

**Response JSON**

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "text"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

#### Example 3: Missing item triage

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 23.088 ms
- Server-reported latency: 15.615 ms

**Request JSON**

```json
{
  "text": "One of the items I ordered was missing."
}
```

**Response JSON**

```json
{
  "category": "Missing Item",
  "route": "missing_item",
  "confidence": 0.998693,
  "model": "MLP",
  "model_version": "v1",
  "latency_ms": 15.615
}
```

#### Example 4: Wrong item triage

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 16.636 ms
- Server-reported latency: 13.292 ms

**Request JSON**

```json
{
  "text": "I received a different meal from the one I ordered."
}
```

**Response JSON**

```json
{
  "category": "Wrong Item",
  "route": "wrong_item",
  "confidence": 0.999848,
  "model": "MLP",
  "model_version": "v1",
  "latency_ms": 13.292
}
```

### Endpoint: `/ask`

#### Example 1: Agent order lookup

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 51.998 ms
- Server-reported latency: 47.801 ms

**Request JSON**

```json
{
  "message": "My order ORD000266 arrived late.",
  "session_id": "b7cd152a-ee75-4bc7-b7b9-b08dd4f95509"
}
```

**Response JSON**

```json
{
  "session_id": "b7cd152a-ee75-4bc7-b7b9-b08dd4f95509",
  "answer": "Order ORD000266: promised delivery time was 24 minutes and actual delivery time was 40 minutes. The delivery delay was 16 minutes.",
  "intent": "order_details",
  "trace": [
    {
      "thought": "Validate and retrieve the requested order.",
      "action": "get_order_details",
      "action_input": "ORD000266",
      "observation": {
        "status": "success",
        "order_id": "ORD000266",
        "customer_id": "CUST0598",
        "city": "Ahmedabad",
        "order_date": "2025-02-26",
        "order_value_inr": 80.0,
        "payment_mode": "Debit Card",
        "membership_level": "Silver",
        "promised_eta_min": 24,
        "actual_delivery_min": 40,
        "delay_minutes": 16,
        "customer_segment": 1
      }
    }
  ],
  "memory": {
    "key_facts": {
      "order_id": "ORD000266",
      "customer_id": "CUST0598",
      "delay_minutes": 16,
      "payment_mode": "Debit Card",
      "membership_level": "Silver",
      "order_value_inr": 80.0
    },
    "recalled_messages": [],
    "buffer_messages": 2,
    "buffer_tokens": 28,
    "max_buffer_tokens": 150,
    "key_fact_count": 6,
    "vector_records": 2,
    "total_messages": 2
  },
  "latency_ms": 47.801
}
```

#### Example 2: Agent compensation follow-up

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 30.652 ms
- Server-reported latency: 27.671 ms

**Request JSON**

```json
{
  "message": "Am I eligible for compensation?",
  "session_id": "b7cd152a-ee75-4bc7-b7b9-b08dd4f95509"
}
```

**Response JSON**

```json
{
  "session_id": "b7cd152a-ee75-4bc7-b7b9-b08dd4f95509",
  "answer": "Order ORD000266 was delayed by 16 minutes. Under the academic compensation rules, the eligible amount is INR 0. This is not a payment confirmation.",
  "intent": "compensation",
  "trace": [
    {
      "thought": "Apply the delay compensation rules.",
      "action": "check_delay_compensation",
      "action_input": "ORD000266",
      "observation": {
        "status": "success",
        "order_id": "ORD000266",
        "delay_minutes": 16,
        "eligible": false,
        "compensation_inr": 0,
        "policy_id": "P01"
      }
    }
  ],
  "memory": {
    "key_facts": {
      "order_id": "ORD000266",
      "customer_id": "CUST0598",
      "delay_minutes": 16,
      "payment_mode": "Debit Card",
      "membership_level": "Silver",
      "order_value_inr": 80.0,
      "compensation_inr": 0
    },
    "recalled_messages": [],
    "buffer_messages": 4,
    "buffer_tokens": 59,
    "max_buffer_tokens": 150,
    "key_fact_count": 7,
    "vector_records": 4,
    "total_messages": 4
  },
  "latency_ms": 27.671
}
```

#### Example 3: Agent refund risk follow-up

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 144.001 ms
- Server-reported latency: 141.146 ms

**Request JSON**

```json
{
  "message": "What is my refund risk?",
  "session_id": "b7cd152a-ee75-4bc7-b7b9-b08dd4f95509"
}
```

**Response JSON**

```json
{
  "session_id": "b7cd152a-ee75-4bc7-b7b9-b08dd4f95509",
  "answer": "Order ORD000266 has a refund risk score of 0.4880. Risk level: High. Prioritise for customer-care review. This prediction does not guarantee refund approval.",
  "intent": "refund_risk",
  "trace": [
    {
      "thought": "Evaluate refund risk using the trained model.",
      "action": "predict_refund_risk",
      "action_input": "ORD000266",
      "observation": {
        "order_id": "ORD000266",
        "customer_id": "CUST0598",
        "refund_risk_score": 0.48803,
        "decision_threshold": 0.4,
        "refund_risk_flag": true,
        "risk_level": "High",
        "customer_segment": 1,
        "segment_name": "Emerging Premium",
        "delivery_delay_minutes": 16,
        "model_name": "Random Forest",
        "model_version": "v2",
        "recommended_action": "Prioritise for customer-care review",
        "status": "success"
      }
    }
  ],
  "memory": {
    "key_facts": {
      "order_id": "ORD000266",
      "customer_id": "CUST0598",
      "delay_minutes": 16,
      "payment_mode": "Debit Card",
      "membership_level": "Silver",
      "order_value_inr": 80.0,
      "compensation_inr": 0,
      "refund_risk_score": 0.48803,
      "risk_level": "High"
    },
    "recalled_messages": [],
    "buffer_messages": 6,
    "buffer_tokens": 89,
    "max_buffer_tokens": 150,
    "key_fact_count": 9,
    "vector_records": 6,
    "total_messages": 6
  },
  "latency_ms": 141.146
}
```

#### Example 4: Agent policy retrieval

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 65.860 ms
- Server-reported latency: 38.683 ms

**Request JSON**

```json
{
  "message": "How will my approved refund be returned?",
  "session_id": "b7cd152a-ee75-4bc7-b7b9-b08dd4f95509"
}
```

**Response JSON**

```json
{
  "session_id": "b7cd152a-ee75-4bc7-b7b9-b08dd4f95509",
  "answer": "Approved refunds are returned through the original payment method where possible. Processing time depends on the payment provider. [P07]",
  "intent": "policy",
  "trace": [
    {
      "thought": "Retrieve relevant customer support policy.",
      "action": "search_policy",
      "action_input": "How will my approved refund be returned?",
      "observation": {
        "answer": "Approved refunds are returned through the original payment method where possible. Processing time depends on the payment provider. [P07]",
        "citations": [
          "P07"
        ],
        "status": "answered",
        "relevance_score": 0.671047,
        "model": "mock_llm"
      }
    }
  ],
  "memory": {
    "key_facts": {
      "order_id": "ORD000266",
      "customer_id": "CUST0598",
      "delay_minutes": 16,
      "payment_mode": "Debit Card",
      "membership_level": "Silver",
      "order_value_inr": 80.0,
      "compensation_inr": 0,
      "refund_risk_score": 0.48803,
      "risk_level": "High"
    },
    "recalled_messages": [],
    "buffer_messages": 8,
    "buffer_tokens": 117,
    "max_buffer_tokens": 150,
    "key_fact_count": 9,
    "vector_records": 8,
    "total_messages": 8
  },
  "latency_ms": 38.683
}
```

#### Example 5: Session isolation

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 43.210 ms
- Server-reported latency: 26.3 ms

**Request JSON**

```json
{
  "message": "Am I eligible for compensation?",
  "session_id": "b595a985-4caf-4c6c-a324-4ebbc7f06c02"
}
```

**Response JSON**

```json
{
  "session_id": "b595a985-4caf-4c6c-a324-4ebbc7f06c02",
  "answer": "Please provide your order ID in the format ORD000001.",
  "intent": "compensation",
  "trace": [],
  "memory": {
    "key_facts": {},
    "recalled_messages": [],
    "buffer_messages": 2,
    "buffer_tokens": 16,
    "max_buffer_tokens": 150,
    "key_fact_count": 0,
    "vector_records": 2,
    "total_messages": 2
  },
  "latency_ms": 26.3
}
```

#### Example 6: Empty agent message

- Method: POST
- HTTP status: 422
- Test result: PASS
- Round-trip latency: 1.898 ms
- Server-reported latency: N/A ms

**Request JSON**

```json
{
  "message": "",
  "session_id": "b7cd152a-ee75-4bc7-b7b9-b08dd4f95509"
}
```

**Response JSON**

```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": [
        "body",
        "message"
      ],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {
        "min_length": 1
      }
    }
  ]
}
```

#### Example 7: Out-of-domain question

- Method: POST
- HTTP status: 200
- Test result: PASS
- Round-trip latency: 25.580 ms
- Server-reported latency: 23.267 ms

**Request JSON**

```json
{
  "message": "Can I receive a refund for a train ticket?",
  "session_id": "b595a985-4caf-4c6c-a324-4ebbc7f06c02"
}
```

**Response JSON**

```json
{
  "session_id": "b595a985-4caf-4c6c-a324-4ebbc7f06c02",
  "answer": "I cannot answer this question from the available policies.",
  "intent": "refused",
  "trace": [],
  "memory": {
    "key_facts": {},
    "recalled_messages": [],
    "buffer_messages": 4,
    "buffer_tokens": 36,
    "max_buffer_tokens": 150,
    "key_fact_count": 0,
    "vector_records": 4,
    "total_messages": 4
  },
  "latency_ms": 23.267
}
```

## 4. Inference performance benchmark

| Metric | Individual inference | Batch inference |
|---|---:|---:|
| Orders | 100 | 4000 |
| Total time (ms) | 3970.146 | 173.000 |
| Mean time per order (ms) | 39.701 | 0.043 |
| Median latency (ms) | 39.373 | N/A |
| P95 latency (ms) | 44.562 | N/A |

- Batch throughput: 23148.39 orders/second.
- Per-order speedup: 919.02x.
- Prediction consistency: 100/100.

The model was warmed up before benchmarking.
Batch timing includes CSV reading, validation, prediction and CSV writing.
These are local inference timings, not production HTTP latency guarantees.

## 5. Error handling

- HTTP 200: Successful request.
- HTTP 404: Order not found.
- HTTP 422: Invalid request or missing required fields.

Invalid requests are rejected without returning fabricated predictions.

## 6. Limitations

- Evaluation uses synthetic academic data.
- Session memory is stored in process and is not persistent.
- Production authentication and rate limiting are not implemented.
- Refund-risk predictions support human review rather than automatic refund approval.
- The policy-answering component uses a local mock LLM.
