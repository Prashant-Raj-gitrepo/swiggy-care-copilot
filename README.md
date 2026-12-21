# Swiggy Care Copilot

**An end-to-end AI-powered customer support, refund-risk prediction and policy-answering system.**

Swiggy Care Copilot is an academic AI/ML capstone project that combines structured machine learning, natural language processing, retrieval-augmented generation (RAG), tool-based agents, conversation memory and REST API deployment.

This project uses synthetic data and simulated customer-support policies. It is not affiliated with Swiggy and is not intended for production deployment.

---

## 1. Project Objectives

- Predict the probability of a customer requesting a refund.
- Identify customer segments using unsupervised learning.
- Automatically classify and route customer-support tickets.
- Retrieve relevant customer-support policies using semantic search.
- Generate grounded, policy-based answers with citations.
- Implement a tool-calling agent with multi-turn conversation memory.
- Expose the system through FastAPI endpoints.
- Support real-time and vectorized batch inference.

## 2. System Architecture

```mermaid
flowchart TD
    A[Raw Synthetic Data] --> B[Data Audit and Feature Engineering]
    B --> C[Customer Segmentation]
    C --> D[Refund Risk Model]
    A --> E[Ticket Classification]
    A --> F[Policy Documents]
    F --> G[Vector Retrieval]
    G --> H[Grounded Mock LLM]
    D --> I[Agent Tools]
    H --> I
    E --> J[Support Agent]
    I --> J
    K[Conversation Memory] <--> J
    D --> L[FastAPI]
    E --> L
    J --> L
    D --> M[Batch Inference]
```

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming | Python 3.11 |
| Data processing | NumPy, Pandas |
| Machine learning | Scikit-learn, XGBoost |
| Deep learning | PyTorch CPU |
| NLP | NLTK, TF-IDF |
| Sentence embeddings | all-MiniLM-L6-v2 |
| Retrieval | Cosine similarity |
| Model serialization | Joblib, PyTorch |
| API framework | FastAPI |
| Application server | Uvicorn |
| Version control | Git and GitHub |

## 4. Dataset Overview

| Attribute | Value |
|---|---:|
| Raw order records | 4,080 |
| Exact duplicate orders | 80 |
| Unique order records | 4,000 |
| Unique customers | 1,048 |
| Support tickets | 900 |
| Ticket categories | 6 |
| Policy sections | 12 |
| Refund-positive orders | 427 |
| Refund-negative orders | 3,573 |
| Refund-positive proportion | 10.675% |
| Final predictive features | 25 |

The dataset includes missing values, duplicate records, numerical outliers and class imbalance to simulate common data-quality challenges.

All records are synthetic and do not represent actual Swiggy customers.

## 5. Implementation: Parts A–F

### Part A — Data Preparation and Exploratory Analysis

- Data loading and schema inspection.
- Missing-value and duplicate detection.
- Numerical and categorical feature analysis.
- Outlier identification.
- Refund-target distribution analysis.
- Date and delivery-related feature engineering.

**Reference:** `docs/data_audit_report.md`

### Part B — Refund Risk Prediction

The following models were compared using stratified training and testing splits and five-fold cross-validation:

| Model | Mean CV ROC-AUC |
|---|---:|
| Logistic Regression — L1 | 0.6649 |
| Logistic Regression — L2 | 0.6625 |
| Random Forest | 0.6807 |
| XGBoost | 0.6650 |

Random Forest was selected as the champion based on cross-validation ROC-AUC.

#### Champion model test results

| Metric | Result |
|---|---:|
| Accuracy | 0.5238 |
| Precision | 0.1337 |
| Recall | 0.6353 |
| F1-score | 0.2209 |
| ROC-AUC | 0.6267 |
| Average precision | 0.1932 |
| Decision threshold | 0.40 |

#### Confusion matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 365 | 350 |
| Positive | 31 | 54 |

The decision threshold was selected using out-of-fold predictions and a simulated business cost of INR 15 per false positive and INR 120 per false negative.

The selected threshold produced a test-set cost of INR 8,970, compared with INR 10,200 for a strategy that flags no orders.

The model supports prioritization for human customer-care review. It does not automatically approve or reject refunds.

#### Customer segmentation

KMeans clustering was evaluated for cluster counts from two to six using silhouette scores.

- Selected clusters: 6
- Silhouette score: 0.2213
- Customers segmented: 1,048

The relatively low silhouette score indicates overlapping customer groups.

**References:**

- `docs/refund_final_evaluation.md`
- `docs/segmentation_report.md`
- `models/model_registry.md`

### Part C — Customer Support Ticket Classification

Two classification approaches were implemented:

1. TF-IDF with Logistic Regression.
2. MiniLM sentence embeddings with a PyTorch multilayer perceptron.

| Model | Validation macro-F1 | Test macro-F1 |
|---|---:|---:|
| TF-IDF + Logistic Regression | 0.6053 | 0.4165 |
| MiniLM + MLP | 0.8864 | 0.7631 |

MiniLM + MLP was selected as the champion.

The neural classifier was trained for 100 epochs, with model selection based on validation performance.

Template-group-based splitting was used to reduce direct template leakage between training, validation and test datasets.

The TF-IDF model did not achieve the target macro-F1 of 0.85. This limitation is reported rather than concealed through test-set tuning.

**References:**

- `docs/text_report.md`
- `docs/mlp_training_history.csv`

### Part D — Retrieval-Augmented Generation

The policy retrieval system compares section-based semantic chunking, fixed-size chunking and keyword retrieval.

| Retrieval method | Hit@1 | Hit@3 |
|---|---:|---:|
| Section-based retrieval | 100% | 100% |
| Fixed-size retrieval | 75% | 100% |
| Keyword retrieval | 91.67% | 100% |

The system uses:

- MiniLM sentence embeddings.
- Persistent vector storage.
- Cosine similarity.
- Top-three policy retrieval.
- A relevance threshold of 0.30.
- Policy citations and refusal responses.
- A deterministic local mock LLM.

The policy-answer evaluation passed 15 of 15 predefined tests, including three out-of-scope questions.

These results apply to the small predefined evaluation set. They do not establish general hallucination-free performance.

**References:**

- `docs/rag_report.md`
- `docs/rag_answer_report.md`
- `docs/rag_answer_evaluation.json`

### Part E — Tool Agent and Conversation Memory

The agent integrates four tools:

| Tool | Responsibility |
|---|---|
| get_order_details | Retrieve order information |
| check_delay_compensation | Evaluate simulated compensation eligibility |
| predict_refund_risk | Estimate refund-request probability |
| search_policy | Retrieve relevant support policies |

The memory system implements:

- A rolling conversation buffer.
- An approximate 150-token buffer budget.
- Persistent key facts within each active session.
- Semantic recall of older conversation messages.
- Session isolation.

#### Evaluation results

| Metric | Result |
|---|---:|
| Multi-turn conversation | 12 turns |
| Fresh-session routing tests | 8/8 |
| Final buffer usage | 134/150 approximate tokens |
| Remembered key facts | 11 |
| Vector memory records | 24 |

The agent uses deterministic intent routing and tool orchestration. It does not require a paid external LLM API.

**Reference:** `docs/agent_evaluation.json`

### Part F — Inference and FastAPI Deployment

The system exposes four endpoints:

| Method | Endpoint | Function |
|---|---|---|
| GET | /health | Application health check |
| POST | /predict-risk | Refund risk prediction |
| POST | /triage | Ticket classification |
| POST | /ask | Conversational customer support |

The refund prediction endpoint accepts both order IDs and prepared model features.

#### API evaluation

| Test suite | Result |
|---|---:|
| API regression tests | 14/14 |
| Feature-based API tests | 6/6 |
| Total automated API tests | 20/20 |
| Logged request-response examples | 22 |

#### Inference benchmark

| Metric | Individual inference | Batch inference |
|---|---:|---:|
| Orders processed | 100 | 4,000 |
| Total processing time | 3,970.15 ms | 173 ms |
| Mean time per order | 39.70 ms | 0.043 ms |
| Median latency | 39.37 ms | N/A |
| P95 latency | 44.56 ms | N/A |

- Batch throughput: 23,148.39 orders/second.
- Per-order speedup: 919.02x.
- Single-versus-batch prediction consistency: 100/100.

The benchmark was performed locally on a CPU with the model warmed up. Batch timing includes CSV reading, validation, prediction and writing. Results are hardware-dependent and are not production performance guarantees.

**References:**

- `docs/api_log.md`
- `docs/api_evaluation.json`
- `docs/feature_api_evaluation.json`
- `docs/inference_benchmark.json`

## 6. Repository Structure

```text
swiggy-care-copilot/
├── app.py
├── generate_data.py
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── models/
├── prompts/
│   └── system_prompt.md
└── src/
    ├── data.py
    ├── audit.py
    ├── features.py
    ├── segments.py
    ├── train.py
    ├── predict.py
    ├── generate_data.py
    ├── generate_tickets.py
    ├── text.py
    ├── rag.py
    ├── llm.py
    ├── tools.py
    ├── memory.py
    ├── agent.py
    ├── inference.py
    ├── inference_test.py
    ├── benchmark.py
    ├── api_tests.py
    ├── feature_api_test.py
    └── generate_api_log.py
```

## 7. Installation and Setup

### Prerequisites

- Python 3.11.
- Git.
- Internet access for initial dependency and pretrained embedding model downloads.
- CPU-based execution is supported.

### Create a virtual environment

Run from the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

### Restore the pretrained MiniLM model

The pretrained embedding model directory is excluded from Git because it is a downloadable dependency.

```powershell
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu').save('models/minilm')"
```

Once downloaded, the embedding model can be loaded locally.

The repository includes the project-trained models and processed datasets. Retraining is not required for ordinary API evaluation.

## 8. Run the Application

Start the server:

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open:

- Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health
- ReDoc: http://127.0.0.1:8000/redoc

### Example refund-risk request

```json
{
  "order_id": "ORD000266"
}
```

### Example ticket-triage request

```json
{
  "text": "The food arrived cold and smelled terrible."
}
```

### Example agent request

```json
{
  "message": "My order ORD000266 arrived late.",
  "session_id": "demo-session"
}
```

A follow-up request can reuse the same session ID:

```json
{
  "message": "Am I eligible for compensation?",
  "session_id": "demo-session"
}
```

Complete feature-based payloads, actual responses and invalid-request examples are available in `docs/api_log.md`.

## 9. Reproduce Evaluation Results

With the API server running, open a second terminal, activate the virtual environment and execute:

```powershell
python -m src.api_tests
python -m src.feature_api_test
python -m src.generate_api_log
```

Run the local inference and agent evaluations:

```powershell
python -m src.inference_test
python -m src.benchmark
python -m src.agent
```

Evaluation reports are saved in the `docs/` directory.

Execution timings may vary across machines.

## 10. Model Versioning

| Version | Model | Role |
|---|---|---|
| v1 | Logistic Regression | Baseline refund model |
| v2 | Random Forest | Champion refund model |
| Ticket TF-IDF v1 | Logistic Regression | Classical NLP baseline |
| Ticket MLP v1 | MiniLM + MLP | Champion ticket classifier |

The model registry and metadata record model identity, evaluation metrics, feature schemas and decision thresholds.

Model promotion should depend on validation performance, business cost, fairness checks and regression testing.

**Reference:** `models/model_registry.md`

## 11. Limitations and Responsible Use

- Synthetic data cannot establish real-world customer representativeness.
- The custom synthetic generator and ticket dataset were revised during development.
- Refund-model precision is relatively low, resulting in false-positive alerts.
- Refund scores have not been independently calibrated.
- The TF-IDF model did not meet the specified performance target.
- Customer segmentation was fitted using the full synthetic customer dataset, which may introduce evaluation leakage.
- Fairness evaluation is limited to available synthetic groups, including Metro and Tier-2 cities.
- Policy evaluation uses a small set of synthetic documents and questions.
- The mock LLM is not equivalent to a general-purpose generative model.
- Conversation memory is process-local and is not retained after a server restart.
- Production authentication, rate limiting and live monitoring are not implemented.
- Compensation rules are academic simulations and must not be treated as official company policies.
- The system is intended to assist human reviewers, not make autonomous financial decisions.

## 12. Future Improvements

- Validate models on representative, appropriately authorized real-world data.
- Improve refund prediction and probability calibration.
- Expand ticket datasets with diverse human-written examples.
- Strengthen out-of-domain detection and prompt-injection defenses.
- Introduce persistent session storage and secure authentication.
- Implement data-drift monitoring and controlled model retraining.
- Conduct broader fairness, robustness and security evaluations.

---

**Academic AI/ML Capstone Project**

Developed as an end-to-end demonstration of machine learning, NLP, RAG, agent orchestration and API deployment.