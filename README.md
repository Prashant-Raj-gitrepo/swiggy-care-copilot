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

### Preliminary experiments

The files `src/train_initial.py`, `src/tune_threshold.py`, `models/refund_model.joblib`, `models/refund_metadata.json` and `docs/threshold_report.md` represent preliminary refund-model experiments. Their metrics and thresholds are not the final production-candidate results. The final application uses `models/model_v2.pkl` and `models/model_metadata.json`, with a decision threshold of 0.40. The final evaluation is documented in `docs/refund_final_evaluation.md`.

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

## 13. Model Card

### Model identity

| Attribute | Description |
|---|---|
| Model name | Swiggy Care Refund Risk Predictor |
| Version | v2 |
| Algorithm | Random Forest Classifier |
| Framework | Scikit-learn |
| Model artifact | `models/model_v2.pkl` |
| Metadata | `models/model_metadata.json` |
| Training records | 3,200 |
| Testing records | 800 |
| Input features | 25 |
| Output | Refund-request risk score and decision flag |
| Decision threshold | 0.40 |
| Random seed | 42 |

### Intended use

The model is designed to identify orders that may require proactive customer-support review based on delivery conditions, order characteristics and customer-related features.

### Out-of-scope use

The model must not be used to automatically reject refunds, penalize customers, determine fraudulent behaviour or make autonomous financial decisions.

### Training and evaluation

The model was trained on synthetic food-delivery records using a stratified 80:20 training-test split and five-fold cross-validation.

The Random Forest champion was selected using mean cross-validation ROC-AUC.

| Evaluation metric | Result |
|---|---:|
| Mean CV ROC-AUC | 0.6807 |
| CV ROC-AUC standard deviation | 0.0460 |
| Test ROC-AUC | 0.6267 |
| Average precision | 0.1932 |
| Precision | 0.1337 |
| Recall | 0.6353 |
| F1-score | 0.2209 |
| Test business cost | INR 8,970 |

### Threshold selection

The decision threshold was selected by minimizing simulated business cost using out-of-fold training predictions.

| Threshold | Estimated OOF cost (INR) |
|---|---:|
| 0.20 | 42,840 |
| 0.30 | 38,400 |
| 0.40 | 30,750 |
| 0.50 | 31,590 |

The selected threshold of 0.40 prioritizes identifying potentially problematic orders while accounting for false-positive review costs.

### Explainability

The most influential features according to Random Forest impurity-based importance were:

| Feature | Importance |
|---|---:|
| Delivery delay | 0.1906 |
| Actual delivery time | 0.1227 |
| Restaurant rating | 0.0900 |
| Late-delivery indicator | 0.0721 |
| Order value | 0.0503 |

Permutation importance was also evaluated. Feature importance indicates predictive association and should not be interpreted as proof of causation.

### Fairness evaluation

| Metric | Metro | Tier-2 |
|---|---:|---:|
| Test records | 296 | 504 |
| Actual positive records | 29 | 56 |
| Flag rate | 49.66% | 50.99% |
| Recall | 72.41% | 58.93% |
| Precision | 14.29% | 12.84% |

The absolute recall gap is approximately 13.49 percentage points.

Although flag rates are similar, the difference in recall indicates that the model identifies refund-positive orders more effectively in the Metro group. Further investigation is required before deployment.

### Ethical considerations and limitations

- The model was trained on synthetic data.
- Low precision may create unnecessary customer-support reviews.
- Risk scores have not been independently calibrated.
- Group-level fairness results do not establish individual fairness.
- The relatively small positive sample sizes limit confidence in subgroup comparisons.
- Predictions require human oversight.

Detailed evidence is available in `docs/refund_final_evaluation.md`.

## 14. Monitoring and Retraining Strategy

The following monitoring framework is proposed for a future production deployment. Continuous monitoring is not currently implemented in this academic prototype.

### Monitoring metrics and triggers

| Monitoring area | Metric | Proposed investigation trigger |
|---|---|---|
| Data quality | Missing-value rate | Increase of more than 5 percentage points from baseline |
| Schema validation | Missing or invalid required features | Any unexpected schema failure |
| Data drift | Population Stability Index | PSI greater than 0.20 |
| Refund model | ROC-AUC | Decline of more than 0.05 from validated baseline |
| Refund model | Recall | Decline of more than 10 percentage points |
| Business impact | Cost per 1,000 evaluated orders | Increase greater than 20% |
| Fairness | Recall gap between customer groups | Gap greater than 10 percentage points |
| Ticket classification | Macro-F1 | Decline greater than 0.05 |
| RAG retrieval | Hit@3 | Below 90% on an updated evaluation set |
| API reliability | HTTP 5xx error rate | Greater than 1% |
| API performance | P95 response latency | Greater than 500 ms for prediction requests |

These thresholds are proposed operational starting points, not validated production service-level agreements.

The current synthetic fairness evaluation already exceeds the proposed recall-gap trigger and would require investigation.

### Monitoring frequency

- Real-time: API errors and request latency.
- Daily: input validation, missing values and prediction distributions.
- Weekly: data drift, ticket-classification quality and retrieval performance.
- Monthly: refund-model performance, fairness and business cost when verified outcome labels are available.

### Retraining workflow

1. Collect authorized and representative recent data.
2. Validate schema, missing values, duplicates and outliers.
3. Investigate data drift and changes in customer behaviour.
4. Train candidate models using reproducible data splits.
5. Compare candidates against the existing champion.
6. Re-evaluate classification thresholds using business cost.
7. Perform fairness, robustness and regression testing.
8. Obtain human approval before promoting a new model.
9. Update model metadata and version registry.
10. Retain the previous champion for rollback.

Retraining should be triggered by sustained performance degradation or material data drift, rather than performed automatically after every monitoring alert.

### Rollback strategy

A newly promoted model should receive a unique version identifier. The previous model artifact, feature schema, preprocessing pipeline and decision threshold should be retained.

If the new model introduces unacceptable performance degradation, fairness issues or API failures, restore the previously approved model version and its associated metadata.

## 15. Responsible AI Checklist

| No. | Responsible AI requirement | Status | Evidence and explanation |
|---|---|---|---|
| 1 | Data representativeness | Not met | Synthetic data cannot establish real-world representativeness. See Sections 4 and 11. |
| 2 | Missing data and outliers handled | Not met | Missing values are handled through preprocessing and outliers are identified, but comprehensive outlier-treatment effectiveness has not been established. See `docs/data_audit_report.md` and `src/train.py`. |
| 3 | Bias evaluated across all relevant groups | Not met | Metro and Tier-2 groups were evaluated, but comprehensive subgroup fairness was not established. See Section 13. |
| 4 | Stability under cross-validation | Met | Five-fold cross-validation and variability reporting were performed. The champion CV ROC-AUC is 0.6807 with standard deviation 0.0460. See `docs/refund_final_evaluation.md`. |
| 5 | Explainability | Met | Impurity-based and permutation feature importance were evaluated. See Section 13 and `docs/refund_final_evaluation.md`. |
| 6 | Privacy | Met | The academic prototype uses synthetic customer records and local model inference without external LLM API calls. Production privacy controls would require separate validation. |
| 7 | Human oversight for high-risk decisions | Met | High-risk predictions recommend customer-care review rather than automatic refund approval or rejection. See `src/predict.py` and Section 13. |
| 8 | Continuous monitoring | Not met | A monitoring and retraining strategy is documented in Section 14, but live production monitoring is not implemented. |

### Responsible AI assessment

Four requirements are marked Met within the scope of the academic prototype, and four are marked Not met.

This assessment distinguishes implemented safeguards from proposed future controls. The project is not considered production-ready.

## 16. Final Evaluation Summary

The project demonstrates the integration of structured machine learning, customer segmentation, NLP, semantic retrieval, grounded policy answering, conversation memory, tool orchestration and API deployment.

Key verified results include:

- 4,000 unique orders processed.
- Random Forest refund-risk model with test ROC-AUC of 0.6267.
- MiniLM neural ticket classifier with test macro-F1 of 0.7631.
- Section-based retrieval Hit@1 and Hit@3 of 100% on the predefined evaluation set.
- 15 of 15 predefined policy-answer tests passed.
- Eight of eight fresh-session agent routing tests passed.
- Twenty of twenty automated API tests passed.
- Twenty-two actual API request-response examples documented.
- One hundred of one hundred single-versus-batch inference consistency checks passed.
- Local batch inference throughput of approximately 23,148 orders per second.

The main achievement is the successful integration of all six project components into a functioning local customer-support application.

The primary limitations are synthetic data, modest refund-model performance, the unmet TF-IDF target, restricted fairness evaluation and the absence of production monitoring and security infrastructure.