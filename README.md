# Customer Churn Prediction and Retention Analytics System

A production-grade machine learning pipeline, REST API microservice, SQL cohort engine, and Power BI executive dashboard for identifying customer attrition risk and automating retention workflows.

---

## Table of Contents
- [Project Overview](#project-overview)
- [System Architecture](#system-architecture)
- [Repository Structure](#repository-structure)
- [Exploratory Data Analysis and Business Findings](#exploratory-data-analysis-and-business-findings)
- [Data Pipeline and Feature Engineering](#data-pipeline-and-feature-engineering)
- [Model Training and Benchmark Evaluation](#model-training-and-benchmark-evaluation)
- [Threshold Calibration and Precision-Recall Trade-offs](#threshold-calibration-and-precision-recall-trade-offs)
- [Top 15 Feature Importances](#top-15-feature-importances)
- [SQL Cohort Analysis and Risk Stratification](#sql-cohort-analysis-and-risk-stratification)
- [FastAPI Microservice and Real-Time Serving](#fastapi-microservice-and-real-time-serving)
- [GenAI Retention Copilot Implementation](#genai-retention-copilot-implementation)
- [Executive Dashboard (Power BI)](#executive-dashboard-power-bi)
- [Automated Testing and Quality Assurance](#automated-testing-and-quality-assurance)
- [Installation and Quickstart Guide](#installation-and-quickstart-guide)
- [Docker Containerization](#docker-containerization)
- [Financial and Business Impact Analysis](#financial-and-business-impact-analysis)
- [License](#license)

---

## Project Overview

Customer churn directly impacts recurring revenue and profitability. In subscription businesses, acquiring a new customer typically costs five to seven times more than retaining an existing account.

This project analyzes 7,043 customer accounts across 21 demographic, contractual, and service features. The goal is two-fold:
1. Build an end-to-end, leak-free machine learning classification pipeline that accurately identifies accounts at risk of leaving.
2. Translate raw model probabilities into actionable business cohorts using SQL, an interactive Power BI dashboard, a deployable FastAPI microservice, and a GenAI-ready retention copilot.

### Key Problem Addressed: The Accuracy Trap in Churn
In imbalanced datasets (here, approximately 26.5% churn vs 73.5% retained), an off-the-shelf classifier can easily achieve ~80% accuracy simply by predicting that everyone stays. In a business context, that model is ineffective because it misses nearly half of the customers who actually leave (false negatives). This project tackles that issue directly through cost-sensitive learning (`class_weight='balanced'`), threshold tuning, and targeted hyperparameter search on the minority class F1-score.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Data Ingestion & Cleansing"]
        A["Telco Customer Data (7,043 rows)"] --> B["Data Validation & Imputation"]
        B -->|TotalCharges whitespace to 0.0| C["Verified Dataset (0 Duplicates)"]
    end

    subgraph Preprocessing ["2. Leak-Free Preprocessing Pipeline"]
        C --> D["Scikit-Learn ColumnTransformer"]
        D -->|StandardScaler| E["4 Numerical Features"]
        D -->|OneHotEncoder drop='first'| F["15 Categorical Features"]
        E --> G["Combined Clean Feature Matrix (30 Features)"]
        F --> G
    end

    subgraph Modeling ["3. Model Evaluation & Optimization"]
        G --> H["80/20 Stratified Train-Test Split"]
        H --> I["Model Benchmarking<br/>Logistic Regression, Decision Tree, Random Forest"]
        I --> J["Cost-Sensitive Balancing (class_weight='balanced')"]
        J --> K["5-Fold Stratified GridSearchCV (F1-Scoring)"]
        K --> L["Probability Threshold Analysis (0.20 to 0.70)"]
        L --> M["Model Serialization<br/>models/churn_model.joblib"]
    end

    subgraph Serving ["4. Production Serving & Intelligence"]
        M --> N["FastAPI Microservice (app.py)<br/>POST /predict & POST /retention-copilot"]
        M --> O["SQLite Database (customer_churn.db)<br/>SQL Cohort Queries"]
        M --> P["GenAI Retention Copilot (src/retention_copilot.py)"]
        O --> Q["Power BI Dashboard (.pbix)"]
    end
```

---

## Repository Structure

```
customer_churn_project/
|-- src/                                        # Modular production source package
|   |-- __init__.py                             # Package exports
|   |-- pipeline.py                             # Reusable Scikit-Learn ColumnTransformer and Pipeline factory
|   |-- train.py                                # Training and model serialization script
|   |-- predict.py                              # Real-time inference and risk-categorization engine
|   `-- retention_copilot.py                    # GenAI copilot: root-cause diagnosis & tailored email copy
|
|-- models/
|   |-- churn_model.joblib                      # Serialized tuned Random Forest pipeline artifact
|   `-- model_metadata.json                     # Model provenance, hyperparameters, and evaluation metrics
|
|-- tests/
|   |-- test_pipeline.py                        # Feature transformation and encoding resilience tests
|   |-- test_inference.py                       # Single, batch, threshold, and fallback inference tests
|   |-- test_copilot.py                         # GenAI retention copilot and CLV calculation tests
|   `-- test_api.py                             # FastAPI REST endpoints and payload validation tests
|
|-- app.py                                      # Production FastAPI microservice with Swagger docs
|-- Dockerfile                                  # Container configuration for production deployment
|-- requirements.txt                            # Pinned Python package dependencies
|-- .gitignore                                  # Standard data science and Python ignore rules
|
|-- Customer_Churn_Data.xlsx                    # Raw customer dataset (7,043 rows, 21 columns)
|-- Customer_Churn_Prediction.ipynb             # Exploratory notebook: EDA, model search, SQL, thresholds
|-- customer_churn_project_power_bi_dashboard.pbix # Executive Power BI reporting dashboard
|-- customer_churn.db                           # Relational SQLite database with 'customers' table
|
|-- customer_churn_cleaned_data_draft1.csv      # Exported cleaned tabular data
|-- customer_churn_risk_predictions_risk.csv    # Scored dataset with predicted probabilities and risk tiers
|-- PowerBI_Customer_Churn_Data.csv             # Formatted data feed for Power BI
|-- model_comparison.csv                        # Benchmark metrics across all evaluated models
|
|-- all_screenshots/                            # Visual outputs from EDA, pipelines, and evaluation
|   |-- dataset_laod_ss.png
|   |-- customer_churn_bar_graph.png
|   |-- customer_churn_pie_chart.png
|   |-- tenure_distribution_graph.png
|   |-- customer_churn_box_plot.png
|   |-- churn_acc_to_internet_service.png
|   |-- churn_acc_to_techsupport.png
|   |-- customer_churn_bar_graph_acc_to_month.png
|   |-- churn_rate_graph.png
|   |-- model_pipeline.png
|   |-- confusion_matrix_of_logistic_regression.png
|   |-- confustion_matrix_of_decision_tree.png
|   |-- confusion_matrix_tunedrandom_forest.png
|   |-- final_confusion_matrix.png
|   |-- precision_recall_thresold.png
|   |-- top_15feature_random_forest.png
|   `-- gridsearch.png
|
|-- PROJECT_SUMMARY.md                          # Executive brief and project technical summary
`-- README.md                                   # Main project documentation
```

---

## Exploratory Data Analysis and Business Findings

Analysis of 7,043 records revealed distinct structural patterns that correlate directly with customer attrition:

| Feature / Segment | Cohort Finding | Business Context |
| :--- | :--- | :--- |
| **Contract Duration** | Month-to-month: **42.71% churn**<br/>One year: **11.27% churn**<br/>Two year: **2.83% churn** | Month-to-month contracts create virtually zero friction for switching. Long-term commitments reduce churn risk by up to 15x. |
| **Customer Tenure** | 0 to 12 Months: **47.44% churn**<br/>49 to 72 Months: **9.51% churn** | The onboarding and initial ramp period is the highest risk window. Nearly half of all first-year accounts churn. |
| **Payment Method** | Electronic check: **45.29% churn**<br/>Credit card / Bank auto-pay: **~15% churn** | Manual payment methods correlate with higher price sensitivity and payment friction compared to automated recurring methods. |
| **Internet Service** | Fiber optic: **41.89% churn**<br/>DSL: **18.96% churn**<br/>No internet: **7.40% churn** | Fiber optic packages have higher baseline monthly charges ($70 to $100+). Without bundled support, users perceive lower value relative to price. |
| **Add-On Services** | No TechSupport: **41.64% churn**<br/>With TechSupport: **15.17% churn** | Account stickiness increases significantly when auxiliary services like TechSupport and OnlineSecurity are activated. |

![Customer Churn Distribution](all_screenshots/customer_churn_bar_graph.png)
*Figure 1: Target distribution displaying class imbalance (5,174 retained vs 1,869 churned).*

![Tenure Distribution](all_screenshots/tenure_distribution_graph.png)
*Figure 2: Distribution of customer tenure showing high early-tenure concentration and attrition risk.*

![Churn by Contract](all_screenshots/customer_churn_bar_graph_acc_to_month.png)
*Figure 3: Churn rate breakdown across contract types (Month-to-month vs 1-Year vs 2-Year).*

---

## Data Pipeline and Feature Engineering

### 1. Data Cleaning and Sanitization
- The `TotalCharges` field was stored as an `object` string type because 11 rows had blank whitespace characters (`" "`).
- These 11 records corresponded to customers with `tenure = 0` (new accounts that had not yet completed a billing cycle).
- The column was converted using `pd.to_numeric(..., errors='coerce')` and missing values were imputed to `0.0`.
- The dataset was validated for uniqueness (`customerID` uniqueness verified, 0 duplicate rows) and valid continuous bounds (0 negative tenure or charge values).

### 2. Preprocessing Pipeline (`ColumnTransformer`)
To guarantee that no test set data leaked into training transformations, the preprocessing workflow was codified into a single Scikit-Learn pipeline:
- **Numerical Features** (`tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen`): Scaled via `StandardScaler`.
- **Categorical Features** (15 features, including `Contract`, `InternetService`, `PaymentMethod`, etc.): Encoded via `OneHotEncoder(drop='first', handle_unknown='ignore')`.

This produced a final feature matrix of 30 clean, non-collinear input variables.

![Model Pipeline Architecture](all_screenshots/model_pipeline.png)
*Figure 4: Complete Scikit-Learn pipeline structure encapsulating preprocessing and model execution.*

---

## Model Training and Benchmark Evaluation

The cleaned dataset was partitioned using a **stratified 80/20 train/test split** (5,634 training instances, 1,409 hold-out test instances). Six model variations were evaluated to understand the balance between precision, recall, and overall discriminative capacity:

| Model Architecture | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Primary Characteristics |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Logistic Regression (Default)** | 80.70% | 66.04% | 56.15% | 0.6069 | 0.8422 | High accuracy, but misses 43.8% of churners |
| **Balanced Logistic Regression** | 73.88% | 50.52% | **78.34%** | 0.6143 | 0.8417 | Prioritizes recall; higher false positive rate |
| **Decision Tree (Default)** | 72.53% | 48.25% | 47.86% | 0.4805 | 0.6460 | Prone to overfitting without depth limits |
| **Random Forest (Default)** | 78.99% | 62.91% | 50.80% | 0.5621 | 0.8259 | Solid discrimination, but low minority recall |
| **Balanced Random Forest** | 78.85% | 62.67% | 50.27% | 0.5579 | 0.8242 | Cost-weighted trees; limited recall shift |
| **Tuned Random Forest (GridSearch)** | **76.65%** | **54.39%** | **74.60%** | **0.6291** | **0.8405** | **Optimal balance of recall, F1, and AUC** |

### Hyperparameter Optimization (GridSearchCV)
A 5-fold cross-validated grid search was executed over the Random Forest space, optimizing specifically for the minority class F1-score:
- **Best Parameters**: `n_estimators=200`, `max_depth=10`, `min_samples_split=5`, `class_weight='balanced'`
- **Validation F1-Score**: 0.6391
- **Key Outcome**: Limiting tree depth to 10 prevented individual decision branches from memorizing noise, while cost-weighting increased the test recall from **50.80% to 74.60%** (+23.8 percentage points).

![Confusion Matrix Comparison](all_screenshots/final_confusion_matrix.png)
*Figure 5: Final confusion matrix for the Tuned Random Forest model showing 279 true churners correctly flagged out of 374.*

---

## Threshold Calibration and Precision-Recall Trade-offs

A standard classifier assigns class labels at a default probability cutoff of $0.50$. In customer retention, this is rarely optimal because the business cost of an undetected churner ($500+ in lost lifetime value) typically far outweighs the cost of an outreach message or retention discount ($10 to $30).

We evaluated decision thresholds from $0.20$ to $0.70$:

| Threshold ($\tau$) | Precision | Recall | F1 Score | Operational Fit |
| :---: | :---: | :---: | :---: | :--- |
| **0.20** | 41.24% | 85.03% | 0.5552 | Broad retention sweeps; high outreach capacity |
| **0.30** | **52.72%** | **72.46%** | **0.6104** | **Recommended operating threshold** |
| **0.40** | 59.88% | 57.22% | 0.5852 | Moderate intervention budget |
| **0.50** | 62.91% | 50.80% | 0.5621 | Default standard cutoff |
| **0.60** | 68.22% | 39.30% | 0.4991 | Limited retention budget; high-confidence targets only |

![Precision Recall Threshold Analysis](all_screenshots/precision_recall_thresold.png)
*Figure 6: Precision and recall curves across decision thresholds, demonstrating the optimal operating window around 0.30.*

---

## Top 15 Feature Importances

Analysis of the Random Forest ensemble isolates the primary indicators driving customer departure:

![Top 15 Feature Importances](all_screenshots/top_15feature_random_forest.png)
*Figure 7: Top 15 feature importances extracted from the calibrated ensemble.*

1. **TotalCharges (17.92%)**: Long-term spending baseline; accounts with high historical payments show differing sensitivity depending on tenure.
2. **Tenure (16.41%)**: The single strongest protective attribute; customers who stay past 24 months are substantially less likely to leave.
3. **MonthlyCharges (15.04%)**: Direct pricing sensitivity indicator.
4. **Contract: Two year (5.92%)**: Strong structural retention mechanism.
5. **InternetService: Fiber optic (4.20%)**: Higher billing rate paired with service delivery sensitivity.
6. **PaymentMethod: Electronic check (3.64%)**: Friction-heavy billing mechanism.
7. **Contract: One year (2.99%)**: Secondary structural retention mechanism.
8. **OnlineSecurity: Yes (2.95%)**: Value-add service that increases switching costs.
9. **Gender: Male (2.59%)**: Minor demographic variance.
10. **PaperlessBilling: Yes (2.38%)**: Electronic billing engagement factor.
11. **TechSupport: Yes (2.29%)**: Critical service lever reducing unresolved technical frustration.
12. **Partner: Yes (2.10%)**: Household stability attribute.
13. **OnlineBackup: Yes (1.97%)**: Secondary data protection service.
14. **Dependents: Yes (1.95%)**: Family account indicator.
15. **SeniorCitizen (1.78%)**: Demographic bracket with differing service utilization patterns.

---

## SQL Cohort Analysis and Risk Stratification

To make these predictions usable for business analysts without requiring Python, the cleaned data and predictions were written to an SQLite database (`customer_churn.db`).

### Key Analytical Queries

```sql
-- 1. Churn rate breakdown by contract duration
SELECT
    Contract,
    COUNT(*) AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(100.0 * SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END) / COUNT(*), 2) AS churn_rate
FROM customers
GROUP BY Contract
ORDER BY churn_rate DESC;
```

```sql
-- 2. Identification of high-risk, high-value accounts for immediate account team intervention
SELECT
    customerID,
    tenure,
    Contract,
    InternetService,
    MonthlyCharges,
    TotalCharges,
    Churn
FROM customers
WHERE MonthlyCharges >= 70
  AND tenure <= 12
  AND Contract = 'Month-to-month'
ORDER BY MonthlyCharges DESC
LIMIT 20;
```

### Risk Tier Segmentation
Every customer is categorized into one of three operational tiers:
- **Low Risk ($P(\text{churn}) < 0.30$)**: 4,120 customers. Standard relationship management, suitable for cross-selling and up-selling.
- **Medium Risk ($0.30 \le P(\text{churn}) \le 0.60$)**: 1,680 customers. Automated satisfaction checks, product usage prompts, and feature adoption campaigns.
- **High Risk ($P(\text{churn}) > 0.60$)**: 1,243 customers. Immediate proactive outreach by retention specialists with targeted contract conversion offers.

---

## FastAPI Microservice and Real-Time Serving

The model is deployed as a high-performance REST microservice in `app.py`.

### Start the Microservice
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
Access the interactive Swagger UI at `http://localhost:8000/docs`.

### API Sample Request (`POST /predict`)
```bash
curl -X POST "http://localhost:8000/predict?threshold=0.30" \
     -H "Content-Type: application/json" \
     -d '{
       "customerID": "9300-AGZNL",
       "gender": "Female",
       "SeniorCitizen": 0,
       "Partner": "No",
       "Dependents": "No",
       "tenure": 1,
       "PhoneService": "Yes",
       "MultipleLines": "No",
       "InternetService": "Fiber optic",
       "OnlineSecurity": "No",
       "OnlineBackup": "No",
       "DeviceProtection": "No",
       "TechSupport": "No",
       "StreamingTV": "Yes",
       "StreamingMovies": "Yes",
       "Contract": "Month-to-month",
       "PaperlessBilling": "Yes",
       "PaymentMethod": "Electronic check",
       "MonthlyCharges": 94.00,
       "TotalCharges": 94.00
     }'
```

### API Sample Response
```json
{
  "churn_prediction": 1,
  "churn_probability": 0.8733,
  "risk_category": "High Risk",
  "operating_threshold": 0.3,
  "key_risk_factors": [
    "Month-to-month contract (high switching velocity)",
    "Early customer lifecycle (1 months tenure)",
    "Payment method friction (Electronic check)",
    "Fiber optic subscription without TechSupport",
    "High monthly bill ($94.00)"
  ]
}
```

### Batch Prediction Endpoint (`POST /predict/batch`)
```bash
curl -X POST "http://localhost:8000/predict/batch?threshold=0.30" \
     -H "Content-Type: application/json" \
     -d '[
       {"customerID": "CUST-01", "tenure": 2, "MonthlyCharges": 95.0, "Contract": "Month-to-month"},
       {"customerID": "CUST-02", "tenure": 60, "MonthlyCharges": 25.0, "Contract": "Two year"}
     ]'
```

### Health Check Endpoint (`GET /health`)
```bash
curl http://localhost:8000/health
```
```json
{
  "status": "healthy",
  "uptime_seconds": 124.5,
  "model_loaded": true,
  "default_decision_threshold": 0.3,
  "api_version": "1.0.0"
}
```

### Batch Scoring CLI Tool
For automated ETL cron jobs or offline scoring without starting the API server:
```bash
python -m src.predict --input customer_churn_cleaned_data_draft1.csv --output scored_output.csv --threshold 0.30
```

---

## GenAI Retention Copilot Implementation

The service provides a dedicated endpoint (`POST /retention-copilot`) powered by `src/retention_copilot.py` that translates statistical predictions into actionable executive strategy and personalized customer outreach:

```json
{
  "prediction_summary": {
    "churn_prediction": 1,
    "churn_probability": 0.8733,
    "risk_category": "High Risk"
  },
  "retention_plan": {
    "customer_id": "9300-AGZNL",
    "churn_probability": 0.8733,
    "estimated_clv": 6674.0,
    "max_allowable_incentive_usd": 533.92,
    "executive_diagnosis": "Account 9300-AGZNL exhibits a 87.3% probability of departure. Primary systemic drivers include: month-to-month commitment vulnerability, first-year onboarding friction, high-tier fiber service without protective technical assistance, heightened price sensitivity at $94.00/month.",
    "recommended_retention_action": "Offer a 12-month contract renewal incentive with a $14.10/month discount plus 3 months of complimentary TechSupport.",
    "projected_impact": "Projected churn risk reduction: 65% to 18%.",
    "personalized_outreach_draft": "Subject: Exclusive appreciation benefit for your service\n\nDear 9300-AGZNL,\n\nWe noticed you have been with us for 1 month(s), and we want to ensure you are receiving the absolute best performance and value from your Fiber optic connection.\n\nAs a valued customer, we have reserved a special upgrade package for your account:\n- Offer a 12-month contract renewal incentive with a $14.10/month discount plus 3 months of complimentary TechSupport.\n\nYou can activate this benefit with a single click in your customer portal or by replying directly to this message."
  }
}
```

---

## Executive Dashboard (Power BI)

The processed data and risk tiers are integrated into an interactive dashboard (`customer_churn_project_power_bi_dashboard.pbix`). 

Key functional views include:
- **Executive Summary KPI Cards**: Real-time totals for total active customers, gross churn rate (26.54%), total monthly recurring revenue at risk, and high-risk account volume.
- **Cohort Drill-Down Slicers**: Interactive filtering by contract duration, payment type, internet tier, and tenure bands.
- **Customer Action Table**: A prioritized list of high-risk customers sorted by MonthlyCharges and ChurnProbability, designed for account managers to export and work directly.

---

## Automated Testing and Quality Assurance

The repository includes test suites using Python's standard `unittest` framework to verify pipeline transformations and inference reliability:

```bash
# Execute unit and integration tests
python -m unittest discover -s tests -p "test_*.py" -v
```

Expected output:
```
test_batch_prediction_endpoint (tests.test_api.TestAPIEndpoints) ... ok
test_health_endpoint (tests.test_api.TestAPIEndpoints) ... ok
test_invalid_payload_error_handling (tests.test_api.TestAPIEndpoints) ... ok
test_retention_copilot_endpoint (tests.test_api.TestAPIEndpoints) ... ok
test_root_endpoint (tests.test_api.TestAPIEndpoints) ... ok
test_single_prediction_endpoint (tests.test_api.TestAPIEndpoints) ... ok
test_high_risk_customer_plan (tests.test_copilot.TestRetentionCopilot) ... ok
test_low_risk_customer_plan (tests.test_copilot.TestRetentionCopilot) ... ok
test_zero_tenure_boundary_safety (tests.test_copilot.TestRetentionCopilot) ... ok
test_batch_dataframe_prediction (tests.test_inference.TestInference) ... ok
test_decision_threshold_boundaries (tests.test_inference.TestInference) ... ok
test_missing_features_fallback_resilience (tests.test_inference.TestInference) ... ok
test_risk_category_bands (tests.test_inference.TestInference) ... ok
test_single_customer_prediction (tests.test_inference.TestInference) ... ok
test_feature_list_definitions (tests.test_pipeline.TestPipeline) ... ok
test_pipeline_architecture_components (tests.test_pipeline.TestPipeline) ... ok
test_preprocessor_fitting_and_transformation (tests.test_pipeline.TestPipeline) ... ok
test_unknown_categorical_values_resilience (tests.test_pipeline.TestPipeline) ... ok

----------------------------------------------------------------------
Ran 18 tests in 0.622s

OK
```

---

## Installation and Quickstart Guide

### Prerequisites
- Python 3.10 or higher
- Microsoft Power BI Desktop (for `.pbix` dashboard exploration)

### Step 1: Clone the Repository
```bash
git clone https://github.com/adarsh2179/Customer_churn_project_ds.git
cd Customer_churn_project_ds
```

### Step 2: Set Up Virtual Environment
```bash
# Windows (PowerShell):
python -m venv venv
.\venv\Scripts\Activate.ps1

# macOS / Linux:
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run Tests & Launch API
```bash
# Run test suite
python -m unittest discover -s tests -p "test_*.py"

# Start the REST microservice
uvicorn app:app --reload
```

---

## Docker Containerization

Deploy the microservice using Docker:

```bash
# Build Docker image
docker build -t customer-churn-service .

# Run container on port 8000
docker run -d -p 8000:8000 --name churn-api customer-churn-service
```
Test the running container:
```bash
curl http://localhost:8000/
```

---

## Financial and Business Impact Analysis

To understand the business value of improving model recall over baseline accuracy, consider an organization with **100,000 active subscribers** with an Average Revenue Per User (**ARPU**) of **$65/month** ($780/year):

| Model Approach | Churn Recall | Detected Churners | Undetected Churners | Annual Revenue at Risk | Revenue Identifiable for Action |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Random Forest** | 50.80% | 13,482 | 13,058 | $20,701,200 | $10,515,960 |
| **Tuned Random Forest Pipeline** | **74.60%** | **19,799** | **6,741** | $20,701,200 | **$15,443,220** |
| **Net Operational Improvement** | **+23.8%** | **+6,317** | **-6,317** | -- | **+$4,927,260** |

If an account management team successfully retains just **25%** of the additional accounts flagged by the tuned pipeline:
$$\text{Additional Retained Accounts} = 6,317 \times 0.25 = 1,579 \text{ accounts}$$
$$\text{Preserved Annual Recurring Revenue} = 1,579 \times \$780 = \mathbf{\$1,231,620 / \text{year}}$$

This financial return demonstrates why optimizing for minority class recall and threshold alignment provides significantly more business value than raw accuracy alone.

---

## License

This project is licensed under the MIT License. Open for educational, portfolio, and commercial reference.
