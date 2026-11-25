# Customer Churn Prediction and Retention Analytics System

A complete data science and machine learning pipeline for predicting customer attrition, analyzing cohort behavior with SQL, and surfacing operational retention insights through Power BI.

---

## Table of Contents
- [Project Overview](#project-overview)
- [System Architecture](#system-architecture)
- [Repository Contents](#repository-contents)
- [Exploratory Data Analysis and Business Findings](#exploratory-data-analysis-and-business-findings)
- [Data Pipeline and Feature Engineering](#data-pipeline-and-feature-engineering)
- [Model Training and Benchmark Evaluation](#model-training-and-benchmark-evaluation)
- [Threshold Calibration and Precision-Recall Trade-offs](#threshold-calibration-and-precision-recall-trade-offs)
- [SQL Cohort Analysis and Risk Stratification](#sql-cohort-analysis-and-risk-stratification)
- [Executive Dashboard (Power BI)](#executive-dashboard-power-bi)
- [Modernization Roadmap: Enterprise GenAI and Causal ML Architecture](#modernization-roadmap-enterprise-genai-and-causal-ml-architecture)
- [Installation and Reproduction](#installation-and-reproduction)
- [Financial and Business Impact Analysis](#financial-and-business-impact-analysis)

---

## Project Overview

Customer churn directly impacts recurring revenue and profitability. In subscription businesses, acquiring a new customer typically costs five to seven times more than retaining an existing account.

This project analyzes 7,043 customer accounts across 21 demographic, contractual, and service features. The goal is two-fold:
1. Build an end-to-end, leak-free machine learning classification pipeline that accurately identifies accounts at risk of leaving.
2. Translate raw model probabilities into actionable business cohorts using SQL and an interactive Power BI dashboard, providing account teams with specific retention levers rather than abstract metrics.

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
    end

    subgraph Business_Serving ["4. SQL Analytics & Executive Reporting"]
        L --> M["SQLite Database (customers table)"]
        M --> N["SQL Cohort Queries (Contract, Payment, Tenure)"]
        L --> O["Risk Segmentation (Low <30%, Medium 30-60%, High >60%)"]
        O --> P["Power BI Dashboard (.pbix)"]
    end
```

---

## Repository Contents

```
customer_churn_project/
|-- Customer_Churn_Data.xlsx                    # Raw customer dataset (7,043 rows, 21 columns)
|-- Customer_Churn_Prediction.ipynb             # Main notebook: data cleaning, EDA, pipelines, tuning, SQL
|-- customer_churn_project_power_bi_dashboard.pbix # Executive Power BI reporting dashboard
|
|-- customer_churn_cleaned_data_draft1.csv      # Exported cleaned tabular data
|-- customer_churn_risk_predictions_risk.csv    # Scored dataset with predicted probabilities and risk tiers
|-- PowerBI_Customer_Churn_Data.csv             # Formatted data feed for Power BI
|-- model_comparison.csv                        # Benchmark metrics across all evaluated models
|
|-- contract_churn_analysis.csv                 # SQL cohort results: Contract duration vs churn rate
|-- payment_method_churn_analysis.csv           # SQL cohort results: Payment methods vs churn rate
|-- internet_service_churn_analysis.csv         # SQL cohort results: Internet service type vs churn rate
|-- tenure_churn_analysis.csv                   # SQL cohort results: Customer tenure cohorts vs churn rate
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

## Executive Dashboard (Power BI)

The processed data and risk tiers are integrated into an interactive dashboard (`customer_churn_project_power_bi_dashboard.pbix`). 

Key functional views include:
- **Executive Summary KPI Cards**: Real-time totals for total active customers, gross churn rate (26.54%), total monthly recurring revenue at risk, and high-risk account volume.
- **Cohort Drill-Down Slicers**: Interactive filtering by contract duration, payment type, internet tier, and tenure bands.
- **Customer Action Table**: A prioritized list of high-risk customers sorted by MonthlyCharges and ChurnProbability, designed for account managers to export and work directly.

---

## Modernization Roadmap: Enterprise GenAI and Causal ML Architecture

In large-scale production environments, predicting an attrition probability is only the first step. An attrition probability does not tell you why an individual is unhappy, what specific intervention will retain them, or how much you should spend to keep them.

The following architecture represents the target evolution for transforming this predictive pipeline into an autonomous, closed-loop customer retention system:

```mermaid
flowchart LR
    subgraph Data_Stream ["Real-Time Event Stream"]
        A["Clickstream & Support Tickets"] --> B["Feast Feature Store"]
        B --> C["FastAPI Low-Latency Serving"]
    end

    subgraph Core_ML ["Predictive & Causal Core"]
        C --> D["Tuned Random Forest / XGBoost<br/>Churn Probability P(Y=1)"]
        C --> E["Causal Forest (EconML)<br/>Uplift Score (ITE)"]
        D --> F["TreeSHAP Engine<br/>Local Attribution"]
    end

    subgraph Agentic_Swarm ["Multi-Agent Retention System (LangGraph)"]
        F --> G["Diagnostics Agent<br/>Summarizes root causes in plain text"]
        E --> H["Incentive Optimizer Agent<br/>Determines allowable discount budget"]
        G --> I["Outreach Copywriter Agent<br/>Generates personalized email / call script"]
        H --> I
        I --> J["Policy Guardrail Agent<br/>Verifies discount limits and tone"]
    end

    subgraph Action_Loop ["CRM Execution & Continuous Learning"]
        J --> K["Salesforce / Zendesk / Email"]
        K --> L["A/B Test Outcome Tracking"]
        L --> M["Evidently AI Drift Monitoring"]
        M -.-> D
    end
```

### 1. Multi-Agent Retention Swarm (LangGraph + Gemini / LLMs)
Instead of delivering raw tabular scores to account managers, an agentic system automates the diagnostic and outreach loop:
- **Diagnostics Agent**: Ingests individual SHAP attributions and customer profile data to produce an actionable diagnosis in plain language (*"Account 7590-VHVEG has a 67.3% churn probability driven by high Fiber Optic charges without bundled TechSupport in their first month"*).
- **Incentive Optimizer Agent**: Calculates Customer Lifetime Value ($CLV$) against allowable retention budget (*"CLV is $1,850. Maximum retention expenditure is $60. Recommendation: Offer 6 months free TechSupport and a $10/month discount on a 1-year contract migration"*).
- **Outreach Copywriter Agent**: Synthesizes the diagnosis and offer into personalized messaging across channels (email, SMS, call script for support reps).
- **Policy Guardrail Agent**: Validates that generated discounts conform to company pricing rules before dispatching to the CRM.

### 2. Causal Machine Learning and Uplift Modeling
Standard predictive models often waste retention spend on customers who were never going to leave, or customers who cannot be saved. Causal uplift modeling (`EconML` or `CausalML`) estimates the **Individual Treatment Effect (ITE)**:
$$\tau_i = \mathbb{E}[Y_i(\text{contacted}) - Y_i(\text{uncontacted}) \mid X_i]$$

This segments customers into four operational quadrants:
1. **Persuadables ($\tau_i > 0$)**: Stay only if contacted. **This is where 90% of retention budget belongs.**
2. **Sure Things**: Will stay regardless of outreach. Discounts here represent lost margin.
3. **Lost Causes**: Will churn regardless of discounts. High-touch interventions here are wasted cost.
4. **Sleeping Dogs ($\tau_i < 0$)**: Accounts that stay quietly until an outreach message reminds them of an unused subscription, *causing* them to cancel.

### 3. Real-Time Feature Store and Low-Latency Serving
- **Feast Feature Store**: Synchronize batch historical features with low-latency streaming features (e.g., failed payment in the last 24 hours, support ticket opened in the last 2 hours).
- **FastAPI + ONNX Runtime**: Export the Scikit-Learn pipeline to ONNX for sub-20ms inference inside customer-facing applications.

### 4. Continuous Model Monitoring and Drift Detection
- **Evidently AI / WhyLogs**: Track data drift (e.g., changes in average monthly charges due to inflation) and concept drift (decay in ROC-AUC or shift in feature importance) in production.
- **Automated Retraining**: Automated triggers via Airflow or GitHub Actions when model discrimination falls below an established threshold ($AUC < 0.80$).

---

## Installation and Reproduction

### Prerequisites
- Python 3.10 or higher
- Jupyter Notebook or JupyterLab
- Microsoft Power BI Desktop (for `.pbix` dashboard exploration)

### Step 1: Clone the Repository
```bash
git clone https://github.com/adarsh2179/Customer_churn_project_ds.git
cd Customer_churn_project_ds
```

### Step 2: Set Up Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate
```

### Step 3: Install Required Packages
```bash
pip install pandas numpy scikit-learn matplotlib seaborn openpyxl ipykernel
```

### Step 4: Run the Main Notebook
```bash
jupyter notebook Customer_Churn_Prediction.ipynb
```
Run all cells sequentially to reproduce data cleansing, feature pipelines, model benchmarking, grid search tuning, and the generation of SQL tables and CSV exports.

### Step 5: Explore Relational SQL Data
```python
import sqlite3
import pandas as pd

conn = sqlite3.connect("customer_churn.db")
query = """
SELECT RiskCategory, COUNT(*) AS Accounts, ROUND(AVG(MonthlyCharges), 2) AS AvgSpend
FROM customers
GROUP BY RiskCategory;
"""
print(pd.read_sql_query(query, conn))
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
