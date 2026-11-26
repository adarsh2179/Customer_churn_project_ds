# Project Technical and Executive Summary: Customer Churn Intelligence Platform

---

## Executive Summary

This project delivers an end-to-end data science, machine learning microservice, and business intelligence platform built on 7,043 customer accounts to address subscription customer attrition (churn). 

In recurring revenue businesses, acquiring a new customer is five to seven times more expensive than retaining an existing one. Standard machine learning models trained on churn data frequently fall into the "accuracy trap": because roughly 73.5% of customers stay, an uncalibrated model can achieve ~80% accuracy while failing to detect nearly half of the customers who actually leave.

This project addresses that gap through:
1. A leak-free Scikit-Learn `ColumnTransformer` preprocessing pipeline.
2. Cost-sensitive training (`class_weight='balanced'`) and 5-fold cross-validated grid search tuning, lifting churn detection recall from 50.80% to 74.60%.
3. Decision threshold analysis demonstrating that operating at a probability cutoff of 0.30 significantly reduces lost revenue.
4. A production-ready Python package (`src/`) and serialized model artifact (`models/churn_model.joblib`).
5. A deployable FastAPI microservice (`app.py`) with Swagger documentation for real-time inference.
6. A working GenAI Retention Copilot (`src/retention_copilot.py`) that translates risk probabilities into root-cause diagnoses, customer lifetime value calculations, and personalized customer win-back emails.
7. An SQLite relational layer (`customer_churn.db`) to enable non-Python analysts to query high-risk segments.
8. An interactive Power BI dashboard (`.pbix`) categorizing accounts into actionable risk tiers (Low, Medium, High).
9. Automated unit and integration testing (`tests/`) and containerized Docker deployment (`Dockerfile`).

---

## Step-by-Step Methodology and Workflow

### 1. Data Cleaning and Sanitization
- Ingested 7,043 customer records across 21 columns from the telecom dataset.
- Located 11 rows where `TotalCharges` contained whitespace strings (`" "`). These records corresponded to new accounts with `tenure = 0`.
- Converted `TotalCharges` to numeric and imputed nulls with `0.0`.
- Verified zero duplicate customer IDs and valid ranges across all continuous variables.

### 2. Exploratory Data Analysis (EDA) and Business Insights
- **Contract Duration**: Customers on month-to-month contracts churn at **42.71%**, compared to **11.27%** on 1-year contracts and **2.83%** on 2-year contracts.
- **Tenure Dynamics**: Customers in their first 12 months churn at **47.44%**. After 4 years, churn drops to under 10%.
- **Payment Method**: Accounts paying by Electronic Check show a **45.29% churn rate**, compared to roughly 15% for automated recurring credit card or bank payments.
- **Service Type**: Fiber optic customers show a **41.89% churn rate**, driven by higher monthly charges ($70 to $100+) without bundled protective services like TechSupport or OnlineSecurity.

### 3. Leak-Free Preprocessing Pipeline
- Wrapped all feature transformations inside a Scikit-Learn `ColumnTransformer` (`src/pipeline.py`) to ensure test-fold isolation.
- Scaled 4 continuous numerical features using `StandardScaler`.
- Encoded 15 categorical features using `OneHotEncoder(drop='first', handle_unknown='ignore')`, producing 30 non-collinear features.

### 4. Model Training and Benchmarking
- Partitioned data using an 80/20 stratified split (5,634 train / 1,409 test).
- Benchmarked 6 architectures:
  1. Logistic Regression (Baseline)
  2. Balanced Logistic Regression
  3. Decision Tree
  4. Random Forest (Baseline)
  5. Balanced Random Forest
  6. Tuned Random Forest (GridSearchCV)

### 5. Hyperparameter Tuning (GridSearchCV)
- Ran a 5-fold cross-validated search across tree estimators, maximum depth, and split requirements, optimizing directly for the minority class F1-score.
- **Best Configuration**: `class_weight='balanced'`, `max_depth=10`, `min_samples_split=5`, `n_estimators=200`.
- **Performance**: 76.65% Accuracy, 54.39% Precision, 74.60% Recall, 0.6291 F1-score, and 0.8405 ROC-AUC.
- **Outcome**: Minority class recall increased by 23.8 percentage points over the baseline Random Forest (from 50.80% to 74.60%).

### 6. Probability Threshold Calibration
- Analyzed decision thresholds between 0.20 and 0.70.
- Established that lowering the decision cutoff to 0.30 provides an optimal operational balance for retention teams, capturing 72.46% of churners with 52.72% precision.

### 7. SQL Cohort Engine and Risk Tiering
- Ingested cleaned data into an SQLite database (`customer_churn.db`).
- Executed cohort queries to isolate high-value, high-risk accounts (e.g., tenure <= 12 months, Month-to-month, MonthlyCharges >= $70).
- Stratified accounts into three operational risk bands:
  - Low Risk: $P(\text{churn}) < 0.30$ (4,120 customers)
  - Medium Risk: $0.30 \le P(\text{churn}) \le 0.60$ (1,680 customers)
  - High Risk: $P(\text{churn}) > 0.60$ (1,243 customers)

### 8. Production FastAPI Serving, CLI Tool & GenAI Retention Copilot
- Packaged inference logic into `src/predict.py` with both single-record and batch DataFrame prediction, as well as a standalone CLI batch-scoring tool (`python -m src.predict --input input.csv --output scored.csv`).
- Exposed the service via a REST API microservice in `app.py` supporting `GET /health`, `POST /predict`, `POST /predict/batch`, and `POST /retention-copilot`.
- Serialized model provenance and evaluation metrics to `models/model_metadata.json` for MLOps tracking.
- Developed `src/retention_copilot.py` to bridge classification probabilities with real-world action, synthesizing Customer Lifetime Value ($CLV$), maximum allowable discount budgets, executive root causes, and personalized retention email copy.

### 9. Executive Reporting (Power BI)
- Exported scored data to `PowerBI_Customer_Churn_Data.csv` and connected it to `customer_churn_project_power_bi_dashboard.pbix`.
- Created drill-down views by contract, tenure, and payment method, along with a prioritized high-risk customer watchlist for direct outreach.

### 10. Automated Testing and Containerization
- Built an 18-test suite in `tests/` verifying pipeline transformations, novel categorical encoding resilience, probability range compliance ($0 \le P \le 1$), decision threshold boundaries, copilot output structures, and REST API contract endpoints.
- Created `Dockerfile` and `requirements.txt` enabling reproducible single-command container deployment.

---

## Model Benchmark Results

| Model Architecture | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Primary Operational Value |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Logistic Regression | 80.70% | 66.04% | 56.15% | 0.6069 | 0.8422 | High baseline precision |
| Balanced Logistic Regression | 73.88% | 50.52% | 78.34% | 0.6143 | 0.8417 | Maximum recall; higher false alarm rate |
| Decision Tree | 72.53% | 48.25% | 47.86% | 0.4805 | 0.6460 | Unpruned baseline |
| Random Forest (Baseline) | 78.99% | 62.91% | 50.80% | 0.5621 | 0.8259 | Standard ensemble |
| Balanced Random Forest | 78.85% | 62.67% | 50.27% | 0.5579 | 0.8242 | Cost-weighted default forest |
| **Tuned Random Forest** | **76.65%** | **54.39%** | **74.60%** | **0.6291** | **0.8405** | **Recommended production model** |

---

## Conclusion

This project demonstrates a production-grade approach to churn analytics: handling raw data anomalies, preventing leakage through Scikit-Learn pipelines, solving class imbalance with cost-sensitive tuning, and turning raw predictions into relational cohorts, REST API endpoints, GenAI retention interventions, and executive Power BI reporting.
