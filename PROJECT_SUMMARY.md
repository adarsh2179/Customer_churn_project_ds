# Project Technical and Executive Summary: Customer Churn Intelligence Platform

---

## Executive Summary

This project delivers an end-to-end data science, machine learning, and business intelligence pipeline built on 7,043 customer accounts to address subscription customer attrition (churn). 

In recurring revenue businesses, acquiring a new customer is five to seven times more expensive than retaining an existing one. Standard machine learning models trained on churn data frequently fall into the "accuracy trap": because roughly 73.5% of customers stay, an uncalibrated model can achieve ~80% accuracy while failing to detect nearly half of the customers who actually leave.

This project addresses that gap through:
1. A leak-free Scikit-Learn `ColumnTransformer` preprocessing pipeline.
2. Cost-sensitive training (`class_weight='balanced'`) and 5-fold cross-validated grid search tuning, lifting churn detection recall from 50.80% to 74.60%.
3. Decision threshold analysis demonstrating that operating at a probability cutoff of 0.30 significantly reduces lost revenue.
4. An SQLite relational layer to enable non-Python analysts to query high-risk segments.
5. An interactive Power BI dashboard (`.pbix`) categorizing accounts into actionable risk tiers (Low, Medium, High).
6. A forward-looking enterprise architecture outlining how Generative AI agent swarms and Causal ML can automate personalized interventions.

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
- Wrapped all feature transformations inside a Scikit-Learn `ColumnTransformer` to ensure test-fold isolation.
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

### 8. Executive Reporting (Power BI)
- Exported scored data to `PowerBI_Customer_Churn_Data.csv` and connected it to `customer_churn_project_power_bi_dashboard.pbix`.
- Created drill-down views by contract, tenure, and payment method, along with a prioritized high-risk customer watchlist for direct outreach.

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

## Senior Architect Perspective: The Enterprise Horizon

In production environments, predicting customer churn is only half the problem. A machine learning model outputs a probability, but account managers need to know:
1. **Why** is the account at risk?
2. **What** specific intervention will prevent them from leaving?
3. **Is it financially rational** to offer a discount given their lifetime value?

To address these questions, this project incorporates an enterprise modernization blueprint:

1. **Multi-Agent Retention Swarm (LangGraph + Gemini / LLMs)**:
   - A Diagnostics Agent reads individual customer data and TreeSHAP attributions to generate root-cause explanations in plain English.
   - An Incentive Optimizer Agent cross-references Customer Lifetime Value ($CLV$) against allowable discount budgets.
   - An Outreach Copywriter Agent generates personalized email, SMS, or call-center scripts matching the customer's specific grievance.
   - A Policy Guardrail Agent ensures discounts adhere to enterprise commercial limits before dispatch.

2. **Causal ML and Uplift Modeling (`EconML`)**:
   - Moves from predictive modeling ($P(Y=1)$) to prescriptive modeling by estimating the Individual Treatment Effect ($\tau_i$).
   - Segregates customers into *Persuadables* (who only stay if contacted), *Sure Things* (stay anyway), *Lost Causes* (leave anyway), and *Sleeping Dogs* (contacting them triggers churn). This prevents wasting retention budgets on the wrong accounts.

3. **Streaming Feature Store and Real-Time Serving**:
   - Uses Feast to bridge batch data with real-time events (e.g. recent failed payments, high latency events, negative support tickets).
   - Serves predictions via a low-latency FastAPI microservice using ONNX runtime.

4. **Continuous Learning and Drift Monitoring**:
   - Integrates Evidently AI to track data drift (shifts in pricing or customer demographics) and concept drift (decay in model discrimination), triggering automated retraining pipelines.

---

## Conclusion

This project demonstrates a production-grade approach to churn analytics: handling raw data anomalies, preventing leakage through Scikit-Learn pipelines, solving class imbalance with cost-sensitive tuning, and turning raw predictions into relational cohorts and executive reporting. It bridges the gap between statistical modeling and commercial decision-making.
