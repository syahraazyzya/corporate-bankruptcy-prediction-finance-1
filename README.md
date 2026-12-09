# Corporate Bankruptcy Prediction
### Financial Risk Analysis & Predictive Modeling

`Financial Analytics` `Data Analytics` `Credit Risk` `Machine Learning` `Python`

## 01. Project Overview

This project presents an end-to-end financial data analytics approach to corporate bankruptcy prediction, integrating financial ratio analysis, exploratory data analysis, statistical feature selection, and machine learning.

From a banking perspective, the project explores how financial indicators can be transformed into actionable insights to support credit risk assessment, identify financially distressed companies, and prioritize potential high-risk borrowers for further review.

Beyond predictive performance, this project emphasizes business understanding, analytical reasoning, model interpretability, and the financial implications of prediction errors.

## 02. Business Background

Bank face considerable challenges in assessing corporate creditworthiness. Traditional financial statement analysis provides valuable information about a company's financial health, but identifying early signs of financial distress across numerous financial indicators can be challenging.

Inaccurate risk assessment may result in two major business consequences:

- **False Negative:** A financially distressed company is classified as financially healthy, potentially exposing financial institutions to credit losses.
- **False Positive:** A financially healthy company is classified as financially distressed, potentially resulting in missed lending opportunities and lost interest revenue.

Therefore, this project explores the application of predictive analytics as a complementary approach to financial risk assessment.

## 03. Business Objectives

The primary objectives of this project are to:

- Identify financial characteristics associated with corporate bankruptcy.
- Examine differences in financial performance between bankrupt and non-bankrupt companies.
- Identify financial indicators that contribute to bankruptcy prediction.
- Develop and evaluate machine learning models for bankruptcy classification.
- Determine an appropriate decision threshold based on business risk considerations.
- Translate analytical findings into actionable recommendations for credit risk management.

**Main Business Question**

How can financial information and predictive analytics support financial institutions in identifying companies with potential bankruptcy risk while balancing credit losses and missed business opportunities?

## 04. Dataset Overview

The dataset is obtained from the Taiwan Economic Journal, covering corporate financial information from 1999 to 2009.

| Dataset Characteristics | Description |
|---|---|
| Total Observations | 6,819 |
| Financial Features | 95 |
| Target Variable | Bankruptcy |
| Non-bankrupt Companies | 6,599 observations |
| Bankrupt Companies | 220 observations |
| Bankruptcy Rate | 3.23% |
| Data Type | Numerical |
| Problem Type | Binary Classification |

**Financial Dimensions**

The dataset includes financial indicators representing several dimensions of corporate financial performance:

- Profitability
- Liquidity
- Solvency and leverage
- Cash flow
- Operational efficiency
- Financial growth
- Capital structure

**Data Source:** [Company Bankruptcy Prediction — Kaggle](https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction)

## 05. Analytical Framework

The project follows a structured analytical workflow, progressing from business problem identification to predictive modeling and business recommendations.

| Stage | Analytical Process |
|---|---|
| 1 | Business Understanding |
| 2 | Data Understanding |
| 3 | Data Quality Assessment |
| 4 | Data Cleaning and Data Splitting |
| 5 | Exploratory Data Analysis |
| 6 | Feature Engineering and Selection |
| 7 | Predictive Modeling |
| 8 | Hyperparameter Tuning |
| 9 | Decision Threshold Optimization |
| 10 | Model Evaluation and Interpretation |
| 11 | Business Recommendations |

## 06. Data Pre-processing

Data preprocessing was conducted to ensure data quality, maintain analytical integrity, and prepare the dataset for predictive modeling.

### Data Quality Assessment

- Missing value identification
- Duplicate observation assessment
- Data type verification
- Constant feature identification
- Unusual value and outlier investigation
- Target distribution assessment

The initial assessment identified no missing values or duplicate observations. A constant feature, Net Income Flag, was removed because it provided no discriminatory information.

Unusual financial values were investigated rather than automatically removed, considering that extreme financial conditions may contain valuable information about financially distressed companies.

### Data Splitting

A stratified 80:20 train-test split was applied to preserve the original bankruptcy distribution across both datasets.

| Dataset | Total | Non-bankrupt | Bankrupt |
|---|---:|---:|---:|
| Training Set | 5,455 | 5,279 | 176 |
| Testing Set | 1,364 | 1,320 | 44 |
| Total | 6,819 | 6,599 | 220 |

The training dataset was used for model development and optimization, while the testing dataset was reserved for final model evaluation.

## 07. Exploratory Data Analysis

Exploratory Data Analysis (EDA) was conducted to understand financial characteristics, investigate relationships among financial indicators, and identify patterns associated with corporate bankruptcy.

The analysis focuses on:

- Target class distribution and class imbalance.
- Financial ratio distributions.
- Financial performance differences between bankrupt and non-bankrupt companies.
- Relationships among financial variables.
- Potential multicollinearity and feature redundancy.
- Financial indicators associated with bankruptcy risk.

Particular attention was given to profitability, liquidity, leverage, and operating cash flow, considering their relevance to corporate financial health and debt repayment capacity.

### Class Imbalance

Approximately 96.77% of observations represent non-bankrupt companies, while only 3.23% represent bankrupt companies.

This substantial imbalance indicates that accuracy alone is insufficient for evaluating model performance. A model that classifies every company as non-bankrupt would achieve approximately 96.77% accuracy while failing to identify any bankrupt companies.

Consequently, the evaluation strategy prioritizes metrics that provide more meaningful insights into minority-class detection.

## 08. Feature Engineering and Selection

Feature selection was performed to reduce redundancy, improve model interpretability, and retain relevant financial information.

The process included correlation-based feature assessment using Spearman correlation and evaluation of alternative feature configurations.

The final model utilized 55 selected financial features.

Feature selection was incorporated into the analytical process to balance predictive performance with the complexity of financial information.

## 09. Predictive Modeling

Predictive modeling was conducted to evaluate the ability of machine learning algorithms to identify companies with potential bankruptcy risk.

The modeling process included:

- Logistic Regression as the baseline model.
- XGBoost as an alternative classification model.
- Comparison of feature configurations.
- Stratified cross-validation.
- Hyperparameter tuning.
- Decision threshold optimization.

### Model Development Results

| Model Configuration | Validation Average Precision |
|---|---:|
| Logistic Regression Baseline | 35.60% |
| XGBoost Configuration C2 | 43.41% |
| Tuned XGBoost Configuration C2 | 46.21% |

The tuned XGBoost configuration was selected for final evaluation based on its validation performance.

## 10. Model Evaluation

The final model was evaluated on the held-out testing dataset using multiple performance metrics relevant to credit risk assessment.

### Final Model Performance

| Evaluation Metric | Result |
|---|---:|
| Selected Model | XGBoost |
| Selected Features | 55 |
| Decision Threshold | 0.05 |
| Recall | 81.82% |
| Precision | 27.91% |
| F1-score | 41.62% |
| Average Precision | 55.76% |
| Accuracy | 92.60% |

Recall was prioritized because failing to identify a financially distressed company may expose financial institutions to substantial credit risk.

However, precision was also considered to account for the potential operational costs and missed opportunities associated with incorrectly flagging financially healthy companies.

### Confusion Matrix

| Actual / Predicted | Non-bankrupt | Bankrupt |
|---|---:|---:|
| Non-bankrupt | 1,227 | 93 |
| Bankrupt | 8 | 36 |

### Business Interpretation

- 36 out of 44 bankrupt observations were successfully identified.
- 8 bankrupt observations remained undetected.
- 93 non-bankrupt observations were incorrectly flagged as high risk.
- 129 out of 1,364 observations were flagged for potential further review.
- Approximately 9.46% of the testing population would require additional assessment under the selected threshold.

These findings demonstrate the trade-off between bankruptcy detection and the operational burden of reviewing potential high-risk companies.

## 11. Model Explainability

SHAP (SHapley Additive exPlanations) was utilized to examine the contribution of financial indicators to model predictions.

The analysis identified several important financial indicators:

| Financial Indicator | Financial Interpretation |
|---|---|
| Borrowing Dependency | Reliance on external financing |
| Retained Earnings to Total Assets | Accumulated profitability and internal financing capacity |
| Return on Assets — ROA(C) | Efficiency in generating profit from assets |
| Quick Ratio | Short-term liquidity and repayment capacity |
| Debt Ratio | Financial leverage and debt exposure |

The findings highlight the relevance of profitability, liquidity, accumulated earnings, and financial leverage in identifying potential financial distress.

Model explainability provides an additional layer of transparency, allowing financial analysts to investigate the factors contributing to individual risk predictions.

These indicators represent predictive associations rather than evidence of causal relationships.

## 12. Key Findings

1. **Class imbalance requires a business-oriented evaluation approach.**

   High classification accuracy does not necessarily indicate effective bankruptcy detection, particularly when bankrupt companies represent a small proportion of the dataset.

2. **Financial ratios provide meaningful information for bankruptcy prediction.**

   Indicators related to profitability, liquidity, borrowing dependency, and financial leverage contribute to the identification of potential financial distress.

3. **Model optimization improves predictive performance.**

   Feature configuration and hyperparameter tuning improved validation average precision compared with the baseline model.

4. **Decision thresholds influence business outcomes.**

   Lowering the classification threshold can improve bankruptcy detection while increasing the number of financially healthy companies flagged for further review.

5. **Predictive modeling should complement financial analysis.**

   Model predictions become more valuable when combined with financial statement interpretation, professional judgment, and additional credit risk information.

## 13. Business Recommendations

Based on the analytical findings, several recommendations are proposed for financial institutions:

- Develop an Early Warning System prototype to identify companies with high potential financial distress.
- Monitor financial indicators related to borrowing dependency, retained earnings, profitability, liquidity, and financial leverage.
- Align classification thresholds with institutional risk appetite and operational review capacity.
- Conduct external validation and probability calibration before implementing the model in real-world credit assessment.
- Monitor model performance periodically to identify potential deterioration in predictive capability.

The proposed model should function as a decision-support tool rather than an automated credit approval or rejection mechanism.

## 14. Project Limitations

Several limitations should be considered when interpreting the results:

- The dataset represents historical financial information from Taiwanese companies between 1999 and 2009.
- The minority bankruptcy class limits the number of positive observations available for model development and evaluation.
- Financial ratios do not capture all qualitative, operational, managerial, and macroeconomic factors affecting bankruptcy risk.

## 15. Tools & Technologies

| Category | Tools |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Statistical Analysis | Spearman Correlation |
| Machine Learning | Scikit-learn, XGBoost |
| Model Explainability | SHAP |
| Development Environment | Kaggle, Google Colab |
| Version Control and Documentation | GitHub |

## 16. Project Resources

- [Original Dataset](https://www.kaggle.com/datasets/fedesoriano/company-bankruptcy-prediction)
- Python Notebook — to be added
- Project Presentation — to be added.

## 17. Skills Demonstrated

**Business & Financial Analysis**

- Financial Ratio Interpretation
- Credit Risk Assessment
- Business Problem Formulation
- Business Insight Communication

**Data Analytics**

- Data Understanding
- Data Quality Assessment
- Data Preprocessing
- Exploratory Data Analysis
- Statistical Analysis
- Data Visualization

**Predictive Analytics**

- Feature Selection
- Imbalanced Classification
- Predictive Modeling
- Hyperparameter Tuning
- Decision Threshold Optimization
- Model Evaluation
- Model Interpretability

---

## About the Author

**Syahra Nur Azyzya**

Accounting undergraduate with an interest in financial data analytics, business intelligence, financial risk analysis, and the application of data-driven approaches to business decision-making.

[GitHub Profile](https://github.com/syahraazyzya)

---

*This project was developed for educational and portfolio purposes, demonstrating the integration of financial analysis, and predictive analytics in addressing a financial risk management problem.*
