#Executive Summary Report — Credit Card Fraud Detection System

https://credit-card-fraud-dashboard-6zgezplrmqdihdpkxz5rsh.streamlit.app/


Project: Credit Card Fraud Detection System
Source Data: credit_card_fraud_10k.csv (10,000 transactions; active slice: 2,000 rows)
Purpose: Provide stakeholders with model performance, risk trade-offs, key fraud drivers, and next steps.

1. Executive Overview
Digital payment fraud directly impacts revenue and customer trust. Using a stratified train/test split and a RandomForestClassifier (class_weight='balanced'), the active dashboard slice achieves:
ROC-AUC: 1.0000
Fraud Recall (Catch Rate): 100.0% (30 of 30 actual fraud cases caught at threshold 0.55)
Alert Precision: 93.8% | Fraud F1-Score: 0.9677
Estimated Fraud Amount Prevented: $5,542.92

2. Data Landscape & Class Imbalance
Severe class imbalance means Accuracy is misleading (a naive "all Normal" model can look accurate while catching zero fraud).
transaction_id is excluded to prevent memorization/overfitting; merchant_category is one-hot encoded.
Evaluation prioritizes Recall, Precision, F1-Score, and ROC-AUC.
3. Methodology & Leakage Controls
Stratified Splitting: Preserves fraud proportions across train/test splits and keeps test data isolated until evaluation.
Hyperparameter Search: RandomizedSearchCV with StratifiedKFold and scoring='f1' balances search breadth against runtime.

4. Confusion Matrix Breakdown (Current Threshold: 0.55)
Outcome	Count	Business Meaning
True Negative (TN)	1,968	Normal transactions cleared without friction
True Positive (TP)	30	Fraudulent transactions caught
False Positive (FP)	2	Normal transactions flagged (handle via OTP/step-up auth)
False Negative (FN)	0	Fraudulent transactions missed (direct loss exposure)

5. Key Fraud Drivers
Device trust score (device_trust_score): Low-trust devices carry elevated risk.
Transaction hour (transaction_hour): Off-hours activity warrants closer scrutiny.
Foreign transaction (foreign_transaction) & Location mismatch (location_mismatch): Cross-border or geo anomalies signal risk.
24h velocity & amount (velocity_last_24h, amount): High-frequency or unusually large transfers amplify exposure.

6. Strategic Action Plan
Threshold Tuning: Lower the cutoff (e.g., 0.30) when reducing missed fraud (FN) outweighs review volume (FP).
SMOTE / Resampling: Test minority oversampling strictly inside cross-validation training folds.
Gradient Boosting Benchmarks: Compare against XGBoost or LightGBM.
Cost-Sensitive Learning: Weight errors using actual chargeback vs. verification costs.
