# Model Card — Malligai Fibernet Churn Prediction

## 1. What the model does

This model predicts whether an active Malligai Fibernet (MFN) broadband customer is at risk of churning (`churned = 1`) or staying (`churned = 0`). It uses a scikit-learn `Pipeline` ending in a balanced `LogisticRegression(max_iter=1000, class_weight="balanced")` classifier. The goal is to flag likely churners early so the customer retention team can make proactive retention calls before a customer cancels their connection.

## 2. Data

The model is trained on cleaned customer records from `data/customers.csv` (621 raw rows reduced to **600 clean rows** after removing invalid churn labels, duplicate `customer_id` entries, and non-positive tenures). The overall churn rate is **26.3%** (158 churned customers).

- **Split**: Stratified 75/25 train-test split (`random_state=42`), giving 450 training rows and **150 test rows** (40 churned, 110 retained).
- **Features used (8 total)**:
  - Numeric: `tenure_months`, `monthly_fee`, `avg_speed_mbps` (31 missing values imputed using the training median inside the pipeline), `outages_last_3m`, `support_calls_last_3m`, `late_payments_last_6m`.
  - Categorical: `plan` (`Basic`, `Plus`, `Pro`) and `payment_mode` (`AutoPay`, `Cash`, `UPI`), encoded with `OneHotEncoder(handle_unknown="ignore")`.
- **Excluded columns**: `customer_id`, `area`, `area_type` (protected/geographic attributes not used as features), and `final_bill_raised` (target leakage).

## 3. Results

All valid models were evaluated on the 150-customer held-out test set:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `baseline` (`DummyClassifier`) | 0.733 | 0.000 | 0.000 | 0.000 |
| `logistic` | 0.800 | 0.750 | 0.375 | 0.500 |
| `logistic_balanced` | 0.680 | 0.429 | 0.600 | 0.500 |
| `tree` (`max_depth=4`) | 0.747 | 0.571 | 0.200 | 0.296 |
| `leakage` (*invalid for deployment*) | 0.993 | 1.000 | 0.975 | 0.987 |

- **Balanced logistic confusion matrix**: `[[78, 32], [16, 24]]` (78 true negatives, 32 false positives, 16 false negatives, 24 true positives).
- **5-fold stratified CV F1 (`logistic_balanced`, training set only)**: **0.527 ± 0.055**.

**Why recall matters (business trade-off):** Calling an existing customer for retention costs **₹50**, whereas losing a customer costs roughly **₹8,388** per year in lost revenue (≈ ₹699/month × 12). On the test set, `logistic` catches only 15 of 40 churners (recall 0.375, missing 25 churners), while `logistic_balanced` catches 24 of 40 churners (recall 0.600, missing 16). Even though `logistic_balanced` produces 32 false-positive calls (32 × ₹50 = ₹1,600), saving 9 additional churners avoids far larger annual revenue loss (9 × ₹8,388 = ₹75,492), making higher recall much more valuable than raw accuracy.

**Why the leakage result cannot be trusted:** Adding `final_bill_raised` pushes test F1 to 0.987 because a final bill is generated *after* a customer decides to cancel. At prediction time for active customers, that column is not available in advance, so the 0.987 score is artificial data leakage and must never be deployed.

## 4. Fairness check

We audited `logistic_balanced` across `area_type` on the 150 test customers (without using `area_type` as a model input):

| Group | Customers | Actual Churn % | Predicted Churn % | Recall |
|---|---:|---:|---:|---:|
| Rural | 68 | 26.5% | 36.8% | 0.500 |
| Urban | 82 | 26.8% | 37.8% | 0.682 |

Both groups have nearly identical actual churn rates (26.5% vs. 26.8%) and similar predicted churn rates (36.8% vs. 37.8%), but **recall is lower for Rural customers (0.500 vs. 0.682)**, meaning Rural churners are missed more often than Urban churners and should be monitored.

## 5. Limitations and safe use

- **Not for automated disconnection or billing decisions**: Outputs should only prioritize human retention outreach and service checks.
- **Moderate precision (0.429)**: Over half of flagged customers do not actually churn, so outreach should be polite, helpful (e.g., speed checks or payment reminders), and never punitive.
- **Small sample size & missing speeds**: With 600 rows and 31 missing `avg_speed_mbps` values, performance should be re-evaluated periodically on fresh monthly cohorts, especially for Rural subscribers where recall lags Urban subscribers.
