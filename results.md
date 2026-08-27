# RevGuard AI — Batch Evaluation Results

> **Evaluation Benchmark**: Held-out test set of **300 payment failure events** (30% split, unseen during model training).
> **Timestamp**: System Run Verification

---

## Headline Financial Performance

| Metric | Measured Value | Description |
| :--- | :--- | :--- |
| **Total Revenue at Risk** | **₹962,446.24** | Total GMV across 300 failed payment events |
| **Revenue Recovered** | **₹374,951.24** | Legitimate revenue successfully recovered |
| **Fraud Losses Avoided** | **₹21,777.68** | Chargeback losses prevented by stopping fraudulent retries |
| **Operational & Friction Costs** | **₹23,850.00** | Retry costs + manual reviews + FP friction |
| 🛡️ **NET VALUE PROTECTED** | **₹372,878.92** | **Net monetary gain delivered to merchant** |

$$\text{Net Value Protected} = \text{Revenue Recovered} + \text{Fraud Losses Avoided} - \text{False Positive Cost} - \text{Operational Costs}$$

---

## 1. Fraud Risk Model Performance

Evaluated strictly on the held-out test set ($N=300$, actual fraud incidence = 42 cases):

- **Precision**: `100.00%`
- **Recall**: `21.43%`
- **F1 Score**: `0.3529`
- **PR-AUC (Average Precision)**: `0.6926`
- **ROC-AUC**: `0.8649`
- **False Positive Rate (FPR)**: `0.00%` (0 legitimate transactions flagged)

---

## 2. Recovery Funnel & Throughput

| Funnel Stage | Count / Rate | Notes |
| :--- | :--- | :--- |
| **Total Failed Payments** | `300` | Ingested failed payments |
| **Eligible for Action** | `291` | Non-blocked transactions |
| **Recovery Retries Executed** | `409` | Enforces maximum 3 attempts per transaction |
| **Successfully Recovered** | `181` | Payments recovered via optimal channel |
| **Risk Surges Halted** | `0` | Stopping rules triggered mid-flight on risk surge |
| **Retries Exhausted** | `76` | Cleanly halted at max limit |
| **Overall Recovery Rate** | `60.33%` | % of total failed batch recovered |
| **Recovery Rate per Attempted** | `70.43%` | Conversion rate of attempted workflows |
| **Automation Rate** | `87.00%` | Decisions resolved without manual human touch |

---

## 3. Financial Unit Cost Assumptions & Breakdown

All unit cost constants are named and configurable:

- `FRAUD_MISSED_COST`: **₹10,000** *(Assumed average chargeback / fraud liability per missed fraudulent txn)*
- `FALSE_POSITIVE_COST`: **₹500** *(Assumed customer friction / churn cost per false block on legitimate user)*
- `RECOVERY_ATTEMPT_COST`: **₹50** *(Gateway / SMS / WhatsApp notification cost per retry attempt)*
- `MANUAL_REVIEW_COST`: **₹100** *(Ops personnel review time cost per escalated case)*

### Itemized Financial Accounting:
- **Revenue Recovered**: `+₹374,951.24`
- **Fraud Losses Avoided**: `+₹21,777.68` (9 of 42 fraud txns blocked)
- **False Positive Cost**: `-₹0.00` (0 false blocks $\times$ ₹500)
- **Recovery Attempt Cost**: `-₹20,450.00` (409 attempts $\times$ ₹50)
- **Manual Review Cost**: `-₹3,400.00` (34 cases $\times$ ₹100)
- **Net Value Protected**: **₹372,878.92**
