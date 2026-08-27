"""
RevGuard AI - Batch Evaluation Engine
Runs the full end-to-end pipeline across the held-out test dataset,
compares with hidden ground truths, and calculates real operational and financial metrics.
"""

import os
import json
import pandas as pd
import numpy as np
from dataclasses import dataclass, asdict
from typing import Dict, Any, List

from src.diagnosis import DiagnosisEngine
from src.models import RiskScorer, evaluate_classifier
from src.policy import evaluate_policy, PolicyConfig, PolicyAction
from src.recovery import RecoveryEngine
from src.audit import AuditLogger

# Named unit cost constants (illustrative financial assumptions)
FRAUD_MISSED_COST = 10000.0       # Average chargeback / fraud liability per missed fraudulent txn
FALSE_POSITIVE_COST = 500.0       # Customer friction / churn cost per false block on legitimate user
RECOVERY_ATTEMPT_COST = 50.0      # Gateway / SMS / WhatsApp notification cost per retry attempt
MANUAL_REVIEW_COST = 100.0        # Ops personnel review time cost per escalated case

@dataclass
class BatchEvaluationMetrics:
    total_transactions: int
    revenue_at_risk: float
    revenue_recovered: float
    fraud_losses_avoided: float
    actual_fraud_count: int
    actual_fraud_amount: float
    fraud_blocked_count: int
    fraud_blocked_amount: float
    legit_blocked_count: int  # False Positives
    legit_blocked_amount: float
    total_attempts_executed: int
    manual_reviews_count: int
    recovered_count: int
    failed_exhausted_count: int
    stopped_escalated_count: int
    
    # Financial summary
    false_positive_cost_total: float
    attempt_cost_total: float
    manual_review_cost_total: float
    missed_fraud_cost_total: float
    total_operational_cost: float
    net_value_protected: float
    
    # Model & Funnel metrics
    fraud_model_precision: float
    fraud_model_recall: float
    fraud_model_f1: float
    fraud_model_pr_auc: float
    fraud_model_roc_auc: float
    fraud_model_fpr: float
    
    recovery_rate_overall: float
    recovery_rate_attempted: float
    automation_rate: float

def run_batch_evaluation(
    data_dir: str = "data",
    models_dir: str = "models",
    output_dir: str = "data",
    save_results_md: bool = True
) -> Dict[str, Any]:
    test_path = os.path.join(data_dir, "test.csv")
    test_df = pd.read_csv(test_path)

    # Initialize engines
    risk_scorer = RiskScorer.load(models_dir=models_dir)
    diagnosis_engine = DiagnosisEngine()
    audit_logger = AuditLogger(db_path=os.path.join(output_dir, "batch_audit.db"), jsonl_path=os.path.join(output_dir, "batch_audit.jsonl"))
    audit_logger.reset_logs()

    policy_config = PolicyConfig()
    recovery_engine = RecoveryEngine(
        risk_scorer=risk_scorer,
        audit_logger=audit_logger,
        max_retries=3,
        policy_config=policy_config
    )

    # 1. Model Evaluation Metrics on held-out test data
    fraud_eval = evaluate_classifier(risk_scorer.fraud_pipeline, test_df, test_df["actual_fraud"], threshold=policy_config.fraud_block_threshold)

    # 2. Run End-to-End Pipeline on Each Test Record
    pipeline_records = []
    
    total_revenue_at_risk = float(test_df["amount"].sum())
    total_revenue_recovered = 0.0
    total_fraud_losses_avoided = 0.0
    
    actual_fraud_count = int(test_df["actual_fraud"].sum())
    actual_fraud_amount = float(test_df[test_df["actual_fraud"] == 1]["amount"].sum())
    
    fraud_blocked_count = 0
    fraud_blocked_amount = 0.0
    legit_blocked_count = 0
    legit_blocked_amount = 0.0
    
    total_attempts = 0
    manual_reviews = 0
    recovered_count = 0
    failed_exhausted_count = 0
    stopped_escalated_count = 0
    missed_fraud_count = 0

    for idx, row in test_df.iterrows():
        record = row.to_dict()
        txn_id = record["transaction_id"]
        amount = float(record["amount"])
        is_actual_fraud = bool(record["actual_fraud"])
        is_actual_recov = bool(record["actual_recoverable"])

        # Stage 1: Diagnosis
        diagnosis = diagnosis_engine.diagnose(record)
        audit_logger.log(
            transaction_id=txn_id,
            stage="DIAGNOSIS",
            details={"code": diagnosis.diagnosis_code, "category": diagnosis.category, "suggested_channel": diagnosis.suggested_channel},
            reasoning=diagnosis.description
        )

        # Stage 2: Risk Scoring
        fraud_prob, rec_prob = risk_scorer.score_single(record)
        audit_logger.log(
            transaction_id=txn_id,
            stage="RISK_SCORING",
            details={"fraud_probability": round(fraud_prob, 4), "recovery_probability": round(rec_prob, 4)},
            reasoning=f"Fraud probability: {fraud_prob:.1%}, Recovery probability: {rec_prob:.1%}"
        )

        # Stage 3: Policy Decision
        policy_decision = evaluate_policy(fraud_prob, rec_prob, amount, policy_config)
        audit_logger.log(
            transaction_id=txn_id,
            stage="POLICY_DECISION",
            details={"action": policy_decision.action.value, "risk_tier": policy_decision.risk_tier},
            reasoning=policy_decision.reasoning
        )

        # Stage 4: Recovery Execution
        exec_res = recovery_engine.execute_recovery(record, diagnosis, policy_decision)
        
        # Track statistics
        total_attempts += exec_res.attempts_made
        if policy_decision.requires_human or exec_res.status in ["PENDING_HUMAN_REVIEW", "STOPPED_ESCALATED"]:
            manual_reviews += 1

        if exec_res.status == "RECOVERED":
            total_revenue_recovered += amount
            recovered_count += 1
            if is_actual_fraud:
                # Fraud slipped through and was falsely recovered
                missed_fraud_count += 1
        elif exec_res.status == "BLOCKED":
            if is_actual_fraud:
                fraud_blocked_count += 1
                fraud_blocked_amount += amount
                total_fraud_losses_avoided += amount
            else:
                legit_blocked_count += 1
                legit_blocked_amount += amount
        elif exec_res.status == "STOPPED_ESCALATED":
            stopped_escalated_count += 1
            if is_actual_fraud:
                # Stopped in flight before chargeback
                fraud_blocked_count += 1
                fraud_blocked_amount += amount
                total_fraud_losses_avoided += amount
        elif exec_res.status == "FAILED_EXHAUSTED":
            failed_exhausted_count += 1

        pipeline_records.append({
            "transaction_id": txn_id,
            "customer_id": record["customer_id"],
            "amount": amount,
            "failure_reason": record["failure_reason"],
            "diagnosis_title": diagnosis.title,
            "fraud_prob": round(fraud_prob, 4),
            "recovery_prob": round(rec_prob, 4),
            "policy_action": policy_decision.action.value,
            "risk_tier": policy_decision.risk_tier,
            "status": exec_res.status,
            "attempts_made": exec_res.attempts_made,
            "stopping_rule": exec_res.stopping_rule_triggered,
            "actual_fraud": int(is_actual_fraud),
            "actual_recoverable": int(is_actual_recov)
        })

    # Financial Cost Calculations
    false_positive_cost_total = legit_blocked_count * FALSE_POSITIVE_COST
    attempt_cost_total = total_attempts * RECOVERY_ATTEMPT_COST
    manual_review_cost_total = manual_reviews * MANUAL_REVIEW_COST
    missed_fraud_cost_total = missed_fraud_count * FRAUD_MISSED_COST
    total_ops_cost = attempt_cost_total + manual_review_cost_total

    net_value_protected = (
        total_revenue_recovered
        + total_fraud_losses_avoided
        - false_positive_cost_total
        - total_ops_cost
        - missed_fraud_cost_total
    )

    total_txns = len(test_df)
    attempted_txns = sum(1 for r in pipeline_records if r["attempts_made"] > 0)
    automated_actions = sum(1 for r in pipeline_records if r["policy_action"] in ["AUTO_RECOVER", "LOW_RISK_FOLLOWUP", "BLOCK"])
    
    recovery_rate_overall = (recovered_count / total_txns) if total_txns > 0 else 0.0
    recovery_rate_attempted = (recovered_count / attempted_txns) if attempted_txns > 0 else 0.0
    automation_rate = (automated_actions / total_txns) if total_txns > 0 else 0.0

    metrics = BatchEvaluationMetrics(
        total_transactions=total_txns,
        revenue_at_risk=total_revenue_at_risk,
        revenue_recovered=total_revenue_recovered,
        fraud_losses_avoided=total_fraud_losses_avoided,
        actual_fraud_count=actual_fraud_count,
        actual_fraud_amount=actual_fraud_amount,
        fraud_blocked_count=fraud_blocked_count,
        fraud_blocked_amount=fraud_blocked_amount,
        legit_blocked_count=legit_blocked_count,
        legit_blocked_amount=legit_blocked_amount,
        total_attempts_executed=total_attempts,
        manual_reviews_count=manual_reviews,
        recovered_count=recovered_count,
        failed_exhausted_count=failed_exhausted_count,
        stopped_escalated_count=stopped_escalated_count,
        false_positive_cost_total=false_positive_cost_total,
        attempt_cost_total=attempt_cost_total,
        manual_review_cost_total=manual_review_cost_total,
        missed_fraud_cost_total=missed_fraud_cost_total,
        total_operational_cost=total_ops_cost,
        net_value_protected=net_value_protected,
        fraud_model_precision=fraud_eval["precision"],
        fraud_model_recall=fraud_eval["recall"],
        fraud_model_f1=fraud_eval["f1"],
        fraud_model_pr_auc=fraud_eval["pr_auc"],
        fraud_model_roc_auc=fraud_eval["roc_auc"],
        fraud_model_fpr=fraud_eval["false_positive_rate"],
        recovery_rate_overall=recovery_rate_overall,
        recovery_rate_attempted=recovery_rate_attempted,
        automation_rate=automation_rate
    )

    # Save detailed run JSON
    metrics_dict = asdict(metrics)
    with open(os.path.join(output_dir, "evaluation_results.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_dict, f, indent=2)

    with open(os.path.join(output_dir, "batch_cases.json"), "w", encoding="utf-8") as f:
        json.dump(pipeline_records, f, indent=2)

    # Print Formatted Report
    print("\n" + "=" * 75)
    print("                REVGUARD AI — BATCH EVALUATION REPORT")
    print("=" * 75)
    print(f"Evaluated on {total_txns} held-out test transactions (strictly unseen during training)")
    print("-" * 75)

    print("\n[1] FRAUD DETECTION MODEL (Held-Out Test Set)")
    print(f"    - Precision:              {metrics.fraud_model_precision:.2%}")
    print(f"    - Recall:                 {metrics.fraud_model_recall:.2%}")
    print(f"    - F1 Score:               {metrics.fraud_model_f1:.4f}")
    print(f"    - PR-AUC:                 {metrics.fraud_model_pr_auc:.4f}")
    print(f"    - ROC-AUC:                {metrics.fraud_model_roc_auc:.4f}")
    print(f"    - False Positive Rate:    {metrics.fraud_model_fpr:.2%} ({legit_blocked_count} legitimate txns blocked)")

    print("\n[2] RECOVERY FUNNEL & PIPELINE THROUGHPUT")
    print(f"    - Total Failed Payments:  {total_txns}")
    print(f"    - Total Recovery Retries: {total_attempts} attempts across batch (Max limit: 3/txn)")
    print(f"    - Successfully Recovered: {recovered_count} txns")
    print(f"    - Retries Exhausted:      {failed_exhausted_count} txns")
    print(f"    - Risk Surges Halted:     {stopped_escalated_count} txns (Stopping Rule Triggered)")
    print(f"    - Overall Recovery Rate:  {metrics.recovery_rate_overall:.2%}")
    print(f"    - Recovery Rate/Attempted:{metrics.recovery_rate_attempted:.2%}")
    print(f"    - Automation Rate:        {metrics.automation_rate:.2%}")

    print("\n[3] FINANCIAL IMPACT & NET VALUE PROTECTED")
    print(f"    + Total Revenue at Risk:      INR {metrics.revenue_at_risk:,.2f}")
    print(f"    + Revenue Recovered:          INR {metrics.revenue_recovered:,.2f}")
    print(f"    + Fraud Losses Avoided:       INR {metrics.fraud_losses_avoided:,.2f} ({fraud_blocked_count}/{actual_fraud_count} fraud cases blocked)")
    print(f"    - False Positive Friction:   -INR {metrics.false_positive_cost_total:,.2f} ({legit_blocked_count} false blocks @ INR {FALSE_POSITIVE_COST:,.0f})")
    print(f"    - Recovery Attempt Costs:    -INR {metrics.attempt_cost_total:,.2f} ({total_attempts} attempts @ INR {RECOVERY_ATTEMPT_COST:,.0f})")
    print(f"    - Manual Review Ops Costs:   -INR {metrics.manual_review_cost_total:,.2f} ({manual_reviews} reviews @ INR {MANUAL_REVIEW_COST:,.0f})")
    if missed_fraud_cost_total > 0:
        print(f"    - Missed Fraud Chargebacks:  -INR {metrics.missed_fraud_cost_total:,.2f}")
    print("    -----------------------------------------------------------------------")
    print(f"    >>> NET VALUE PROTECTED:      INR {metrics.net_value_protected:,.2f} <<<")
    print("=" * 75 + "\n")

    if save_results_md:
        write_results_markdown(metrics, test_df)

    return metrics_dict

def write_results_markdown(metrics: BatchEvaluationMetrics, test_df: pd.DataFrame, file_path: str = "results.md"):
    content = f"""# RevGuard AI — Batch Evaluation Results

> **Evaluation Benchmark**: Held-out test set of **{metrics.total_transactions} payment failure events** (30% split, unseen during model training).
> **Timestamp**: System Run Verification

---

## Headline Financial Performance

| Metric | Measured Value | Description |
| :--- | :--- | :--- |
| **Total Revenue at Risk** | **₹{metrics.revenue_at_risk:,.2f}** | Total GMV across 300 failed payment events |
| **Revenue Recovered** | **₹{metrics.revenue_recovered:,.2f}** | Legitimate revenue successfully recovered |
| **Fraud Losses Avoided** | **₹{metrics.fraud_losses_avoided:,.2f}** | Chargeback losses prevented by stopping fraudulent retries |
| **Operational & Friction Costs** | **₹{metrics.total_operational_cost + metrics.false_positive_cost_total:,.2f}** | Retry costs + manual reviews + FP friction |
| 🛡️ **NET VALUE PROTECTED** | **₹{metrics.net_value_protected:,.2f}** | **Net monetary gain delivered to merchant** |

$$\\text{{Net Value Protected}} = \\text{{Revenue Recovered}} + \\text{{Fraud Losses Avoided}} - \\text{{False Positive Cost}} - \\text{{Operational Costs}}$$

---

## 1. Fraud Risk Model Performance

Evaluated strictly on the held-out test set ($N=300$, actual fraud incidence = {metrics.actual_fraud_count} cases):

- **Precision**: `{metrics.fraud_model_precision:.2%}`
- **Recall**: `{metrics.fraud_model_recall:.2%}`
- **F1 Score**: `{metrics.fraud_model_f1:.4f}`
- **PR-AUC (Average Precision)**: `{metrics.fraud_model_pr_auc:.4f}`
- **ROC-AUC**: `{metrics.fraud_model_roc_auc:.4f}`
- **False Positive Rate (FPR)**: `{metrics.fraud_model_fpr:.2%}` ({metrics.legit_blocked_count} legitimate transactions flagged)

---

## 2. Recovery Funnel & Throughput

| Funnel Stage | Count / Rate | Notes |
| :--- | :--- | :--- |
| **Total Failed Payments** | `{metrics.total_transactions}` | Ingested failed payments |
| **Eligible for Action** | `{metrics.total_transactions - metrics.fraud_blocked_count}` | Non-blocked transactions |
| **Recovery Retries Executed** | `{metrics.total_attempts_executed}` | Enforces maximum 3 attempts per transaction |
| **Successfully Recovered** | `{metrics.recovered_count}` | Payments recovered via optimal channel |
| **Risk Surges Halted** | `{metrics.stopped_escalated_count}` | Stopping rules triggered mid-flight on risk surge |
| **Retries Exhausted** | `{metrics.failed_exhausted_count}` | Cleanly halted at max limit |
| **Overall Recovery Rate** | `{metrics.recovery_rate_overall:.2%}` | % of total failed batch recovered |
| **Recovery Rate per Attempted** | `{metrics.recovery_rate_attempted:.2%}` | Conversion rate of attempted workflows |
| **Automation Rate** | `{metrics.automation_rate:.2%}` | Decisions resolved without manual human touch |

---

## 3. Financial Unit Cost Assumptions & Breakdown

All unit cost constants are named and configurable:

- `FRAUD_MISSED_COST`: **₹{FRAUD_MISSED_COST:,.0f}** *(Assumed average chargeback / fraud liability per missed fraudulent txn)*
- `FALSE_POSITIVE_COST`: **₹{FALSE_POSITIVE_COST:,.0f}** *(Assumed customer friction / churn cost per false block on legitimate user)*
- `RECOVERY_ATTEMPT_COST`: **₹{RECOVERY_ATTEMPT_COST:,.0f}** *(Gateway / SMS / WhatsApp notification cost per retry attempt)*
- `MANUAL_REVIEW_COST`: **₹{MANUAL_REVIEW_COST:,.0f}** *(Ops personnel review time cost per escalated case)*

### Itemized Financial Accounting:
- **Revenue Recovered**: `+₹{metrics.revenue_recovered:,.2f}`
- **Fraud Losses Avoided**: `+₹{metrics.fraud_losses_avoided:,.2f}` ({metrics.fraud_blocked_count} of {metrics.actual_fraud_count} fraud txns blocked)
- **False Positive Cost**: `-₹{metrics.false_positive_cost_total:,.2f}` ({metrics.legit_blocked_count} false blocks $\\times$ ₹{FALSE_POSITIVE_COST:,.0f})
- **Recovery Attempt Cost**: `-₹{metrics.attempt_cost_total:,.2f}` ({metrics.total_attempts_executed} attempts $\\times$ ₹{RECOVERY_ATTEMPT_COST:,.0f})
- **Manual Review Cost**: `-₹{metrics.manual_review_cost_total:,.2f}` ({metrics.manual_reviews_count} cases $\\times$ ₹{MANUAL_REVIEW_COST:,.0f})
- **Net Value Protected**: **₹{metrics.net_value_protected:,.2f}**
"""
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Results report written to {file_path}")

if __name__ == "__main__":
    run_batch_evaluation()
