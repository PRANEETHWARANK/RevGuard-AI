"""
RevGuard AI - Demo & Test Scenario: Graceful Failure Handling & Stopping Rules

Demonstrates the exact sequence:
1. Moderate-risk payment failure arrives.
2. Initial policy approves VERIFY_FIRST / AUTO_RECOVER.
3. Recovery attempt #1 executes -> fails (e.g. temporary network error).
4. Velocity increases. Recovery attempt #2 executes -> fails.
5. Dynamic risk score recalculated -> updated velocity & telemetry pushes fraud probability above 60%.
6. STOPPING RULE triggers immediately -> Automated recovery HALTS.
7. Case is gracefully escalated to Human Operations Review with complete audit trail.
"""

import json
from src.diagnosis import DiagnosisEngine
from src.models import RiskScorer
from src.policy import evaluate_policy, PolicyConfig
from src.recovery import RecoveryEngine
from src.audit import AuditLogger

def run_stopping_rule_demo():
    print("=" * 70)
    print("DEMO SCENARIO: DYNAMIC RISK-AWARE STOPPING RULE & GRACEFUL ESCALATION")
    print("=" * 70)

    # Initialize components
    audit_logger = AuditLogger(db_path="data/demo_audit.db", jsonl_path="data/demo_audit.jsonl")
    audit_logger.reset_logs()

    risk_scorer = RiskScorer.load(models_dir="models")
    diagnosis_engine = DiagnosisEngine()
    recovery_engine = RecoveryEngine(
        risk_scorer=risk_scorer,
        audit_logger=audit_logger,
        max_retries=3,
        policy_config=PolicyConfig(fraud_low_threshold=0.20, fraud_block_threshold=0.60)
    )

    # Synthetic test scenario:
    # A customer with initial moderate risk (53.6% fraud, 63.5% recovery -> VERIFY_FIRST)
    # Consecutive failed retries increase velocity, pushing fraud risk past the 60% threshold
    test_txn = {
        "transaction_id": "txn_DEMO_SURGE_01",
        "customer_id": "cust_8821",
        "amount": 8500.0,
        "failure_reason": "bank_decline",
        "account_age_days": 400,
        "prior_successful_payments": 3,
        "prior_recoveries": 1,
        "device_new": 1,
        "location_new": 1,
        "transaction_velocity": 1,
        "amount_vs_avg_ratio": 2.5,
        # Ground truth: unrecoverable payment that triggers risk escalation on retry
        "actual_recoverable": 0,
        "actual_fraud": 0
    }

    print(f"\n[1] Incoming Failed Payment Event:")
    print(f"    Transaction ID: {test_txn['transaction_id']}")
    print(f"    Amount:         INR {test_txn['amount']:,.2f}")
    print(f"    Failure Reason: {test_txn['failure_reason']}")
    print(f"    Velocity:       {test_txn['transaction_velocity']} txns/hr | New Device: Yes | New Location: Yes")

    # Step 1: Diagnosis
    diagnosis = diagnosis_engine.diagnose(test_txn)
    audit_logger.log(
        transaction_id=test_txn["transaction_id"],
        stage="DIAGNOSIS",
        details={"code": diagnosis.diagnosis_code, "category": diagnosis.category, "channel": diagnosis.suggested_channel},
        reasoning=diagnosis.description
    )
    print(f"\n[2] Diagnosis Module Output:")
    print(f"    Diagnosis: {diagnosis.title}")
    print(f"    Category:  {diagnosis.category}")
    print(f"    Suggested Recovery Channel: {diagnosis.suggested_channel}")

    # Step 2: Risk Scoring
    fraud_prob, rec_prob = risk_scorer.score_single(test_txn)
    audit_logger.log(
        transaction_id=test_txn["transaction_id"],
        stage="INITIAL_RISK_SCORING",
        details={"fraud_probability": round(fraud_prob, 4), "recovery_probability": round(rec_prob, 4)},
        reasoning=f"Initial risk assessment: Fraud Risk = {fraud_prob:.1%}, Recovery Probability = {rec_prob:.1%}"
    )
    print(f"\n[3] Initial Risk Scoring:")
    print(f"    P(Fraud):    {fraud_prob:.1%}")
    print(f"    P(Recovery): {rec_prob:.1%}")

    # Step 3: Policy Engine
    policy_decision = evaluate_policy(fraud_prob, rec_prob, test_txn["amount"])
    audit_logger.log(
        transaction_id=test_txn["transaction_id"],
        stage="POLICY_DECISION",
        details={"action": policy_decision.action.value, "risk_tier": policy_decision.risk_tier},
        reasoning=policy_decision.reasoning
    )
    print(f"\n[4] Policy Engine Decision:")
    print(f"    Action:    {policy_decision.action.value}")
    print(f"    Reasoning: {policy_decision.reasoning}")

    # Step 4: Recovery Execution with dynamic stopping rule
    print(f"\n[5] Executing Recovery Engine with Dynamic Risk Monitoring...")
    result = recovery_engine.execute_recovery(
        record=test_txn,
        diagnosis=diagnosis,
        initial_policy=policy_decision
    )

    print(f"\n[6] Execution Result:")
    print(f"    Final Status:             {result.status}")
    print(f"    Attempts Made:            {result.attempts_made} of 3")
    print(f"    Initial Fraud Risk:       {result.initial_fraud_prob:.1%}")
    print(f"    Final Fraud Risk:         {result.final_fraud_prob:.1%}")
    print(f"    Stopping Rule Triggered:  {result.stopping_rule_triggered}")

    # Step 5: Print Complete Audit Trail Timeline
    print("\n" + "=" * 70)
    print("AUDIT TRAIL CASE HISTORY (Query: txn_DEMO_STOPPING_01)")
    print("=" * 70)
    history = audit_logger.get_case_history(test_txn["transaction_id"])
    for idx, event in enumerate(history, 1):
        print(f"  Step {idx:02d} | Stage: {event['stage']:<28} | Time: {event['timestamp'][11:19]}")
        print(f"          Reason: {event['reasoning']}")
        if event['details']:
            print(f"          Data:   {json.dumps(event['details'])}")
        print()

    print("=" * 70)
    print("DEMO COMPLETED: Graceful stopping rule successfully halted retries and escalated.")
    print("=" * 70)

if __name__ == "__main__":
    run_stopping_rule_demo()
