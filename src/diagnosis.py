"""
RevGuard AI - Diagnosis Module
Rule-based classifier that maps failure codes and payment telemetry into human-readable,
actionable diagnoses with root causes and optimal recovery channels.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional

@dataclass
class DiagnosisResult:
    diagnosis_code: str
    category: str
    title: str
    description: str
    suggested_channel: str
    optimal_retry_delay_sec: int
    is_immediate_retry_allowed: bool
    requires_customer_action: bool
    metadata: Dict[str, Any]

class DiagnosisEngine:
    """
    Evaluates failed payment telemetry and outputs structured, human-readable diagnoses.
    """

    def diagnose(self, record: Dict[str, Any]) -> DiagnosisResult:
        reason = record.get("failure_reason", "unknown")
        velocity = record.get("transaction_velocity", 1)
        device_new = bool(record.get("device_new", 0))
        location_new = bool(record.get("location_new", 0))
        ratio = record.get("amount_vs_avg_ratio", 1.0)
        amount = record.get("amount", 0.0)

        # 1. Suspicious Activity / Security Anomaly
        if reason == "suspicious_activity" or (velocity >= 7 and device_new and location_new):
            return DiagnosisResult(
                diagnosis_code="SECURITY_ANOMALY_TRIGGERED",
                category="Security",
                title="Security Filter Triggered / High Velocity Anomaly",
                description=f"Transaction flagged by gateway/issuer security filters. High velocity ({velocity} txns/hr) or mismatched telemetry detected.",
                suggested_channel="no_action",
                optimal_retry_delay_sec=0,
                is_immediate_retry_allowed=False,
                requires_customer_action=False,
                metadata={"severity": "CRITICAL", "velocity": velocity, "device_new": device_new}
            )

        # 2. Network / Gateway Timeout
        elif reason == "gateway_timeout":
            return DiagnosisResult(
                diagnosis_code="NETWORK_GATEWAY_TIMEOUT",
                category="Network / Infrastructure",
                title="Gateway Communication Timeout",
                description="Temporary communication failure or timeout with payment processing network. No cardholder fault detected.",
                suggested_channel="delayed_retry",
                optimal_retry_delay_sec=60,
                is_immediate_retry_allowed=True,
                requires_customer_action=False,
                metadata={"severity": "LOW", "recommended_backoff": "exponential"}
            )

        # 3. Bank Decline (Temporary / Traffic)
        elif reason == "bank_decline":
            return DiagnosisResult(
                diagnosis_code="ISSUER_BANK_DECLINE",
                category="Issuer Bank",
                title="Temporary Bank Decline / Issuer Downtime",
                description="Card issuer declined authorization, typically due to peak-hour downtime or temporary bank-side throttling.",
                suggested_channel="delayed_retry",
                optimal_retry_delay_sec=1800, # 30 mins
                is_immediate_retry_allowed=False,
                requires_customer_action=False,
                metadata={"severity": "MEDIUM", "recommended_backoff": "scheduled_off_peak"}
            )

        # 4. Insufficient Funds
        elif reason == "insufficient_funds":
            return DiagnosisResult(
                diagnosis_code="INSUFFICIENT_FUNDS",
                category="Customer Account",
                title="Insufficient Account Balance",
                description="Account balance was insufficient at the time of charge. Smart recovery recommended aligned with pay-cycle or customer notification.",
                suggested_channel="customer_notification",
                optimal_retry_delay_sec=86400, # 24 hrs
                is_immediate_retry_allowed=False,
                requires_customer_action=True,
                metadata={"severity": "MEDIUM", "notification_channel": "WhatsApp/SMS"}
            )

        # 5. Expired Card / Invalid Details
        elif reason == "expired_card":
            return DiagnosisResult(
                diagnosis_code="EXPIRED_PAYMENT_METHOD",
                category="Payment Instrument",
                title="Expired Payment Method",
                description="The card or payment instrument on file has expired. Customer must supply updated payment details via secure link.",
                suggested_channel="payment_update_link",
                optimal_retry_delay_sec=0,
                is_immediate_retry_allowed=False,
                requires_customer_action=True,
                metadata={"severity": "MEDIUM", "action": "send_hosted_page_link"}
            )

        # Fallback default
        else:
            return DiagnosisResult(
                diagnosis_code="UNCLASSIFIED_PAYMENT_FAILURE",
                category="General",
                title="Unclassified Payment Failure",
                description=f"Transaction failed with reason: {reason}. Standard diagnostics applied.",
                suggested_channel="delayed_retry",
                optimal_retry_delay_sec=300,
                is_immediate_retry_allowed=False,
                requires_customer_action=False,
                metadata={"severity": "LOW"}
            )

if __name__ == "__main__":
    engine = DiagnosisEngine()
    test_cases = [
        {"failure_reason": "gateway_timeout", "amount": 1500, "transaction_velocity": 1},
        {"failure_reason": "bank_decline", "amount": 3500, "transaction_velocity": 2},
        {"failure_reason": "insufficient_funds", "amount": 2500, "transaction_velocity": 1},
        {"failure_reason": "expired_card", "amount": 999, "transaction_velocity": 1},
        {"failure_reason": "suspicious_activity", "amount": 45000, "transaction_velocity": 8, "device_new": 1, "location_new": 1},
    ]
    for tc in test_cases:
        diag = engine.diagnose(tc)
        print(f"[{diag.category}] {diag.title} -> Suggested Action: {diag.suggested_channel}")
