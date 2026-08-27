"""
RevGuard AI - Policy Engine
Pure decision engine taking (fraud_probability, recovery_probability, amount) and
returning policy actions with explainable reasoning strings and configurable thresholds.
"""

from dataclasses import dataclass
from typing import Dict, Any, Optional
from enum import Enum

class PolicyAction(str, Enum):
    AUTO_RECOVER = "AUTO_RECOVER"
    LOW_RISK_FOLLOWUP = "LOW_RISK_FOLLOWUP"
    VERIFY_FIRST = "VERIFY_FIRST"
    HUMAN_REVIEW = "HUMAN_REVIEW"
    BLOCK = "BLOCK"

# Configurable Default Threshold Constants
DEFAULT_FRAUD_LOW_THRESHOLD = 0.20       # Below this is considered safe / low risk
DEFAULT_FRAUD_BLOCK_THRESHOLD = 0.60     # Above or equal to this is strictly blocked
DEFAULT_RECOVERY_HIGH_THRESHOLD = 0.60   # Above this indicates high recoverability

@dataclass(frozen=True)
class PolicyConfig:
    fraud_low_threshold: float = DEFAULT_FRAUD_LOW_THRESHOLD
    fraud_block_threshold: float = DEFAULT_FRAUD_BLOCK_THRESHOLD
    recovery_high_threshold: float = DEFAULT_RECOVERY_HIGH_THRESHOLD

@dataclass
class PolicyDecision:
    action: PolicyAction
    reasoning: str
    fraud_probability: float
    recovery_probability: float
    amount: float
    risk_tier: str
    requires_human: bool
    is_blocked: bool
    can_automate: bool

def evaluate_policy(
    fraud_probability: float,
    recovery_probability: float,
    amount: float = 0.0,
    config: Optional[PolicyConfig] = None
) -> PolicyDecision:
    """
    Pure policy function mapping risk & recovery probabilities to governance actions.
    
    Decision Matrix:
    - fraud < 20% & recovery > 60%      -> AUTO_RECOVER
    - fraud < 20% & recovery <= 60%     -> LOW_RISK_FOLLOWUP
    - 20% <= fraud < 60% & rec > 60%    -> VERIFY_FIRST
    - 20% <= fraud < 60% & rec <= 60%   -> HUMAN_REVIEW
    - fraud >= 60%                      -> BLOCK
    """
    if config is None:
        config = PolicyConfig()

    fraud_pct = fraud_probability * 100.0
    rec_pct = recovery_probability * 100.0

    # 1. High Fraud Risk -> Strictly BLOCK
    if fraud_probability >= config.fraud_block_threshold:
        reasoning = (
            f"Fraud risk {fraud_pct:.1f}% exceeds automated safety threshold of {config.fraud_block_threshold * 100:.0f}%. "
            f"Recovery blocked to prevent chargeback loss."
        )
        return PolicyDecision(
            action=PolicyAction.BLOCK,
            reasoning=reasoning,
            fraud_probability=fraud_probability,
            recovery_probability=recovery_probability,
            amount=amount,
            risk_tier="HIGH_RISK",
            requires_human=False,
            is_blocked=True,
            can_automate=False
        )

    # 2. Moderate Fraud Risk (20% <= fraud < 60%)
    elif fraud_probability >= config.fraud_low_threshold:
        if recovery_probability > config.recovery_high_threshold:
            reasoning = (
                f"Moderate fraud risk ({fraud_pct:.1f}%) with viable recovery ({rec_pct:.1f}%). "
                f"Requires step-up authentication / verification (OTP/2FA) before executing recovery."
            )
            return PolicyDecision(
                action=PolicyAction.VERIFY_FIRST,
                reasoning=reasoning,
                fraud_probability=fraud_probability,
                recovery_probability=recovery_probability,
                amount=amount,
                risk_tier="MODERATE_RISK",
                requires_human=False,
                is_blocked=False,
                can_automate=True
            )
        else:
            reasoning = (
                f"Moderate fraud risk ({fraud_pct:.1f}%) and low recovery probability ({rec_pct:.1f}% <= {config.recovery_high_threshold * 100:.0f}%). "
                f"Escalated to human ops review to avoid unnecessary friction or risk."
            )
            return PolicyDecision(
                action=PolicyAction.HUMAN_REVIEW,
                reasoning=reasoning,
                fraud_probability=fraud_probability,
                recovery_probability=recovery_probability,
                amount=amount,
                risk_tier="MODERATE_RISK",
                requires_human=True,
                is_blocked=False,
                can_automate=False
            )

    # 3. Low Fraud Risk (fraud < 20%)
    else:
        if recovery_probability > config.recovery_high_threshold:
            reasoning = (
                f"Low fraud risk ({fraud_pct:.1f}%) and strong recovery probability ({rec_pct:.1f}%). "
                f"Approved for immediate automated recovery workflow."
            )
            return PolicyDecision(
                action=PolicyAction.AUTO_RECOVER,
                reasoning=reasoning,
                fraud_probability=fraud_probability,
                recovery_probability=recovery_probability,
                amount=amount,
                risk_tier="LOW_RISK",
                requires_human=False,
                is_blocked=False,
                can_automate=True
            )
        else:
            reasoning = (
                f"Low fraud risk ({fraud_pct:.1f}%), but moderate/low recovery probability ({rec_pct:.1f}%). "
                f"Scheduled for low-cost passive follow-up (email/SMS prompt) rather than aggressive retries."
            )
            return PolicyDecision(
                action=PolicyAction.LOW_RISK_FOLLOWUP,
                reasoning=reasoning,
                fraud_probability=fraud_probability,
                recovery_probability=recovery_probability,
                amount=amount,
                risk_tier="LOW_RISK",
                requires_human=False,
                is_blocked=False,
                can_automate=True
            )

if __name__ == "__main__":
    test_cases = [
        (0.05, 0.85, 1200.0),
        (0.08, 0.45, 800.0),
        (0.35, 0.75, 4500.0),
        (0.40, 0.30, 9000.0),
        (0.88, 0.90, 25000.0)
    ]
    print("=== Testing Policy Engine ===")
    for f, r, amt in test_cases:
        dec = evaluate_policy(f, r, amt)
        print(f"Fraud: {f:.1%}, Rec: {r:.1%}, Amt: INR {amt:.2f} -> Action: {dec.action.value}")
        print(f"  Reason: {dec.reasoning}\n")
