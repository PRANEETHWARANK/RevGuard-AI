"""
RevGuard AI - Synthetic Dataset Generator
Generates realistic payment failure records with correlated fraud and recovery signals,
and splits into 70% Train / 30% Held-Out Test sets.
"""

import os
import numpy as np
import pandas as pd

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

def generate_dataset(num_samples: int = 1000, random_seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    np.random.seed(random_seed)

    # Base features
    txn_ids = [f"txn_{i+1:05d}" for i in range(num_samples)]
    num_customers = max(50, num_samples // 3)
    cust_pool = [f"cust_{i+1:04d}" for i in range(num_customers)]
    customer_ids = np.random.choice(cust_pool, size=num_samples)

    # Customer profile mapping for consistency
    cust_profiles = {}
    for cid in cust_pool:
        age_days = int(np.random.exponential(scale=240)) + 1
        age_days = min(age_days, 1500)
        avg_amt = float(np.random.choice([499, 999, 1499, 2999, 4999, 9999, 19999], 
                                         p=[0.3, 0.25, 0.2, 0.12, 0.08, 0.03, 0.02]))
        prior_success = int(np.random.poisson(lam=max(1, age_days / 30)))
        prior_recov = int(np.random.binomial(n=max(0, prior_success // 2), p=0.15))
        cust_profiles[cid] = {
            "account_age_days": age_days,
            "avg_amount": avg_amt,
            "prior_successful_payments": prior_success,
            "prior_recoveries": prior_recov
        }

    account_age_days = []
    prior_successful_payments = []
    prior_recoveries = []
    amounts = []
    amount_vs_avg_ratio = []

    for cid in customer_ids:
        prof = cust_profiles[cid]
        account_age_days.append(prof["account_age_days"])
        prior_successful_payments.append(prof["prior_successful_payments"])
        prior_recoveries.append(prof["prior_recoveries"])
        
        # Amount variation around average amount
        multiplier = float(np.random.lognormal(mean=0.0, sigma=0.45))
        # occasional anomalous large amount
        if np.random.rand() < 0.08:
            multiplier *= np.random.uniform(2.5, 6.0)
        amt = round(prof["avg_amount"] * multiplier, 2)
        amt = max(99.0, min(amt, 85000.0))
        amounts.append(amt)
        amount_vs_avg_ratio.append(round(amt / prof["avg_amount"], 3))

    failure_reasons_list = [
        "bank_decline",
        "insufficient_funds",
        "gateway_timeout",
        "expired_card",
        "suspicious_activity"
    ]
    failure_reason_probs = [0.38, 0.28, 0.16, 0.10, 0.08]
    failure_reasons = np.random.choice(failure_reasons_list, size=num_samples, p=failure_reason_probs)

    # Risk telemetry features
    device_new = []
    location_new = []
    transaction_velocity = []

    for i in range(num_samples):
        reason = failure_reasons[i]
        is_suspicious_reason = (reason == "suspicious_activity")
        
        p_dev_new = 0.55 if is_suspicious_reason else 0.15
        p_loc_new = 0.50 if is_suspicious_reason else 0.12
        vel_mean = 5.5 if is_suspicious_reason else 1.6

        dev = 1 if np.random.rand() < p_dev_new else 0
        loc = 1 if np.random.rand() < p_loc_new else 0
        vel = int(np.clip(np.random.poisson(lam=vel_mean), 1, 20))

        device_new.append(dev)
        location_new.append(loc)
        transaction_velocity.append(vel)

    # Ground Truth Generation (Hidden from Model Training)
    actual_fraud = []
    actual_recoverable = []
    actual_outcome = []

    for i in range(num_samples):
        dev = device_new[i]
        loc = location_new[i]
        vel = transaction_velocity[i]
        ratio = amount_vs_avg_ratio[i]
        reason = failure_reasons[i]
        age = account_age_days[i]
        success = prior_successful_payments[i]
        recov = prior_recoveries[i]

        # Fraud log-odds
        z_fraud = (
            -3.8
            + 2.1 * dev
            + 1.9 * loc
            + 0.35 * (vel - 1)
            + 0.75 * (ratio - 1.0)
            + (2.2 if reason == "suspicious_activity" else 0.0)
            - 0.0025 * age
            - 0.04 * success
        )
        p_fraud = sigmoid(z_fraud)
        is_fraud = 1 if np.random.rand() < p_fraud else 0
        actual_fraud.append(is_fraud)

        # Recoverability log-odds
        if is_fraud == 1:
            is_recov = 0
            outcome = "fail"
        else:
            # Legitimate transactions
            z_rec = (
                0.4
                + 0.0015 * age
                + 0.05 * success
                + 0.10 * recov
                - 0.25 * max(0.0, ratio - 2.0)
                + (1.3 if reason == "gateway_timeout" else 0.0)
                + (0.4 if reason == "bank_decline" else 0.0)
                - (0.2 if reason == "insufficient_funds" else 0.0)
                - (0.6 if reason == "expired_card" else 0.0)
                - (1.5 if reason == "suspicious_activity" else 0.0)
            )
            p_rec = sigmoid(z_rec)
            is_recov = 1 if np.random.rand() < p_rec else 0
            outcome = "success" if is_recov == 1 else "fail"

        actual_recoverable.append(is_recov)
        actual_outcome.append(outcome)

    df = pd.DataFrame({
        "transaction_id": txn_ids,
        "customer_id": customer_ids,
        "amount": amounts,
        "failure_reason": failure_reasons,
        "account_age_days": account_age_days,
        "prior_successful_payments": prior_successful_payments,
        "prior_recoveries": prior_recoveries,
        "device_new": device_new,
        "location_new": location_new,
        "transaction_velocity": transaction_velocity,
        "amount_vs_avg_ratio": amount_vs_avg_ratio,
        # Hidden ground truth fields (evaluation only)
        "actual_fraud": actual_fraud,
        "actual_recoverable": actual_recoverable,
        "actual_outcome": actual_outcome
    })

    # Shuffle and split into 70% Train, 30% Test
    shuffled = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    train_size = int(0.70 * num_samples)
    train_df = shuffled.iloc[:train_size].reset_index(drop=True)
    test_df = shuffled.iloc[train_size:].reset_index(drop=True)

    return df, train_df, test_df

def save_datasets(data_dir: str = "data"):
    os.makedirs(data_dir, exist_ok=True)
    full_df, train_df, test_df = generate_dataset(num_samples=1000, random_seed=42)
    
    full_path = os.path.join(data_dir, "dataset_full.csv")
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    
    full_df.to_csv(full_path, index=False)
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"=== Synthetic Dataset Generated ===")
    print(f"Total Records: {len(full_df)}")
    print(f"Train Set: {len(train_df)} rows saved to {train_path}")
    print(f"Test Set:  {len(test_df)} rows saved to {test_path}")
    print(f"Overall Fraud Rate: {full_df['actual_fraud'].mean():.2%}")
    print(f"Overall Recoverable Rate: {full_df['actual_recoverable'].mean():.2%}")
    print(f"Train Fraud Rate: {train_df['actual_fraud'].mean():.2%}, Test Fraud Rate: {test_df['actual_fraud'].mean():.2%}")
    print(f"Train Recoverable Rate: {train_df['actual_recoverable'].mean():.2%}, Test Recoverable Rate: {test_df['actual_recoverable'].mean():.2%}")

if __name__ == "__main__":
    save_datasets()
