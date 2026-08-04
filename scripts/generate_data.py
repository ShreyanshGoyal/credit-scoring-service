import argparse
import os

import numpy as np
import pandas as pd


def generate_synthetic_credit_data(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic dataset mimicking German Credit risk data."""
    np.random.seed(seed)
    
    # 1. Generate numerical features
    age = np.random.normal(35, 12, n_samples).clip(18, 90).astype(int)
    duration = np.random.choice([6, 12, 18, 24, 36, 48, 60], n_samples)
    credit_amount = np.random.lognormal(mean=8, sigma=1, size=n_samples).astype(int)
    
    # 2. Generate categorical features
    checking_status = np.random.choice(['<0', '0<=X<200', '>=200', 'no checking'], n_samples, p=[0.2, 0.3, 0.1, 0.4])
    credit_history = np.random.choice(['all paid', 'existing paid', 'delayed previously', 'critical/other existing credit'], n_samples, p=[0.1, 0.5, 0.1, 0.3])
    purpose = np.random.choice(['car (new)', 'car (used)', 'furniture/equipment', 'radio/tv', 'domestic appliances', 'repairs', 'education', 'vacation', 'retraining', 'business', 'other'], n_samples)
    savings_status = np.random.choice(['<100', '100<=X<500', '500<=X<1000', '>=1000', 'no known savings'], n_samples, p=[0.5, 0.1, 0.05, 0.05, 0.3])
    employment = np.random.choice(['unemployed', '<1', '1<=X<4', '4<=X<7', '>=7'], n_samples, p=[0.05, 0.15, 0.3, 0.2, 0.3])
    
    df = pd.DataFrame({
        'age': age,
        'duration': duration,
        'credit_amount': credit_amount,
        'checking_status': checking_status,
        'credit_history': credit_history,
        'purpose': purpose,
        'savings_status': savings_status,
        'employment': employment
    })
    
    # 3. Create a synthetic target logic
    # Higher risk for: no checking or <0, low savings, bad history, high amount, long duration, young age
    risk_score = (
        (df['checking_status'].isin(['<0', 'no checking'])) * 2.0 +
        (df['savings_status'] == '<100') * 1.0 +
        (df['credit_history'] == 'critical/other existing credit') * 1.5 +
        (df['credit_amount'] > 5000) * 1.0 +
        (df['duration'] > 24) * 1.0 +
        (df['age'] < 25) * 1.0
    )
    
    # Add noise
    risk_score += np.random.normal(0, 1.5, n_samples)
    
    # Target: 1 = Good Risk (Paid), 0 = Bad Risk (Default). Wait, let's make 1 = Default (predicting default is more standard).
    # We will make 1 = Default, 0 = Non-Default
    # Let's say top 30% risk scores default.
    threshold = np.percentile(risk_score, 70)
    df['target'] = (risk_score >= threshold).astype(int)
    
    return df

def main():
    parser = argparse.ArgumentParser(description="Generate synthetic credit risk data.")
    parser.add_argument('--output', type=str, default='data/train.csv', help='Output CSV path')
    parser.add_argument('--samples', type=int, default=1000, help='Number of samples to generate')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    df = generate_synthetic_credit_data(n_samples=args.samples, seed=args.seed)
    df.to_csv(args.output, index=False)
    print(f"Generated {args.samples} rows of synthetic data at {args.output}")

if __name__ == "__main__":
    main()
