"""
Request generators for the drift demo.

Two populations:

  normal_batch()   mirrors the training distribution in generate_data.py
  shifted_batch()  an older, unemployed, much-larger-loan population

Why sample rather than repeat one payload: PSI compares distributions, so a
window of 100 *identical* requests has zero variance and scores a huge PSI even
when the applicant is entirely ordinary. Repeating one payload therefore proves
nothing about drift detection. Sampling from a genuine distribution does: normal
traffic stays below the 0.2 threshold, shifted traffic blows through it.
"""
import numpy as np

PURPOSES = ['car (new)', 'car (used)', 'furniture/equipment', 'radio/tv',
            'domestic appliances', 'repairs', 'education', 'vacation',
            'retraining', 'business', 'other']
DURATIONS = [6, 12, 18, 24, 36, 48, 60]


def normal_batch(n=100, seed=None):
    """Applicants drawn from the same distribution the model was trained on."""
    rng = np.random.default_rng(seed)
    return [{
        "age": int(np.clip(rng.normal(35, 12), 18, 90)),
        "duration": int(rng.choice(DURATIONS)),
        "credit_amount": max(1, int(rng.lognormal(8, 1))),
        "checking_status": str(rng.choice(['<0', '0<=X<200', '>=200', 'no checking'],
                                          p=[0.2, 0.3, 0.1, 0.4])),
        "credit_history": str(rng.choice(['all paid', 'existing paid', 'delayed previously',
                                          'critical/other existing credit'],
                                         p=[0.1, 0.5, 0.1, 0.3])),
        "purpose": str(rng.choice(PURPOSES)),
        "savings_status": str(rng.choice(['<100', '100<=X<500', '500<=X<1000',
                                          '>=1000', 'no known savings'],
                                         p=[0.5, 0.1, 0.05, 0.05, 0.3])),
        "employment": str(rng.choice(['unemployed', '<1', '1<=X<4', '4<=X<7', '>=7'],
                                     p=[0.05, 0.15, 0.3, 0.2, 0.3])),
    } for _ in range(n)]


def shifted_batch(n=100, seed=None):
    """A materially different population: older, unemployed, far larger loans."""
    rng = np.random.default_rng(seed)
    return [{
        "age": int(np.clip(rng.normal(72, 9), 18, 120)),
        "duration": int(np.clip(rng.normal(54, 8), 1, 120)),
        "credit_amount": int(np.clip(rng.lognormal(9.9, 0.45), 1, 200000)),
        "checking_status": str(rng.choice(['<0', '0<=X<200'], p=[0.85, 0.15])),
        "credit_history": str(rng.choice(['critical/other existing credit',
                                          'delayed previously'], p=[0.8, 0.2])),
        "purpose": str(rng.choice(['vacation', 'business', 'other'], p=[0.6, 0.25, 0.15])),
        "savings_status": str(rng.choice(['<100', 'no known savings'], p=[0.7, 0.3])),
        "employment": str(rng.choice(['unemployed', '<1'], p=[0.85, 0.15])),
    } for _ in range(n)]
