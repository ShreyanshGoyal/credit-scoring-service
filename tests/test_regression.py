from fastapi.testclient import TestClient

from src.serving.app import app

GOLDEN_ROWS = [
    ({'age': 40, 'duration': 60, 'credit_amount': 9180, 'checking_status': '0<=X<200', 'credit_history': 'existing paid', 'purpose': 'car (used)', 'savings_status': 'no known savings', 'employment': '1<=X<4'}, 0.2677804883652478),
    ({'age': 33, 'duration': 24, 'credit_amount': 1340, 'checking_status': 'no checking', 'credit_history': 'existing paid', 'purpose': 'other', 'savings_status': '<100', 'employment': '4<=X<7'}, 0.3259338203274252),
    ({'age': 42, 'duration': 6, 'credit_amount': 4001, 'checking_status': '0<=X<200', 'credit_history': 'existing paid', 'purpose': 'car (used)', 'savings_status': '<100', 'employment': '1<=X<4'}, 0.25913685788487806),
    ({'age': 53, 'duration': 18, 'credit_amount': 535, 'checking_status': '>=200', 'credit_history': 'all paid', 'purpose': 'domestic appliances', 'savings_status': '<100', 'employment': '>=7'}, 0.2670876190301494),
    ({'age': 32, 'duration': 36, 'credit_amount': 1736, 'checking_status': '0<=X<200', 'credit_history': 'delayed previously', 'purpose': 'repairs', 'savings_status': '100<=X<500', 'employment': '4<=X<7'}, 0.2711790536115977),
    ({'age': 32, 'duration': 18, 'credit_amount': 4080, 'checking_status': 'no checking', 'credit_history': 'critical/other existing credit', 'purpose': 'car (used)', 'savings_status': '<100', 'employment': '<1'}, 0.36403518926936546),
    ({'age': 53, 'duration': 18, 'credit_amount': 1632, 'checking_status': '0<=X<200', 'credit_history': 'critical/other existing credit', 'purpose': 'domestic appliances', 'savings_status': '100<=X<500', 'employment': '>=7'}, 0.28763643194858074),
    ({'age': 44, 'duration': 48, 'credit_amount': 3918, 'checking_status': 'no checking', 'credit_history': 'existing paid', 'purpose': 'education', 'savings_status': '<100', 'employment': '>=7'}, 0.3401596361585848),
    ({'age': 29, 'duration': 6, 'credit_amount': 2941, 'checking_status': '0<=X<200', 'credit_history': 'existing paid', 'purpose': 'business', 'savings_status': '<100', 'employment': '<1'}, 0.25913685788487806),
    ({'age': 41, 'duration': 48, 'credit_amount': 5097, 'checking_status': '0<=X<200', 'credit_history': 'critical/other existing credit', 'purpose': 'business', 'savings_status': 'no known savings', 'employment': '4<=X<7'}, 0.3173753535314836),
    ({'age': 29, 'duration': 6, 'credit_amount': 1950, 'checking_status': 'no checking', 'credit_history': 'critical/other existing credit', 'purpose': 'vacation', 'savings_status': '<100', 'employment': '1<=X<4'}, 0.36403518926936546),
    ({'age': 29, 'duration': 60, 'credit_amount': 1164, 'checking_status': '0<=X<200', 'credit_history': 'existing paid', 'purpose': 'education', 'savings_status': 'no known savings', 'employment': '1<=X<4'}, 0.2638306977536011),
    ({'age': 37, 'duration': 60, 'credit_amount': 13070, 'checking_status': 'no checking', 'credit_history': 'existing paid', 'purpose': 'vacation', 'savings_status': '<100', 'employment': '<1'}, 0.3456207426855875),
    ({'age': 18, 'duration': 6, 'credit_amount': 1815, 'checking_status': 'no checking', 'credit_history': 'existing paid', 'purpose': 'retraining', 'savings_status': 'no known savings', 'employment': '4<=X<7'}, 0.28396916348184403),
    ({'age': 18, 'duration': 12, 'credit_amount': 5767, 'checking_status': 'no checking', 'credit_history': 'critical/other existing credit', 'purpose': 'domestic appliances', 'savings_status': '100<=X<500', 'employment': '>=7'}, 0.34699522991121956),
    ({'age': 28, 'duration': 24, 'credit_amount': 12522, 'checking_status': '<0', 'credit_history': 'delayed previously', 'purpose': 'domestic appliances', 'savings_status': '<100', 'employment': '4<=X<7'}, 0.33185282549709955),
    ({'age': 22, 'duration': 12, 'credit_amount': 3507, 'checking_status': 'no checking', 'credit_history': 'existing paid', 'purpose': 'other', 'savings_status': '<100', 'employment': '<1'}, 0.3129665765095782),
    ({'age': 38, 'duration': 24, 'credit_amount': 1266, 'checking_status': '0<=X<200', 'credit_history': 'existing paid', 'purpose': 'business', 'savings_status': '500<=X<1000', 'employment': '4<=X<7'}, 0.2617359894936382),
    ({'age': 24, 'duration': 48, 'credit_amount': 2493, 'checking_status': 'no checking', 'credit_history': 'critical/other existing credit', 'purpose': 'radio/tv', 'savings_status': 'no known savings', 'employment': '1<=X<4'}, 0.31782522998055224),
    ({'age': 18, 'duration': 24, 'credit_amount': 8246, 'checking_status': 'no checking', 'credit_history': 'all paid', 'purpose': 'retraining', 'savings_status': '<100', 'employment': '>=7'}, 0.33356140372616305),
]

def test_regression():
    with TestClient(app) as client:
        for payload, expected_prob in GOLDEN_ROWS:
            resp = client.post('/score', json=payload)
            assert resp.status_code == 200
            assert abs(resp.json()['probability'] - expected_prob) < 1e-5
