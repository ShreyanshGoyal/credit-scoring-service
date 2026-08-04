import httpx
import time

def simulate():
    # Base payload
    payload = {
        "age": 85,  # Shifted heavily (training mean was 35)
        "duration": 60, # Shifted to max
        "credit_amount": 50000, # Shifted way higher
        "checking_status": "<0",
        "credit_history": "critical/other existing credit",
        "purpose": "vacation",
        "savings_status": "<100",
        "employment": "unemployed"
    }

    url = "http://127.0.0.1:8000/score"
    print(f"Sending 100 requests with highly shifted data to {url}...")
    
    with httpx.Client() as client:
        for i in range(100):
            resp = client.post(url, json=payload)
            if resp.status_code != 200:
                print(f"Error on request {i}: {resp.text}")
                break
                
    print("Done. Check the server logs for DRIFT ALERT warnings.")
    
    metrics = httpx.get("http://127.0.0.1:8000/metrics").json()
    print("Metrics endpoint shows drift for age and credit_amount:")
    
    drift = metrics.get('feature_drift', {})
    for f in ['age', 'credit_amount', 'duration']:
        print(f"  - {f}: PSI = {drift.get(f, 0.0):.4f}")

if __name__ == "__main__":
    simulate()
