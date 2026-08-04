import pandas as pd
from fastapi.testclient import TestClient

from src.serving.app import app


def generate_golden_test():
    df = pd.read_csv("data/train.csv").head(20)
    
    with TestClient(app) as client:
        golden_rows = []
        for _, row in df.iterrows():
            payload = row.to_dict()
            # Drop target if it exists
            payload.pop('target', None)
            
            resp = client.post("/score", json=payload)
            assert resp.status_code == 200
            
            prob = resp.json()["probability"]
            golden_rows.append((payload, prob))
            
    # Write the test file
    with open("tests/test_regression.py", "w") as f:
        f.write("from fastapi.testclient import TestClient\n")
        f.write("from src.serving.app import app\n\n")
        f.write("GOLDEN_ROWS = [\n")
        for payload, prob in golden_rows:
            f.write(f"    ({payload}, {prob}),\n")
        f.write("]\n\n")
        f.write("def test_regression():\n")
        f.write("    with TestClient(app) as client:\n")
        f.write("        for payload, expected_prob in GOLDEN_ROWS:\n")
        f.write("            resp = client.post('/score', json=payload)\n")
        f.write("            assert resp.status_code == 200\n")
        f.write("            assert abs(resp.json()['probability'] - expected_prob) < 1e-5\n")

if __name__ == "__main__":
    generate_golden_test()
