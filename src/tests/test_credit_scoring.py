import json
from fastapi.testclient import TestClient
from src.api.credit_scoring_api import app

client = TestClient(app)

def load_json(filename):
    with open(filename, "r") as f:
        return json.load(f)

def test_generate_credit_score():
    gst_data = load_json("demo_json_data/demo_gst_data.json")
    upi_data = load_json("demo_json_data/demo_upi_data.json")
    bank_statement_data = load_json("demo_json_data/demo_bank_statement_data.json")
    additional_data = load_json("demo_json_data/demo_additional_data.json")

    request_payload = {
        "applicant_id": "demo_applicant_001",
        "gst_data": gst_data,
        "upi_data": upi_data,
        "bank_statement_data": bank_statement_data,
        "additional_data": additional_data
    }

    # Assume you have a valid token here or adjust auth depends in test
    headers = {"Authorization": "Bearer valid_jwt_token_here"}

    response = client.post("/score", json=request_payload, headers=headers)
    assert response.status_code == 200

    data = response.json()
    assert "credit_score" in data
    assert data["applicant_id"] == "demo_applicant_001"

if __name__ == "__main__":
    test_generate_credit_score()
    print("Test passed.")
