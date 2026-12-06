import requests
import json
import time

API_BASE = "http://127.0.0.1:8000"

def assert_test(cond, msg):
    if not cond:
        print(f"❌ FAIL: {msg}")
        raise AssertionError(msg)
    else:
        print(f"  ✓ PASS: {msg}")

def test_pure_text_scenario(name, prompt, expected_rows, expected_cols_subset):
    print(f"\n--- Testing Scenario: {name} ---")
    print(f"Prompt: \"{prompt}\"")
    r = requests.post(
        f"{API_BASE}/generation/start",
        json={
            "session_id": f"sess-text-{int(time.time()*1000)%100000}",
            "dataset_id": None,
            "user_request": prompt
        }
    )
    assert_test(r.status_code == 200, f"HTTP status is 200 (got {r.status_code})")
    job_id = r.json()["job_id"]
    
    # Check status
    r_status = requests.get(f"{API_BASE}/generation/status/{job_id}").json()
    assert_test(r_status.get("status") == "completed", f"Status is completed (got {r_status.get('status')})")
    
    # Check preview
    r_prev = requests.get(f"{API_BASE}/generation/{job_id}/preview").json()
    rows = r_prev.get("rows", 0)
    data = r_prev.get("data", [])
    cols = set(r_prev.get("columns", []))
    
    assert_test(rows == expected_rows, f"Generated exactly {expected_rows} rows (got {rows})")
    assert_test(expected_cols_subset.issubset(cols), f"Expected columns {expected_cols_subset} present in {cols}")
    
    print(f"Sample generated row from {name}:")
    print(" ", data[0] if data else "No data")

def main():
    print("=" * 70)
    print("TESTING PURE NATURAL LANGUAGE TEXT PROMPTS (ZERO FILE / ZERO JSON)")
    print("=" * 70)
    time.sleep(1)

    # 1. Healthcare / Patients
    test_pure_text_scenario(
        name="Healthcare / Patients",
        prompt="Generate 30 synthetic patient records with age, gender, blood pressure, cholesterol, condition, status",
        expected_rows=30,
        expected_cols_subset={"patient_id", "age", "gender"}
    )

    # 2. E-Commerce / Orders
    test_pure_text_scenario(
        name="E-Commerce Orders",
        prompt="Generate 25 e-commerce order transactions with product_category, amount, payment_method, order_status",
        expected_rows=25,
        expected_cols_subset={"order_id", "product_category", "amount"}
    )

    # 3. HR / Employees
    test_pure_text_scenario(
        name="HR Employees",
        prompt="Create 20 employee records with department, salary, experience_years, performance_rating",
        expected_rows=20,
        expected_cols_subset={"employee_id", "department", "salary"}
    )

    # 4. Banking / Loan Applications
    test_pure_text_scenario(
        name="Banking Loans",
        prompt="Create 35 loan applications with credit_score, annual_income, loan_amount, approval_status",
        expected_rows=35,
        expected_cols_subset={"applicant_id", "credit_score", "loan_amount"}
    )

    # 5. Generic prompt with zero schema specified
    test_pure_text_scenario(
        name="Generic Prompt (No columns/format given)",
        prompt="Generate customer records for our Indian retail loyalty program",
        expected_rows=25,
        expected_cols_subset={"customer_id", "age", "tier"}
    )

    print("\n" + "=" * 70)
    print("🎉 ALL 5 PURE TEXT SCENARIOS PASSED PERFECTLY!")
    print("=" * 70)

if __name__ == "__main__":
    main()
