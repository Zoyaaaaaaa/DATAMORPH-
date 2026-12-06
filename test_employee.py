import requests
import json
import time

API_BASE = "http://127.0.0.1:8000"

def test_employee_generation():
    print("=" * 70)
    print("TESTING EMPLOYEE SYNTHETIC DATA GENERATION (Original Test)")
    print("=" * 70)

    prompt = """Generate exactly 10 synthetic employee records for an HR analytics platform.

Requirements:

Each record must contain:

1. employee_id
2. name
3. department
4. salary
5. experience_years
6. age

Business constraints:

- employee_id must be unique and follow the format EMP001, EMP002, etc.
- department must be one of Engineering, Sales, Marketing, HR, or Finance.
- salary must be between 30000 and 150000.
- experience_years must be between 0 and 20.
- age must be between 22 and 65.
- All fields must have valid, non-null values.
- Generate exactly 10 records.

Return valid JSON only, without additional explanations."""

    print(f"\nPrompt: {prompt[:200]}...")

    # Start generation
    r = requests.post(
        f"{API_BASE}/generation/start",
        json={
            "session_id": f"sess-emp-{int(time.time()*1000)%100000}",
            "dataset_id": None,
            "user_request": prompt
        }
    )

    print(f"\nStatus Code: {r.status_code}")
    if r.status_code != 200:
        print(f"Error: {r.text}")
        return

    job_id = r.json()["job_id"]
    print(f"Job ID: {job_id}")

    # Poll for completion
    print("\nPolling for job completion...")
    max_attempts = 60
    for attempt in range(max_attempts):
        r_status = requests.get(f"{API_BASE}/generation/status/{job_id}").json()
        status = r_status.get("status")
        print(f"  Attempt {attempt + 1}/{max_attempts}: Status = {status}")

        if status == "completed":
            print("\n[PASS] Job completed successfully!")
            break
        elif status == "failed":
            print(f"\n[FAIL] Job failed: {r_status}")
            return
        elif status in ["pending", "running"]:
            time.sleep(2)
        else:
            print(f"\n? Unknown status: {status}")
            time.sleep(2)
    else:
        print("\n[FAIL] Job timed out")
        return

    # Get preview
    print("\nFetching preview...")
    r_prev = requests.get(f"{API_BASE}/generation/{job_id}/preview").json()
    rows = r_prev.get("rows", 0)
    data = r_prev.get("data", [])
    cols = r_prev.get("columns", [])

    print(f"\nGenerated rows: {rows}")
    print(f"Columns: {cols}")

    # Get logs
    print("\nFetching execution logs...")
    try:
        r_status = requests.get(f"{API_BASE}/generation/status/{job_id}").json()
        state = r_status.get("state", {})
        final_report = state.get("final_report", {})

        print("\n=== EXECUTION LOGS ===")
        logs = final_report.get("execution_logs", [])
        for log in logs:
            print(f"  {log}")

        # Extract latency metrics
        print("\n=== LATENCY METRICS ===")
        for log in logs:
            if "Latency" in log:
                print(f"  {log}")

    except Exception as e:
        print(f"Error fetching logs: {e}")

    # Validation
    print("\n=== VALIDATION ===")
    print(f"Expected rows: 10, Got: {rows} - {'[PASS]' if rows == 10 else '[FAIL]'}")

    print("\n" + "=" * 70)
    print("TEST COMPLETED")
    print("=" * 70)

if __name__ == "__main__":
    test_employee_generation()
