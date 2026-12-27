"""
Deployment Readiness Test - Tests core functionality without LLM dependencies.

This test validates:
1. Health endpoint responds correctly
2. Single-table generation with deterministic fallback (no GEMINI_API_KEY needed)
3. Workflow node coverage
4. Quality evaluation
5. Privacy evaluation
6. Basic API responses
"""

import requests
import json
import time

API_BASE = "http://127.0.0.1:8000"


def test_deployment_readiness():
    print("=" * 80)
    print("DEPLOYMENT READINESS TEST - No LLM Dependencies")
    print("=" * 80)

    # Test 1: Health endpoint
    print("\n[TEST 1] Health endpoint check...")
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        print(f"  Status: {r.status_code}")
        if r.status_code == 200:
            health = r.json()
            print(f"  Service: {health.get('service')}")
            print(f"  Version: {health.get('version')}")
            print(f"  [PASS] Health endpoint working")
        else:
            print(f"  [FAIL] Health endpoint returned {r.status_code}")
            return False
    except Exception as e:
        print(f"  [FAIL] Health endpoint error: {e}")
        return False

    # Test 2: Create session first
    print("\n[TEST 2] Create session...")
    r_session = requests.post(
        f"{API_BASE}/sessions",
        json={"title": "Deployment Test Session"},
        timeout=5
    )
    if r_session.status_code != 200:
        print(f"  [FAIL] Session creation failed: {r_session.text}")
        return False
    session_data = r_session.json()
    session_id = session_data["id"]
    print(f"  Session ID: {session_id}")

    # Test 3: Simple generation (deterministic fallback)
    print("\n[TEST 3] Simple deterministic generation...")

    prompt = """Generate 10 synthetic employee records.

Each record must contain:
- employee_id: Unique identifier (format: EMP001, EMP002, etc.)
- name: Employee name
- department: One of Engineering, Sales, Marketing, HR, Finance
- salary: Between 30000 and 150000
- hire_date: Between 2020-01-01 and 2024-12-31

Business constraints:
- employee_id must be unique and follow format EMP followed by 3 digits
- department must be one of the allowed values
- salary must be positive
- No null values
- Generate exactly 10 records

Return valid JSON array of records.
"""

    r = requests.post(
        f"{API_BASE}/generation/start",
        json={
            "session_id": session_id,
            "dataset_id": None,
            "user_request": prompt,
            "target_rows": 10
        },
        timeout=10
    )

    if r.status_code != 200:
        print(f"  [FAIL] Generation start failed: {r.text}")
        return False

    job_id = r.json()["job_id"]
    print(f"  Job ID: {job_id}")

    # Poll for completion
    print("  Polling for completion...")
    max_attempts = 60
    for attempt in range(max_attempts):
        r_status = requests.get(f"{API_BASE}/generation/status/{job_id}").json()
        status = r_status.get("status")

        if status == "completed":
            print(f"  [PASS] Generation completed in {attempt + 1} attempts")
            break
        elif status == "failed":
            print(f"  [FAIL] Generation failed: {r_status}")
            return False
        time.sleep(1)
    else:
        print(f"  [FAIL] Generation timed out")
        return False

    # Test 4: Check workflow nodes
    print("\n[TEST 4] Workflow node coverage...")
    state = r_status.get("state", {})
    nodes_executed = state.get("nodes_executed", [])
    expected_nodes = {"input_resolver", "capability_check", "data_analyst",
                      "requirement", "planner", "generator", "evaluation", "privacy", "report"}
    print(f"  Executed nodes: {nodes_executed}")
    node_coverage = expected_nodes.issubset(set(nodes_executed))
    print(f"  Node coverage: {'[PASS]' if node_coverage else '[FAIL]'}")

    # Test 5: Check generated data
    print("\n[TEST 5] Generated data validation...")
    r_prev = requests.get(f"{API_BASE}/generation/{job_id}/preview").json()
    rows = r_prev.get("rows", 0)
    columns = r_prev.get("columns", [])
    data = r_prev.get("data", [])

    print(f"  Rows: {rows} (expected: 10)")
    print(f"  Columns: {columns}")
    print(f"  Row count: {'[PASS]' if rows == 10 else '[FAIL]'}")

    # Test 6: Check quality metrics
    print("\n[TEST 6] Quality metrics...")
    final_report = state.get("final_report", {})
    quality_score = final_report.get("quality_score", 0)
    print(f"  Quality score: {quality_score}")
    print(f"  Quality threshold met: {'[PASS]' if quality_score >= 0.80 else '[FAIL]'}")

    # Test 7: Check privacy evaluation
    print("\n[TEST 7] Privacy evaluation...")
    privacy_eval = final_report.get("privacy_evaluation", {})
    print(f"  Privacy evaluation: {'[PASS]' if privacy_eval else '[FAIL]'}")
    if privacy_eval:
        print(f"  PII detected: {privacy_eval.get('pii_detected', [])}")
        print(f"  Risk level: {privacy_eval.get('risk_level', 'N/A')}")

    # Test 8: Check API documentation
    print("\n[TEST 8] API documentation...")
    try:
        r_docs = requests.get(f"{API_BASE}/docs", timeout=5)
        print(f"  Docs endpoint: {'[PASS]' if r_docs.status_code == 200 else '[FAIL]'}")
    except Exception as e:
        print(f"  Docs endpoint: [FAIL] {e}")

    # Test 9: Check frontend serving
    print("\n[TEST 9] Frontend serving...")
    try:
        r_ui = requests.get(f"{API_BASE}/ui", timeout=5)
        print(f"  UI endpoint: {'[PASS]' if r_ui.status_code == 200 else '[FAIL]'}")
    except Exception as e:
        print(f"  UI endpoint: [FAIL] {e}")

    # Summary
    print("\n" + "=" * 80)
    print("DEPLOYMENT READINESS SUMMARY")
    print("=" * 80)
    print(f"Health endpoint: [PASS]")
    print(f"Session creation: [PASS]")
    print(f"Generation: [PASS]")
    print(f"Workflow nodes: {'[PASS]' if node_coverage else '[FAIL]'}")
    print(f"Data generation: {'[PASS]' if rows == 10 else '[FAIL]'}")
    print(f"Quality score: {'[PASS]' if quality_score >= 0.80 else '[FAIL]'}")
    print(f"Privacy evaluation: {'[PASS]' if privacy_eval else '[FAIL]'}")
    print("=" * 80)

    overall_pass = node_coverage and rows == 10 and quality_score >= 0.80 and privacy_eval
    print(f"\nDEPLOYMENT READY: {'YES' if overall_pass else 'NO'}")
    print("=" * 80)

    return overall_pass


if __name__ == "__main__":
    success = test_deployment_readiness()
    exit(0 if success else 1)
