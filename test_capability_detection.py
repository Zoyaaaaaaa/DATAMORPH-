"""Tests for capability detection in synthetic data generation."""

import requests
import json
import time

API_BASE = "http://127.0.0.1:8000"


def test_single_table_generation():
    """Test 1: Normal single-table generation still works."""
    print("\n" + "=" * 80)
    print("TEST 1: Single-Table Generation (should PASS)")
    print("=" * 80)

    prompt = """
    Generate exactly 10 synthetic employee records.
    Required fields:
    - employee_id (format EMP001, EMP002, etc.)
    - employee_name
    - department (Engineering, HR, Marketing, Sales, Finance)
    - age (between 22 and 55)
    - salary (between 25000 and 150000)
    No field can contain null values.
    """

    session_id = f"single-table-test-{int(time.time()*1000)}"
    r = requests.post(f"{API_BASE}/generation/start", json={
        "session_id": session_id,
        "user_request": prompt
    })

    print(f"Status Code: {r.status_code}")
    if r.status_code != 200:
        print(f"Error: {r.text}")
        raise Exception(f"Generation failed with status {r.status_code}")

    result = r.json()
    job_id = result['job_id']
    print(f"Job ID: {job_id}")

    # Poll for completion
    for i in range(30):
        time.sleep(1)
        status_r = requests.get(f"{API_BASE}/generation/status/{job_id}")
        if status_r.status_code == 200:
            status_result = status_r.json()
            if status_result['status'] == 'completed':
                result = status_result
                break
            elif status_result['status'] == 'failed':
                print(f"Job failed: {status_result.get('error', 'Unknown error')}")
                raise Exception("Generation failed")

    # Check if it's unsupported or successful
    if 'decision' in result:
        if result['decision'] == 'UNSUPPORTED':
            print(f"[FAIL] Single-table request incorrectly marked as UNSUPPORTED")
            print(f"Reason: {result.get('reason', 'N/A')}")
            raise Exception("Single-table generation should be supported")
        elif result['decision'] == 'pass':
            print(f"[PASS] Single-table generation succeeded")
            print(f"Decision: {result['decision']}")
            print(f"Quality Score: {result['score']}")
        else:
            print(f"[FAIL] Unexpected decision: {result['decision']}")
            raise Exception(f"Unexpected decision: {result['decision']}")
    else:
        # Check the state
        state = result.get('state', {})
        if state.get('error'):
            print(f"[FAIL] Generation error: {state['error']}")
            raise Exception(f"Generation error: {state['error']}")
        print("[PASS] Single-table generation completed")


def test_two_table_relational():
    """Test 2: Two-table relational generation is identified as unsupported."""
    print("\n" + "=" * 80)
    print("TEST 2: Two-Table Relational Generation (should be UNSUPPORTED)")
    print("=" * 80)

    prompt = """
    Generate synthetic data for a simple e-commerce system with two tables:
    
    1. Customers Table (10 records)
       - customer_id (unique, format CUST001, CUST002, etc.)
       - customer_name
       - email
       
    2. Orders Table (15 records)
       - order_id (unique, format ORD001, ORD002, etc.)
       - customer_id (foreign key to Customers table)
       - order_date
       - total_amount
       
    The customer_id in Orders must reference a valid customer_id from Customers.
    """

    session_id = f"two-table-test-{int(time.time()*1000)}"
    r = requests.post(f"{API_BASE}/generation/start", json={
        "session_id": session_id,
        "user_request": prompt
    })

    print(f"Status Code: {r.status_code}")
    if r.status_code != 200:
        print(f"Error: {r.text}")
        raise Exception(f"Generation failed with status {r.status_code}")

    result = r.json()
    job_id = result['job_id']
    print(f"Job ID: {job_id}")

    # Poll for completion
    for i in range(30):
        time.sleep(1)
        status_r = requests.get(f"{API_BASE}/generation/status/{job_id}")
        if status_r.status_code == 200:
            status_result = status_r.json()
            if status_result['status'] == 'completed':
                result = status_result
                break
            elif status_result['status'] == 'failed':
                print(f"Job failed: {status_result.get('error', 'Unknown error')}")
                raise Exception("Generation failed")

    # Check final report
    final_report = result.get('state', {}).get('final_report', {})
    if final_report:
        decision = final_report.get('decision')
        if decision == 'UNSUPPORTED':
            print(f"[PASS] Two-table request correctly identified as UNSUPPORTED")
            print(f"Reason: {final_report.get('reason', 'N/A')}")
            print(f"Detected tables: {final_report.get('detected_tables', [])}")
            print(f"Detected relationships: {final_report.get('detected_relationships', [])}")
        else:
            print(f"[FAIL] Expected UNSUPPORTED, got {decision}")
            raise Exception(f"Expected UNSUPPORTED decision, got {decision}")
    else:
        # Check if generation was attempted (should not happen)
        if result.get('state', {}).get('generation'):
            print(f"[FAIL] Generation was attempted for multi-table request")
            raise Exception("Generation should not be attempted for multi-table requests")
        print("[FAIL] No final report and no generation - unexpected state")
        raise Exception("Unexpected state - no final report")


def test_five_table_relational():
    """Test 3: Five-table relational generation is identified as unsupported."""
    print("\n" + "=" * 80)
    print("TEST 3: Five-Table Relational Generation (should be UNSUPPORTED)")
    print("=" * 80)

    prompt = """
    Generate synthetic data for an e-commerce order management system with five tables:
    
    1. Customers Table (10 records)
    2. Products Table (15 records)
    3. Orders Table (18 records)
    4. Order Items Table (12 records)
    5. Payments Table (3 records)
    
    All tables have foreign key relationships linking them together.
    """

    session_id = f"five-table-test-{int(time.time()*1000)}"
    r = requests.post(f"{API_BASE}/generation/start", json={
        "session_id": session_id,
        "user_request": prompt
    })

    print(f"Status Code: {r.status_code}")
    if r.status_code != 200:
        print(f"Error: {r.text}")
        raise Exception(f"Generation failed with status {r.status_code}")

    result = r.json()
    job_id = result['job_id']
    print(f"Job ID: {job_id}")

    # Poll for completion
    for i in range(30):
        time.sleep(1)
        status_r = requests.get(f"{API_BASE}/generation/status/{job_id}")
        if status_r.status_code == 200:
            status_result = status_r.json()
            if status_result['status'] == 'completed':
                result = status_result
                break
            elif status_result['status'] == 'failed':
                print(f"Job failed: {status_result.get('error', 'Unknown error')}")
                raise Exception("Generation failed")

    # Check final report
    final_report = result.get('state', {}).get('final_report', {})
    if final_report:
        decision = final_report.get('decision')
        if decision == 'UNSUPPORTED':
            print(f"[PASS] Five-table request correctly identified as UNSUPPORTED")
            print(f"Reason: {final_report.get('reason', 'N/A')}")
            print(f"Detected tables: {final_report.get('detected_tables', [])}")
        else:
            print(f"[FAIL] Expected UNSUPPORTED, got {decision}")
            raise Exception(f"Expected UNSUPPORTED decision, got {decision}")
    else:
        # Check if generation was attempted (should not happen)
        if result.get('state', {}).get('generation'):
            print(f"[FAIL] Generation was attempted for multi-table request")
            raise Exception("Generation should not be attempted for multi-table requests")
        print("[FAIL] No final report and no generation - unexpected state")
        raise Exception("Unexpected state - no final report")


def test_no_generation_invoked():
    """Test 4: Unsupported requests never invoke any generator."""
    print("\n" + "=" * 80)
    print("TEST 4: Unsupported Requests Don't Invoke Generator")
    print("=" * 80)

    prompt = """
    Generate multi-table relational data with foreign keys and relationships.
    """

    session_id = f"no-gen-test-{int(time.time()*1000)}"
    r = requests.post(f"{API_BASE}/generation/start", json={
        "session_id": session_id,
        "user_request": prompt
    })

    print(f"Status Code: {r.status_code}")
    if r.status_code != 200:
        print(f"Error: {r.text}")
        raise Exception(f"Generation failed with status {r.status_code}")

    result = r.json()
    job_id = result['job_id']

    # Poll for completion
    for i in range(30):
        time.sleep(1)
        status_r = requests.get(f"{API_BASE}/generation/status/{job_id}")
        if status_r.status_code == 200:
            status_result = status_r.json()
            if status_result['status'] == 'completed':
                result = status_result
                break
            elif status_result['status'] == 'failed':
                print(f"Job failed: {status_result.get('error', 'Unknown error')}")
                raise Exception("Generation failed")

    # Check execution logs
    state = result.get('state', {})
    execution_logs = state.get('execution_logs', [])

    # Look for generator node
    generator_invoked = any('[Node Latency] generator:' in log for log in execution_logs)
    generation_agent_invoked = any('Generation Agent' in log for log in execution_logs)

    if generator_invoked or generation_agent_invoked:
        print(f"[FAIL] Generator was invoked for unsupported request")
        print(f"Execution logs showing generator invocation:")
        for log in execution_logs:
            if 'generator' in log.lower() or 'generation agent' in log.lower():
                print(f"  {log}")
        raise Exception("Generator should not be invoked for unsupported requests")
    else:
        print(f"[PASS] Generator was not invoked for unsupported request")

    # Check for capability check logs
    capability_check_logs = [log for log in execution_logs if 'Capability Check' in log]
    if capability_check_logs:
        print(f"[PASS] Capability check was performed:")
        for log in capability_check_logs:
            print(f"  {log}")
    else:
        print(f"[WARN] No capability check logs found")


def test_flattened_not_reported_as_success():
    """Test 5: A flattened table cannot be reported as successful multi-table generation."""
    print("\n" + "=" * 80)
    print("TEST 5: Flattened Table Not Reported as Success")
    print("=" * 80)

    prompt = """
    Generate data for customers and orders with foreign key relationships.
    10 customers, 15 orders.
    """

    session_id = f"flattened-test-{int(time.time()*1000)}"
    r = requests.post(f"{API_BASE}/generation/start", json={
        "session_id": session_id,
        "user_request": prompt
    })

    print(f"Status Code: {r.status_code}")
    if r.status_code != 200:
        print(f"Error: {r.text}")
        raise Exception(f"Generation failed with status {r.status_code}")

    result = r.json()
    job_id = result['job_id']

    # Poll for completion
    for i in range(30):
        time.sleep(1)
        status_r = requests.get(f"{API_BASE}/generation/status/{job_id}")
        if status_r.status_code == 200:
            status_result = status_r.json()
            if status_result['status'] == 'completed':
                result = status_result
                break
            elif status_result['status'] == 'failed':
                print(f"Job failed: {status_result.get('error', 'Unknown error')}")
                raise Exception("Generation failed")

    # Check final report
    final_report = result.get('state', {}).get('final_report', {})
    if final_report:
        decision = final_report.get('decision')
        if decision == 'UNSUPPORTED':
            print(f"[PASS] Multi-table request correctly rejected")
        elif decision == 'pass':
            print(f"[FAIL] Flattened data was reported as successful")
            raise Exception("Multi-table request should not be reported as successful")
        else:
            print(f"[FAIL] Unexpected decision: {decision}")
            raise Exception(f"Unexpected decision: {decision}")
    else:
        # Check evaluation
        evaluation = result.get('state', {}).get('evaluation')
        if evaluation and evaluation.get('decision') == 'pass':
            print(f"[FAIL] Evaluation passed for multi-table request")
            raise Exception("Evaluation should not pass for multi-table requests")
        print("[PASS] No successful multi-table generation reported")


def test_clear_communication():
    """Test 6: Response clearly communicates the limitation."""
    print("\n" + "=" * 80)
    print("TEST 6: Clear Communication of Limitation")
    print("=" * 80)

    prompt = """
    Generate multi-table relational data with foreign keys.
    """

    session_id = f"comm-test-{int(time.time()*1000)}"
    r = requests.post(f"{API_BASE}/generation/start", json={
        "session_id": session_id,
        "user_request": prompt
    })

    print(f"Status Code: {r.status_code}")
    if r.status_code != 200:
        print(f"Error: {r.text}")
        raise Exception(f"Generation failed with status {r.status_code}")

    result = r.json()
    job_id = result['job_id']

    # Poll for completion
    for i in range(30):
        time.sleep(1)
        status_r = requests.get(f"{API_BASE}/generation/status/{job_id}")
        if status_r.status_code == 200:
            status_result = status_r.json()
            if status_result['status'] == 'completed':
                result = status_result
                break
            elif status_result['status'] == 'failed':
                print(f"Job failed: {status_result.get('error', 'Unknown error')}")
                raise Exception("Generation failed")

    # Check final report
    final_report = result.get('state', {}).get('final_report', {})
    if final_report:
        reason = final_report.get('reason', '')
        supported_capabilities = final_report.get('supported_capabilities', [])
        unsupported_capabilities = final_report.get('unsupported_capabilities', [])
        suggested_alternative = final_report.get('suggested_alternative', '')

        print(f"Reason: {reason}")
        print(f"Supported capabilities: {supported_capabilities}")
        print(f"Unsupported capabilities: {unsupported_capabilities}")
        print(f"Suggested alternative: {suggested_alternative}")

        # Verify communication
        checks = [
            ('single-table' in reason.lower() or 'single table' in reason.lower(), 
             "Reason mentions single-table limitation"),
            ('multi-table' in reason.lower() or 'multi table' in reason.lower() or 'relational' in reason.lower(),
             "Reason mentions multi-table/relational limitation"),
            (len(supported_capabilities) > 0, "Supported capabilities listed"),
            (len(unsupported_capabilities) > 0, "Unsupported capabilities listed"),
            (suggested_alternative, "Suggested alternative provided"),
        ]

        all_passed = True
        for check, description in checks:
            if check:
                print(f"[PASS] {description}")
            else:
                print(f"[FAIL] {description}")
                all_passed = False

        if not all_passed:
            raise Exception("Not all communication checks passed")
    else:
        print("[FAIL] No final report found")
        raise Exception("No final report found")


def main():
    print("=" * 80)
    print("CAPABILITY DETECTION TESTS")
    print("=" * 80)

    # Wait for server to be ready
    time.sleep(2)

    try:
        test_single_table_generation()
        test_two_table_relational()
        test_five_table_relational()
        test_no_generation_invoked()
        test_flattened_not_reported_as_success()
        test_clear_communication()

        print("\n" + "=" * 80)
        print("ALL TESTS PASSED")
        print("=" * 80)

    except AssertionError as e:
        print(f"\n[FAIL] Test failed: {e}")
        raise
    except Exception as e:
        print(f"\n[ERROR] Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
