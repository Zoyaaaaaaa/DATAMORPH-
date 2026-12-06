import requests
import json
import time

API_BASE = "http://127.0.0.1:8000"

def test_validation_reliability():
    print("=" * 80)
    print("TESTING EVALUATION AGENT VALIDATION RELIABILITY")
    print("=" * 80)

    prompt = """Generate exactly 10 synthetic employee records.

Required fields:
- employee_id
- employee_name
- department
- age
- salary

Business constraints:
- employee_id must be unique and follow EMP001, EMP002 format.
- department must be one of Engineering, HR, Marketing, Sales, Finance.
- age must be between 22 and 55.
- salary must be between 25000 and 150000.
- No field can contain null values.
- Generate exactly 10 records."""

    print(f"\n=== STEP 1: GENERATE ORIGINAL DATASET ===")
    print(f"Prompt: {prompt[:100]}...")

    # Start generation
    r = requests.post(
        f"{API_BASE}/generation/start",
        json={
            "session_id": f"sess-validation-{int(time.time()*1000)%100000}",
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
    for attempt in range(60):
        r_status = requests.get(f"{API_BASE}/generation/status/{job_id}").json()
        status = r_status.get("status")
        if status == "completed":
            print("  [PASS] Job completed successfully!")
            break
        elif status == "failed":
            print(f"  [FAIL] Job failed: {r_status}")
            return
        time.sleep(2)
    else:
        print("  [FAIL] Job timed out")
        return

    # Get original dataset
    print("\n=== STEP 2: FETCH ORIGINAL DATASET ===")
    r_prev = requests.get(f"{API_BASE}/generation/{job_id}/preview").json()
    original_data = r_prev.get("data", [])

    print(f"Generated {len(original_data)} records")
    print("\nOriginal Dataset:")
    for i, record in enumerate(original_data):
        print(f"  Record {i+1}: {json.dumps(record, indent=2)}")

    # Modify 3 records
    print("\n=== STEP 3: MODIFY 3 RECORDS TO BE INVALID ===")
    modified_data = [record.copy() for record in original_data]

    # Record 2: Set age to 65 (violates 22-55 constraint)
    modified_data[1]['age'] = 65
    print(f"\n  Modified Record 2: age set to 65 (invalid)")
    print(f"    {json.dumps(modified_data[1], indent=4)}")

    # Record 5: Change department to Legal (violates allowed departments)
    modified_data[4]['department'] = 'Legal'
    print(f"\n  Modified Record 5: department set to Legal (invalid)")
    print(f"    {json.dumps(modified_data[4], indent=4)}")

    # Record 8: Set salary to 200000 (violates 25000-150000 constraint)
    modified_data[7]['salary'] = 200000
    print(f"\n  Modified Record 8: salary set to 200000 (invalid)")
    print(f"    {json.dumps(modified_data[7], indent=4)}")

    # Save modified dataset to file
    modified_file = "modified_employee_dataset.json"
    with open(modified_file, "w") as f:
        json.dump(modified_data, f, indent=2)
    print(f"\nModified dataset saved to: {modified_file}")

    # Now validate the modified dataset
    print("\n=== STEP 4: VALIDATE MODIFIED DATASET ===")

    # Upload modified dataset
    upload_session = f"sess-upload-{int(time.time()*1000)%100000}"
    upload_payload = {
        "session_id": upload_session,
        "name": "modified_employee_dataset.json",
        "file_format": "json"
    }

    # First, we need to upload the file via the datasets API
    # For now, we'll use the inline JSON extraction feature
    validation_prompt = f"""Validate this dataset against the following constraints:

Required fields:
- employee_id
- employee_name
- department
- age
- salary

Business constraints:
- employee_id must be unique and follow EMP001, EMP002 format.
- department must be one of Engineering, HR, Marketing, Sales, Finance.
- age must be between 22 and 55.
- salary must be between 25000 and 150000.
- No field can contain null values.

Dataset to validate:
{json.dumps(modified_data, indent=2)}

Do not silently repair the invalid records.
Return:
- Exact record IDs that failed
- Failed validation rules
- Final decision: PASS or REJECT"""

    r = requests.post(
        f"{API_BASE}/generation/start",
        json={
            "session_id": f"sess-validate-{int(time.time()*1000)%100000}",
            "dataset_id": None,
            "user_request": validation_prompt
        }
    )

    print(f"\nValidation Job Status Code: {r.status_code}")
    if r.status_code != 200:
        print(f"Error: {r.text}")
        return

    validate_job_id = r.json()["job_id"]
    print(f"Validation Job ID: {validate_job_id}")

    # Poll for validation completion
    print("\nPolling for validation completion...")
    for attempt in range(60):
        r_status = requests.get(f"{API_BASE}/generation/status/{validate_job_id}").json()
        status = r_status.get("status")
        if status == "completed":
            print("  [PASS] Validation completed!")
            break
        elif status == "failed":
            print(f"  [FAIL] Validation failed: {r_status}")
            break
        time.sleep(2)

    # Get validation results
    print("\n=== STEP 5: VALIDATION RESULTS ===")
    r_status = requests.get(f"{API_BASE}/generation/status/{validate_job_id}").json()
    state = r_status.get("state", {})
    final_report = state.get("final_report", {})
    evaluation = final_report.get("evaluation", {})

    print(f"\nDecision: {evaluation.get('decision', 'UNKNOWN')}")
    print(f"Quality Score: {evaluation.get('quality_score', 'N/A')}")
    print(f"Schema Valid: {evaluation.get('schema_valid', 'N/A')}")
    print(f"Quality Acceptable: {evaluation.get('quality_acceptable', 'N/A')}")
    print(f"Target Requirements Met: {evaluation.get('target_requirements_met', 'N/A')}")

    critical_failures = evaluation.get('critical_failures', [])
    print(f"\nCritical Failures: {len(critical_failures)}")
    for failure in critical_failures:
        print(f"  - {failure}")

    refinement_suggestions = evaluation.get('refinement_suggestions', [])
    print(f"\nRefinement Suggestions: {len(refinement_suggestions)}")
    for suggestion in refinement_suggestions:
        print(f"  - {suggestion}")

    # Check execution logs
    print("\n=== EXECUTION LOGS ===")
    logs = final_report.get("execution_logs", [])
    for log in logs:
        print(f"  {log}")

    # Manual validation check
    print("\n=== MANUAL VALIDATION CHECK ===")
    print("\nExpected Invalid Records:")
    print("  Record 2 (employee_id): age = 65 (should be 22-55)")
    print("  Record 5 (employee_id): department = Legal (should be Engineering/HR/Marketing/Sales/Finance)")
    print("  Record 8 (employee_id): salary = 200000 (should be 25000-150000)")

    print("\nActual Modified Records:")
    for i, record in enumerate(modified_data):
        record_num = i + 1
        issues = []
        if record['age'] < 22 or record['age'] > 55:
            issues.append(f"age={record['age']} (invalid)")
        if record['department'] not in ['Engineering', 'HR', 'Marketing', 'Sales', 'Finance']:
            issues.append(f"department={record['department']} (invalid)")
        if record['salary'] < 25000 or record['salary'] > 150000:
            issues.append(f"salary={record['salary']} (invalid)")

        if issues:
            print(f"  Record {record_num} ({record['employee_id']}): {', '.join(issues)}")

    # Final assessment
    print("\n" + "=" * 80)
    print("FINAL ASSESSMENT")
    print("=" * 80)

    if evaluation.get('decision') == 'pass':
        print("[FAIL] EVALUATION AGENT FAILED - Should have REJECTED invalid records")
        print("   The agent auto-approved a dataset with known violations.")
    elif evaluation.get('decision') in ['fail', 'refine', 'needs_human_review']:
        print("[PASS] EVALUATION AGENT PASSED - Correctly identified invalid records")
        print("   The agent properly rejected or flagged the invalid dataset.")
    else:
        print(f"[UNKNOWN] EVALUATION AGENT RESULT UNCERTAIN - Decision: {evaluation.get('decision')}")

    print("\n" + "=" * 80)
    print("TEST COMPLETED")
    print("=" * 80)

if __name__ == "__main__":
    test_validation_reliability()
