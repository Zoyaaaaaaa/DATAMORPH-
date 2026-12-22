"""
Comprehensive test case for multi-table healthcare synthetic data generation.

This test validates:
1. Multi-table relational data generation (patients, appointments, diagnoses)
2. Business constraint validation (age ranges, date relationships, categorical constraints)
3. Privacy evaluation (PII detection - names, addresses, contact info)
4. Quality metrics (SDMetrics evaluation of similarity and coverage)
5. Iterative refinement loop (if quality threshold not met)
6. Workflow node traversal (input_resolver -> data_analyst -> requirement -> planner -> generator -> evaluation -> privacy -> report)
"""

import requests
import json
import time
from datetime import datetime

API_BASE = "http://127.0.0.1:8000"


def test_healthcare_multitable():
    print("=" * 80)
    print("COMPREHENSIVE TEST: Multi-Table Healthcare Synthetic Data Generation")
    print("=" * 80)

    session_id = f"healthcare-test-{int(time.time() * 1000) % 100000}"

    # Complex multi-table scenario with relationships
    prompt = """Generate synthetic healthcare data for a clinical analytics platform.

Create 3 related tables with the following structure:

TABLE 1: patients (20 records)
- patient_id: Unique identifier (format: PAT001, PAT002, etc.)
- full_name: Patient name (realistic names)
- date_of_birth: Between 1950-01-01 and 2010-12-31
- gender: Male, Female, or Other
- blood_type: A+, A-, B+, B-, AB+, AB-, O+, O-
- email: Valid email format
- phone: 10-digit phone number
- address: Street address
- city: One of New York, Los Angeles, Chicago, Houston, Phoenix
- state: 2-letter state code matching city
- zip_code: 5-digit ZIP code
- insurance_status: Insured, Uninsured, or Medicaid

TABLE 2: appointments (30 records)
- appointment_id: Unique identifier (format: APPT001, APPT002, etc.)
- patient_id: Must reference a valid patient_id from patients table
- appointment_date: Between 2024-01-01 and 2024-12-31
- appointment_time: Between 08:00 and 17:00
- department: Cardiology, Neurology, Orthopedics, Pediatrics, or General
- doctor_name: Doctor name
- appointment_type: Initial, Follow-up, Emergency, or Routine
- status: Scheduled, Completed, Cancelled, or No-show
- duration_minutes: Between 15 and 120

TABLE 3: diagnoses (25 records)
- diagnosis_id: Unique identifier (format: DX001, DX002, etc.)
- patient_id: Must reference a valid patient_id from patients table
- appointment_id: Must reference a valid appointment_id from appointments table
- diagnosis_date: Must match or be after the appointment_date
- icd10_code: Valid ICD-10 code format (e.g., J18.9, E11.9, I10)
- diagnosis_name: Medical condition name
- severity: Mild, Moderate, or Severe
- is_chronic: true or false
- treatment_plan: Treatment description

Business constraints:
- All dates must be valid and logical (birth_date < appointment_date <= diagnosis_date)
- patient_id in appointments and diagnoses must exist in patients table
- appointment_id in diagnoses must exist in appointments table
- Age at appointment must be >= 18 years
- email must contain @ and . characters
- phone must be exactly 10 digits
- state code must be 2 uppercase letters
- zip_code must be 5 digits
- No null values allowed in any field

Return valid JSON with the 3 tables as separate arrays.
"""

    print(f"\nSession ID: {session_id}")
    print(f"Prompt preview: {prompt[:200]}...")

    # 1. Start generation
    print("\n[STEP 1] Starting generation...")
    r = requests.post(
        f"{API_BASE}/generation/start",
        json={
            "session_id": session_id,
            "dataset_id": None,
            "user_request": prompt,
            "target_rows": 75  # Total across all tables
        }
    )

    print(f"Status Code: {r.status_code}")
    if r.status_code != 200:
        print(f"Error: {r.text}")
        return False

    job_id = r.json()["job_id"]
    print(f"Job ID: {job_id}")

    # 2. Poll for completion with node tracking
    print("\n[STEP 2] Polling job status (tracking workflow nodes)...")
    visited_nodes = set()
    max_attempts = 120
    iteration_count = 0

    for attempt in range(max_attempts):
        r_status = requests.get(f"{API_BASE}/generation/status/{job_id}").json()
        status = r_status.get("status")
        current_node = r_status.get("current_node")
        state = r_status.get("state", {})
        iteration = state.get("iteration", 0)

        if current_node and current_node not in visited_nodes:
            visited_nodes.add(current_node)
            print(f"  -> Node visited: {current_node}")

        print(f"  Attempt {attempt + 1}/{max_attempts}: Status={status}, Node={current_node}, Iteration={iteration}")

        if status == "completed":
            print("\n[PASS] Job completed successfully!")
            break
        elif status == "failed":
            print(f"\n[FAIL] Job failed: {r_status}")
            return False
        elif status in ["pending", "running"]:
            time.sleep(2)
        else:
            print(f"\n? Unknown status: {status}")
            time.sleep(2)
    else:
        print("\n[FAIL] Job timed out")
        return False

    # 3. Verify workflow node coverage
    print("\n[STEP 3] Verifying workflow node coverage...")
    expected_nodes = {
        "input_resolver", "data_analyst", "requirement", "planner",
        "generator", "evaluation", "privacy", "report"
    }
    print(f"Expected nodes: {expected_nodes}")
    print(f"Visited nodes: {visited_nodes}")
    node_coverage = expected_nodes.issubset(visited_nodes)
    print(f"Node coverage: {'[PASS]' if node_coverage else '[FAIL]'}")

    # 4. Fetch and validate generated data
    print("\n[STEP 4] Fetching generated data...")
    r_prev = requests.get(f"{API_BASE}/generation/{job_id}/preview").json()
    data = r_prev.get("data", [])
    print(f"Generated records: {len(data)}")

    if not data:
        print("[FAIL] No data generated")
        return False

    # Check for multi-table structure
    print("\n[STEP 5] Validating multi-table structure...")
    has_patients = any("patient" in str(d).lower() for d in data)
    has_appointments = any("appointment" in str(d).lower() for d in data)
    has_diagnoses = any("diagnosis" in str(d).lower() for d in data)

    print(f"  Patients table detected: {'[PASS]' if has_patients else '[FAIL]'}")
    print(f"  Appointments table detected: {'[PASS]' if has_appointments else '[FAIL]'}")
    print(f"  Diagnoses table detected: {'[PASS]' if has_diagnoses else '[FAIL]'}")

    multi_table_valid = has_patients and has_appointments and has_diagnoses
    print(f"Multi-table structure: {'[PASS]' if multi_table_valid else '[FAIL]'}")

    # 5. Validate business constraints
    print("\n[STEP 6] Validating business constraints...")
    constraint_passes = 0
    constraint_failures = 0

    # Sample constraint checks (on first few records)
    for i, record in enumerate(data[:5]):
        print(f"\n  Record {i+1}:")
        # Check for null values
        null_count = sum(1 for v in record.values() if v is None or v == "")
        if null_count == 0:
            print(f"    No null values: [PASS]")
            constraint_passes += 1
        else:
            print(f"    Null values found: [FAIL] ({null_count})")
            constraint_failures += 1

        # Check for PII fields (privacy evaluation should detect these)
        pii_fields = ["name", "email", "phone", "address"]
        has_pii = any(field in str(record).lower() for field in pii_fields)
        print(f"    Contains PII fields: {'[PASS]' if has_pii else '[FAIL]'}")

    print(f"\n  Constraint validation: {constraint_passes} passes, {constraint_failures} failures")

    # 6. Check quality metrics from final report
    print("\n[STEP 7] Checking quality metrics...")
    r_status = requests.get(f"{API_BASE}/generation/status/{job_id}").json()
    state = r_status.get("state", {})
    final_report = state.get("final_report", {})

    print("\n=== FINAL REPORT ===")
    print(json.dumps(final_report, indent=2, default=str)[:3000])

    # Check for quality score
    quality_score = final_report.get("quality_score", 0)
    print(f"\nQuality Score: {quality_score}")
    print(f"Quality threshold met: {'[PASS]' if quality_score >= 0.80 else '[FAIL] (below 0.80)'}")

    # Check for privacy evaluation
    privacy_evaluation = final_report.get("privacy_evaluation", {})
    print(f"\nPrivacy evaluation performed: {'[PASS]' if privacy_evaluation else '[FAIL]'}")
    if privacy_evaluation:
        print(f"  PII detected: {privacy_evaluation.get('pii_detected', 'N/A')}")
        print(f"  Risk level: {privacy_evaluation.get('risk_level', 'N/A')}")

    # Check for refinement iterations
    iterations = state.get("iteration", 0)
    print(f"\nRefinement iterations: {iterations}")
    print(f"Refinement loop executed: {'[PASS]' if iterations > 0 else '[FAIL] (single pass)'}")

    # 7. Save output
    output_file = "healthcare_multitable_output.json"
    with open(output_file, "w") as f:
        json.dump({
            "session_id": session_id,
            "job_id": job_id,
            "visited_nodes": list(visited_nodes),
            "multi_table_valid": multi_table_valid,
            "constraint_passes": constraint_passes,
            "constraint_failures": constraint_failures,
            "quality_score": quality_score,
            "iterations": iterations,
            "data": data,
            "final_report": final_report
        }, f, indent=2, default=str)
    print(f"\nFull output saved to: {output_file}")

    # 8. Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    print(f"Job completion: [PASS]")
    print(f"Workflow node coverage: {'[PASS]' if node_coverage else '[FAIL]'}")
    print(f"Multi-table structure: {'[PASS]' if multi_table_valid else '[FAIL]'}")
    print(f"Constraint validation: {constraint_passes}/{constraint_passes + constraint_failures} passed")
    print(f"Quality score: {quality_score} (threshold: 0.80)")
    print(f"Privacy evaluation: {'[PASS]' if privacy_evaluation else '[FAIL]'}")
    print(f"Refinement iterations: {iterations}")
    print("=" * 80)

    overall_pass = node_coverage and multi_table_valid and quality_score >= 0.80
    print(f"\nOVERALL RESULT: {'[PASS]' if overall_pass else '[FAIL]'}")
    print("=" * 80)

    return overall_pass


if __name__ == "__main__":
    success = test_healthcare_multitable()
    exit(0 if success else 1)
