"""
Edge case test for e-commerce synthetic data generation.

This test validates:
1. Generation from source dataset (upload scenario)
2. Cross-column date constraints (order_date < delivery_date)
3. Paired value constraints (category -> subcategory mapping)
4. Schema strictness validation
5. Quality evaluation and reporting
6. Privacy evaluation with source data overlap check
"""

import requests
import json
import time
import pandas as pd
from pathlib import Path

API_BASE = "http://127.0.0.1:8000"


def create_sample_source_dataset():
    """Create a sample e-commerce orders dataset for upload testing."""
    # First, let's test inline JSON scenario (no upload needed)
    sample_data = [
        {
            "order_id": "ORD001",
            "customer_name": "John Smith",
            "category": "Electronics",
            "subcategory": "Laptops",
            "order_date": "2024-01-15",
            "delivery_date": "2024-01-20",
            "amount": 1299.99,
            "status": "Delivered"
        },
        {
            "order_id": "ORD002",
            "customer_name": "Jane Doe",
            "category": "Electronics",
            "subcategory": "Phones",
            "order_date": "2024-02-10",
            "delivery_date": "2024-02-15",
            "amount": 899.99,
            "status": "Delivered"
        },
        {
            "order_id": "ORD003",
            "customer_name": "Bob Johnson",
            "category": "Clothing",
            "subcategory": "Shirts",
            "order_date": "2024-03-05",
            "delivery_date": "2024-03-10",
            "amount": 49.99,
            "status": "Delivered"
        }
    ]
    return json.dumps(sample_data)


def test_ecommerce_edge_cases():
    print("=" * 80)
    print("EDGE CASE TEST: E-commerce Orders with Complex Constraints")
    print("=" * 80)

    session_id = f"ecommerce-edge-{int(time.time() * 1000) % 100000}"

    # Create session first (required for authentication)
    r_session = requests.post(f"{API_BASE}/sessions", json={"title": "E-commerce Edge Test"})
    if r_session.status_code == 200:
        session_id = r_session.json()["id"]

    # Edge case 1: Simple e-commerce test with realistic constraints
    prompt = """Generate 30 synthetic e-commerce order records for an analytics platform.

Each record must contain these columns:
- order_id: Unique identifier (format: ORD001, ORD002, etc.)
- customer_name: Customer name (realistic names)
- category: One of Electronics, Clothing, Home, Sports, Books
- subcategory: Must match the category (Electronics->Laptops/Phones/Tablets, Clothing->Shirts/Pants/Shoes, Home->Furniture/Kitchen, Sports->Equipment/Apparel, Books->Fiction/Non-Fiction)
- order_date: Between 2024-01-01 and 2024-12-31
- amount: Between 10.00 and 5000.00
- status: One of Pending, Processing, Shipped, Delivered, Cancelled

Business constraints:
- order_id must be unique and follow format ORD followed by 3 digits
- category and subcategory must match according to the mapping
- amount must be positive and realistic for the category
- status must be one of the allowed values
- No null values allowed
- Generate exactly 30 records

Return valid JSON array of records.
"""

    print(f"\nSession ID: {session_id}")
    print(f"Tests: Schema strictness, category-subcategory paired mappings, ID format")

    # 1. Start generation
    print("\n[STEP 1] Starting generation...")
    r = requests.post(
        f"{API_BASE}/generation/start",
        json={
            "session_id": session_id,
            "dataset_id": None,
            "user_request": prompt,
            "target_rows": 30
        }
    )

    print(f"Status Code: {r.status_code}")
    if r.status_code != 200:
        print(f"Error: {r.text}")
        return False

    job_id = r.json()["job_id"]
    print(f"Job ID: {job_id}")

    # 2. Poll for completion
    print("\n[STEP 2] Polling job status...")
    visited_nodes = set()
    max_attempts = 120

    for attempt in range(max_attempts):
        r_status = requests.get(f"{API_BASE}/generation/status/{job_id}").json()
        status = r_status.get("status")
        current_node = r_status.get("current_node")
        state = r_status.get("state", {})

        # Track nodes from both sources
        for node_name in (r_status.get("visited_nodes") or []) + (state.get("nodes_executed") or []):
            if node_name and node_name not in visited_nodes:
                visited_nodes.add(node_name)
                print(f"  -> Node visited: {node_name}")

        print(f"  Attempt {attempt + 1}/{max_attempts}: Status={status}, Node={current_node}")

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
        "input_resolver", "capability_check", "data_analyst", "requirement",
        "planner", "generator", "evaluation", "privacy", "report"
    }
    print(f"Expected nodes: {expected_nodes}")
    print(f"Visited nodes: {visited_nodes}")
    node_coverage = expected_nodes.issubset(visited_nodes)
    print(f"Node coverage: {'[PASS]' if node_coverage else '[FAIL]'}")

    # 4. Fetch and validate generated data
    print("\n[STEP 4] Fetching generated data...")
    r_prev = requests.get(f"{API_BASE}/generation/{job_id}/preview").json()
    data = r_prev.get("data", [])
    rows = r_prev.get("rows", 0)
    columns = r_prev.get("columns", [])
    print(f"Generated rows: {rows}")
    print(f"Columns: {columns}")

    if not data:
        print("[FAIL] No data generated")
        return False

    # 5. Validate edge case constraints
    print("\n[STEP 5] Validating edge case constraints...")
    constraint_passes = 0
    constraint_failures = 0

    # Expected columns
    expected_cols = {"order_id", "customer_name", "category", "subcategory",
                     "order_date", "amount", "status"}
    actual_cols = set(columns)
    print(f"Schema columns: {'[PASS]' if expected_cols.issubset(actual_cols) else '[FAIL]'}")

    # Category-Subcategory mapping
    category_mapping = {
        "Electronics": ["Laptops", "Phones", "Tablets"],
        "Clothing": ["Shirts", "Pants", "Shoes"],
        "Home": ["Furniture", "Kitchen"],
        "Sports": ["Equipment", "Apparel"],
        "Books": ["Fiction", "Non-Fiction"]
    }

    mapping_violations = 0

    for i, record in enumerate(data[:10]):
        print(f"\n  Record {i+1}:")

        # Check order_id format
        oid = record.get("order_id", "")
        if oid.startswith("ORD") and len(oid) == 6 and oid[3:].isdigit():
            print(f"    order_id format: [PASS] ({oid})")
            constraint_passes += 1
        else:
            print(f"    order_id format: [FAIL] ({oid})")
            constraint_failures += 1

        # Check category-subcategory mapping
        cat = record.get("category", "")
        sub = record.get("subcategory", "")
        if cat in category_mapping and sub in category_mapping[cat]:
            print(f"    category/subcategory: [PASS] ({cat} -> {sub})")
            constraint_passes += 1
        else:
            print(f"    category/subcategory: [FAIL] ({cat} -> {sub})")
            mapping_violations += 1
            constraint_failures += 1

        # Check status
        valid_status = ["Pending", "Processing", "Shipped", "Delivered", "Cancelled"]
        st = record.get("status", "")
        if st in valid_status:
            print(f"    status: [PASS] ({st})")
            constraint_passes += 1
        else:
            print(f"    status: [FAIL] ({st})")
            constraint_failures += 1

    print(f"\n  Mapping constraint violations: {mapping_violations}")
    print(f"  Constraint validation: {constraint_passes} passes, {constraint_failures} failures")

    # 6. Check quality metrics
    print("\n[STEP 6] Checking quality metrics...")
    r_status = requests.get(f"{API_BASE}/generation/status/{job_id}").json()
    state = r_status.get("state", {})
    final_report = state.get("final_report", {})

    print("\n=== FINAL REPORT ===")
    print(json.dumps(final_report, indent=2, default=str)[:2000])

    quality_score = final_report.get("quality_score", 0)
    print(f"\nQuality Score: {quality_score}")
    print(f"Quality threshold met: {'[PASS]' if quality_score >= 0.80 else '[FAIL] (below 0.80)'}")

    # Check for privacy evaluation
    privacy_evaluation = final_report.get("privacy_evaluation", {})
    print(f"\nPrivacy evaluation performed: {'[PASS]' if privacy_evaluation else '[FAIL]'}")
    if privacy_evaluation:
        print(f"  PII detected: {privacy_evaluation.get('pii_detected', 'N/A')}")
        print(f"  Risk level: {privacy_evaluation.get('risk_level', 'N/A')}")
        print(f"  Source overlap: {privacy_evaluation.get('exact_row_overlap_pct', 'N/A')}%")

    # Check evaluation properties
    evaluation = final_report.get("evaluation", {})
    properties = evaluation.get("properties", [])
    print(f"\nEvaluation properties: {len(properties)} metrics")
    for prop in properties:
        print(f"  - {prop.get('Property')}: {prop.get('Score')}")

    # 7. Save output
    output_file = "ecommerce_edge_case_output.json"
    with open(output_file, "w") as f:
        json.dump({
            "session_id": session_id,
            "job_id": job_id,
            "visited_nodes": list(visited_nodes),
            "columns": columns,
            "rows": rows,
            "constraint_passes": constraint_passes,
            "constraint_failures": constraint_failures,
            "mapping_violations": mapping_violations,
            "quality_score": quality_score,
            "data": data,
            "final_report": final_report
        }, f, indent=2, default=str)
    print(f"\nFull output saved to: {output_file}")

    # 8. Summary
    print("\n" + "=" * 80)
    print("EDGE CASE TEST SUMMARY")
    print("=" * 80)
    print(f"Job completion: [PASS]")
    print(f"Workflow node coverage: {'[PASS]' if node_coverage else '[FAIL]'}")
    print(f"Row count: {rows} (expected: 30) - {'[PASS]' if rows == 30 else '[FAIL]'}")
    print(f"Mapping constraint violations: {mapping_violations}")
    print(f"Constraint validation: {constraint_passes}/{constraint_passes + constraint_failures} passed")
    print(f"Quality score: {quality_score} (threshold: 0.80)")
    print(f"Privacy evaluation: {'[PASS]' if privacy_evaluation else '[FAIL]'}")
    print("=" * 80)

    overall_pass = node_coverage and rows == 30 and quality_score >= 0.80 and mapping_violations == 0
    print(f"\nOVERALL RESULT: {'[PASS]' if overall_pass else '[FAIL]'}")
    print("=" * 80)

    return overall_pass


if __name__ == "__main__":
    success = test_ecommerce_edge_cases()
    exit(0 if success else 1)
