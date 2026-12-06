"""Test multi-table e-commerce order management data generation."""

import requests
import json
import time

API_BASE = "http://127.0.0.1:8000"

# E-commerce Order Management prompt
prompt = """
Generate synthetic data for an e-commerce order management system with the following five tables:

1. Customers Table (10 records)
   - customer_id (unique, format CUST001, CUST002, etc.)
   - customer_name
   - email
   - phone
   - registration_date (between 2024-01-01 and 2024-12-31)

2. Products Table (15 records)
   - product_id (unique, format PROD001, PROD002, etc.)
   - product_name
   - category (Electronics, Clothing, Home, Sports, Books)
   - unit_price (between 10 and 5000)
   - stock_quantity (between 1 and 1000)

3. Orders Table (18 records)
   - order_id (unique, format ORD001, ORD002, etc.)
   - customer_id (foreign key to Customers table)
   - order_date (between 2024-01-01 and 2024-12-31)
   - total_amount (sum of all order items for this order)
   - status (Pending, Shipped, Delivered, Cancelled)

4. Order Items Table (12 records)
   - order_item_id (unique, format ITEM001, ITEM002, etc.)
   - order_id (foreign key to Orders table)
   - product_id (foreign key to Products table)
   - quantity (between 1 and 10)
   - unit_price (should match product's unit_price)
   - subtotal (quantity * unit_price)

5. Payments Table (3 records)
   - payment_id (unique, format PAY001, PAY002, etc.)
   - order_id (foreign key to Orders table)
   - payment_date (on or after order_date)
   - amount (should match order's total_amount)
   - payment_method (Credit Card, PayPal, Bank Transfer)

Business constraints:
- All foreign keys must reference valid primary keys from their respective tables.
- order total_amount must equal the sum of all related order_item subtotals.
- payment amount must equal the related order's total_amount.
- payment_date must be on or after the order_date.
- All fields must have valid, non-null values.
- No duplicate primary keys in any table.
- Generate exactly 58 total records across all five tables (10 + 15 + 18 + 12 + 3).

Return valid JSON only, without additional explanations.
"""

print("=" * 80)
print("TEST CASE 4: Multi-Table E-Commerce Order Management Generation")
print("=" * 80)
print("\nSending generation request...")

session_id = f"ecommerce-test-{int(time.time()*1000)}"
r = requests.post(f"{API_BASE}/generation/start", json={
    "session_id": session_id,
    "user_request": prompt
})

print(f"\nStatus Code: {r.status_code}")
if r.status_code != 200:
    print(f"Error: {r.text}")
    exit(1)

result = r.json()
print(f"\nInitial Response: {json.dumps(result, indent=2)}")

if 'job_id' in result:
    job_id = result['job_id']
    print(f"\nJob ID: {job_id}")
    print(f"Status: {result['status']}")

    # Poll for job completion
    if result['status'] in ['pending', 'processing']:
        print("Waiting for job to complete...")
        for i in range(30):  # Wait up to 30 seconds
            time.sleep(1)
            status_r = requests.get(f"{API_BASE}/generation/status/{job_id}")
            if status_r.status_code == 200:
                status_result = status_r.json()
                print(f"  Status: {status_result['status']}")
                if status_result['status'] == 'completed':
                    result = status_result
                    break
                elif status_result['status'] == 'failed':
                    print(f"Job failed: {status_result.get('error', 'Unknown error')}")
                    exit(1)

if 'decision' in result:
    print(f"\nDecision: {result['decision']}")
    print(f"Quality Score: {result['score']}")
    print(f"Checks Passed: {result['checks_passed']}/{result['checks_total']}")

    if result['decision'] == 'pass' and 'output_path' in result:
        output_path = result['output_path']
        print(f"\nOutput Path: {output_path}")

        # Read and display the generated data
        with open(output_path, 'r') as f:
            generated_data = json.load(f)

        print("\n" + "=" * 80)
        print("GENERATED DATA")
        print("=" * 80)

        for table_name, records in generated_data.items():
            print(f"\n{table_name.upper()} TABLE:")
            print(f"  Record Count: {len(records)}")
            if records:
                print(f"  Sample Record:")
                print(f"    {json.dumps(records[0], indent=4)}")

        print("\n" + "=" * 80)
        print("EXECUTION LOGS")
        print("=" * 80)
        if 'execution_logs' in result:
            for log in result['execution_logs']:
                print(f"  {log}")

        print("\n" + "=" * 80)
        print("VALIDATION SUMMARY")
        print("=" * 80)
        if 'details' in result and 'checks' in result['details']:
            for check in result['details']['checks']:
                status = "[PASS]" if check['passed'] else "[FAIL]"
                print(f"  {status} {check['check']}")

        # Save to file for inspection
        output_file = "synthetic-data-intelligence/ecommerce_generated.json"
        with open(output_file, 'w') as f:
            json.dump(generated_data, f, indent=2)
        print(f"\nFull output saved to: {output_file}")

    else:
        print("\nGeneration failed or no output path available")
else:
    print("\nResponse does not contain 'decision' field")
