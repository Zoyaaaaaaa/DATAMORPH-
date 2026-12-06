import requests
import json
import time

API_BASE = "http://127.0.0.1:8000"

def test_hotel_booking():
    print("=" * 70)
    print("TESTING HOTEL BOOKING SYNTHETIC DATA GENERATION")
    print("=" * 70)

    prompt = """Generate exactly 15 synthetic hotel booking records for a hotel analytics platform.

Requirements:

Each record must contain:

1. booking_id
2. guest_name
3. hotel_name
4. room_type
5. check_in_date
6. check_out_date
7. number_of_guests
8. total_amount
9. booking_status

Business constraints:

- booking_id must be unique and follow the format HTL001, HTL002, etc.
- room_type must be one of Standard, Deluxe, Suite, or Presidential.
- number_of_guests must be between 1 and 6.
- total_amount must be between 2000 and 100000.
- check_in_date must fall between 2026-09-01 and 2026-12-31.
- check_out_date must be after check_in_date.
- booking_status must be one of Confirmed, Cancelled, Completed, or Pending.
- All fields must have valid, non-null values.
- Generate exactly 15 records.

Return valid JSON only, without additional explanations."""

    print(f"\nPrompt: {prompt[:200]}...")

    # Start generation
    r = requests.post(
        f"{API_BASE}/generation/start",
        json={
            "session_id": f"sess-hotel-{int(time.time()*1000)%100000}",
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
    max_attempts = 120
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
    print(f"\nFirst 3 records:")
    for i, row in enumerate(data[:3]):
        print(f"  Record {i+1}: {json.dumps(row, indent=2)}")

    # Get logs from job state
    print("\nFetching execution logs...")
    try:
        r_status = requests.get(f"{API_BASE}/generation/status/{job_id}").json()
        state = r_status.get("state", {})
        final_report = state.get("final_report", {})

        print("\n=== EXECUTION LOGS ===")
        print(json.dumps(final_report, indent=2))
    except Exception as e:
        print(f"Error fetching logs: {e}")

    # Validation
    print("\n=== VALIDATION ===")
    print(f"Expected rows: 15, Got: {rows} - {'[PASS]' if rows == 15 else '[FAIL]'}")
    expected_cols = {"booking_id", "guest_name", "hotel_name", "room_type", "check_in_date",
                     "check_out_date", "number_of_guests", "total_amount", "booking_status"}
    actual_cols = set(cols)
    print(f"Expected columns: {expected_cols}")
    print(f"Actual columns: {actual_cols}")
    print(f"Columns match: {'[PASS]' if expected_cols.issubset(actual_cols) else '[FAIL]'}")

    # Check specific constraints
    if data:
        print("\n=== CONSTRAINT CHECKS ===")
        for i, row in enumerate(data[:5]):  # Check first 5 records
            print(f"\nRecord {i+1}:")
            print(f"  booking_id format: {row.get('booking_id')} - {'[PASS]' if row.get('booking_id', '').startswith('HTL') else '[FAIL]'}")
            print(f"  room_type: {row.get('room_type')} - {'[PASS]' if row.get('room_type') in ['Standard', 'Deluxe', 'Suite', 'Presidential'] else '[FAIL]'}")
            print(f"  number_of_guests: {row.get('number_of_guests')} - {'[PASS]' if 1 <= row.get('number_of_guests', 0) <= 6 else '[FAIL]'}")
            print(f"  total_amount: {row.get('total_amount')} - {'[PASS]' if 2000 <= row.get('total_amount', 0) <= 100000 else '[FAIL]'}")
            print(f"  booking_status: {row.get('booking_status')} - {'[PASS]' if row.get('booking_status') in ['Confirmed', 'Cancelled', 'Completed', 'Pending'] else '[FAIL]'}")

    # Save full JSON
    output_file = "hotel_booking_output.json"
    with open(output_file, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nFull output saved to: {output_file}")

    print("\n" + "=" * 70)
    print("TEST COMPLETED")
    print("=" * 70)

if __name__ == "__main__":
    test_hotel_booking()
