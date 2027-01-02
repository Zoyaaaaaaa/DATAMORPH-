from __future__ import annotations

import asyncio

import pandas as pd
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.agents.generator import GenerationAgent
from app.agents.requirements import RequirementAgent
from app.api import datasets, sessions
from app.api.datasets import _validate_dataset_shape
from app.api.evaluations import router as evaluations_router
from app.api.generation import router as generation_router
from app.api.sessions import router as sessions_router
from app.api.validation import router as validation_router
from app.config import settings
from app.graph.nodes import node_privacy_evaluation
from app.graph.state import (
    DatasetProfile,
    EvaluationResult,
    GenerationRequirement,
    GenerationResult,
    GraphState,
)
from app.tools.constraints import (
    AmbiguousConstraintError,
    extract_conditional_rules,
    extract_explicit_columns,
    extract_field_constraints,
    extract_target_rows,
    validate_synthetic_dataframe,
)


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(settings, "API_ACCESS_TOKEN", "test-token")
    monkeypatch.setattr(settings, "API_OWNER_ID", "test-owner")
    sessions._sessions.clear()
    datasets._datasets.clear()
    app = FastAPI()
    app.include_router(sessions_router)
    app.include_router(datasets.router)
    app.include_router(generation_router)
    app.include_router(evaluations_router)
    app.include_router(validation_router)
    return TestClient(app), {"Authorization": "Bearer test-token"}


def test_protected_routes_require_bearer_token(api):
    client, _ = api
    assert client.get("/sessions").status_code == 401
    assert client.get("/evaluations/dataset-id").status_code == 401
    assert client.post(
        "/validation/start",
        json={"dataset_id": "dataset-id", "constraints": {}},
    ).status_code == 401


def test_session_and_dataset_access_is_owner_scoped(api, tmp_path):
    client, headers = api
    created = client.post("/sessions", headers=headers, json={"title": "owned"})
    assert created.status_code == 200
    session_id = created.json()["id"]

    with pytest.raises(HTTPException) as exc_info:
        sessions.get_owned_session(session_id, "different-owner")
    assert exc_info.value.status_code == 404

    path = tmp_path / "source.csv"
    pd.DataFrame([{"age": 31}]).to_csv(path, index=False)
    datasets._datasets["dataset-1"] = {
        "id": "dataset-1",
        "session_id": session_id,
        "name": "source.csv",
        "original_filename": "source.csv",
        "storage_path": str(path),
        "file_format": "csv",
        "row_count": 1,
        "column_count": 1,
        "metadata_json": {},
        "profile_json": None,
    }

    assert client.get("/datasets/dataset-1", headers=headers).status_code == 200
    with pytest.raises(HTTPException) as exc_info:
        datasets.get_owned_dataset("dataset-1", "different-owner")
    assert exc_info.value.status_code == 404


def test_upload_shape_limits_reject_oversized_input(monkeypatch):
    monkeypatch.setattr(settings, "MAX_INPUT_ROWS", 2)
    with pytest.raises(HTTPException) as exc_info:
        _validate_dataset_shape({"rows": 3, "columns": 1})
    assert exc_info.value.status_code == 413

    monkeypatch.setattr(settings, "MAX_INPUT_COLUMNS", 1)
    with pytest.raises(HTTPException) as exc_info:
        _validate_dataset_shape({"rows": 1, "columns": 2})
    assert exc_info.value.status_code == 413


def test_upload_byte_limit_discards_partial_file(api, tmp_path, monkeypatch):
    client, headers = api
    session = client.post("/sessions", headers=headers, json={}).json()
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 5)

    response = client.post(
        f"/datasets/upload?session_id={session['id']}",
        headers=headers,
        files={"file": ("large.csv", b"age\n31\n", "text/csv")},
    )
    assert response.status_code == 413
    assert list(tmp_path.rglob("*.csv")) == []


def test_generation_row_limit_returns_422_not_server_error(api):
    client, headers = api
    session = client.post("/sessions", headers=headers, json={}).json()
    response = client.post(
        "/generation/start",
        headers=headers,
        json={
            "session_id": session["id"],
            "user_request": "Generate 1,000,001 employee records",
        },
    )
    assert response.status_code == 422
    assert "generation limit" in response.json()["detail"]

def test_target_parser_preserves_comma_grouped_counts():
    assert extract_target_rows("Generate 100,000 employee records") == 100_000
    assert extract_target_rows("Generate 1,000,001 employee records") == 1_000_001


def test_prompt_byte_limit_is_enforced(api, monkeypatch):
    client, headers = api
    session = client.post("/sessions", headers=headers, json={}).json()
    monkeypatch.setattr(settings, "MAX_PROMPT_BYTES", 8)

    response = client.post(
        "/generation/start",
        headers=headers,
        json={"session_id": session["id"], "user_request": "Generate 100 rows"},
    )
    assert response.status_code == 413


def test_field_ranges_bind_to_their_own_column():
    constraints = extract_field_constraints(
        "age between 22 and 55 and salary between 25000 and 150000",
        ["age", "salary"],
    )
    assert constraints["age"]["min"] == 22
    assert constraints["age"]["max"] == 55
    assert constraints["salary"]["min"] == 25000
    assert constraints["salary"]["max"] == 150000


def test_ambiguous_ranges_fail_closed():
    with pytest.raises(AmbiguousConstraintError):
        extract_field_constraints(
            "age and salary must be between 22 and 55",
            ["age", "salary"],
        )


def test_requirement_agent_rejects_ambiguous_constraint():
    state = GraphState(
        user_request="Create employees. age and salary must be between 22 and 55",
        dataset_profile=DatasetProfile(
            dataset_summary={
                "column_names": ["age", "salary"],
                "strict_schema": True,
            }
        ),
    )
    result = asyncio.run(RequirementAgent().run(state))
    assert result.error
    assert "Could not associate every range" in result.error
    assert result.next_agent == "end"


def test_requirement_agent_does_not_continue_after_invalid_spec():
    state = GraphState(
        user_request="Create employees. age between 70 and 20",
        dataset_profile=DatasetProfile(
            dataset_summary={
                "column_names": ["age"],
                "strict_schema": True,
            }
        ),
    )
    result = asyncio.run(RequirementAgent().run(state))
    assert result.error
    assert "cannot be greater than max" in result.error
    assert result.next_agent == "end"


def test_privacy_policy_blocks_source_identifier_overlap(tmp_path, monkeypatch):
    storage_root = tmp_path / "synthetic"
    output_dir = storage_root / "job-1"
    output_dir.mkdir(parents=True)
    source_path = tmp_path / "source.csv"
    pd.DataFrame([{"email": "person@example.test", "age": 31}]).to_csv(
        source_path, index=False
    )
    output_file = output_dir / "synthetic.csv"
    pd.DataFrame([{"email": "person@example.test", "age": 32}]).to_csv(
        output_file, index=False
    )
    monkeypatch.setattr(settings, "SYNTHETIC_DATA_DIR", storage_root)
    state = GraphState(
        dataset_path=str(source_path),
        generation=GenerationResult(status="completed", output_path=str(output_dir)),
        evaluation=EvaluationResult(decision="pass", privacy_pass=True),
    )

    result = asyncio.run(node_privacy_evaluation(state))
    assert result.evaluation.privacy_pass is False
    assert result.evaluation.decision == "fail"
    assert result.generation.output_path is None
    assert not output_file.exists()


def test_synthetic_pii_like_fields_warn_without_blocking(tmp_path, monkeypatch):
    storage_root = tmp_path / "synthetic"
    output_dir = storage_root / "job-2"
    output_dir.mkdir(parents=True)
    output_file = output_dir / "synthetic.csv"
    pd.DataFrame([{"email": "fake@example.test"}]).to_csv(output_file, index=False)
    monkeypatch.setattr(settings, "SYNTHETIC_DATA_DIR", storage_root)
    state = GraphState(
        generation=GenerationResult(status="completed", output_path=str(output_dir)),
        evaluation=EvaluationResult(decision="pass", privacy_pass=True),
    )

    result = asyncio.run(node_privacy_evaluation(state))
    assert result.evaluation.privacy_pass is True
    assert result.evaluation.privacy_evaluation["pii_detected"] == ["email"]
    assert result.evaluation.privacy_evaluation["warnings"]
    assert output_file.exists()


def test_generation_outputs_are_job_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SYNTHETIC_DATA_DIR", tmp_path)

    def fake_chunked_generation(user_request, target_rows, random_seed, columns, *args):
        return pd.DataFrame({"value": [user_request] * target_rows}), [], None

    monkeypatch.setattr(
        GenerationAgent,
        "_generate_chunked_with_validation",
        staticmethod(fake_chunked_generation),
    )
    agent = GenerationAgent()

    async def run_jobs():
        results = []
        for job_id, label in (("job-a", "Alpha"), ("job-b", "Beta")):
            state = GraphState(
                thread_id=job_id,
                user_request=label,
                requirement=GenerationRequirement(
                    target_rows=1,
                    required_columns=["value"],
                ),
            )
            results.append(await agent.run(state))
        return results

    first, second = asyncio.run(run_jobs())
    first_frame = pd.read_csv(f"{first.generation.output_path}/synthetic.csv")
    second_frame = pd.read_csv(f"{second.generation.output_path}/synthetic.csv")
    assert first.generation.output_path != second.generation.output_path
    assert first_frame.loc[0, "value"] == "Alpha"
    assert second_frame.loc[0, "value"] == "Beta"


def test_generator_rejects_explicit_zero_row_target():
    state = GraphState(
        requirement=GenerationRequirement(target_rows=0),
    )
    result = asyncio.run(GenerationAgent().run(state))
    assert result.generation.status == "failed"
    assert "between 1 and" in result.generation.error


def test_flattened_single_line_bullet_prompt_parses_cleanly():
    flattened = (
        "Generate 20 employee records for an HR system. "
        "Each record must contain: "
        "- employee_id: Unique identifier (format: EMP001, EMP002, etc.) "
        "- name: Employee name "
        "- department: One of Engineering, Sales, Marketing, HR, Finance "
        "- position: Job title "
        "- salary: Between 40000 and 150000 "
        "- hire_date: Between 2020-01-01 and 2024-12-31 "
        "- email: Valid email address "
        "- status: One of Active, On Leave, Terminated "
        "Business constraints: "
        "- employee_id must be unique "
        "- salary must be positive "
        "- email must contain @ symbol "
        "- department must be one of the allowed values "
        "- No null values "
        "- Generate exactly 20 records"
    )
    cols, is_strict = extract_explicit_columns(flattened)
    assert is_strict is True
    assert cols == [
        "employee_id",
        "name",
        "department",
        "position",
        "salary",
        "hire_date",
        "email",
        "status",
    ]
    fc = extract_field_constraints(flattened, cols)
    assert fc["employee_id"]["id_prefix"] == "EMP"
    assert fc["employee_id"]["id_width"] == 3
    assert fc["employee_id"]["unique"] is True
    assert fc["department"]["allowed_values"] == [
        "Engineering",
        "Sales",
        "Marketing",
        "HR",
        "Finance",
    ]
    assert fc["salary"]["min"] == 40000
    assert fc["salary"]["max"] == 150000
    assert fc["hire_date"]["date_min"] == "2020-01-01"
    assert fc["hire_date"]["date_max"] == "2024-12-31"
    assert fc["email"]["format_type"] == "email"
    assert fc["status"]["allowed_values"] == ["Active", "On Leave", "Terminated"]

    state = GraphState(
        user_request=flattened,
        dataset_profile=DatasetProfile(
            dataset_summary={"column_names": cols, "strict_schema": is_strict}
        ),
    )
    req_state = asyncio.run(RequirementAgent().run(state))
    assert req_state.error is None
    assert req_state.requirement is not None
    assert req_state.requirement.target_rows == 20
    assert req_state.requirement.required_columns == cols


def test_conditional_rules_enforced_and_validated_across_domains(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SYNTHETIC_DATA_DIR", tmp_path / "synth")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")

    # 1. Fintech multi-rule prompt (exact scenario from bug report)
    fintech_prompt = """Generate 50 customer transaction records for a fintech platform.

Each record must contain:
- transaction_id: Unique identifier (format: TXN001, TXN002, etc.)
- customer_id: Unique identifier (format: CUST001, CUST002, etc.)
- customer_name: Customer name
- account_type: One of Checking, Savings, Credit Card, Investment
- transaction_type: One of Purchase, Withdrawal, Deposit, Transfer, Refund
- amount: Between 10.00 and 50000.00
- currency: Must be USD
- transaction_date: Between 2024-01-01 and 2024-12-31
- merchant_category: One of Retail, Food, Travel, Entertainment, Utilities, Healthcare
- merchant_name: Merchant name
- status: One of Completed, Pending, Failed, Refunded
- fraud_score: Between 0.0 and 1.0
- ip_address: Valid IPv4 address format

Business constraints:
- transaction_id and customer_id must be unique
- Withdrawal and Refund amounts must be <= 10000.00
- Purchase amounts must be <= 5000.00
- Deposit amounts must be between 100.00 and 50000.00
- transaction_date must be in 2024
- fraud_score must be between 0.0 and 1.0
- If transaction_type is Refund, status must be Refunded
- If transaction_type is Withdrawal, account_type cannot be Investment
- If amount > 10000.00, account_type must be Credit Card or Investment
- ip_address must be valid IPv4 format (xxx.xxx.xxx.xxx)
- No null values
- Generate exactly 50 records"""

    cols, is_strict = extract_explicit_columns(fintech_prompt)
    assert is_strict is True
    fc = extract_field_constraints(fintech_prompt, cols)
    cond = extract_conditional_rules(fintech_prompt, cols, fc)
    assert len(cond) == 6
    assert fc["currency"]["allowed_values"] == ["USD"]
    assert fc["ip_address"]["format_type"] == "ipv4"

    df, _, err = GenerationAgent._generate_chunked_with_validation(
        user_request=fintech_prompt,
        target_rows=50,
        random_seed=42,
        columns=cols,
        field_constraints=fc,
        conditional_rules=cond,
    )
    assert err is None
    assert df is not None
    assert len(df) == 50

    for rec in df.to_dict(orient="records"):
        if rec["transaction_type"] in ("Withdrawal", "Refund"):
            assert rec["amount"] <= 10000.0
        if rec["transaction_type"] == "Purchase":
            assert rec["amount"] <= 5000.0
        if rec["transaction_type"] == "Deposit":
            assert 100.0 <= rec["amount"] <= 50000.0
        if rec["transaction_type"] == "Refund":
            assert rec["status"] == "Refunded"
        if rec["transaction_type"] == "Withdrawal":
            assert rec["account_type"] != "Investment"
        if rec["amount"] > 10000.0:
            assert rec["account_type"] in ("Credit Card", "Investment")

    # Validator catches deliberately introduced violations
    bad_df = df.copy()
    bad_df.loc[0, "transaction_type"] = "Refund"
    bad_df.loc[0, "status"] = "Pending"
    bad_df.loc[0, "amount"] = 25000.0
    bad_df.loc[1, "transaction_type"] = "Withdrawal"
    bad_df.loc[1, "account_type"] = "Investment"
    report = validate_synthetic_dataframe(
        bad_df,
        target_rows=50,
        required_columns=cols,
        field_constraints=fc,
        conditional_rules=cond,
    )
    assert report["passed"] is False
    assert any("Conditional rule violation" in f for f in report["critical_failures"])

    # 2. Unseen domain (insurance / support SLA) conditional constraints
    sla_prompt = """Generate 30 support tickets.
Each record must contain:
- ticket_id: Unique identifier (format: TKT001, TKT002)
- plan_tier: One of Free, Pro, Enterprise
- priority: One of Low, Normal, Urgent
- age: Between 10 and 80
- guardian_consent: One of Yes, No
- sla_hours: Between 1 and 72
- discount_pct: Between 0 and 40

Business constraints:
- When age < 18, guardian_consent must be Yes
- For Urgent priority, sla_hours must be between 1 and 4
- If plan_tier is Free and priority is Low, discount_pct must be <= 5
- If plan_tier is Enterprise, sla_hours must be <= 8"""

    s_cols, _ = extract_explicit_columns(sla_prompt)
    s_fc = extract_field_constraints(sla_prompt, s_cols)
    s_cond = extract_conditional_rules(sla_prompt, s_cols, s_fc)
    assert len(s_cond) == 4
    s_df, _, s_err = GenerationAgent._generate_chunked_with_validation(
        user_request=sla_prompt,
        target_rows=30,
        random_seed=7,
        columns=s_cols,
        field_constraints=s_fc,
        conditional_rules=s_cond,
    )
    assert s_err is None
    assert s_df is not None
    for rec in s_df.to_dict(orient="records"):
        if rec["age"] < 18:
            assert rec["guardian_consent"] == "Yes"
        if rec["priority"] == "Urgent":
            assert 1 <= rec["sla_hours"] <= 4
        if rec["plan_tier"] == "Free" and rec["priority"] == "Low":
            assert rec["discount_pct"] <= 5
        if rec["plan_tier"] == "Enterprise":
            assert rec["sla_hours"] <= 8


def test_conditional_rule_contradiction_rejected():
    with pytest.raises(ValueError):
        GenerationRequirement(
            field_constraints={"status": {"allowed_values": ["Active", "Closed"]}},
            conditional_rules=[
                {
                    "when": [{"column": "tier", "op": "==", "value": "Gold"}],
                    "then": [{"column": "status", "op": "==", "value": "Pending"}],
                }
            ],
        )


def test_validation_api_reports_conditional_violations(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "API_ACCESS_TOKEN", "test-secret")
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "MAX_INPUT_ROWS", 1000)
    monkeypatch.setattr(settings, "MAX_INPUT_COLUMNS", 50)
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 1_000_000)
    datasets._datasets.clear()
    sessions._sessions.clear()

    api = FastAPI()
    api.include_router(sessions_router)
    api.include_router(datasets.router)
    api.include_router(validation_router)
    client = TestClient(api)
    headers = {"Authorization": "Bearer test-secret"}

    session = client.post("/sessions", headers=headers, json={"title": "val"}).json()
    csv_bytes = b"transaction_id,transaction_type,account_type,amount,status\nTXN001,Refund,Savings,15000,Pending\nTXN002,Withdrawal,Investment,500,Completed\n"
    upload = client.post(
        "/datasets/upload",
        headers=headers,
        data={"session_id": session["id"]},
        files={"file": ("txns.csv", csv_bytes, "text/csv")},
    ).json()

    resp = client.post(
        "/validation/start",
        headers=headers,
        json={
            "dataset_id": upload["dataset_id"],
            "constraints": {
                "conditional_rules": [
                    {
                        "when": [{"column": "transaction_type", "op": "==", "value": "Refund"}],
                        "then": [{"column": "status", "op": "==", "value": "Refunded"}],
                    },
                    {
                        "when": [{"column": "transaction_type", "op": "==", "value": "Withdrawal"}],
                        "then": [{"column": "account_type", "op": "!=", "value": "Investment"}],
                    },
                ]
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "REJECT"
    assert body["invalid_records"] == 2
    assert any(v["violation_type"] == "conditional_rule_violation" for v in body["violations"])


def test_currency_numeric_equality_semantic_hints_and_capability_detection(tmp_path, monkeypatch):
    from app.graph.nodes import node_capability_check

    monkeypatch.setattr(settings, "SYNTHETIC_DATA_DIR", tmp_path / "synth")

    # 1. Currency symbols & numeric == / != solver
    prompt = """Generate 30 e-commerce orders and payments summary records.
Each record must contain:
- order_id: format ORD001, ORD002
- amount: between $50 and $1,000
- shipping_fee: between $0 and $50
- merchant_category: One of Retail, Travel
- merchant_name: Merchant name

Business constraints:
- If amount >= $500, shipping_fee must be $0
- If amount < $500, shipping_fee cannot be 0"""

    # Single-table prompt mentioning plural nouns ("orders and payments") must remain supported
    cap_state = asyncio.run(node_capability_check(GraphState(user_request=prompt)))
    assert cap_state.capability_check is not None
    assert cap_state.capability_check.supported is True

    # Multi-table explicit prompt must still be marked unsupported
    multi_prompt = (
        "Generate 2 tables:\n1. Customers Table (10 records)\n2. Orders Table (20 records)\n"
        "orders.customer_id foreign key to customers"
    )
    multi_cap = asyncio.run(node_capability_check(GraphState(user_request=multi_prompt)))
    assert multi_cap.capability_check.supported is False

    cols, _ = extract_explicit_columns(prompt)
    fc = extract_field_constraints(prompt, cols)
    cond = extract_conditional_rules(prompt, cols, fc)
    assert fc["amount"]["min"] == 50
    assert fc["amount"]["max"] == 1000
    assert len(cond) == 2

    df, _, err = GenerationAgent._generate_chunked_with_validation(
        user_request=prompt,
        target_rows=30,
        random_seed=99,
        columns=cols,
        field_constraints=fc,
        conditional_rules=cond,
        paired_semantic_hints={
            "merchant_name": {
                "key_column": "merchant_category",
                "pools": {
                    "Retail": ["Target", "Walmart"],
                    "Travel": ["Delta Airlines", "Hilton"],
                },
            }
        },
    )
    assert err is None
    assert df is not None
    for rec in df.to_dict(orient="records"):
        if rec["amount"] >= 500:
            assert rec["shipping_fee"] == 0
        else:
            assert rec["shipping_fee"] != 0
        if rec["merchant_category"] == "Retail":
            assert rec["merchant_name"] in ("Target", "Walmart")
        else:
            assert rec["merchant_name"] in ("Delta Airlines", "Hilton")


def test_validation_api_extracts_pattern_date_and_cross_column_violations(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "API_ACCESS_TOKEN", "test-secret")
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "MAX_INPUT_ROWS", 1000)
    monkeypatch.setattr(settings, "MAX_INPUT_COLUMNS", 50)
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 1_000_000)
    datasets._datasets.clear()
    sessions._sessions.clear()

    api = FastAPI()
    api.include_router(sessions_router)
    api.include_router(datasets.router)
    api.include_router(validation_router)
    client = TestClient(api)
    headers = {"Authorization": "Bearer test-secret"}

    session = client.post("/sessions", headers=headers, json={"title": "fmt-val"}).json()
    csv_bytes = (
        b"booking_id,check_in_date,check_out_date\n"
        b"BAD_ID,2023-05-01,2023-04-01\n"
    )
    upload = client.post(
        "/datasets/upload",
        headers=headers,
        data={"session_id": session["id"]},
        files={"file": ("bookings.csv", csv_bytes, "text/csv")},
    ).json()

    resp = client.post(
        "/validation/start",
        headers=headers,
        json={
            "dataset_id": upload["dataset_id"],
            "constraints": {
                "field_constraints": {
                    "booking_id": {"id_regex": r"^HTL\d{3}$"},
                    "check_in_date": {"date_min": "2024-01-01", "date_max": "2024-12-31"},
                },
                "cross_column_rules": [
                    {"left": "check_out_date", "op": ">", "right": "check_in_date"}
                ],
            },
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"] == "REJECT"
    v_types = {v["violation_type"] for v in body["violations"]}
    assert "format_violation" in v_types
    assert "date_range_violation" in v_types
    assert "cross_column_violation" in v_types


def test_symbolic_cross_column_operators_extracted_and_enforced(tmp_path, monkeypatch):
    from app.tools.constraints import extract_cross_column_rules

    monkeypatch.setattr(settings, "SYNTHETIC_DATA_DIR", tmp_path / "synth")
    prompt = """Generate 20 insurance claim records.
Each record must contain:
- claim_id: format CLM001, CLM002
- claim_date: Between 2024-01-01 and 2024-06-30
- settlement_date: Between 2024-01-01 and 2024-12-31
Business constraints:
- settlement_date must be >= claim_date"""

    cols, _ = extract_explicit_columns(prompt)
    fc = extract_field_constraints(prompt, cols)
    cross = extract_cross_column_rules(prompt, cols)
    assert {"left": "settlement_date", "op": ">=", "right": "claim_date"} in cross

    df, _, err = GenerationAgent._generate_chunked_with_validation(
        user_request=prompt,
        target_rows=20,
        random_seed=11,
        columns=cols,
        field_constraints=fc,
        cross_column_rules=cross,
    )
    assert err is None
    assert df is not None
    assert (df["settlement_date"] >= df["claim_date"]).all()


def test_comma_grouped_numbers_in_conditional_clauses():
    prompt = """Generate 20 SaaS billing rows.
Each record must contain:
- invoice_id: format INV001, INV002
- base_amount: Between $0.00 and $20,000.00
- invoice_status: One of Paid, Pending
- plan_tier: One of Free, Starter, Business, Enterprise
Business constraints:
- If base_amount >= $5,000.00 and invoice_status is Paid, plan_tier must be Business or Enterprise"""
    cols, _ = extract_explicit_columns(prompt)
    fc = extract_field_constraints(prompt, cols)
    cond = extract_conditional_rules(prompt, cols, fc)
    assert len(cond) == 1
    assert cond[0]["when"] == [
        {"column": "base_amount", "op": ">=", "value": 5000.0},
        {"column": "invoice_status", "op": "==", "value": "Paid"},
    ]
    assert cond[0]["then"] == [
        {"column": "plan_tier", "op": "in", "value": ["Business", "Enterprise"]}
    ]
