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
    extract_explicit_columns,
    extract_field_constraints,
    extract_target_rows,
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
