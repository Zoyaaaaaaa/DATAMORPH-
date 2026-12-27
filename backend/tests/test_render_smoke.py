from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from app.api import datasets, generation, sessions
from app.config import settings
from app.graph import nodes


def test_render_style_demo_serves_ui_and_finishes_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "API_ACCESS_TOKEN", "render-smoke-token")
    monkeypatch.setattr(settings, "API_OWNER_ID", "render-smoke")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(settings, "LANGCHAIN_TRACING_V2", False)
    monkeypatch.setattr(settings, "ENABLE_MCP", False)
    monkeypatch.setattr(settings, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(settings, "SYNTHETIC_DATA_DIR", tmp_path / "synthetic")
    monkeypatch.setattr(settings, "EVALUATION_PLOTS_DIR", tmp_path / "plots")
    for path in (
        settings.UPLOAD_DIR,
        settings.SYNTHETIC_DATA_DIR,
        settings.EVALUATION_PLOTS_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)

    for agent in (
        nodes.analyst_agent,
        nodes.requirement_agent,
        nodes.planner_agent,
        nodes.generation_agent,
        nodes.evaluation_agent,
        nodes.reporter_agent,
    ):
        monkeypatch.setattr(agent, "llm", None)
        monkeypatch.setattr(agent, "fallback_llm", None)

    sessions._sessions.clear()
    datasets._datasets.clear()
    generation._jobs.clear()
    generation._job_events.clear()

    from app.main import app

    headers = {"Authorization": "Bearer render-smoke-token"}
    demo_rows = [
        {
            "customer_id": "C001",
            "age": 24,
            "city": "Mumbai",
            "tier": "Basic",
            "monthly_spend_inr": 1200,
            "churned": 0,
        },
        {
            "customer_id": "C002",
            "age": 37,
            "city": "Delhi",
            "tier": "Gold",
            "monthly_spend_inr": 8500,
            "churned": 0,
        },
        {
            "customer_id": "C003",
            "age": 51,
            "city": "Pune",
            "tier": "Silver",
            "monthly_spend_inr": 5100,
            "churned": 1,
        },
        {
            "customer_id": "C004",
            "age": 29,
            "city": "Chennai",
            "tier": "Basic",
            "monthly_spend_inr": 1400,
            "churned": 0,
        },
    ]

    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "api-token" in page.text
        assert "Load 20 Customer Records" in page.text
        assert client.get("/health").json()["status"] == "ok"

        session_response = client.post(
            "/sessions",
            headers=headers,
            json={"title": "Render demo smoke"},
        )
        assert session_response.status_code == 200
        session_id = session_response.json()["id"]

        dataset_response = client.post(
            "/datasets/paste",
            headers=headers,
            json={
                "session_id": session_id,
                "name": "demo.json",
                "content": json.dumps(demo_rows),
            },
        )
        assert dataset_response.status_code == 200

        start_response = client.post(
            "/generation/start",
            headers=headers,
            json={
                "session_id": session_id,
                "dataset_id": dataset_response.json()["dataset_id"],
                "user_request": (
                    "Generate exactly 20 synthetic customer records. "
                    "Age between 18 and 65. "
                    "Monthly spend between 500 and 30000."
                ),
            },
        )
        assert start_response.status_code == 200
        job_id = start_response.json()["job_id"]

        deadline = time.monotonic() + 60
        job_status = None
        while time.monotonic() < deadline:
            response = client.get(
                f"/generation/status/{job_id}",
                headers=headers,
            )
            assert response.status_code == 200
            job_status = response.json()
            if job_status["status"] in ("completed", "failed", "interrupted"):
                break
            time.sleep(0.1)

        assert job_status is not None
        assert job_status["status"] == "completed"
        report = job_status["state"]["final_report"]
        assert report["decision"] == "pass"
        assert report["evaluation"]["privacy_pass"] is True

        preview = client.get(f"/generation/{job_id}/preview", headers=headers)
        assert preview.status_code == 200
        assert preview.json()["rows"] == 20

        download = client.get(
            f"/generation/{job_id}/download?format=csv",
            headers=headers,
        )
        assert download.status_code == 200
        assert download.content.startswith(b"customer_id,")

    sessions._sessions.clear()
    datasets._datasets.clear()
    generation._jobs.clear()
    generation._job_events.clear()
