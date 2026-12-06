"""Generation API — starts LangGraph workflows and streams via SSE (in-memory fallback)."""

from __future__ import annotations

import asyncio
import json
import time
from uuid import uuid4
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel

from app.config import settings
from app.graph.workflow import build_graph_in_memory
from app.graph.state import GraphState
from app.api.datasets import _datasets
from app.tools.profiling import local_inspect_dataset

router = APIRouter(prefix="/generation", tags=["generation"])

# In-memory job registry
_jobs: dict = {}
_job_events: dict = {}


class GenerationStartRequest(BaseModel):
    session_id: str
    dataset_id: Optional[str] = None
    user_request: str
    target_rows: Optional[int] = None


class GenerationStartResponse(BaseModel):
    job_id: str
    status: str


class ClarificationSubmit(BaseModel):
    job_id: str
    answer: str


class ApprovalSubmit(BaseModel):
    job_id: str
    approved: bool


async def _resolve_dataset_path(dataset_id: Optional[str]) -> Optional[str]:
    """Resolve dataset path by querying the datasets API."""
    if not dataset_id:
        return None
    try:
        import httpx
        async with httpx.AsyncClient() as client:
            r = await client.get(
                f"http://127.0.0.1:8000/datasets/{dataset_id}", timeout=5.0
            )
            if r.status_code == 200:
                return r.json().get("path")
    except Exception:  # noqa: BLE001
        pass
    return None


@router.post("/start", response_model=GenerationStartResponse)
async def start_generation(payload: GenerationStartRequest):
    start_time = time.time()
    try:
        import re

        dataset_path = None
        if payload.dataset_id and payload.dataset_id in _datasets:
            dataset_path = _datasets[payload.dataset_id]["storage_path"]
        elif payload.dataset_id:
            dataset_path = await _resolve_dataset_path(payload.dataset_id)

        # Smart fallback: if no dataset attached, check if user pasted JSON array inline
        if not dataset_path:
            match = re.search(r'(\[\s*\{.*?\}\s*\])', payload.user_request, re.DOTALL)
            if match:
                try:
                    raw_json = match.group(1)
                    parsed = json.loads(raw_json)
                    if isinstance(parsed, list) and len(parsed) > 0 and isinstance(parsed[0], dict):
                        auto_id = str(uuid4())
                        save_dir = settings.UPLOAD_DIR / payload.session_id
                        save_dir.mkdir(parents=True, exist_ok=True)
                        save_file = save_dir / f"extracted_{auto_id}.json"
                        with open(save_file, "w", encoding="utf-8") as f:
                            f.write(raw_json)
                        inspect = local_inspect_dataset(str(save_file))
                        _datasets[auto_id] = {
                            "id": auto_id,
                            "session_id": payload.session_id,
                            "name": "inline_customer_data.json",
                            "original_filename": "inline_customer_data.json",
                            "storage_path": str(save_file),
                            "file_format": "json",
                            "row_count": inspect.get("rows"),
                            "column_count": inspect.get("columns"),
                            "metadata_json": {"inspect": inspect},
                            "profile_json": None,
                        }
                        payload.dataset_id = auto_id
                        dataset_path = str(save_file)
                except Exception:
                    pass

        # Inferred target rows
        if not payload.target_rows:
            from app.tools.constraints import extract_target_rows
            payload.target_rows = extract_target_rows(payload.user_request)

        job_id = str(uuid4())

        state = GraphState(
            session_id=payload.session_id,
            user_request=payload.user_request,
            dataset_path=dataset_path,
            dataset_id=payload.dataset_id,
            thread_id=payload.session_id,
        )
        if payload.target_rows:
            state.max_iterations = 5

        graph = build_graph_in_memory()
        config = {"configurable": {"thread_id": payload.session_id}}

        final_state = None
        async for event in graph.astream(
            state.model_dump(mode="json"), config=config, stream_mode="values"
        ):
            final_state = event

        status = "running"
        if (final_state or {}).get("completed"):
            status = "completed"
        elif (final_state or {}).get("error"):
            status = "failed"

        interrupting = (final_state or {}).get("next_agent") in ("approval", "clarification")
        interrupt_reason = (final_state or {}).get("next_agent") if interrupting else None

        job = {
            "status": status,
            "graph": graph,
            "config": config,
            "state": final_state or state.model_dump(mode="json"),
            "session_id": payload.session_id,
            "current_node": (final_state or {}).get("next_agent", "end"),
            "interrupting": interrupting,
            "interrupt_reason": interrupt_reason,
            "final_report": (final_state or {}).get("final_report"),
            "error": (final_state or {}).get("error"),
        }
        _jobs[job_id] = job
        _job_events[job_id] = asyncio.Event()
        _job_events[job_id].set()

        # Log API latency
        api_latency_ms = (time.time() - start_time) * 1000
        print(f"[API Latency] generation/start: {api_latency_ms:.2f}ms")

        return GenerationStartResponse(job_id=job_id, status=job["status"])
    except Exception as exc:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


async def _run_graph(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        return
    graph = job["graph"]
    config = job["config"]
    state = GraphState(**job["state"])

    try:
        async for event in graph.astream(
            state.model_dump(mode="json"), config=config, stream_mode="values"
        ):
            job["state"] = event
            job["current_node"] = event.get("next_agent", "end")
            job["status"] = "running"
            if event.get("next_agent") in ("approval", "clarification"):
                job["interrupting"] = True
                job["interrupt_reason"] = event.get("next_agent")
                _job_events[job_id].set()
                return
            _job_events[job_id].set()

        job["status"] = "completed"
        job["interrupting"] = False
        final_state = GraphState(**event)
        job["final_report"] = final_state.final_report
        _job_events[job_id].set()

    except Exception as exc:  # noqa: BLE001
        job["status"] = "failed"
        job["error"] = str(exc)
        _job_events[job_id].set()


@router.get("/stream/{job_id}")
async def stream_generation(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="Job not found")

    async def event_generator():
        while True:
            event = _job_events[job_id]
            await event.wait()
            event.clear()
            job = _jobs.get(job_id)
            if not job:
                break
            data = {
                "job_id": job_id,
                "status": job["status"],
                "current_node": job.get("current_node"),
                "interrupting": job.get("interrupting", False),
                "interrupt_reason": job.get("interrupt_reason"),
                "iteration": (job.get("state") or {}).get("iteration", 0),
                "tool_call_count": (job.get("state") or {}).get("tool_call_count", 0),
                "error": job.get("error"),
            }
            if job.get("final_report"):
                data["final_report"] = job["final_report"]
            yield f"data: {json.dumps(data)}\n\n"
            if job["status"] in ("completed", "failed") and not job.get("interrupting"):
                break

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.get("/status/{job_id}")
async def generation_status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job_id,
        "status": job["status"],
        "current_node": job.get("current_node"),
        "interrupting": job.get("interrupting", False),
        "interrupt_reason": job.get("interrupt_reason"),
        "state": job.get("state"),
    }


@router.post("/clarify")
async def submit_clarification(payload: ClarificationSubmit):
    job = _jobs.get(payload.job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    state_dict = job.get("state") or {}
    state_dict["user_clarification_answer"] = payload.answer
    state_dict["interrupting"] = False
    job["state"] = state_dict
    job["interrupting"] = False
    _job_events[payload.job_id].set()
    return {"status": "clarification_submitted"}


@router.post("/approve")
async def submit_approval(payload: ApprovalSubmit):
    job = _jobs.get(payload.job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    state_dict = job.get("state") or {}
    state_dict["user_approved"] = payload.approved
    state_dict["interrupting"] = False
    job["state"] = state_dict
    job["interrupting"] = False
    _job_events[payload.job_id].set()
    return {"status": "approval_submitted"}


@router.get("/{job_id}/download")
async def download_synthetic(job_id: str, format: str = "csv"):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    report = job.get("final_report") or {}
    generation = report.get("generation") or {}
    output_path = generation.get("output_path")
    if not output_path:
        raise HTTPException(status_code=404, detail="No synthetic data generated for this job")

    ext = "json" if format.lower() == "json" else "csv"
    file_path = Path(output_path) / f"synthetic.{ext}"
    if not file_path.exists():
        file_path = Path(output_path) / "synthetic.csv"
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="Synthetic output file not found")

    media_type = "application/json" if file_path.suffix == ".json" else "text/csv"
    return FileResponse(
        path=str(file_path),
        filename=f"synthetic_records_{job_id[:8]}{file_path.suffix}",
        media_type=media_type,
    )


@router.get("/{job_id}/preview")
async def preview_synthetic(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    report = job.get("final_report") or {}
    generation = report.get("generation") or {}
    output_path = generation.get("output_path")
    if not output_path:
        raise HTTPException(status_code=404, detail="No synthetic output found")

    csv_path = Path(output_path) / "synthetic.csv"
    if not csv_path.exists():
        raise HTTPException(status_code=404, detail="Synthetic data not found")

    import pandas as pd
    df = pd.read_csv(csv_path)
    return {
        "job_id": job_id,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "data": df.head(100).replace({float("nan"): None}).to_dict(orient="records"),
    }
