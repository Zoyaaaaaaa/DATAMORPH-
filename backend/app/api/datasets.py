"""Dataset upload and management API — in-memory fallback."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional
from uuid import uuid4
from datetime import datetime

from fastapi import APIRouter, File, UploadFile, HTTPException, Query, Form
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd

from app.config import settings
from app.tools.profiling import local_inspect_dataset, _read_dataset

router = APIRouter(prefix="/datasets", tags=["datasets"])

# In-memory dataset store
_datasets: dict = {}


class PasteDatasetRequest(BaseModel):
    session_id: Optional[str] = None
    name: Optional[str] = "custom_dataset.json"
    content: str


@router.post("/upload")
async def upload_dataset(
    session_id: Optional[str] = Query(None),
    session_id_form: Optional[str] = Form(None, alias="session_id"),
    file: UploadFile = File(...),
):
    sid = session_id or session_id_form or "default_session"
    ext = Path(file.filename or "data").suffix.lower()
    if ext not in (".csv", ".xlsx", ".xls", ".json"):
        raise HTTPException(status_code=400, detail="Unsupported file format")
    dataset_id = str(uuid4())
    save_dir = settings.UPLOAD_DIR / sid
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{dataset_id}{ext}"

    with open(save_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        info = local_inspect_dataset(str(save_path))
    except Exception as exc:
        if save_path.exists():
            os.remove(save_path)
        raise HTTPException(status_code=400, detail=f"Cannot read file: {exc}")

    _datasets[dataset_id] = {
        "id": dataset_id,
        "session_id": sid,
        "name": file.filename or "dataset",
        "original_filename": file.filename or "dataset",
        "storage_path": str(save_path),
        "file_format": ext.lstrip("."),
        "row_count": info.get("rows"),
        "column_count": info.get("columns"),
        "metadata_json": {"inspect": info},
        "profile_json": None,
        "created_at": datetime.utcnow(),
    }

    return {
        "dataset_id": dataset_id,
        "name": file.filename or "dataset",
        "path": str(save_path),
        "format": ext.lstrip("."),
        "rows": info.get("rows"),
        "columns": info.get("columns"),
        "sample": info.get("sample", []),
    }


@router.post("/paste")
async def paste_dataset(payload: PasteDatasetRequest):
    sid = payload.session_id or "default_session"
    raw = payload.content.strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Content cannot be empty")

    name = payload.name or "pasted_data.json"
    ext = Path(name).suffix.lower()
    if ext not in (".csv", ".json"):
        # Auto-detect JSON or CSV
        if raw.startswith("[") or raw.startswith("{"):
            ext = ".json"
            name = "pasted_data.json"
        else:
            ext = ".csv"
            name = "pasted_data.csv"

    dataset_id = str(uuid4())
    save_dir = settings.UPLOAD_DIR / sid
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{dataset_id}{ext}"

    with open(save_path, "w", encoding="utf-8") as f:
        f.write(raw)

    try:
        info = local_inspect_dataset(str(save_path))
    except Exception as exc:
        if save_path.exists():
            os.remove(save_path)
        raise HTTPException(status_code=400, detail=f"Invalid data format: {exc}")

    _datasets[dataset_id] = {
        "id": dataset_id,
        "session_id": sid,
        "name": name,
        "original_filename": name,
        "storage_path": str(save_path),
        "file_format": ext.lstrip("."),
        "row_count": info.get("rows"),
        "column_count": info.get("columns"),
        "metadata_json": {"inspect": info},
        "profile_json": None,
        "created_at": datetime.utcnow(),
    }

    return {
        "dataset_id": dataset_id,
        "name": name,
        "path": str(save_path),
        "format": ext.lstrip("."),
        "rows": info.get("rows"),
        "columns": info.get("columns"),
        "sample": info.get("sample", []),
    }


@router.get("/{dataset_id}/preview")
async def preview_dataset(dataset_id: str, limit: int = 15):
    if dataset_id not in _datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    path = _datasets[dataset_id]["storage_path"]
    try:
        df = _read_dataset(path)
        return {
            "dataset_id": dataset_id,
            "name": _datasets[dataset_id]["name"],
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "column_names": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "data": df.head(limit).replace({float("nan"): None}).to_dict(orient="records"),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Cannot preview: {exc}")


@router.get("")
async def list_datasets(session_id: str):
    return [
        {
            "id": d["id"],
            "name": d["name"],
            "format": d["file_format"],
            "rows": d["row_count"],
            "columns": d["column_count"],
            "created_at": str(d["created_at"]),
        }
        for d in _datasets.values()
        if d["session_id"] == session_id
    ]


@router.get("/{dataset_id}")
async def get_dataset(dataset_id: str):
    if dataset_id not in _datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    d = _datasets[dataset_id]
    return {
        "id": d["id"],
        "name": d["name"],
        "path": d["storage_path"],
        "format": d["file_format"],
        "rows": d["row_count"],
        "columns": d["column_count"],
        "metadata": d["metadata_json"],
        "profile": d["profile_json"],
    }


@router.get("/{dataset_id}/download")
async def download_dataset(dataset_id: str):
    if dataset_id not in _datasets:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return FileResponse(
        path=_datasets[dataset_id]["storage_path"],
        filename=_datasets[dataset_id]["original_filename"],
        media_type="application/octet-stream",
    )
