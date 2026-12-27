"""Evaluation results API — in-memory fallback."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.security import require_api_token

router = APIRouter(
    prefix="/evaluations",
    tags=["evaluations"],
    dependencies=[Depends(require_api_token)],
)


@router.get("/{dataset_id}")
async def list_evaluations(dataset_id: str):
    return []


@router.get("/latest/{dataset_id}")
async def latest_evaluation(dataset_id: str):
    return {"dataset_id": dataset_id, "profile": None}
