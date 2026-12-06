"""Evaluation results API — in-memory fallback."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/evaluations", tags=["evaluations"])


@router.get("/{dataset_id}")
async def list_evaluations(dataset_id: str):
    return []


@router.get("/latest/{dataset_id}")
async def latest_evaluation(dataset_id: str):
    return {"dataset_id": dataset_id, "profile": None}
