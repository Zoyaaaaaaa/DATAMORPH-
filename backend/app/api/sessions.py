"""Session management API — in-memory fallback (no PostgreSQL required)."""

from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from uuid import uuid4
from datetime import datetime

router = APIRouter(prefix="/sessions", tags=["sessions"])

# In-memory session store (fallback when PostgreSQL is unavailable)
_sessions: dict = {}


class SessionCreate(BaseModel):
    user_id: str = "anonymous"
    title: Optional[str] = None


class SessionOut(BaseModel):
    id: str
    user_id: str
    title: Optional[str]
    created_at: str


@router.post("", response_model=SessionOut)
async def create_session(payload: SessionCreate):
    session_id = str(uuid4())
    now = datetime.utcnow()
    _sessions[session_id] = {
        "id": session_id,
        "user_id": payload.user_id,
        "title": payload.title,
        "created_at": now,
    }
    return SessionOut(
        id=session_id,
        user_id=payload.user_id,
        title=payload.title,
        created_at=str(now),
    )


@router.get("", response_model=list[SessionOut])
async def list_sessions():
    return [
        SessionOut(
            id=s["id"],
            user_id=s["user_id"],
            title=s["title"],
            created_at=str(s["created_at"]),
        )
        for s in _sessions.values()
    ]


@router.get("/{session_id}", response_model=SessionOut)
async def get_session(session_id: str):
    if session_id not in _sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    s = _sessions[session_id]
    return SessionOut(
        id=s["id"],
        user_id=s["user_id"],
        title=s["title"],
        created_at=str(s["created_at"]),
    )
