"""Session management API — in-memory fallback (no PostgreSQL required)."""

from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from uuid import uuid4
from datetime import datetime

from app.security import require_api_token

router = APIRouter(prefix="/sessions", tags=["sessions"])

# In-memory session store (fallback when PostgreSQL is unavailable)
_sessions: dict = {}


class SessionCreate(BaseModel):
    user_id: Optional[str] = None
    title: Optional[str] = None


class SessionOut(BaseModel):
    id: str
    user_id: str
    title: Optional[str]
    created_at: str


def get_owned_session(session_id: str, owner_id: str) -> dict:
    session = _sessions.get(session_id)
    if not session or session["user_id"] != owner_id:
        raise HTTPException(status_code=404, detail="Session not found")
    return session


@router.post("", response_model=SessionOut)
async def create_session(
    payload: SessionCreate,
    owner_id: str = Depends(require_api_token),
):
    if payload.user_id and payload.user_id != owner_id:
        raise HTTPException(status_code=403, detail="Cannot create a session for another owner")
    session_id = str(uuid4())
    now = datetime.utcnow()
    _sessions[session_id] = {
        "id": session_id,
        "user_id": owner_id,
        "title": payload.title,
        "created_at": now,
    }
    return SessionOut(
        id=session_id,
        user_id=owner_id,
        title=payload.title,
        created_at=str(now),
    )


@router.get("", response_model=list[SessionOut])
async def list_sessions(owner_id: str = Depends(require_api_token)):
    return [
        SessionOut(
            id=s["id"],
            user_id=s["user_id"],
            title=s["title"],
            created_at=str(s["created_at"]),
        )
        for s in _sessions.values()
        if s["user_id"] == owner_id
    ]


@router.get("/{session_id}", response_model=SessionOut)
async def get_session(
    session_id: str,
    owner_id: str = Depends(require_api_token),
):
    s = get_owned_session(session_id, owner_id)
    return SessionOut(
        id=s["id"],
        user_id=s["user_id"],
        title=s["title"],
        created_at=str(s["created_at"]),
    )
