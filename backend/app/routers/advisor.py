"""Advisor chatbot endpoints (Phase B). Thin router — logic lives in services.

- POST /api/advisor/chat        : one advisor turn (Groq if keyed, else local Ollama; grounded)
- GET/POST /api/advisor/manager-id : read / set the saved target FPL entry id
- GET  /api/advisor/context     : the raw step-2 grounded advice context (for the UI)
"""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.db import get_db
from app.services import advisor_chat, advisor_context
from app.services import advisor_tools

router = APIRouter(prefix="/api/advisor")


class ChatIn(BaseModel):
    message: str
    history: Optional[list[dict]] = None


class ChatOut(BaseModel):
    reply: str
    tool_calls: list[dict] = []
    context_gw: Optional[int] = None
    error: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None


@router.post("/chat", response_model=ChatOut)
async def chat(body: ChatIn, db: Session = Depends(get_db)) -> ChatOut:
    result = await advisor_chat.chat(db, body.message, body.history)
    return ChatOut(provider=advisor_chat.PROVIDER, model=advisor_chat.ACTIVE_MODEL, **result)


class ManagerIdIn(BaseModel):
    manager_id: int


class ManagerIdOut(BaseModel):
    manager_id: Optional[int] = None
    saved: bool
    error: Optional[str] = None


@router.get("/manager-id", response_model=ManagerIdOut)
def get_manager_id() -> ManagerIdOut:
    mid = advisor_tools.get_saved_manager_id()
    return ManagerIdOut(manager_id=mid, saved=mid is not None)


@router.post("/manager-id", response_model=ManagerIdOut)
def set_manager_id(body: ManagerIdIn) -> ManagerIdOut:
    try:
        r = advisor_tools.set_manager_id(body.manager_id)
        return ManagerIdOut(manager_id=r["manager_id"], saved=True)
    except advisor_tools.ToolError as e:
        return ManagerIdOut(manager_id=None, saved=False, error=str(e))


@router.get("/context")
async def context(db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return await advisor_context.build_advice_context(db)
    except advisor_tools.ToolError as e:
        return {"error": str(e)}
