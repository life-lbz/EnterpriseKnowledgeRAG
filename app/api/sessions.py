"""会话 API：会话绑定用户，历史回答打开时提示引用版本是否已更新。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_async_session
from app.models.entities import ChatSession, QueryLog
from app.security.deps import get_current_user
from app.security.permissions import AuthUser

router = APIRouter(prefix="/api/v1/sessions", tags=["sessions"])


class SessionRename(BaseModel):
    title: str


def _session_dict(s: ChatSession) -> dict:
    return {"id": s.id, "title": s.title, "kb_id": s.kb_id,
            "created_at": str(s.created_at) if s.created_at else None,
            "updated_at": str(s.updated_at) if s.updated_at else None}


@router.get("")
async def list_sessions(user: AuthUser = Depends(get_current_user),
                        session: AsyncSession = Depends(get_async_session)):
    if user.id is None:
        return []
    rows = (await session.execute(
        select(ChatSession).where(ChatSession.user_id == user.id)
        .order_by(ChatSession.updated_at.desc()).limit(200)
    )).scalars().all()
    return [_session_dict(s) for s in rows]


@router.get("/{session_id}")
async def get_session(session_id: str, user: AuthUser = Depends(get_current_user),
                      session: AsyncSession = Depends(get_async_session)):
    chat = await session.get(ChatSession, session_id)
    if chat is None:
        raise HTTPException(404, "会话不存在")
    if user.id is not None and chat.user_id != user.id:
        raise HTTPException(403, "该会话不属于当前用户")

    logs = (await session.execute(
        select(QueryLog).where(QueryLog.session_id == session_id)
        .order_by(QueryLog.created_at)
    )).scalars().all()

    from app.db.session import SyncSessionLocal
    from app.governance.lifecycle import citation_status
    from app.models.entities import Document
    from app.security.permissions import acl_allows

    # 权限撤销后：历史回答若引用了当前账号已无权访问的文档，隐藏内容与引用
    cited_ids = {c.get("doc_id") for log in logs for c in (log.citations or []) if c.get("doc_id")}
    doc_map = {}
    if cited_ids:
        rows = (await session.execute(
            select(Document).where(Document.id.in_(cited_ids))
        )).scalars().all()
        doc_map = {d.id: d for d in rows}

    messages = []
    with SyncSessionLocal() as sync_session:
        for log in logs:
            messages.append({"role": "user", "content": log.query,
                             "created_at": str(log.created_at)})
            citations = log.citations or []
            revoked = any(
                (doc := doc_map.get(c.get("doc_id"))) is not None and not acl_allows(user, doc)
                for c in citations if c.get("doc_id")
            )
            messages.append({
                "role": "assistant",
                "content": "[该回答引用的资料当前无权访问]" if revoked else log.answer,
                "citations": [] if revoked else citations,
                "citation_status": citation_status(sync_session, None if revoked else citations),
                "permission_revoked": revoked,
                "refused": log.refused,
                "refusal_reason": log.refusal_reason,
                "log_id": log.id,
                "route": log.route,
                "created_at": str(log.created_at),
            })
    return {"session": _session_dict(chat), "messages": messages}


@router.patch("/{session_id}")
async def rename_session(session_id: str, body: SessionRename,
                         user: AuthUser = Depends(get_current_user),
                         session: AsyncSession = Depends(get_async_session)):
    chat = await session.get(ChatSession, session_id)
    if chat is None:
        raise HTTPException(404, "会话不存在")
    if user.id is not None and chat.user_id != user.id:
        raise HTTPException(403, "该会话不属于当前用户")
    chat.title = body.title.strip()[:120] or "新对话"
    await session.commit()
    return _session_dict(chat)


@router.delete("/{session_id}")
async def delete_session(session_id: str, user: AuthUser = Depends(get_current_user),
                         session: AsyncSession = Depends(get_async_session)):
    chat = await session.get(ChatSession, session_id)
    if chat is None:
        raise HTTPException(404, "会话不存在")
    if user.id is not None and chat.user_id != user.id:
        raise HTTPException(403, "该会话不属于当前用户")
    await session.delete(chat)
    await session.commit()
    return {"status": "ok"}
