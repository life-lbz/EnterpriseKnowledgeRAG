"""纯检索（调试/评估）、引用原文与反馈 API。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_async_session
from app.models.entities import Chunk, Document, DocumentVersion, QueryLog
from app.security.deps import get_current_user
from app.security.permissions import AuthUser, acl_allows

router = APIRouter(prefix="/api/v1", tags=["search"])


class SearchRequest(BaseModel):
    kb_id: str
    query: str
    top_k: int | None = None


@router.post("/search")
async def search(body: SearchRequest, user: AuthUser = Depends(get_current_user),
                 session: AsyncSession = Depends(get_async_session)):
    from app.retrieval.retriever import hybrid_search

    chunks = await hybrid_search(body.query, [body.kb_id], top_k=body.top_k, user=user)
    return [{
        "chunk_id": c.chunk_id, "doc_id": c.doc_id, "doc_title": c.doc_title,
        "version": c.version, "score": round(c.score, 4), "cosine": round(c.cosine, 4),
        "rerank_score": round(c.rerank_score, 4) if c.rerank_score is not None else None,
        "page": c.page, "content": c.content[:500],
    } for c in chunks]


@router.get("/citations/{chunk_id}")
async def get_citation(chunk_id: str, user: AuthUser = Depends(get_current_user),
                       session: AsyncSession = Depends(get_async_session)):
    """打开引用原文（服务端复核文档级权限；未授权内容不返回）。"""
    row = (await session.execute(
        select(Chunk, Document, DocumentVersion)
        .join(Document, Document.id == Chunk.doc_id)
        .join(DocumentVersion, DocumentVersion.id == Chunk.version_id)
        .where(Chunk.id == chunk_id)
    )).first()
    if row is None:
        raise HTTPException(404, "引用片段不存在")
    chunk, doc, version = row
    if not acl_allows(user, doc):
        raise HTTPException(403, "无权访问该引用原文")
    return {
        "chunk_id": chunk.id, "doc_id": doc.id, "doc_title": doc.title,
        "version": version.version, "version_status": version.status,
        "publish_status": doc.publish_status, "page": (chunk.meta or {}).get("page"),
        "chapter_path": chunk.chapter_path, "content": chunk.content,
        "effective_from": str(version.effective_from) if version.effective_from else None,
        "effective_to": str(version.effective_to) if version.effective_to else None,
    }


class FeedbackRequest(BaseModel):
    log_id: str
    feedback: int | None = None       # 1 赞 / -1 踩 / null 仅转人工
    reason: str | None = None         # no_answer|wrong_answer|outdated|permission|unclear|other
    comment: str | None = None
    request_handoff: bool = False     # 明确请求转人工


@router.post("/feedback")
async def feedback(body: FeedbackRequest, user: AuthUser = Depends(get_current_user),
                   session: AsyncSession = Depends(get_async_session)):
    """同一 log_id 重复提交以最后一次为准；点踩/转人工自动建反馈工单。"""
    log = await session.get(QueryLog, body.log_id)
    if log is None:
        return {"status": "not_found"}
    if log.user_id and user.id and log.user_id != user.id and not user.is_admin:
        return {"status": "forbidden"}

    if body.feedback is not None:
        log.feedback = body.feedback
    log.feedback_type = body.reason
    log.feedback_comment = body.comment
    await session.commit()

    ticket_id = None
    need_ticket = body.request_handoff or body.feedback == -1 or bool(body.reason)
    if need_ticket and settings_ticket_enabled():
        from app.api.tickets import create_ticket_from_log

        ticket = await create_ticket_from_log(
            session, log, user=user, reason=body.reason or "no_answer",
            comment=body.comment, request_handoff=body.request_handoff,
        )
        ticket_id = ticket.id
    return {"status": "ok", "ticket_id": ticket_id}


def settings_ticket_enabled() -> bool:
    from app.config import settings

    return settings.feedback.auto_ticket_on_negative
