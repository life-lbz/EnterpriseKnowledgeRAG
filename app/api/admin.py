"""管理 API：检索诊断、审计、发布巡检、治理统计（仅管理员）。"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.db.session import get_async_session
from app.models.entities import (
    AuditLog,
    Document,
    DocumentVersion,
    FeedbackTicket,
    QueryLog,
)
from app.security.deps import require_admin

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/admin", tags=["admin"])


@router.get("/query-logs", dependencies=[Depends(require_admin)])
async def list_query_logs(user_id: str | None = None, session_id: str | None = None,
                          refused: bool | None = None, route: str | None = None,
                          limit: int = 50,
                          session: AsyncSession = Depends(get_async_session)):
    q = select(QueryLog).order_by(QueryLog.created_at.desc()).limit(min(limit, 200))
    if user_id:
        q = q.where(QueryLog.user_id == user_id)
    if session_id:
        q = q.where(QueryLog.session_id == session_id)
    if refused is not None:
        q = q.where(QueryLog.refused.is_(refused))
    if route:
        q = q.where(QueryLog.route == route)
    rows = (await session.execute(q)).scalars().all()
    return [{
        "id": x.id, "session_id": x.session_id, "user_id": x.user_id,
        "query": x.query, "route": x.route, "refused": x.refused,
        "refusal_reason": x.refusal_reason, "feedback": x.feedback,
        "feedback_type": x.feedback_type, "latency_ms": x.latency_ms,
        "citations": x.citations, "created_at": str(x.created_at),
    } for x in rows]


@router.get("/query-logs/{log_id}", dependencies=[Depends(require_admin)])
async def get_query_log(log_id: str, session: AsyncSession = Depends(get_async_session)):
    """诊断详情：路由、候选、过滤、重排、上下文与引用版本状态（不含原文）。"""
    from app.db.session import SyncSessionLocal
    from app.governance.lifecycle import citation_status

    log = await session.get(QueryLog, log_id)
    if log is None:
        raise HTTPException(404, "问答记录不存在")
    with SyncSessionLocal() as sync_session:
        citations = citation_status(sync_session, log.citations)
    return {
        "id": log.id, "session_id": log.session_id, "user_id": log.user_id,
        "kb_ids": log.kb_ids, "query": log.query, "route": log.route,
        "plan": log.plan, "retrieved_ids": log.retrieved_ids,
        "rerank_scores": log.rerank_scores, "answer": log.answer,
        "refused": log.refused, "refusal_reason": log.refusal_reason,
        "feedback": log.feedback, "feedback_type": log.feedback_type,
        "feedback_comment": log.feedback_comment,
        "trace": log.trace, "citations": citations,
        "latency_ms": log.latency_ms, "created_at": str(log.created_at),
    }


@router.get("/audit", dependencies=[Depends(require_admin)])
async def list_audit(action: str | None = None, target_id: str | None = None,
                     limit: int = 100, session: AsyncSession = Depends(get_async_session)):
    q = select(AuditLog).order_by(AuditLog.created_at.desc()).limit(min(limit, 500))
    if action:
        q = q.where(AuditLog.action == action)
    if target_id:
        q = q.where(AuditLog.target_id == target_id)
    rows = (await session.execute(q)).scalars().all()
    return [{"id": a.id, "action": a.action, "actor": a.actor_name,
             "target_type": a.target_type, "target_id": a.target_id,
             "detail": a.detail, "created_at": str(a.created_at)} for a in rows]


@router.post("/publish-due", dependencies=[Depends(require_admin)])
async def publish_due():
    """手动触发定时发布/失效扫描（等价于 Celery Beat 任务）。"""
    from app.db.session import SyncSessionLocal
    from app.governance.lifecycle import publish_due_versions

    def _run():
        with SyncSessionLocal() as session:
            return publish_due_versions(session)

    return await run_in_threadpool(_run)


@router.get("/stats", dependencies=[Depends(require_admin)])
async def governance_stats(days: int = 7, session: AsyncSession = Depends(get_async_session)):
    since = datetime.now(timezone.utc) - timedelta(days=max(1, min(days, 90)))

    doc_rows = (await session.execute(
        select(Document.publish_status, func.count()).group_by(Document.publish_status)
    )).all()
    ready_versions = (await session.execute(
        select(func.count()).select_from(DocumentVersion)
        .where(DocumentVersion.status == "ready")
    )).scalar_one()
    open_tickets = (await session.execute(
        select(func.count()).select_from(FeedbackTicket)
        .where(FeedbackTicket.status.in_(("pending", "processing", "revised", "verifying")))
    )).scalar_one()
    refusal_rows = (await session.execute(
        select(QueryLog.refusal_reason, func.count()).where(
            QueryLog.created_at >= since, QueryLog.refused.is_(True)
        ).group_by(QueryLog.refusal_reason)
    )).all()
    top_rows = (await session.execute(
        select(QueryLog.query, func.count().label("n")).where(
            QueryLog.created_at >= since, QueryLog.refused.is_(True)
        ).group_by(QueryLog.query).order_by(func.count().desc()).limit(10)
    )).all()

    return {
        "documents_by_publish_status": {s or "unknown": n for s, n in doc_rows},
        "versions_ready": ready_versions,
        "open_tickets": open_tickets,
        "refusals_by_reason": {r or "unknown": n for r, n in refusal_rows},
        "top_unanswered_queries": [{"query": q, "count": n} for q, n in top_rows],
    }
