"""反馈工单与转人工：问题—答案—引用版本—责任部门—处理状态。"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.session import get_async_session
from app.governance.lifecycle import audit
from app.models.entities import (
    ROLE_KNOWLEDGE_MANAGER,
    ROLE_REVIEWER,
    TICKET_CLOSED,
    TICKET_STATUSES,
    Document,
    FeedbackTicket,
    QueryLog,
)
from app.security.deps import get_current_user
from app.security.permissions import AuthUser

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/tickets", tags=["tickets"])


class TicketCreate(BaseModel):
    log_id: str | None = None
    query: str | None = None
    answer: str | None = None
    reason: str = "other"
    comment: str | None = None


class TicketUpdate(BaseModel):
    status: str | None = None
    assignee_id: str | None = None
    department: str | None = None
    resolution: str | None = None


def _ticket_dict(t: FeedbackTicket) -> dict:
    return {
        "id": t.id, "log_id": t.log_id, "session_id": t.session_id,
        "user_id": t.user_id, "query": t.query, "answer": t.answer,
        "reason": t.reason, "comment": t.comment, "cited_versions": t.cited_versions,
        "status": t.status, "department": t.department, "assignee_id": t.assignee_id,
        "resolution": t.resolution,
        "created_at": str(t.created_at) if t.created_at else None,
        "updated_at": str(t.updated_at) if t.updated_at else None,
        "closed_at": str(t.closed_at) if t.closed_at else None,
    }


def _can_handle(user: AuthUser, ticket: FeedbackTicket) -> bool:
    if user.is_admin:
        return True
    if ticket.assignee_id and ticket.assignee_id == user.id:
        return True
    return bool(
        user.role in (ROLE_KNOWLEDGE_MANAGER, ROLE_REVIEWER)
        and user.department and ticket.department == user.department
    )


async def _resolve_department(session: AsyncSession, log: QueryLog | None,
                              user: AuthUser) -> str | None:
    if log and log.citations:
        doc_ids = [c.get("doc_id") for c in log.citations if c.get("doc_id")]
        if doc_ids:
            dept = (await session.execute(
                select(Document.department).where(Document.id.in_(doc_ids),
                                                  Document.department.isnot(None)).limit(1)
            )).scalar_one_or_none()
            if dept:
                return dept
    return user.department or settings.feedback.default_department or None


async def create_ticket_from_log(session: AsyncSession, log: QueryLog, user: AuthUser,
                                 reason: str = "other", comment: str | None = None,
                                 request_handoff: bool = False) -> FeedbackTicket:
    """同一问答重复点踩/转人工时复用未关闭工单。"""
    existing = (await session.execute(
        select(FeedbackTicket).where(
            FeedbackTicket.log_id == log.id,
            FeedbackTicket.status.in_(("pending", "processing", "revised", "verifying")),
        ).limit(1)
    )).scalar_one_or_none()
    if existing is not None:
        if comment and not existing.comment:
            existing.comment = comment
            await session.commit()
        return existing

    ticket = FeedbackTicket(
        log_id=log.id,
        session_id=log.session_id,
        user_id=log.user_id or user.id,
        query=log.query,
        answer=log.answer,
        reason=reason,
        comment=comment or ("用户请求转人工" if request_handoff else None),
        cited_versions=log.citations or [],
        status="pending",
        department=await _resolve_department(session, log, user),
    )
    session.add(ticket)
    await session.flush()
    audit(session, user, "ticket_create", "ticket", ticket.id,
          {"reason": reason, "log_id": log.id, "department": ticket.department})
    await session.commit()
    await session.refresh(ticket)
    return ticket


@router.post("")
async def create_ticket(body: TicketCreate, user: AuthUser = Depends(get_current_user),
                        session: AsyncSession = Depends(get_async_session)):
    if body.log_id:
        log = await session.get(QueryLog, body.log_id)
        if log is None:
            raise HTTPException(404, "问答记录不存在")
        if log.user_id and user.id and log.user_id != user.id and not user.is_admin:
            raise HTTPException(403, "无权对该问答提交反馈")
        ticket = await create_ticket_from_log(
            session, log, user, body.reason, body.comment, request_handoff=True
        )
        return _ticket_dict(ticket)
    if not body.query:
        raise HTTPException(400, "query 与 log_id 至少提供一个")
    ticket = FeedbackTicket(
        user_id=user.id, query=body.query, answer=body.answer, reason=body.reason,
        comment=body.comment, status="pending",
        department=user.department or settings.feedback.default_department or None,
    )
    session.add(ticket)
    await session.flush()
    audit(session, user, "ticket_create", "ticket", ticket.id, {"reason": body.reason})
    await session.commit()
    await session.refresh(ticket)
    return _ticket_dict(ticket)


@router.get("")
async def list_tickets(status: str | None = None, department: str | None = None,
                       limit: int = 50, user: AuthUser = Depends(get_current_user),
                       session: AsyncSession = Depends(get_async_session)):
    q = select(FeedbackTicket).order_by(FeedbackTicket.created_at.desc()).limit(min(limit, 200))
    if status:
        q = q.where(FeedbackTicket.status == status)
    if department:
        q = q.where(FeedbackTicket.department == department)
    if not user.is_admin:
        if user.role in (ROLE_KNOWLEDGE_MANAGER, ROLE_REVIEWER):
            if user.department:
                q = q.where(or_(FeedbackTicket.department == user.department,
                                FeedbackTicket.assignee_id == user.id))
            else:
                q = q.where(FeedbackTicket.assignee_id == user.id)
        else:
            q = q.where(FeedbackTicket.user_id == user.id)
    rows = (await session.execute(q)).scalars().all()
    return [_ticket_dict(t) for t in rows]


@router.get("/stats")
async def ticket_stats(days: int = 30, user: AuthUser = Depends(get_current_user),
                       session: AsyncSession = Depends(get_async_session)):
    since = datetime.now(timezone.utc) - timedelta(days=max(1, min(days, 365)))
    dept = None if user.is_admin else user.department
    if not user.is_admin and user.role not in (ROLE_KNOWLEDGE_MANAGER, ROLE_REVIEWER):
        raise HTTPException(403, "仅维护/审核人员可查看统计")

    ticket_q = select(FeedbackTicket.status, func.count()).where(
        FeedbackTicket.created_at >= since
    )
    if dept:
        ticket_q = ticket_q.where(FeedbackTicket.department == dept)
    ticket_rows = (await session.execute(ticket_q.group_by(FeedbackTicket.status))).all()

    log_q = select(QueryLog.refusal_reason, func.count()).where(
        QueryLog.created_at >= since, QueryLog.refused.is_(True)
    )
    log_rows = (await session.execute(log_q.group_by(QueryLog.refusal_reason))).all()

    top_q = select(QueryLog.query, func.count().label("n")).where(
        QueryLog.created_at >= since, QueryLog.refused.is_(True)
    ).group_by(QueryLog.query).order_by(func.count().desc()).limit(10)
    top_rows = (await session.execute(top_q)).all()

    negative = (await session.execute(
        select(func.count()).select_from(QueryLog).where(
            QueryLog.created_at >= since, QueryLog.feedback == -1
        )
    )).scalar_one()

    return {
        "window_days": days,
        "tickets_by_status": {s or "unknown": n for s, n in ticket_rows},
        "refusals_by_reason": {r or "unknown": n for r, n in log_rows},
        "top_unanswered_queries": [{"query": q, "count": n} for q, n in top_rows],
        "negative_feedback": negative,
    }


@router.patch("/{ticket_id}")
async def update_ticket(ticket_id: str, body: TicketUpdate,
                        user: AuthUser = Depends(get_current_user),
                        session: AsyncSession = Depends(get_async_session)):
    ticket = await session.get(FeedbackTicket, ticket_id)
    if ticket is None:
        raise HTTPException(404, "工单不存在")
    if not _can_handle(user, ticket):
        raise HTTPException(403, "无权处理该工单")
    if body.status is not None:
        if body.status not in TICKET_STATUSES:
            raise HTTPException(422, f"status 只能是 {', '.join(TICKET_STATUSES)}")
        ticket.status = body.status
        ticket.closed_at = datetime.now(timezone.utc) if body.status == TICKET_CLOSED else None
    if body.assignee_id is not None:
        ticket.assignee_id = body.assignee_id or None
    if body.department is not None:
        ticket.department = body.department or None
    if body.resolution is not None:
        ticket.resolution = body.resolution
    audit(session, user, "ticket_update", "ticket", ticket.id,
          {"status": ticket.status, "resolution": ticket.resolution})
    await session.commit()
    await session.refresh(ticket)
    return _ticket_dict(ticket)
