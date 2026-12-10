"""企业术语表 API：简称/同义表达 → 正式名称，供检索改写。"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_async_session
from app.governance.lifecycle import audit
from app.models.entities import ROLE_ADMIN, Term
from app.security.deps import get_current_user, require_knowledge_manager
from app.security.permissions import AuthUser

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/terms", tags=["terms"])


class TermCreate(BaseModel):
    term: str
    canonical: str
    synonyms: list[str] = []
    department: str | None = None
    enabled: bool = True


class TermUpdate(BaseModel):
    canonical: str | None = None
    synonyms: list[str] | None = None
    department: str | None = None
    enabled: bool | None = None


def _term_dict(t: Term) -> dict:
    return {"id": t.id, "term": t.term, "canonical": t.canonical,
            "synonyms": t.synonyms, "department": t.department, "enabled": t.enabled,
            "created_at": str(t.created_at) if t.created_at else None}


def _guard_department(user: AuthUser, department: str | None) -> str | None:
    if user.role == ROLE_ADMIN:
        return department or None
    dept = (department or "").strip() or user.department
    if not dept:
        raise HTTPException(400, "维护人员必须指定术语所属部门")
    if dept != user.department:
        raise HTTPException(403, "只能维护本部门术语")
    return dept


@router.get("")
async def list_terms(department: str | None = None, include_disabled: bool = False,
                     user: AuthUser = Depends(get_current_user),
                     session: AsyncSession = Depends(get_async_session)):
    q = select(Term).order_by(Term.term)
    if department:
        q = q.where(Term.department == department)
    if user.role != ROLE_ADMIN:
        q = q.where(or_(Term.department.is_(None), Term.department == user.department))
    if not include_disabled:
        q = q.where(Term.enabled.is_(True))
    rows = (await session.execute(q)).scalars().all()
    return [_term_dict(t) for t in rows]


@router.post("", dependencies=[Depends(require_knowledge_manager)])
async def create_term(body: TermCreate, user: AuthUser = Depends(get_current_user),
                      session: AsyncSession = Depends(get_async_session)):
    term = body.term.strip()
    canonical = body.canonical.strip()
    if not term or not canonical:
        raise HTTPException(400, "term 与 canonical 不能为空")
    dept = _guard_department(user, body.department)
    row = Term(term=term, canonical=canonical,
               synonyms=[s.strip() for s in body.synonyms if s.strip()],
               department=dept, enabled=body.enabled, created_by=user.id)
    session.add(row)
    try:
        await session.flush()
    except IntegrityError:
        await session.rollback()
        raise HTTPException(409, "该部门下已存在同名术语")
    audit(session, user, "term_create", "term", row.id,
          {"term": term, "canonical": canonical, "department": dept})
    await session.commit()
    await session.refresh(row)
    return _term_dict(row)


@router.patch("/{term_id}", dependencies=[Depends(require_knowledge_manager)])
async def update_term(term_id: str, body: TermUpdate, user: AuthUser = Depends(get_current_user),
                      session: AsyncSession = Depends(get_async_session)):
    row = await session.get(Term, term_id)
    if row is None:
        raise HTTPException(404, "术语不存在")
    if user.role != ROLE_ADMIN and row.department != user.department:
        raise HTTPException(403, "只能维护本部门术语")
    if body.canonical is not None:
        if not body.canonical.strip():
            raise HTTPException(400, "canonical 不能为空")
        row.canonical = body.canonical.strip()
    if body.synonyms is not None:
        row.synonyms = [s.strip() for s in body.synonyms if s.strip()]
    if body.department is not None:
        row.department = _guard_department(user, body.department)
    if body.enabled is not None:
        row.enabled = body.enabled
    audit(session, user, "term_update", "term", row.id, {"canonical": row.canonical})
    await session.commit()
    await session.refresh(row)
    return _term_dict(row)


@router.delete("/{term_id}", dependencies=[Depends(require_knowledge_manager)])
async def delete_term(term_id: str, user: AuthUser = Depends(get_current_user),
                      session: AsyncSession = Depends(get_async_session)):
    row = await session.get(Term, term_id)
    if row is None:
        raise HTTPException(404, "术语不存在")
    if user.role != ROLE_ADMIN and row.department != user.department:
        raise HTTPException(403, "只能维护本部门术语")
    audit(session, user, "term_delete", "term", row.id, {"term": row.term})
    await session.delete(row)
    await session.commit()
    return {"status": "ok"}
