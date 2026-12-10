"""知识生命周期：索引就绪 → 审核 → 发布/定时生效 → 失效/撤回。

关键约束：
  - 入库完成只代表“索引就绪”，不等于员工可用；发布需审核 + 生效条件 + 索引就绪。
  - 新版本发布前，旧 active 版本保持可用（更新失败不影响旧口径）。
  - 撤回/失效先阻止检索（searchable=false），清理可异步重试，避免先删数据。
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import date, datetime, timezone

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import settings
from app.models.entities import (
    PUBLISH_EXPIRED,
    PUBLISH_PENDING,
    PUBLISH_PUBLISHED,
    PUBLISH_REJECTED,
    PUBLISH_SCHEDULED,
    PUBLISH_WITHDRAWN,
    VERSION_ACTIVE,
    VERSION_READY,
    VERSION_REJECTED,
    AuditLog,
    Chunk,
    Document,
    DocumentVersion,
)
from app.security.permissions import AuthUser

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def config_digest() -> str:
    """发布记录关联的检索/路由/提示词配置版本指纹（变更后可追溯到发布批次）。"""
    payload = {
        "per_channel_top_k": settings.retrieve.per_channel_top_k,
        "fusion": settings.retrieve.fusion.model_dump(),
        "rerank": settings.retrieve.rerank.model_dump(),
        "relevance": settings.retrieve.relevance.model_dump(),
        "router": settings.router.model_dump(),
        "prompt_version": "v3-evidence-guard",
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def audit(session: Session, actor: AuthUser | None, action: str,
          target_type: str, target_id: str | None, detail: dict | None = None) -> None:
    session.add(AuditLog(
        actor_id=actor.id if actor else None,
        actor_name=actor.display_name or actor.username if actor else "system",
        action=action,
        target_type=target_type,
        target_id=target_id,
        detail=detail or {},
    ))


def _set_searchable(session: Session, version_id: str, value: bool) -> None:
    for c in session.execute(select(Chunk).where(Chunk.version_id == version_id)).scalars():
        c.searchable = value


def _set_doc_searchable(session: Session, doc_id: str, value: bool) -> None:
    for v in session.execute(
        select(DocumentVersion).where(DocumentVersion.doc_id == doc_id)
    ).scalars():
        _set_searchable(session, v.id, value)


def _has_other_active(session: Session, doc_id: str, exclude_version_id: str | None = None) -> bool:
    q = select(func.count()).select_from(DocumentVersion).where(
        DocumentVersion.doc_id == doc_id,
        DocumentVersion.status == VERSION_ACTIVE,
    )
    if exclude_version_id:
        q = q.where(DocumentVersion.id != exclude_version_id)
    return session.execute(q).scalar_one() > 0


def mark_version_ready(session: Session, doc: Document, version: DocumentVersion,
                       chunk_count: int) -> None:
    """入库完成：版本置 ready。

    若旧版本仍在生效（replace 更新场景），保持文档 published，避免审核期间旧制度消失；
    仅当文档当前没有可用版本时才进入待审核状态。
    """
    version.status = VERSION_READY
    version.chunk_count = chunk_count
    # 显式提交过生效日期时以版本为准（None 表示不限期）；旧调用方未提供时继承文档日期
    if not (version.meta or {}).get("governance_dates"):
        if version.effective_from is None:
            version.effective_from = doc.effective_from
        if version.effective_to is None:
            version.effective_to = doc.effective_to
    if doc.publish_status == PUBLISH_PUBLISHED and _has_other_active(session, doc.id, version.id):
        logger.info("文档 %s 新版本 v%s 待审核，旧版本继续生效", doc.id, version.version)
    else:
        doc.publish_status = PUBLISH_PENDING
        doc.status = "pending_review"
    audit(session, None, "ingest_ready", "document", doc.id,
          {"version": version.version, "chunk_count": chunk_count})


def validate_publish(session: Session, doc: Document, version: DocumentVersion) -> list[str]:
    """发布前检查清单；返回问题列表（空 = 可发布）。"""
    issues: list[str] = []
    if version.status in (VERSION_REJECTED, "archived", "superseded"):
        issues.append(f"版本状态为 {version.status}，不可发布")
    if version.status == VERSION_ACTIVE and doc.current_version == version.version:
        issues.append("该版本已是当前生效版本")
    if version.reviewed_at is None:
        issues.append("尚未完成审核")
    chunk_total = version.chunk_count or 0
    if settings.publish.check_index_ready:
        chunk_total = session.execute(
            select(func.count()).select_from(Chunk).where(Chunk.version_id == version.id)
        ).scalar_one()
        if chunk_total <= 0:
            issues.append("索引未就绪（版本无切片）")
    else:
        if chunk_total <= 0:
            issues.append("版本切片数为 0")
    eff_from = version.effective_from if version.effective_from is not None else doc.effective_from
    eff_to = version.effective_to if version.effective_to is not None else doc.effective_to
    if eff_from and eff_to and eff_from > eff_to:
        issues.append("生效时间晚于失效时间")
    if doc.visibility == "department" and not doc.department:
        issues.append("部门可见文档必须填写责任部门")
    if doc.visibility == "restricted" and not (doc.allowed_roles or doc.allowed_departments):
        issues.append("受限文档必须配置允许角色或允许部门")
    return issues


def approve_version(session: Session, doc: Document, version: DocumentVersion,
                    reviewer: AuthUser, comment: str | None = None) -> None:
    version.reviewed_by = reviewer.id
    version.reviewed_at = _now()
    version.review_comment = comment
    doc.review_comment = comment
    keep_old = doc.publish_status == PUBLISH_PUBLISHED and _has_other_active(session, doc.id, version.id)
    if keep_old:
        # 旧版本继续生效，新版本等生效日由定时任务切换
        if version.effective_from and version.effective_from > date.today():
            doc.review_comment = comment
    elif version.effective_from and version.effective_from > date.today():
        doc.publish_status = PUBLISH_SCHEDULED
        doc.status = "scheduled"
    else:
        doc.publish_status = PUBLISH_PENDING  # 审核通过，等待发布动作
    audit(session, reviewer, "review_approve", "document", doc.id,
          {"version": version.version, "comment": comment})


def reject_version(session: Session, doc: Document, version: DocumentVersion,
                   reviewer: AuthUser, comment: str | None = None) -> None:
    version.status = VERSION_REJECTED
    version.reviewed_by = reviewer.id
    version.reviewed_at = _now()
    version.review_comment = comment
    if not (doc.publish_status == PUBLISH_PUBLISHED and _has_other_active(session, doc.id, version.id)):
        doc.publish_status = PUBLISH_REJECTED
        doc.status = "rejected"
    doc.review_comment = comment
    audit(session, reviewer, "review_reject", "document", doc.id,
          {"version": version.version, "comment": comment})


def publish_version(session: Session, doc: Document, version: DocumentVersion,
                    actor: AuthUser, force: bool = False,
                    comment: str | None = None) -> dict:
    """执行发布。未到生效时间则置 scheduled，由定时任务在生效日切换。"""
    from app.ingest.version import promote_version

    if force:
        if version.reviewed_at is None:
            version.reviewed_by = actor.id
            version.reviewed_at = _now()
            version.review_comment = comment or "管理员强制发布"
    issues = validate_publish(session, doc, version)
    if issues:
        return {"status": "blocked", "issues": issues}

    eff_from = version.effective_from if version.effective_from is not None else doc.effective_from
    if eff_from and eff_from > date.today():
        keep_old = doc.publish_status == PUBLISH_PUBLISHED and _has_other_active(
            session, doc.id, version.id
        )
        if not keep_old:
            # 首次发布：到生效日前不可检索
            doc.publish_status = PUBLISH_SCHEDULED
            doc.status = "scheduled"
        audit(session, actor, "publish_scheduled", "document", doc.id,
              {"version": version.version, "effective_from": str(eff_from),
               "old_version_still_active": keep_old,
               "config_digest": config_digest()})
        return {"status": "scheduled", "effective_from": str(eff_from),
                "old_version_still_active": keep_old}

    chunk_count = version.chunk_count or session.execute(
        select(func.count()).select_from(Chunk).where(Chunk.version_id == version.id)
    ).scalar_one()
    promote_version(session, doc, version, chunk_count)
    version.published_at = _now()
    doc.publish_status = PUBLISH_PUBLISHED
    doc.status = "active"
    doc.published_at = _now()
    doc.current_version = version.version
    # 当前生效版本的日期镜像到文档；检索只按文档日期判断当前版本时效
    doc.effective_from = version.effective_from
    doc.effective_to = version.effective_to

    # 替代关系：新制度生效后，旧制度停止检索但保留审计
    if doc.supersedes_doc_id:
        old = session.get(Document, doc.supersedes_doc_id)
        if old is not None and old.id != doc.id:
            old.publish_status = PUBLISH_EXPIRED
            old.status = "expired"
            old.superseded_by_doc_id = doc.id
            _set_doc_searchable(session, old.id, False)
            audit(session, actor, "superseded", "document", old.id, {"by": doc.id})

    audit(session, actor, "publish", "document", doc.id,
          {"version": version.version, "chunk_count": chunk_count,
           "effective_from": str(doc.effective_from) if doc.effective_from else None,
           "effective_to": str(doc.effective_to) if doc.effective_to else None,
           "config_digest": config_digest()})
    return {"status": "published", "version": version.version, "chunk_count": chunk_count}


def withdraw_document(session: Session, doc: Document, actor: AuthUser,
                      reason: str | None = None) -> None:
    """撤回/下架：先阻止检索，再等待人工或定时清理。"""
    _set_doc_searchable(session, doc.id, False)
    doc.publish_status = PUBLISH_WITHDRAWN
    doc.status = "withdrawn"
    doc.review_comment = reason
    audit(session, actor, "withdraw", "document", doc.id, {"reason": reason})


def expire_document(session: Session, doc: Document, reason: str = "已过失效时间") -> None:
    _set_doc_searchable(session, doc.id, False)
    doc.publish_status = PUBLISH_EXPIRED
    doc.status = "expired"
    audit(session, None, "expire", "document", doc.id, {"reason": reason})


def publish_due_versions(session: Session) -> dict:
    """定时任务：生效日到达的 scheduled 文档发布；过失效日的 published 文档失效。"""
    today = date.today()
    published, expired, blocked = 0, 0, []

    # 既覆盖“首次发布到生效日”，也覆盖“旧版仍在发、新版已审核等到生效日”的切换
    due = session.execute(
        select(Document).where(
            Document.publish_status.in_((PUBLISH_SCHEDULED, PUBLISH_PUBLISHED)),
            (Document.effective_from.is_(None)) | (Document.effective_from <= today),
        )
    ).scalars().all()
    for doc in due:
        version = session.execute(
            select(DocumentVersion).where(
                DocumentVersion.doc_id == doc.id,
                DocumentVersion.status == VERSION_READY,
                DocumentVersion.reviewed_at.isnot(None),
            ).order_by(DocumentVersion.version.desc()).limit(1)
        ).scalar_one_or_none()
        if version is None:
            if doc.publish_status == PUBLISH_SCHEDULED:
                blocked.append({"doc_id": doc.id, "reason": "无已审核的待发布版本"})
            continue
        if version.effective_from and version.effective_from > today:
            continue
        actor = AuthUser(id=None, username="system", display_name="系统定时任务", role="admin")
        result = publish_version(session, doc, version, actor)
        if result.get("status") == "published":
            published += 1
        else:
            blocked.append({"doc_id": doc.id, "issues": result.get("issues")})

    expired_docs = session.execute(
        select(Document).where(
            Document.publish_status == PUBLISH_PUBLISHED,
            Document.effective_to.isnot(None),
            Document.effective_to < today,
        )
    ).scalars().all()
    for doc in expired_docs:
        expire_document(session, doc)
        expired += 1

    session.commit()
    return {"published": published, "expired": expired, "blocked": blocked}


def citation_status(session: Session, citations: list[dict] | None) -> list[dict]:
    """比较历史引用版本与当前版本：用于“制度已更新”提示。"""
    out: list[dict] = []
    for c in citations or []:
        doc_id = c.get("doc_id")
        cited_version = c.get("version")
        item = {"chunk_id": c.get("chunk_id"), "doc_id": doc_id,
                "doc_title": c.get("doc_title"), "cited_version": cited_version,
                "current_version": None, "publish_status": None, "outdated": False,
                "reason": None}
        if not doc_id:
            out.append(item)
            continue
        doc = session.get(Document, doc_id)
        if doc is None:
            item.update(reason="文档已删除", outdated=True)
            out.append(item)
            continue
        item["current_version"] = doc.current_version
        item["publish_status"] = doc.publish_status
        if doc.publish_status != PUBLISH_PUBLISHED:
            item.update(reason=f"文档状态为 {doc.publish_status}", outdated=True)
        elif cited_version is not None and cited_version != doc.current_version:
            item.update(reason="引用版本已被新版本替代", outdated=True)
        out.append(item)
    return out
