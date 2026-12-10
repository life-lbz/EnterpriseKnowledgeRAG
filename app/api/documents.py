"""文档管理 API：上传（含治理信息）/ 状态 / 版本 / 审核发布 / 撤回 / 删除。"""
from __future__ import annotations

import logging
from datetime import date, datetime, timezone

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.session import get_async_session
from app.models.entities import (
    VISIBILITIES,
    AuditLog,
    Chunk,
    Document,
    DocumentVersion,
    IngestTask,
    KnowledgeBase,
)
from app.observability import get_request_id
from app.security.deps import get_current_user
from app.security.permissions import (
    AuthUser,
    can_access_document,
    can_manage_document,
    can_review_document,
    document_read_condition,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/documents", tags=["documents"])

ALLOWED_EXT = {".txt", ".md", ".pdf", ".docx", ".doc", ".html", ".htm", ".json", ".csv"}
ALLOWED_MIME = {
    "text/plain", "text/markdown", "text/x-markdown", "text/csv", "text/x-csv",
    "text/html", "application/json", "application/csv", "application/vnd.ms-excel",
    "application/pdf", "application/msword",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
}
# 文件头魔数（H3）：防止把 .exe 改名为 .txt 绕过扩展名校验
_MAGIC_BYTES = {
    ".pdf": (b"%PDF-",),
    ".docx": (b"PK\x03\x04",),
    ".doc": (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1",),
}
_TEXT_EXTS = {".txt", ".md", ".json", ".csv", ".html", ".htm"}


def _check_signature(ext: str, data: bytes) -> str | None:
    """按扩展名校验文件头/内容特征，返回错误信息（None 表示通过）。"""
    if ext in _MAGIC_BYTES:
        if not any(data.startswith(sig) for sig in _MAGIC_BYTES[ext]):
            return f"文件内容与扩展名 {ext} 不匹配（魔数校验失败）"
        return None
    if ext in (".html", ".htm"):
        head = data[:2048].lstrip().lower()
        if b"<html" not in head and b"<!doctype" not in head:
            return "HTML 文件缺少 <!doctype> 或 <html> 标记"
        return None
    if ext == ".json":
        head = data[:2048].lstrip()
        if not head.startswith((b"{", b"[")):
            return "JSON 文件必须以 { 或 [ 开头"
        return None
    if ext in _TEXT_EXTS:
        head = data[:4096]
        if b"\x00" in head:
            return "文本文件包含二进制内容（NUL 字节）"
        for enc in ("utf-8", "gbk"):
            try:
                head.decode(enc)
                return None
            except UnicodeDecodeError:
                continue
        return "文本文件不是有效的 UTF-8/GBK 编码"
    return None


# ---------- 治理字段解析 ----------

def _split_list(value: str | None) -> list[str]:
    if not value:
        return []
    return [x.strip() for x in value.replace("，", ",").split(",") if x.strip()]


def _parse_date(value: str | None, label: str) -> date | None:
    if not value or not value.strip():
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        raise HTTPException(400, f"{label} 格式应为 YYYY-MM-DD")


class ReviewRequest(BaseModel):
    decision: str          # approve | reject
    comment: str | None = None
    version: int | None = None


class PublishRequest(BaseModel):
    version: int | None = None
    force: bool = False
    comment: str | None = None


class WithdrawRequest(BaseModel):
    reason: str | None = None


class SubmitReviewRequest(BaseModel):
    version: int | None = None


async def _get_doc(session: AsyncSession, doc_id: str) -> Document:
    doc = await session.get(Document, doc_id)
    if doc is None:
        raise HTTPException(404, "文档不存在")
    return doc


def _require_view(user: AuthUser, doc: Document) -> None:
    if not can_access_document(user, doc):
        raise HTTPException(403, "无权查看该文档")


def _require_manage(user: AuthUser, doc: Document) -> None:
    if not can_manage_document(user, doc):
        raise HTTPException(403, "无权维护该文档")


def _require_review(user: AuthUser, doc: Document) -> None:
    if not can_review_document(user, doc):
        raise HTTPException(403, "无权审核该文档")


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...),
    kb_id: str = Form(...),
    doc_id: str | None = Form(None),
    version_policy: str = Form("replace"),
    title: str | None = Form(None),
    department: str | None = Form(None),
    audience: str | None = Form(None),
    visibility: str | None = Form(None),
    allowed_roles: str | None = Form(None),
    allowed_departments: str | None = Form(None),
    effective_from: str | None = Form(None),
    effective_to: str | None = Form(None),
    supersedes_doc_id: str | None = Form(None),
    user: AuthUser = Depends(get_current_user),
    session: AsyncSession = Depends(get_async_session),
):
    if not user.can_manage_knowledge:
        raise HTTPException(403, "仅知识维护人员或管理员可上传文档")

    # ① KB 存在校验
    if await session.get(KnowledgeBase, kb_id) is None:
        raise HTTPException(404, "知识库不存在")

    # ② 版本策略校验
    if version_policy not in ("replace", "coexist"):
        raise HTTPException(400, "version_policy 只能是 replace（覆盖式）或 coexist（并存式）")

    # ③ 已有文档：校验维护权限
    if doc_id:
        existing = await _get_doc(session, doc_id)
        if existing.kb_id != kb_id:
            raise HTTPException(400, "doc_id 不属于该知识库")
        _require_manage(user, existing)
    if supersedes_doc_id:
        superseded = await _get_doc(session, supersedes_doc_id)
        _require_manage(user, superseded)

    # ④ 治理字段
    vis = (visibility or settings.publish.default_visibility).strip()
    if vis not in VISIBILITIES:
        raise HTTPException(400, f"visibility 只能是 {', '.join(VISIBILITIES)}")
    dept = (department or "").strip() or user.department
    eff_from = _parse_date(effective_from, "effective_from")
    eff_to = _parse_date(effective_to, "effective_to")
    if eff_from and eff_to and eff_from > eff_to:
        raise HTTPException(400, "生效时间不能晚于失效时间")
    if vis == "restricted" and not (_split_list(allowed_roles) or _split_list(allowed_departments)):
        logger.warning("受限文档未配置允许角色/部门，发布前检查会阻断 doc_id=%s", doc_id)

    governance: dict = {
        "department": dept,
        "audience": (audience or "").strip() or None,
        "visibility": vis,
        "allowed_roles": _split_list(allowed_roles),
        "allowed_departments": _split_list(allowed_departments),
        "effective_from": eff_from.isoformat() if eff_from else None,
        "effective_to": eff_to.isoformat() if eff_to else None,
    }
    if user.id:
        governance["owner_id"] = user.id
    if supersedes_doc_id:
        governance["supersedes_doc_id"] = supersedes_doc_id

    # ⑤ 文件类型白名单（扩展名 + MIME）
    filename = file.filename or "unnamed.txt"
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXT:
        raise HTTPException(
            400, f"不支持的文件类型: {ext or '无扩展名'}。支持: {', '.join(sorted(ALLOWED_EXT))}"
        )
    mime = (file.content_type or "").split(";")[0].strip().lower()
    if mime and mime != "application/octet-stream" and mime not in ALLOWED_MIME:
        raise HTTPException(400, f"文件 MIME 类型不支持: {mime}")

    # ⑥ 文件大小 + 内容特征校验
    max_bytes = settings.ingest.upload_max_mb * 1024 * 1024
    data = await file.read()
    if len(data) > max_bytes:
        raise HTTPException(413, f"文件超过 {settings.ingest.upload_max_mb}MB 上限")
    if not data:
        raise HTTPException(400, "空文件")
    sig_error = _check_signature(ext, data)
    if sig_error:
        raise HTTPException(400, sig_error)

    # ⑦ 原文件落 MinIO（object key 回传给任务，保证 source_uri 与实际对象一致）
    import uuid

    from app.clients.minio_client import upload_bytes

    placeholder_doc = str(uuid.uuid4())
    object_key = f"kb/{kb_id}/doc/{placeholder_doc}/{filename}"
    upload_bytes(object_key, data, content_type=file.content_type or "application/octet-stream")

    # ⑧ 建 task 并投递
    task = IngestTask(status="pending", stage="pending")
    session.add(task)
    await session.commit()
    await session.refresh(task)

    from app.ingest.tasks import run_pipeline
    import base64

    # Celery 使用 JSON 序列化，bytes 无法直接入队；base64 包装后由任务解码
    payload = {"__b64__": base64.b64encode(data).decode("ascii")}
    run_pipeline.apply_async(
        args=[task.id, payload, filename, kb_id, doc_id, None, version_policy,
              governance, user.id, object_key, title],
        queue="high_priority",
        headers={"request_id": get_request_id()},
    )
    return {"task_id": task.id, "doc_id_hint": placeholder_doc,
            "version_policy": version_policy, "governance": governance,
            "title_hint": (title or filename.rsplit(".", 1)[0])}


@router.get("")
async def list_documents(kb_id: str, page: int = 1, size: int = 20,
                         user: AuthUser = Depends(get_current_user),
                         session: AsyncSession = Depends(get_async_session)):
    q = (select(Document)
         .where(Document.kb_id == kb_id, document_read_condition(user))
         .order_by(Document.updated_at.desc())
         .offset((page - 1) * size).limit(size))
    rows = (await session.execute(q)).scalars().all()
    out = []
    for d in rows:
        versions = (await session.execute(
            select(DocumentVersion).where(DocumentVersion.doc_id == d.id)
            .order_by(DocumentVersion.version)
        )).scalars().all()
        active = next((v for v in versions if v.status == "active"), None)
        out.append({
            "id": d.id, "title": d.title, "doc_type": d.doc_type,
            "current_version": d.current_version, "status": d.status,
            "version_policy": d.version_policy,
            "chunk_count": active.chunk_count if active else None,
            "versions": [{"version": v.version, "status": v.status,
                          "chunk_count": v.chunk_count, "created_at": str(v.created_at),
                          "reviewed_at": str(v.reviewed_at) if v.reviewed_at else None}
                         for v in versions],
            "publish_status": d.publish_status,
            "department": d.department,
            "audience": d.audience,
            "visibility": d.visibility,
            "allowed_roles": d.allowed_roles,
            "allowed_departments": d.allowed_departments,
            "effective_from": str(d.effective_from) if d.effective_from else None,
            "effective_to": str(d.effective_to) if d.effective_to else None,
            "owner_id": d.owner_id,
            "can_manage": can_manage_document(user, d),
            "can_review": can_review_document(user, d),
            "updated_at": str(d.updated_at),
        })
    return out


@router.get("/{doc_id}/status")
async def document_status(doc_id: str, user: AuthUser = Depends(get_current_user),
                          session: AsyncSession = Depends(get_async_session)):
    """入库任务状态：{status, stage, progress}。doc_id 可传文档 id 或上传返回的 task_id。"""
    from sqlalchemy import or_

    task = (await session.execute(
        select(IngestTask).where(or_(IngestTask.doc_id == doc_id, IngestTask.id == doc_id))
        .order_by(IngestTask.created_at.desc()).limit(1)
    )).scalar_one_or_none()
    if task is None:
        doc = await _get_doc(session, doc_id)
        _require_view(user, doc)
        return {"status": doc.status, "stage": "done", "progress": 100,
                "publish_status": doc.publish_status}
    if task.doc_id:
        doc = await session.get(Document, task.doc_id)
        if doc is not None:
            _require_view(user, doc)
    stage_order = ["pending", "parsing", "splitting", "enhancing", "embedding", "writing", "done"]
    progress = int(stage_order.index(task.stage or "pending") / (len(stage_order) - 1) * 100) if task.status != "failed" else 0
    return {"status": task.status, "stage": task.stage, "progress": progress, "error": task.error}


@router.get("/{doc_id}/versions")
async def list_versions(doc_id: str, user: AuthUser = Depends(get_current_user),
                        session: AsyncSession = Depends(get_async_session)):
    doc = await _get_doc(session, doc_id)
    _require_view(user, doc)
    rows = (await session.execute(
        select(DocumentVersion).where(DocumentVersion.doc_id == doc_id)
        .order_by(DocumentVersion.version)
    )).scalars().all()
    return [{"version": v.version, "status": v.status, "chunk_count": v.chunk_count,
             "created_at": str(v.created_at),
             "reviewed_at": str(v.reviewed_at) if v.reviewed_at else None,
             "published_at": str(v.published_at) if v.published_at else None,
             "review_comment": v.review_comment} for v in rows]


@router.post("/{doc_id}/versions/{version_no}/rollback")
async def rollback(doc_id: str, version_no: int, user: AuthUser = Depends(get_current_user),
                   session: AsyncSession = Depends(get_async_session)):
    from app.db.session import SyncSessionLocal
    from app.ingest.version import rollback_to_version, sync_version_vectors

    doc = await _get_doc(session, doc_id)
    _require_manage(user, doc)

    with SyncSessionLocal() as sync_session:
        doc = sync_session.get(Document, doc_id)
        pending = sync_session.execute(
            select(DocumentVersion).where(
                DocumentVersion.doc_id == doc_id,
                DocumentVersion.status == "ready",
            )
        ).scalars().all()
        if pending:
            raise HTTPException(409, "存在待审核版本，请先审核或驳回后再回滚")
        if not rollback_to_version(sync_session, doc, version_no):
            raise HTTPException(400, "回滚失败: 版本不存在或已过清理窗口")
        doc.publish_status = "published"
        doc.status = "active"
        doc.published_at = datetime.now(timezone.utc)
        sync_session.commit()
        vector_stats = sync_version_vectors(sync_session, doc, version_no)
        from app.governance.lifecycle import audit

        audit(sync_session, user, "rollback", "document", doc_id, {"version": version_no})
        sync_session.commit()

    return {"status": "ok", "current_version": version_no, "vector_sync": vector_stats}


@router.post("/{doc_id}/submit-review")
async def submit_review(doc_id: str, body: SubmitReviewRequest | None = None,
                        user: AuthUser = Depends(get_current_user),
                        session: AsyncSession = Depends(get_async_session)):
    """知识维护人员提交审核（入库完成后默认已是待审核，可指定版本重新提交）。"""
    doc = await _get_doc(session, doc_id)
    _require_manage(user, doc)
    from app.db.session import SyncSessionLocal
    from app.models.entities import PUBLISH_PENDING
    from app.governance.lifecycle import audit
    from sqlalchemy import func

    with SyncSessionLocal() as s:
        d = s.get(Document, doc_id)
        versions = s.execute(
            select(DocumentVersion).where(DocumentVersion.doc_id == doc_id)
            .order_by(DocumentVersion.version.desc())
        ).scalars().all()
        target = None
        if body and body.version:
            target = next((v for v in versions if v.version == body.version), None)
        else:
            target = next((v for v in versions if v.status in ("ready", "processing")), None)
        if target is None:
            raise HTTPException(400, "没有可提交审核的版本")
        target.status = "ready"
        active_others = s.execute(
            select(func.count()).select_from(DocumentVersion).where(
                DocumentVersion.doc_id == doc_id,
                DocumentVersion.status == "active",
                DocumentVersion.id != target.id,
            )
        ).scalar_one()
        if not active_others:
            d.publish_status = PUBLISH_PENDING
            d.status = "pending_review"
        audit(s, user, "submit_review", "document", doc_id, {"version": target.version})
        s.commit()
        version_no = target.version
    return {"status": "pending_review", "version": version_no}


@router.post("/{doc_id}/review")
async def review_document(doc_id: str, body: ReviewRequest,
                          user: AuthUser = Depends(get_current_user),
                          session: AsyncSession = Depends(get_async_session)):
    """部门审核：approve 通过后若已到生效日则直接发布；reject 退回维护人员。"""
    if body.decision not in ("approve", "reject"):
        raise HTTPException(422, "decision 只能是 approve | reject")
    doc = await _get_doc(session, doc_id)
    _require_review(user, doc)
    from app.db.session import SyncSessionLocal
    from app.governance import lifecycle

    with SyncSessionLocal() as s:
        d = s.get(Document, doc_id)
        target = _find_version(s, doc_id, body.version, ("ready", "processing"))
        if target is None:
            raise HTTPException(400, "没有待审核版本")
        result = None
        if body.decision == "approve":
            lifecycle.approve_version(s, d, target, user, body.comment)
            result = lifecycle.publish_version(s, d, target, user, comment=body.comment)
        else:
            lifecycle.reject_version(s, d, target, user, body.comment)
        s.commit()
        version_no = target.version
    return {"status": body.decision, "version": version_no, "publish": result}


@router.post("/{doc_id}/publish")
async def publish_document(doc_id: str, body: PublishRequest | None = None,
                           user: AuthUser = Depends(get_current_user),
                           session: AsyncSession = Depends(get_async_session)):
    doc = await _get_doc(session, doc_id)
    _require_manage(user, doc)
    from app.db.session import SyncSessionLocal
    from app.governance import lifecycle

    body = body or PublishRequest()
    with SyncSessionLocal() as s:
        d = s.get(Document, doc_id)
        target = _find_version(s, doc_id, body.version, ("ready", "active"))
        if target is None:
            raise HTTPException(400, "没有可发布的版本")
        result = lifecycle.publish_version(s, d, target, user, force=body.force,
                                           comment=body.comment)
        s.commit()
    if result.get("status") == "blocked":
        raise HTTPException(409, {"message": "发布前检查未通过", "issues": result["issues"]})
    return result


@router.get("/{doc_id}/publish-check")
async def publish_check(doc_id: str, user: AuthUser = Depends(get_current_user),
                        session: AsyncSession = Depends(get_async_session)):
    doc = await _get_doc(session, doc_id)
    _require_review(user, doc)
    from app.db.session import SyncSessionLocal
    from app.governance.lifecycle import validate_publish

    with SyncSessionLocal() as s:
        d = s.get(Document, doc_id)
        target = _find_version(s, doc_id, None, ("ready", "processing", "active"))
        if target is None:
            return {"ok": False, "issues": ["没有可发布的版本"], "version": None}
        issues = validate_publish(s, d, target)
        return {"ok": not issues, "issues": issues, "version": target.version,
                "publish_status": d.publish_status}


@router.post("/{doc_id}/withdraw")
async def withdraw_document(doc_id: str, body: WithdrawRequest | None = None,
                            user: AuthUser = Depends(get_current_user),
                            session: AsyncSession = Depends(get_async_session)):
    doc = await _get_doc(session, doc_id)
    _require_manage(user, doc)
    from app.db.session import SyncSessionLocal
    from app.governance.lifecycle import withdraw_document as do_withdraw

    with SyncSessionLocal() as s:
        d = s.get(Document, doc_id)
        do_withdraw(s, d, user, (body.reason if body else None))
        s.commit()
    return {"status": "withdrawn"}


@router.get("/{doc_id}/audit")
async def document_audit(doc_id: str, user: AuthUser = Depends(get_current_user),
                         session: AsyncSession = Depends(get_async_session)):
    doc = await _get_doc(session, doc_id)
    _require_view(user, doc)
    if not (user.is_admin or can_review_document(user, doc) or can_manage_document(user, doc)):
        raise HTTPException(403, "无权查看审计记录")
    rows = (await session.execute(
        select(AuditLog).where(AuditLog.target_type == "document", AuditLog.target_id == doc_id)
        .order_by(AuditLog.created_at.desc()).limit(200)
    )).scalars().all()
    return [{"action": a.action, "actor": a.actor_name, "detail": a.detail,
             "created_at": str(a.created_at)} for a in rows]


def _find_version(session, doc_id: str, version_no: int | None,
                  allowed_statuses: tuple[str, ...]) -> DocumentVersion | None:
    q = select(DocumentVersion).where(DocumentVersion.doc_id == doc_id)
    if version_no is not None:
        q = q.where(DocumentVersion.version == version_no)
    rows = session.execute(q.order_by(DocumentVersion.version.desc())).scalars().all()
    return next((v for v in rows if v.status in allowed_statuses), None)


@router.patch("/{doc_id}")
async def update_policy(doc_id: str, version_policy: str = Form(...),
                        user: AuthUser = Depends(get_current_user),
                        session: AsyncSession = Depends(get_async_session)):
    if version_policy not in ("replace", "coexist"):
        raise HTTPException(422, "version_policy 只能为 replace|coexist")
    doc = await _get_doc(session, doc_id)
    _require_manage(user, doc)
    doc.version_policy = version_policy
    await session.commit()
    return {"status": "ok", "version_policy": version_policy}


@router.delete("/{doc_id}")
async def delete_document(doc_id: str, user: AuthUser = Depends(get_current_user),
                          session: AsyncSession = Depends(get_async_session)):
    from app.ingest.tasks import delete_document_task

    doc = await _get_doc(session, doc_id)
    _require_manage(user, doc)

    # 入库进行中拒绝删除：避免删除与写入并发导致外键冲突/孤儿数据
    running = (await session.execute(
        select(IngestTask).where(
            IngestTask.doc_id == doc_id,
            IngestTask.status.in_(("pending", "running")),
        ).limit(1)
    )).scalar_one_or_none()
    if running is not None:
        raise HTTPException(409, "文档正在入库，请等待入库完成后再删除")

    # 先阻止检索（searchable=false），再异步清理各存储
    await session.execute(
        update(Chunk).where(Chunk.doc_id == doc_id).values(searchable=False)
    )
    doc.status = "deleting"
    doc.publish_status = "withdrawn"
    await session.commit()
    delete_document_task.apply_async(
        args=[doc_id], queue="high_priority",
        headers={"request_id": get_request_id()},
    )
    return {"status": "deleting"}
