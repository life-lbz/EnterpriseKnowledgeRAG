"""PostgreSQL ORM 模型，依据《RAG系统方案设计文档.md》§4.1 与《企业知识库优化方案》。"""
from __future__ import annotations

import uuid
from datetime import date, datetime

from sqlalchemy import (
    ARRAY,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def gen_uuid() -> str:
    return str(uuid.uuid4())


# ---------- 角色 / 状态常量（服务端校验与前端展示共用取值） ----------

ROLE_ADMIN = "admin"                    # 平台管理员
ROLE_KNOWLEDGE_MANAGER = "knowledge_manager"  # 知识维护人员
ROLE_REVIEWER = "reviewer"              # 部门审核人员
ROLE_EMPLOYEE = "employee"              # 普通员工
ROLES = (ROLE_ADMIN, ROLE_KNOWLEDGE_MANAGER, ROLE_REVIEWER, ROLE_EMPLOYEE)

# 文档发布状态：技术入库完成不等于允许员工使用
PUBLISH_DRAFT = "draft"                # 草稿（未提交/审核未通过）
PUBLISH_PENDING = "pending_review"     # 待审核
PUBLISH_SCHEDULED = "scheduled"        # 已审核、未到生效时间
PUBLISH_PUBLISHED = "published"        # 已发布可检索
PUBLISH_REJECTED = "rejected"          # 审核驳回
PUBLISH_EXPIRED = "expired"            # 已失效
PUBLISH_WITHDRAWN = "withdrawn"        # 已撤回
PUBLISH_STATUSES = (
    PUBLISH_DRAFT, PUBLISH_PENDING, PUBLISH_SCHEDULED,
    PUBLISH_PUBLISHED, PUBLISH_REJECTED, PUBLISH_EXPIRED, PUBLISH_WITHDRAWN,
)

VISIBILITY_PUBLIC = "public"          # 全员可见
VISIBILITY_DEPARTMENT = "department"  # 本部门可见
VISIBILITY_RESTRICTED = "restricted"  # 指定角色/部门/维护人可见
VISIBILITIES = (VISIBILITY_PUBLIC, VISIBILITY_DEPARTMENT, VISIBILITY_RESTRICTED)

# 版本状态：processing → ready（索引就绪待审核）→ active（已发布）→ archived（替换清理）
# 审核驳回 → rejected；coexist 策略下旧版本 → superseded（仍可检索）
VERSION_PROCESSING = "processing"
VERSION_READY = "ready"
VERSION_ACTIVE = "active"
VERSION_REJECTED = "rejected"
VERSION_ARCHIVED = "archived"
VERSION_SUPERSEDED = "superseded"
VERSION_STATUSES = (
    VERSION_PROCESSING, VERSION_READY, VERSION_ACTIVE,
    VERSION_REJECTED, VERSION_ARCHIVED, VERSION_SUPERSEDED,
)

# 反馈工单状态
TICKET_PENDING = "pending"        # 待受理
TICKET_PROCESSING = "processing"  # 已受理处理中
TICKET_REVISED = "revised"        # 知识已修订
TICKET_VERIFYING = "verifying"    # 待验证
TICKET_CLOSED = "closed"          # 已关闭
TICKET_REJECTED = "rejected"      # 不予处理
TICKET_STATUSES = (
    TICKET_PENDING, TICKET_PROCESSING, TICKET_REVISED,
    TICKET_VERIFYING, TICKET_CLOSED, TICKET_REJECTED,
)

FEEDBACK_REASONS = ("no_answer", "wrong_answer", "outdated", "permission", "unclear", "other")


class Base(DeclarativeBase):
    """ORM 基类。

    命名约定：凡 ORM 属性叫 `meta` 的模型（documents / document_versions / chunks），
    数据库列名都是 `metadata`——因为 `metadata` 是 DeclarativeBase 的保留属性，
    无法直接作为字段名。写 ORM 查询用 `.meta`，写原生 SQL 用 `metadata`。
    """


class User(Base):
    """内部账号（试点期不接企业统一登录）。密码仅存 PBKDF2 哈希。"""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(128), default="")
    password_hash: Mapped[str] = mapped_column(String(256), default="")
    role: Mapped[str] = mapped_column(String(32), default=ROLE_EMPLOYEE, index=True)
    department: Mapped[str | None] = mapped_column(String(64), index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class KnowledgeBase(Base):
    __tablename__ = "knowledge_bases"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    retrieval_config: Mapped[dict] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Document(Base):
    """逻辑文档（稳定标识，不含版本信息）。"""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    kb_id: Mapped[str] = mapped_column(UUID(as_uuid=False), ForeignKey("knowledge_bases.id"), nullable=False)
    title: Mapped[str] = mapped_column(String(512))
    doc_type: Mapped[str] = mapped_column(String(32))
    current_version: Mapped[int] = mapped_column(Integer, default=0)  # active 版本指针
    version_policy: Mapped[str] = mapped_column(String(16), default="replace")  # replace|coexist
    status: Mapped[str] = mapped_column(String(16), default="processing")
    meta: Mapped[dict] = mapped_column("metadata", JSONB, default=dict)

    # ---------- 企业知识治理（责任部门 / 适用对象 / 发布与时效 / 访问控制） ----------
    owner_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="SET NULL"), index=True
    )
    department: Mapped[str | None] = mapped_column(String(64), index=True)
    audience: Mapped[str | None] = mapped_column(String(64))  # 适用对象：全员/新员工/外包等
    publish_status: Mapped[str] = mapped_column(
        String(24), default=PUBLISH_DRAFT, index=True
    )
    visibility: Mapped[str] = mapped_column(String(16), default=VISIBILITY_PUBLIC)
    allowed_roles: Mapped[list[str]] = mapped_column(ARRAY(String(32)), default=list)
    allowed_departments: Mapped[list[str]] = mapped_column(ARRAY(String(64)), default=list)
    effective_from: Mapped[date | None] = mapped_column(Date)
    effective_to: Mapped[date | None] = mapped_column(Date)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    review_comment: Mapped[str | None] = mapped_column(Text)
    supersedes_doc_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("documents.id", ondelete="SET NULL")
    )
    superseded_by_doc_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("documents.id", ondelete="SET NULL")
    )

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class DocumentVersion(Base):
    """文档版本（每次入库一行）。"""

    __tablename__ = "document_versions"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    doc_id: Mapped[str] = mapped_column(UUID(as_uuid=False), ForeignKey("documents.id"), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    source_uri: Mapped[str | None] = mapped_column(Text)  # 该版本 MinIO 原文件
    content_hash: Mapped[str | None] = mapped_column(String(64))  # 版本判定+幂等依据
    status: Mapped[str] = mapped_column(
        String(16), default=VERSION_PROCESSING
    )  # processing/ready/active/rejected/archived/superseded
    chunk_count: Mapped[int | None] = mapped_column(Integer)
    purge_after: Mapped[date | None] = mapped_column(Date)  # archived 版本的清理窗口
    meta: Mapped[dict] = mapped_column("metadata", JSONB, default=dict)  # 法规: effective_date/version_no 等

    # ---------- 版本级审核与生效信息（发布记录可追溯） ----------
    reviewed_by: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="SET NULL")
    )
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    effective_from: Mapped[date | None] = mapped_column(Date)
    effective_to: Mapped[date | None] = mapped_column(Date)
    review_comment: Mapped[str | None] = mapped_column(Text)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    # 真实唯一约束：同一文档不允许出现重复版本号（并发上传时的最终防线）
    __table_args__ = (
        UniqueConstraint("doc_id", "version", name="uq_document_versions_doc_id_version"),
    )


class Chunk(Base):
    """切片（挂 version_id，版本间隔离）。"""

    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # hash(version_id+content)
    version_id: Mapped[str] = mapped_column(UUID(as_uuid=False), ForeignKey("document_versions.id"), nullable=False)
    doc_id: Mapped[str] = mapped_column(UUID(as_uuid=False), ForeignKey("documents.id"), nullable=False)  # 冗余, 便于按文档级联
    chunk_index: Mapped[int | None] = mapped_column(Integer)
    parent_id: Mapped[str | None] = mapped_column(String(64))
    prev_id: Mapped[str | None] = mapped_column(String(64))
    next_id: Mapped[str | None] = mapped_column(String(64))
    content: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int | None] = mapped_column(Integer)
    chapter_path: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    milvus_id: Mapped[str | None] = mapped_column(String(64))
    searchable: Mapped[bool] = mapped_column(Boolean, default=False)
    meta: Mapped[dict] = mapped_column("metadata", JSONB, default=dict)


class LawArticle(Base):
    """法规扩展（领域插件）。"""

    __tablename__ = "law_articles"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    doc_id: Mapped[str] = mapped_column(UUID(as_uuid=False), ForeignKey("documents.id"), nullable=False)
    law_name: Mapped[str | None] = mapped_column(String(256))
    law_level: Mapped[str | None] = mapped_column(String(32))
    doc_number: Mapped[str | None] = mapped_column(String(64))
    article_no: Mapped[str | None] = mapped_column(String(32))
    chapter_path: Mapped[list[str] | None] = mapped_column(ARRAY(Text))
    effective_date: Mapped[date | None] = mapped_column(Date)
    status: Mapped[str | None] = mapped_column(String(16))
    version: Mapped[str | None] = mapped_column(String(32))


class IngestTask(Base):
    """入库任务。"""

    __tablename__ = "ingest_tasks"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    doc_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False), ForeignKey("documents.id"))
    version_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False), ForeignKey("document_versions.id"))
    stage: Mapped[str | None] = mapped_column(String(32))
    status: Mapped[str | None] = mapped_column(String(16))  # pending/running/done/failed
    error: Mapped[str | None] = mapped_column(Text)
    retry_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class ChatSession(Base):
    """会话（绑定用户身份；问答历史仍以 query_logs 为事实来源）。"""

    __tablename__ = "chat_sessions"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    user_id: Mapped[str] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="CASCADE"), index=True, nullable=False
    )
    title: Mapped[str] = mapped_column(String(256), default="新对话")
    kb_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False), ForeignKey("knowledge_bases.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class QueryLog(Base):
    """检索日志（评估/反馈回流/诊断回放）。"""

    __tablename__ = "query_logs"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    session_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False), index=True)
    user_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False), index=True)
    kb_ids: Mapped[list[str] | None] = mapped_column(ARRAY(String(36)))
    query: Mapped[str | None] = mapped_column(Text)
    route: Mapped[str | None] = mapped_column(String(16))
    plan: Mapped[dict | None] = mapped_column(JSONB)
    retrieved_ids: Mapped[list[str] | None] = mapped_column(ARRAY(String(64)))
    rerank_scores: Mapped[list[float] | None] = mapped_column(ARRAY(Float))
    citations: Mapped[list[dict] | None] = mapped_column(JSONB)  # 引用绑定：doc/version/chunk/page
    answer: Mapped[str | None] = mapped_column(Text)
    refused: Mapped[bool] = mapped_column(Boolean, default=False)
    refusal_reason: Mapped[str | None] = mapped_column(String(32))
    trace: Mapped[dict | None] = mapped_column(JSONB)  # 检索诊断：各路候选/过滤/重排/耗时
    feedback: Mapped[int | None] = mapped_column(Integer)  # 1赞/-1踩/null
    feedback_type: Mapped[str | None] = mapped_column(String(24))
    feedback_comment: Mapped[str | None] = mapped_column(Text)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)


class FeedbackTicket(Base):
    """反馈/转人工工单：问题—答案—引用版本—责任部门—处理状态。"""

    __tablename__ = "feedback_tickets"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    log_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("query_logs.id", ondelete="SET NULL"), index=True
    )
    session_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False))
    user_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False), index=True)
    query: Mapped[str | None] = mapped_column(Text)
    answer: Mapped[str | None] = mapped_column(Text)
    reason: Mapped[str] = mapped_column(String(32), default="other")
    comment: Mapped[str | None] = mapped_column(Text)
    cited_versions: Mapped[list[dict] | None] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(24), default=TICKET_PENDING, index=True)
    department: Mapped[str | None] = mapped_column(String(64), index=True)
    assignee_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="SET NULL")
    )
    resolution: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Term(Base):
    """企业术语表：简称/同义表达 → 正式名称，供检索改写使用。"""

    __tablename__ = "terms"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    term: Mapped[str] = mapped_column(String(128), nullable=False)
    canonical: Mapped[str] = mapped_column(String(256), nullable=False)
    synonyms: Mapped[list[str]] = mapped_column(ARRAY(String(128)), default=list)
    department: Mapped[str | None] = mapped_column(String(64), index=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_by: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="SET NULL")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    __table_args__ = (
        UniqueConstraint("term", "department", name="uq_terms_term_department"),
    )


class AuditLog(Base):
    """治理审计：上传、审核、发布、撤回、失效、反馈处理等关键动作。"""

    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=gen_uuid)
    actor_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), ForeignKey("users.id", ondelete="SET NULL"), index=True
    )
    actor_name: Mapped[str | None] = mapped_column(String(128))
    action: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    target_type: Mapped[str] = mapped_column(String(32), nullable=False)
    target_id: Mapped[str | None] = mapped_column(String(64), index=True)
    detail: Mapped[dict | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
