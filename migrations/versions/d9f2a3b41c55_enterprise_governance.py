"""enterprise governance: users / publish / acl / tickets / terms / sessions / audit

Revision ID: d9f2a3b41c55
Revises: b7c4e1a90f22
Create Date: 2026-12-10

新增企业知识治理闭环：
- 内部账号与角色（用户/部门/维护人）
- 文档责任部门、适用对象、发布状态、生效/失效时间、文档级访问控制
- 版本审核记录与发布记录
- 会话绑定用户、反馈工单、术语表、审计日志
- 问答日志增加用户、引用版本、拒答原因与检索诊断 trace
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "d9f2a3b41c55"
down_revision = "b7c4e1a90f22"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ---------- 内部账号 ----------
    op.create_table(
        "users",
        sa.Column("id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("username", sa.String(length=64), nullable=False),
        sa.Column("display_name", sa.String(length=128), nullable=False),
        sa.Column("password_hash", sa.String(length=256), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("department", sa.String(length=64), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_users_username", "users", ["username"], unique=True)
    op.create_index("ix_users_role", "users", ["role"])
    op.create_index("ix_users_department", "users", ["department"])

    # ---------- 文档治理字段 ----------
    op.add_column("documents", sa.Column("owner_id", sa.UUID(as_uuid=False), nullable=True))
    op.add_column("documents", sa.Column("department", sa.String(length=64), nullable=True))
    op.add_column("documents", sa.Column("audience", sa.String(length=64), nullable=True))
    op.add_column("documents", sa.Column(
        "publish_status", sa.String(length=24), nullable=False, server_default=sa.text("'draft'")))
    op.add_column("documents", sa.Column(
        "visibility", sa.String(length=16), nullable=False, server_default=sa.text("'public'")))
    op.add_column("documents", sa.Column(
        "allowed_roles", sa.ARRAY(sa.String(length=32)), nullable=False, server_default=sa.text("'{}'")))
    op.add_column("documents", sa.Column(
        "allowed_departments", sa.ARRAY(sa.String(length=64)), nullable=False, server_default=sa.text("'{}'")))
    op.add_column("documents", sa.Column("effective_from", sa.Date(), nullable=True))
    op.add_column("documents", sa.Column("effective_to", sa.Date(), nullable=True))
    op.add_column("documents", sa.Column("published_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("documents", sa.Column("review_comment", sa.Text(), nullable=True))
    op.add_column("documents", sa.Column("supersedes_doc_id", sa.UUID(as_uuid=False), nullable=True))
    op.add_column("documents", sa.Column("superseded_by_doc_id", sa.UUID(as_uuid=False), nullable=True))
    op.create_foreign_key("fk_documents_owner", "documents", "users", ["owner_id"], ["id"], ondelete="SET NULL")
    op.create_foreign_key("fk_documents_supersedes", "documents", "documents",
                          ["supersedes_doc_id"], ["id"], ondelete="SET NULL")
    op.create_foreign_key("fk_documents_superseded_by", "documents", "documents",
                          ["superseded_by_doc_id"], ["id"], ondelete="SET NULL")
    op.create_index("ix_documents_department", "documents", ["department"])
    op.create_index("ix_documents_publish_status", "documents", ["publish_status"])
    op.create_index("ix_documents_owner_id", "documents", ["owner_id"])

    # 既有可用文档保持可检索；删除中的文档标记撤回，其余保持草稿
    op.execute("UPDATE documents SET publish_status = 'published', published_at = updated_at "
               "WHERE status = 'active'")
    op.execute("UPDATE documents SET publish_status = 'withdrawn' WHERE status = 'deleting'")

    # ---------- 版本审核字段 ----------
    op.add_column("document_versions", sa.Column("reviewed_by", sa.UUID(as_uuid=False), nullable=True))
    op.add_column("document_versions", sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("document_versions", sa.Column("published_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("document_versions", sa.Column("effective_from", sa.Date(), nullable=True))
    op.add_column("document_versions", sa.Column("effective_to", sa.Date(), nullable=True))
    op.add_column("document_versions", sa.Column("review_comment", sa.Text(), nullable=True))
    op.create_foreign_key("fk_document_versions_reviewed_by", "document_versions", "users",
                          ["reviewed_by"], ["id"], ondelete="SET NULL")
    op.execute("UPDATE document_versions SET published_at = created_at WHERE status = 'active'")

    # ---------- 问答日志：用户 / 引用版本 / 拒答 / 诊断 ----------
    op.add_column("query_logs", sa.Column("user_id", sa.UUID(as_uuid=False), nullable=True))
    op.add_column("query_logs", sa.Column("kb_ids", sa.ARRAY(sa.String(length=36)), nullable=True))
    op.add_column("query_logs", sa.Column("citations", postgresql.JSONB(astext_type=sa.Text()), nullable=True))
    op.add_column("query_logs", sa.Column(
        "refused", sa.Boolean(), nullable=False, server_default=sa.text("false")))
    op.add_column("query_logs", sa.Column("refusal_reason", sa.String(length=32), nullable=True))
    op.add_column("query_logs", sa.Column("trace", postgresql.JSONB(astext_type=sa.Text()), nullable=True))
    op.add_column("query_logs", sa.Column("feedback_type", sa.String(length=24), nullable=True))
    op.add_column("query_logs", sa.Column("feedback_comment", sa.Text(), nullable=True))
    op.create_index("ix_query_logs_user_id", "query_logs", ["user_id"])
    op.create_index("ix_query_logs_session_id", "query_logs", ["session_id"])
    op.create_index("ix_query_logs_created_at", "query_logs", ["created_at"])

    # ---------- 会话 ----------
    op.create_table(
        "chat_sessions",
        sa.Column("id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("user_id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("title", sa.String(length=256), nullable=False),
        sa.Column("kb_id", sa.UUID(as_uuid=False), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["kb_id"], ["knowledge_bases.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_chat_sessions_user_id", "chat_sessions", ["user_id"])

    # ---------- 反馈工单 ----------
    op.create_table(
        "feedback_tickets",
        sa.Column("id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("log_id", sa.UUID(as_uuid=False), nullable=True),
        sa.Column("session_id", sa.UUID(as_uuid=False), nullable=True),
        sa.Column("user_id", sa.UUID(as_uuid=False), nullable=True),
        sa.Column("query", sa.Text(), nullable=True),
        sa.Column("answer", sa.Text(), nullable=True),
        sa.Column("reason", sa.String(length=32), nullable=False),
        sa.Column("comment", sa.Text(), nullable=True),
        sa.Column("cited_versions", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("department", sa.String(length=64), nullable=True),
        sa.Column("assignee_id", sa.UUID(as_uuid=False), nullable=True),
        sa.Column("resolution", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["log_id"], ["query_logs.id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["assignee_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_feedback_tickets_log_id", "feedback_tickets", ["log_id"])
    op.create_index("ix_feedback_tickets_user_id", "feedback_tickets", ["user_id"])
    op.create_index("ix_feedback_tickets_status", "feedback_tickets", ["status"])
    op.create_index("ix_feedback_tickets_department", "feedback_tickets", ["department"])

    # ---------- 术语表 ----------
    op.create_table(
        "terms",
        sa.Column("id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("term", sa.String(length=128), nullable=False),
        sa.Column("canonical", sa.String(length=256), nullable=False),
        sa.Column("synonyms", sa.ARRAY(sa.String(length=128)), nullable=False, server_default=sa.text("'{}'")),
        sa.Column("department", sa.String(length=64), nullable=True),
        sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.text("true")),
        sa.Column("created_by", sa.UUID(as_uuid=False), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["created_by"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("term", "department", name="uq_terms_term_department"),
    )
    op.create_index("ix_terms_department", "terms", ["department"])

    # ---------- 审计 ----------
    op.create_table(
        "audit_logs",
        sa.Column("id", sa.UUID(as_uuid=False), nullable=False),
        sa.Column("actor_id", sa.UUID(as_uuid=False), nullable=True),
        sa.Column("actor_name", sa.String(length=128), nullable=True),
        sa.Column("action", sa.String(length=48), nullable=False),
        sa.Column("target_type", sa.String(length=32), nullable=False),
        sa.Column("target_id", sa.String(length=64), nullable=True),
        sa.Column("detail", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["actor_id"], ["users.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_audit_logs_action", "audit_logs", ["action"])
    op.create_index("ix_audit_logs_target_id", "audit_logs", ["target_id"])
    op.create_index("ix_audit_logs_created_at", "audit_logs", ["created_at"])
    op.create_index("ix_audit_logs_actor_id", "audit_logs", ["actor_id"])


def downgrade() -> None:
    op.drop_table("audit_logs")
    op.drop_table("terms")
    op.drop_table("feedback_tickets")
    op.drop_table("chat_sessions")

    op.drop_index("ix_query_logs_created_at", table_name="query_logs")
    op.drop_index("ix_query_logs_session_id", table_name="query_logs")
    op.drop_index("ix_query_logs_user_id", table_name="query_logs")
    for col in ("user_id", "kb_ids", "citations", "refused", "refusal_reason",
                "trace", "feedback_type", "feedback_comment"):
        op.drop_column("query_logs", col)

    op.drop_constraint("fk_document_versions_reviewed_by", "document_versions", type_="foreignkey")
    for col in ("reviewed_by", "reviewed_at", "published_at",
                "effective_from", "effective_to", "review_comment"):
        op.drop_column("document_versions", col)

    op.drop_index("ix_documents_owner_id", table_name="documents")
    op.drop_index("ix_documents_publish_status", table_name="documents")
    op.drop_index("ix_documents_department", table_name="documents")
    op.drop_constraint("fk_documents_superseded_by", "documents", type_="foreignkey")
    op.drop_constraint("fk_documents_supersedes", "documents", type_="foreignkey")
    op.drop_constraint("fk_documents_owner", "documents", type_="foreignkey")
    for col in ("owner_id", "department", "audience", "publish_status", "visibility",
                "allowed_roles", "allowed_departments", "effective_from", "effective_to",
                "published_at", "review_comment", "supersedes_doc_id", "superseded_by_doc_id"):
        op.drop_column("documents", col)

    op.drop_table("users")
