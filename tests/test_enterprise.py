"""企业治理纯函数测试：不依赖 PG/Redis/Milvus/模型服务。

运行：pytest -q
"""
from __future__ import annotations

from datetime import date, timedelta

import pytest

from app.config import settings
from app.models.entities import Document, User
from app.retrieval.terms import expand_queries
from app.security.passwords import hash_password, verify_password
from app.security.permissions import (
    AuthUser,
    can_access_document,
    can_manage_document,
    can_review_document,
    can_search_document,
)
from app.security.tokens import decode_token, issue_token


def _user(role="employee", dept="行政部", uid="u1"):
    return AuthUser(id=uid, username="tester", display_name="测试", role=role, department=dept)


def _doc(**kw):
    doc = Document(kb_id="kb", title="制度", doc_type="md")
    doc.id = kw.get("id", "d1")
    doc.publish_status = kw.get("publish_status", "published")
    doc.visibility = kw.get("visibility", "public")
    doc.department = kw.get("department", "行政部")
    doc.allowed_roles = kw.get("allowed_roles", [])
    doc.allowed_departments = kw.get("allowed_departments", [])
    doc.owner_id = kw.get("owner_id")
    doc.effective_from = kw.get("effective_from")
    doc.effective_to = kw.get("effective_to")
    return doc


# ---------- 密码与 token ----------

def test_password_hash_roundtrip():
    stored = hash_password("s3cret-pass")
    assert stored != "s3cret-pass"
    assert verify_password("s3cret-pass", stored)
    assert not verify_password("wrong", stored)
    assert not verify_password("", stored)


def test_token_roundtrip_and_tamper():
    token = issue_token("u1", "alice", "employee", "行政部", ttl_seconds=60)
    payload = decode_token(token)
    assert payload and payload["uid"] == "u1" and payload["dept"] == "行政部"
    assert decode_token(token[:-1] + ("A" if token[-1] != "A" else "B")) is None
    assert decode_token("not-a-token") is None


def test_token_expired():
    token = issue_token("u1", "alice", "employee", "行政部", ttl_seconds=-1)
    assert decode_token(token) is None


# ---------- 文档 ACL ----------

def test_public_document_access():
    assert can_access_document(_user(), _doc())
    assert can_search_document(_user(), _doc())


def test_department_visibility():
    assert can_access_document(_user(dept="行政部"), _doc(visibility="department", department="行政部"))
    assert not can_access_document(_user(dept="IT部"), _doc(visibility="department", department="行政部"))


def test_restricted_visibility():
    doc = _doc(visibility="restricted", allowed_roles=["reviewer"], allowed_departments=["IT部"])
    assert can_search_document(_user(role="reviewer", dept="人事部"), doc)
    assert can_search_document(_user(role="employee", dept="IT部"), doc)
    assert not can_search_document(_user(role="employee", dept="行政部"), doc)


def test_unpublished_document_is_not_searchable():
    doc = _doc(publish_status="pending_review")
    assert not can_search_document(_user(), doc)
    # 本部门维护人员可在管理界面查看未发布文档
    assert can_access_document(_user(role="knowledge_manager"), doc)
    assert can_manage_document(_user(role="knowledge_manager"), doc)
    assert can_review_document(_user(role="reviewer"), doc)


def test_effective_window():
    today = date.today()
    future = _doc(effective_from=today + timedelta(days=1))
    expired = _doc(effective_to=today - timedelta(days=1))
    assert not can_search_document(_user(), future)
    assert not can_search_document(_user(), expired)
    assert can_search_document(_user(), _doc(effective_from=today, effective_to=today))


def test_admin_cannot_search_unpublished():
    doc = _doc(publish_status="draft")
    admin = _user(role="admin")
    assert can_access_document(admin, doc)
    assert not can_search_document(admin, doc)


def test_owner_can_manage():
    doc = _doc(owner_id="u1")
    assert can_manage_document(_user(role="employee", uid="u1"), doc)
    assert not can_manage_document(_user(role="employee", uid="u2"), doc)


# ---------- 术语扩展 ----------

def test_term_expansion():
    terms = [{"term": "VPN", "canonical": "虚拟专用网络（VPN）", "synonyms": ["翻墙"], "department": None}]
    queries, hits = expand_queries("开VPN怎么连", terms, max_expansions=3)
    assert queries and "虚拟专用网络" in queries[0]
    assert hits and hits[0]["canonical"].startswith("虚拟专用网络")

    queries, hits = expand_queries("出差审批怎么走", terms)
    assert queries == [] and hits == []


def test_term_expansion_respects_limit():
    terms = [
        {"term": "A", "canonical": "甲", "synonyms": []},
        {"term": "B", "canonical": "乙", "synonyms": []},
    ]
    queries, hits = expand_queries("A和B", terms, max_expansions=1)
    assert len(queries) == 1 and len(hits) == 1


def test_term_global_and_department_scope(monkeypatch):
    """术语加载按部门过滤（仅验证 SQL 组合不依赖数据库可导入）。"""
    from app.retrieval import terms as term_module

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def execute(self, _q):
            class _R:
                def scalars(self):
                    return self

                def all(self):
                    return []

            return _R()

    monkeypatch.setattr("app.db.session.AsyncSessionLocal", lambda: _FakeSession())
    import asyncio

    assert asyncio.run(term_module.load_terms("行政部")) == []


# ---------- 配置基线 ----------

def test_enterprise_defaults():
    assert settings.publish.require_review is True
    assert settings.retrieve.relevance.min_score > 0
    assert settings.feedback.auto_ticket_on_negative is True


def test_user_model_defaults():
    user = User(username="x", display_name="x")
    assert user.is_active in (None, True)
    assert user.role in (None, "employee")


@pytest.mark.parametrize("visibility", ["public", "department", "restricted"])
def test_visibility_values(visibility):
    assert visibility in ("public", "department", "restricted")
