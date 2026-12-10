"""角色 / 部门 / 文档级权限判定（纯函数 + SQL 条件，供 API 与检索共用）。

原则：
  - 权限在服务端判定；未授权文档不得进入检索候选、上下文、引用和下载。
  - 检索只允许「已发布且在生效期内」的文档；管理界面可查看本部门未发布文档。
  - 管理员可查看全部，但检索同样只命中已发布内容。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from sqlalchemy import and_, false, or_, true

from app.models.entities import (
    ROLE_ADMIN,
    ROLE_EMPLOYEE,
    ROLE_KNOWLEDGE_MANAGER,
    ROLE_REVIEWER,
    PUBLISH_PUBLISHED,
    VISIBILITY_DEPARTMENT,
    VISIBILITY_PUBLIC,
    VISIBILITY_RESTRICTED,
    Document,
)

_MANAGE_ROLES = (ROLE_ADMIN, ROLE_KNOWLEDGE_MANAGER)
_REVIEW_ROLES = (ROLE_ADMIN, ROLE_REVIEWER, ROLE_KNOWLEDGE_MANAGER)


@dataclass(frozen=True)
class AuthUser:
    """请求级用户身份（static token 兼容旧前端，按管理员处理）。"""

    id: str | None
    username: str
    display_name: str = ""
    role: str = ROLE_EMPLOYEE
    department: str | None = None
    is_static: bool = False

    @property
    def is_admin(self) -> bool:
        return self.role == ROLE_ADMIN

    @property
    def is_employee(self) -> bool:
        return self.role == ROLE_EMPLOYEE

    @property
    def can_manage_knowledge(self) -> bool:
        return self.role in _MANAGE_ROLES

    @property
    def can_review(self) -> bool:
        return self.role in _REVIEW_ROLES


ANONYMOUS_ADMIN = AuthUser(
    id=None, username="anonymous", display_name="匿名管理员", role=ROLE_ADMIN
)


def _restricted_expr(user: AuthUser):
    """restricted 文档：命中允许角色 / 允许部门 / 维护人本人。"""
    parts = []
    if user.role:
        parts.append(Document.allowed_roles.any(user.role))
    if user.department:
        parts.append(Document.allowed_departments.any(user.department))
    if user.id:
        parts.append(Document.owner_id == user.id)
    return or_(*parts) if parts else false()


def acl_condition(user: AuthUser):
    """文档可见性（不含发布状态）。"""
    if user.is_admin:
        return true()
    parts = [Document.visibility == VISIBILITY_PUBLIC]
    if user.department:
        parts.append(and_(
            Document.visibility == VISIBILITY_DEPARTMENT,
            Document.department == user.department,
        ))
    parts.append(and_(Document.visibility == VISIBILITY_RESTRICTED, _restricted_expr(user)))
    return or_(*parts)


def publish_effective_condition(today: date | None = None):
    """已发布且在生效期内。"""
    d = today or date.today()
    return and_(
        Document.publish_status == PUBLISH_PUBLISHED,
        or_(Document.effective_from.is_(None), Document.effective_from <= d),
        or_(Document.effective_to.is_(None), Document.effective_to >= d),
    )


def document_search_condition(user: AuthUser, today: date | None = None):
    """检索用：已发布 + 生效期内 + 当前用户授权范围。"""
    conds = [publish_effective_condition(today)]
    if not user.is_admin:
        conds.append(acl_condition(user))
    return and_(*conds)


def document_read_condition(user: AuthUser, today: date | None = None):
    """列表/详情用：员工只看已发布；维护/审核可看本部门未发布；管理员看全部。"""
    if user.is_admin:
        return true()
    if user.role in (ROLE_KNOWLEDGE_MANAGER, ROLE_REVIEWER):
        parts = [acl_condition(user)]
        if user.department:
            parts.append(Document.department == user.department)
        if user.id:
            parts.append(Document.owner_id == user.id)
        return or_(*parts)
    return and_(publish_effective_condition(today), acl_condition(user))


def is_published_effective(doc: Document, today: date | None = None) -> bool:
    d = today or date.today()
    if doc.publish_status != PUBLISH_PUBLISHED:
        return False
    if doc.effective_from and doc.effective_from > d:
        return False
    if doc.effective_to and doc.effective_to < d:
        return False
    return True


def can_access_document(user: AuthUser, doc: Document, today: date | None = None) -> bool:
    """查看（含管理界面）权限。"""
    if user.is_admin:
        return True
    if not _acl_allows(user, doc):
        return False
    if is_published_effective(doc, today):
        return True
    # 维护/审核人员可查看本部门未发布文档
    return user.role in (ROLE_KNOWLEDGE_MANAGER, ROLE_REVIEWER) and bool(
        user.department and doc.department == user.department
    )


def can_search_document(user: AuthUser, doc: Document, today: date | None = None) -> bool:
    """检索/问答权限：必须已发布生效，且未授权内容不可命中。"""
    if not is_published_effective(doc, today):
        return False
    return user.is_admin or _acl_allows(user, doc)


def can_manage_document(user: AuthUser, doc: Document) -> bool:
    """上传新版本 / 修改策略 / 删除。"""
    if user.is_admin:
        return True
    if user.role == ROLE_KNOWLEDGE_MANAGER and user.department and doc.department == user.department:
        return True
    return bool(user.id and doc.owner_id == user.id)


def can_review_document(user: AuthUser, doc: Document) -> bool:
    if user.is_admin:
        return True
    if user.role not in (ROLE_REVIEWER, ROLE_KNOWLEDGE_MANAGER):
        return False
    return bool(user.department and doc.department == user.department)


def acl_allows(user: AuthUser, doc: Document) -> bool:
    """仅判断文档级访问控制（不含发布/生效状态），供历史记录权限复核使用。"""
    return user.is_admin or _acl_allows(user, doc)


def _acl_allows(user: AuthUser, doc: Document) -> bool:
    if doc.visibility == VISIBILITY_PUBLIC:
        return True
    if doc.visibility == VISIBILITY_DEPARTMENT:
        return bool(user.department and doc.department == user.department)
    if doc.visibility == VISIBILITY_RESTRICTED:
        return bool(
            user.role in (doc.allowed_roles or [])
            or (user.department and user.department in (doc.allowed_departments or []))
            or (user.id and doc.owner_id == user.id)
        )
    return False
