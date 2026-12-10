"""FastAPI 身份依赖：从 scope.state 取中间件解析出的用户，并做角色校验。"""
from __future__ import annotations

import hmac
import logging

from fastapi import HTTPException, Request

from app.config import settings
from app.models.entities import ROLE_ADMIN, ROLE_KNOWLEDGE_MANAGER, User
from app.security.permissions import ANONYMOUS_ADMIN, AuthUser
from app.security.tokens import decode_token

logger = logging.getLogger(__name__)

# 登录/探活/静态资源无需 token
PUBLIC_PATHS = {
    "/health",
    "/api/v1/auth/login",
}


def extract_token(headers: list[tuple[bytes, bytes]]) -> str:
    api_key = ""
    auth = ""
    for key, value in headers:
        name = key.decode("latin-1").lower()
        if name == "x-api-key":
            api_key = value.decode("latin-1").strip()
        elif name == "authorization":
            auth = value.decode("latin-1")
    if api_key:
        return api_key
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


async def resolve_user(token: str) -> AuthUser | None:
    """静态 token → 管理员（兼容旧前端）；签名 token → 回查 users 表（变更立即生效）。"""
    if not settings.auth.enabled:
        return ANONYMOUS_ADMIN
    if not token:
        return None
    if any(hmac.compare_digest(token, t) for t in settings.auth.tokens if t):
        return AuthUser(
            id=None, username="static-token", display_name="静态令牌管理员",
            role=ROLE_ADMIN, is_static=True,
        )
    payload = decode_token(token)
    if payload is None:
        return None
    from app.db.session import AsyncSessionLocal

    async with AsyncSessionLocal() as session:
        user = await session.get(User, payload["uid"])
    if user is None or not user.is_active:
        return None
    return AuthUser(
        id=user.id,
        username=user.username,
        display_name=user.display_name or user.username,
        role=user.role,
        department=user.department,
    )


def set_user(request: Request, user: AuthUser) -> None:
    request.state.user = user


def get_current_user(request: Request) -> AuthUser:
    user = getattr(request.state, "user", None)
    if user is None:
        raise HTTPException(401, "unauthorized")
    return user


def require_roles(*roles: str):
    """依赖工厂：要求当前用户角色在给定集合内。"""

    def _dep(request: Request) -> AuthUser:
        user = get_current_user(request)
        if user.role not in roles:
            raise HTTPException(403, "无权执行该操作")
        return user

    return _dep


require_admin = require_roles(ROLE_ADMIN)
require_knowledge_manager = require_roles(ROLE_ADMIN, ROLE_KNOWLEDGE_MANAGER)
