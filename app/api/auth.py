"""身份接口：登录、当前用户、管理员维护内部账号。"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_async_session
from app.models.entities import ROLES, User
from app.security.deps import get_current_user, require_admin
from app.security.passwords import hash_password, verify_password
from app.security.permissions import AuthUser
from app.security.tokens import issue_token

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str
    password: str


class UserCreate(BaseModel):
    username: str = Field(min_length=2, max_length=64)
    password: str = Field(min_length=6, max_length=128)
    display_name: str = ""
    role: str = "employee"
    department: str | None = None


class UserUpdate(BaseModel):
    display_name: str | None = None
    role: str | None = None
    department: str | None = None
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=6, max_length=128)


def _user_dict(u: User) -> dict:
    return {
        "id": u.id, "username": u.username, "display_name": u.display_name,
        "role": u.role, "department": u.department, "is_active": u.is_active,
        "created_at": str(u.created_at) if u.created_at else None,
    }


@router.post("/login")
async def login(body: LoginRequest, session: AsyncSession = Depends(get_async_session)):
    user = (await session.execute(
        select(User).where(User.username == body.username.strip())
    )).scalar_one_or_none()
    if user is None or not user.is_active or not verify_password(body.password, user.password_hash):
        # 统一提示，避免枚举账号
        raise HTTPException(401, "用户名或密码错误")
    token = issue_token(user.id, user.username, user.role, user.department)
    return {"token": token, "user": _user_dict(user)}


@router.get("/me")
async def me(user: AuthUser = Depends(get_current_user)):
    return {
        "id": user.id, "username": user.username, "display_name": user.display_name,
        "role": user.role, "department": user.department, "is_static": user.is_static,
    }


@router.post("/users", dependencies=[Depends(require_admin)])
async def create_user(body: UserCreate, session: AsyncSession = Depends(get_async_session)):
    if body.role not in ROLES:
        raise HTTPException(422, f"role 只能是 {', '.join(ROLES)}")
    exists = (await session.execute(
        select(User).where(User.username == body.username.strip())
    )).scalar_one_or_none()
    if exists is not None:
        raise HTTPException(409, "用户名已存在")
    user = User(
        username=body.username.strip(),
        display_name=body.display_name.strip() or body.username.strip(),
        password_hash=hash_password(body.password),
        role=body.role,
        department=(body.department or "").strip() or None,
    )
    session.add(user)
    await session.commit()
    await session.refresh(user)
    return _user_dict(user)


@router.get("/users", dependencies=[Depends(require_admin)])
async def list_users(session: AsyncSession = Depends(get_async_session)):
    rows = (await session.execute(select(User).order_by(User.created_at))).scalars().all()
    return [_user_dict(u) for u in rows]


@router.patch("/users/{user_id}", dependencies=[Depends(require_admin)])
async def update_user(user_id: str, body: UserUpdate,
                      session: AsyncSession = Depends(get_async_session)):
    user = await session.get(User, user_id)
    if user is None:
        raise HTTPException(404, "用户不存在")
    if body.role is not None:
        if body.role not in ROLES:
            raise HTTPException(422, f"role 只能是 {', '.join(ROLES)}")
        user.role = body.role
    if body.display_name is not None:
        user.display_name = body.display_name.strip()
    if body.department is not None:
        user.department = body.department.strip() or None
    if body.is_active is not None:
        user.is_active = body.is_active
    if body.password:
        user.password_hash = hash_password(body.password)
    await session.commit()
    await session.refresh(user)
    return _user_dict(user)
