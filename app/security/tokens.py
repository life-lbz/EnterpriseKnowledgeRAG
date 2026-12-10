"""签名 token：base64url(payload).base64url(HMAC-SHA256)。

不使用 JWT 库，避免新增依赖；载荷只放用户标识与角色快照，每次请求仍回查 users 表，
因此角色/部门/停用变更立即生效（payload 里的角色仅用于日志展示）。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid

from app.config import settings

_DEV_SECRET = "dev-insecure-secret-change-me"


def _secret() -> bytes:
    return (settings.auth.secret or _DEV_SECRET).encode("utf-8")


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64d(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def _sign(payload_b64: str) -> str:
    return _b64e(hmac.new(_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest())


def issue_token(user_id: str, username: str, role: str, department: str | None,
                ttl_seconds: int | None = None) -> str:
    now = int(time.time())
    ttl = ttl_seconds if ttl_seconds is not None else settings.auth.token_ttl_seconds
    payload = {
        "uid": user_id,
        "uname": username,
        "role": role,
        "dept": department,
        "iat": now,
        "exp": now + ttl,
        "jti": uuid.uuid4().hex[:12],
    }
    payload_b64 = _b64e(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return f"{payload_b64}.{_sign(payload_b64)}"


def decode_token(token: str) -> dict | None:
    """校验签名与有效期；失败返回 None。"""
    if not token or "." not in token:
        return None
    payload_b64, sig = token.rsplit(".", 1)
    if not hmac.compare_digest(_sign(payload_b64), sig):
        return None
    try:
        payload = json.loads(_b64d(payload_b64).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict) or not payload.get("uid"):
        return None
    if int(payload.get("exp", 0)) < int(time.time()):
        return None
    return payload
