"""检索问答 API（SSE 流式，§6 接口契约）：
SSE 事件：
  {"delta": "..."}                                    增量文本
  {"citations": [{n, chunk_id, doc_title, version, ...}]}  引用（绑定版本）
  {"handoff": {reason, department}}                    无答案/证据不足时转人工建议
  {"route": "...", "latency_ms": N, "done": true}      结束
  {"error": {code, message}, "done": true}             异常终止
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.session import get_async_session
from app.models.entities import ChatSession, QueryLog
from app.observability import get_request_id
from app.retrieval.generator import generate_stream
from app.retrieval.workflow import run_retrieval
from app.security.deps import get_current_user
from app.security.permissions import AuthUser

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["chat"])

_REFUSAL_MESSAGES = {
    "no_evidence": "根据现有知识库内容无法回答该问题。",
    "low_relevance": "现有知识中没有找到足够支持该问题的依据。",
    "empty_retrieval": "知识库中暂未检索到相关内容。",
    "permission": "当前账号可访问的知识范围内没有找到相关内容。",
    "restricted": "相关内容未发布或当前账号无权访问。",
}


class ChatRequest(BaseModel):
    kb_id: str | None = None  # 缺省=全部知识库（综合问答），指定时只检索该库
    query: str
    session_id: str | None = None
    mode: str = "auto"  # auto|direct|rule|hybrid|multi_hop


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _valid_uuid(value: str | None) -> bool:
    if not value:
        return False
    try:
        uuid.UUID(value)
        return True
    except (ValueError, TypeError):
        return False


async def _bind_session(session: AsyncSession, user: AuthUser, body: ChatRequest,
                        session_id: str) -> None:
    """会话绑定用户：已有会话属于他人则拒绝；新会话自动登记。"""
    if user.id is None:
        return  # 静态令牌/开发模式不做会话归属校验
    existing = await session.get(ChatSession, session_id)
    if existing is None:
        session.add(ChatSession(
            id=session_id, user_id=user.id, title=(body.query or "新对话")[:120],
            kb_id=body.kb_id,
        ))
        await session.commit()
        return
    if existing.user_id != user.id:
        raise HTTPException(403, "该会话不属于当前用户")
    existing.updated_at = datetime.now(timezone.utc)
    if existing.title in ("", "新对话"):
        existing.title = (body.query or "新对话")[:120]
    await session.commit()


@router.post("/chat/completions")
async def chat_completions(body: ChatRequest, request: Request,
                           user: AuthUser = Depends(get_current_user),
                           session: AsyncSession = Depends(get_async_session)):
    from app.models.entities import KnowledgeBase

    # C5: KB 存在性校验（快速失败，不入流）；未指定 kb_id 时按全部知识库检索
    if body.query and len(body.query.strip()) > 2000:
        raise HTTPException(400, "query 过长（上限 2000 字）")
    if body.mode not in ("auto", "direct", "rule", "hybrid", "multi_hop"):
        raise HTTPException(400, f"无效 mode: {body.mode}")
    if body.kb_id:
        if await session.get(KnowledgeBase, body.kb_id) is None:
            raise HTTPException(404, "知识库不存在或已删除")
        kb_ids = [body.kb_id]
    else:
        kb_ids = list((await session.execute(select(KnowledgeBase.id))).scalars().all())
        if not kb_ids:
            raise HTTPException(400, "暂无知识库，请先创建知识库并上传文档")

    session_id = body.session_id or str(uuid.uuid4())
    if not _valid_uuid(session_id):
        raise HTTPException(400, "session_id 必须是 UUID")
    await _bind_session(session, user, body, session_id)

    log_id = str(uuid.uuid4())
    request_id = get_request_id()

    async def event_stream():
        t0 = time.time()
        answer_parts: list[str] = []
        citations: list[dict] = []
        try:
            state = await run_retrieval(body.query, kb_ids, session_id, body.mode, user=user)
            yield _sse({"route": state.route, "session_id": session_id, "log_id": log_id,
                        "request_id": request_id})

            if state.error_code in ("REFUSE", "LOW_CONFIDENCE"):
                reason = state.refusal_reason or "no_evidence"
                message = _REFUSAL_MESSAGES.get(reason, _REFUSAL_MESSAGES["no_evidence"])
                yield _sse({"delta": message})
                yield _sse({"handoff": {"reason": reason, "suggest_ticket": True}})
                yield _sse({"error": {"code": state.error_code, "message": message}, "done": True})
                await _save_log(log_id, session_id, body, state, message, session, user, kb_ids,
                                [], refused=True, refusal_reason=reason)
                return

            if state.route == "direct_answer":
                # 直答：无检索上下文
                async for delta in generate_stream("", body.query):
                    if await request.is_disconnected():
                        logger.info("客户端已断开, 终止生成 log_id=%s", log_id)
                        return
                    answer_parts.append(delta)
                    yield _sse({"delta": delta})
            else:
                if not state.used_chunks:
                    reason = "empty_retrieval"
                    message = _REFUSAL_MESSAGES[reason]
                    yield _sse({"delta": message})
                    yield _sse({"handoff": {"reason": reason, "suggest_ticket": True}})
                    yield _sse({"error": {"code": "RETRIEVAL_EMPTY", "message": message}, "done": True})
                    await _save_log(log_id, session_id, body, state, message, session, user, kb_ids,
                                    [], refused=True, refusal_reason=reason)
                    return
                if state.route == "rule_search":
                    # 规则通道精确命中：直出条文原文（§5.2 ②），不经 LLM 改写
                    for i, c in enumerate(state.used_chunks, 1):
                        loc = f"（来源: {c.doc_title}{' 第' + str(c.page) + '页' if c.page else ''}）"
                        piece = f"[{i}] {c.content}\n{loc}\n\n"
                        answer_parts.append(piece)
                        yield _sse({"delta": piece})
                else:
                    async for delta in generate_stream(state.context, body.query):
                        if await request.is_disconnected():
                            logger.info("客户端已断开, 终止生成 log_id=%s", log_id)
                            return
                        answer_parts.append(delta)
                        yield _sse({"delta": delta})

            answer = "".join(answer_parts)
            from app.retrieval.generator import extract_citations

            # H1: rule_search 通道下 answer 是条文原文而非 LLM 输出，跳过 citation 正则提取
            if state.route == "rule_search":
                citations = [{"n": i + 1, "chunk_id": c.chunk_id, "doc_id": c.doc_id,
                              "doc_title": c.doc_title, "version": c.version,
                              "version_id": c.version_id}
                             for i, c in enumerate(state.used_chunks)]
            else:
                citations = extract_citations(answer, state.used_chunks)
            yield _sse({"citations": citations})
            yield _sse({"route": state.route, "latency_ms": int((time.time() - t0) * 1000), "done": True})
            await _save_log(log_id, session_id, body, state, answer, session, user, kb_ids, citations)
            # 结束前额外发一个 SSE 注释帧并短暂等待，确保浏览器读完终止块后再由服务端关闭连接，
            # 否则 Chrome 会将该请求标记为 net::ERR_ABORTED（数据虽完整但控制台报错）。
            yield ": end\n\n"
            await asyncio.sleep(0.2)
        except Exception as e:
            logger.exception("chat 异常")
            # C4: 生产环境不暴露堆栈给前端，只给通用错误
            if settings.env != "prod":
                msg = str(e)[:500]
            else:
                msg = "服务器内部错误, 请稍后重试"
            yield _sse({"error": {"code": "INTERNAL", "message": msg}, "done": True})

    return StreamingResponse(event_stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


async def _save_log(log_id, session_id, body: ChatRequest, state, answer: str,
                    session: AsyncSession, user: AuthUser, kb_ids: list[str],
                    citations: list | None = None, refused: bool = False,
                    refusal_reason: str | None = None):
    if not settings.logging.query_log_enabled:
        return
    try:
        session.add(QueryLog(
            id=log_id,
            session_id=session_id,
            user_id=user.id,
            kb_ids=kb_ids,
            query=body.query,
            route=state.route,
            plan={"sub_queries": state.sub_queries, "retry_count": state.retry_count,
                  "error_code": state.error_code},
            retrieved_ids=[c.chunk_id for c in state.used_chunks],
            rerank_scores=[c.rerank_score for c in state.used_chunks if c.rerank_score is not None],
            citations=citations or [],
            answer=answer,
            refused=refused,
            refusal_reason=refusal_reason,
            trace=state.trace if settings.trace.enabled else None,
            latency_ms=state.latency_ms,
        ))
        await session.commit()
    except Exception:
        logger.exception("query_log 落库失败")
