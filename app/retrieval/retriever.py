"""三段式检索：宽召回（向量+稀疏+术语扩展）→ 权限/发布/版本过滤 → 融合 → rerank。

依据《RAG系统方案设计文档.md》§3.2.2/§5.2 与《企业知识库优化方案》：
  - 未授权、未发布、已过失效期的文档不进入候选与上下文；
  - 术语表扩展保留原问题，合并候选去重；
  - 低相关度由上层拒答，不以兜底候选充当“有依据”。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date

from sqlalchemy import select

from app.clients import milvus_client
from app.clients.model_services import embed_query, rerank as rerank_api
from app.config import settings
from app.security.permissions import AuthUser, document_search_condition

logger = logging.getLogger(__name__)


@dataclass
class ScoredChunk:
    chunk_id: str
    doc_id: str | None = None
    score: float = 0.0          # 融合分
    cosine: float = 0.0
    fulltext: float = 0.0
    rerank_score: float | None = None
    content: str = ""
    token_count: int = 0
    doc_title: str = ""
    page: int | None = None
    parent_id: str | None = None
    metadata: dict = field(default_factory=dict)
    # 引用绑定与时效
    version_id: str | None = None
    version: int | None = None
    effective_from: date | None = None
    effective_to: date | None = None
    publish_status: str | None = None


def _trace(trace: dict | None, key: str, value) -> None:
    if trace is not None:
        trace[key] = value


async def hybrid_search(query: str, kb_ids: str | list[str], top_k: int | None = None,
                        user: AuthUser | None = None,
                        trace: dict | None = None) -> list[ScoredChunk]:
    """宽召回 → 权限/发布/版本过滤 → 融合 → rerank。

    kb_ids 可传单库 id 或多库列表；user=None 表示内部离线调用（仅按 searchable 过滤）。
    """
    cfg = settings.retrieve
    k = top_k or cfg.per_channel_top_k
    ids = [kb_ids] if isinstance(kb_ids, str) else list(kb_ids)
    if not ids:
        return []

    # 术语扩展（原问题 + 规范化问题各召回一次，候选合并取 max）
    variants = [query]
    term_hits: list[dict] = []
    if cfg.terms.enabled:
        try:
            from app.retrieval.terms import expand_queries, load_terms

            terms = await load_terms(user.department if user else None)
            expanded, term_hits = expand_queries(query, terms, cfg.terms.max_expansions)
            variants.extend(expanded)
        except Exception:
            logger.exception("术语扩展失败，降级为原问题检索")
    _trace(trace, "terms", term_hits)
    _trace(trace, "query_variants", variants)

    dense_hits: list[dict] = []
    question_hits: list[dict] = []
    sparse_hits: list[dict] = []
    for variant in variants:
        try:
            dense_vec, sparse_vec = await embed_query(variant)
        except Exception:
            logger.exception("查询向量化失败 variant=%s", variant[:30])
            continue
        for kid in ids:
            try:
                dense_hits += milvus_client.search_dense(kid, dense_vec, k)
                question_hits += milvus_client.search_question(kid, dense_vec, k)
                sparse_hits += milvus_client.search_sparse(kid, sparse_vec, k)
            except Exception:
                # 跨库检索时单库不可用（未建 collection / 连接异常）不应拖垮整个问答
                logger.exception("单库检索失败，跳过 kb_id=%s", kid)
    _trace(trace, "channel_hits", {
        "dense": len(dense_hits), "question": len(question_hits), "sparse": len(sparse_hits),
    })

    # question 召回与 dense 召回对同一 chunk 取分数最大值，视为同一路 cosine
    cosine_map: dict[str, float] = {}
    for h in dense_hits:
        cosine_map[h["chunk_id"]] = max(cosine_map.get(h["chunk_id"], 0.0), h["score"])
    for h in question_hits:
        cosine_map[h["chunk_id"]] = max(cosine_map.get(h["chunk_id"], 0.0), h["score"])

    # sparse 分数归一化到 0-1（IP 内积除以最大值）
    sparse_map: dict[str, float] = {h["chunk_id"]: h["score"] for h in sparse_hits}
    max_sparse = max(sparse_map.values()) if sparse_map else 0.0
    if max_sparse > 0:
        sparse_map = {cid: s / max_sparse for cid, s in sparse_map.items()}

    # 融合（weighted | rrf）
    all_ids = set(cosine_map) | set(sparse_map)
    scored: dict[str, ScoredChunk] = {}
    if cfg.fusion.mode == "rrf":
        rrf_k = 60
        rank_dense = {h["chunk_id"]: i for i, h in enumerate(
            sorted(dense_hits + question_hits, key=lambda x: -x["score"]))}
        rank_sparse = {h["chunk_id"]: i for i, h in enumerate(sparse_hits)}
        for cid in all_ids:
            s = 0.0
            if cid in rank_dense:
                s += 1.0 / (rrf_k + rank_dense[cid])
            if cid in rank_sparse:
                s += 1.0 / (rrf_k + rank_sparse[cid])
            scored[cid] = ScoredChunk(chunk_id=cid, score=s)
    else:
        w = cfg.fusion.vector_weight
        for cid in all_ids:
            cos = cosine_map.get(cid, 0.0)
            full = sparse_map.get(cid, 0.0)
            scored[cid] = ScoredChunk(chunk_id=cid, score=w * cos + (1 - w) * full,
                                      cosine=cos, fulltext=full)

    # 版本/发布/权限过滤：回 PG 过滤 searchable + 文档授权 + 生效期 + 版本状态
    candidates = sorted(scored.values(), key=lambda x: -x.score)[: cfg.rerank.candidate_pool_max]
    candidates = await _filter_authorized(candidates, ids, user, trace)

    if not candidates:
        _trace(trace, "rerank", {"best_score": None, "passed": 0, "top": []})
        return []
    texts = await _load_contents(candidates)
    scores = await rerank_api(query, texts)
    for c, s in zip(candidates, scores):
        c.rerank_score = float(s)
    passed = [c for c in candidates if c.rerank_score >= cfg.rerank.score_threshold]
    passed.sort(key=lambda x: -(c.rerank_score or 0))
    result = passed[: cfg.rerank.top_n]

    # 兜底：rerank 全未过阈值时保留语义/关键词候选；是否可用由上层低相关度判定决定
    if not result and cfg.relevance.allow_fallback:
        v_top = sorted(candidates, key=lambda x: -(x.cosine or 0))[:3]
        s_top = sorted(candidates, key=lambda x: -(x.fulltext or 0))[:3]
        seen: set[str] = set()
        fallback: list[ScoredChunk] = []
        for c in v_top + s_top:
            if c.chunk_id not in seen:
                seen.add(c.chunk_id)
                fallback.append(c)
        fallback = fallback[: cfg.rerank.top_n]
        logger.warning(
            "rerank 通过=0, 降级 vector+sparse-top%d (threshold=%.2f, v=%d s=%d)",
            len(fallback), cfg.rerank.score_threshold, len(v_top), len(s_top),
        )
        result = fallback

    _trace(trace, "rerank", {
        "best_score": max((c.rerank_score or 0) for c in result) if result else None,
        "passed": len(passed),
        "top": [{"chunk_id": c.chunk_id, "score": round(c.rerank_score or 0, 4)}
                for c in sorted(candidates, key=lambda x: -(x.rerank_score or 0))[:20]],
    })
    logger.info("检索 %s: 候选%d → 授权后%d → rerank通过%d → 取%d",
                query[:20], len(scored), len(candidates), len(passed), len(result))
    return result


async def _filter_authorized(candidates: list[ScoredChunk], kb_ids: list[str],
                             user: AuthUser | None, trace: dict | None) -> list[ScoredChunk]:
    """回 PG 做三重过滤：searchable、文档授权/发布/生效期、版本状态。"""
    from app.db.session import AsyncSessionLocal
    from app.models.entities import Chunk as ChunkORM
    from app.models.entities import Document, DocumentVersion

    from sqlalchemy import and_, or_

    today = date.today()
    version_window = and_(
        DocumentVersion.status.in_(("active", "superseded")),
        or_(DocumentVersion.effective_from.is_(None), DocumentVersion.effective_from <= today),
        or_(DocumentVersion.effective_to.is_(None), DocumentVersion.effective_to >= today),
    )
    ids = [c.chunk_id for c in candidates]
    async with AsyncSessionLocal() as session:
        # 仅 searchable + 版本状态/时效，用于统计“权限/发布”淘汰数
        eligible_ids = set((await session.execute(
            select(ChunkORM.id)
            .join(DocumentVersion, DocumentVersion.id == ChunkORM.version_id)
            .where(
                ChunkORM.id.in_(ids),
                ChunkORM.searchable.is_(True),
                version_window,
            )
        )).scalars().all())

        q = (
            select(
                ChunkORM.id, ChunkORM.doc_id, ChunkORM.parent_id, ChunkORM.meta,
                ChunkORM.version_id, Document.title, Document.publish_status,
                DocumentVersion.version, DocumentVersion.effective_from, DocumentVersion.effective_to,
            )
            .join(Document, Document.id == ChunkORM.doc_id)
            .join(DocumentVersion, DocumentVersion.id == ChunkORM.version_id)
            .where(
                ChunkORM.id.in_(ids),
                ChunkORM.searchable.is_(True),
                version_window,
            )
        )
        if user is not None:
            q = q.where(document_search_condition(user))
        rows = (await session.execute(q)).all()

    valid = {r.id: r for r in rows}
    out: list[ScoredChunk] = []
    for c in candidates:
        r = valid.get(c.chunk_id)
        if r is None:
            continue
        c.doc_id = r.doc_id
        c.parent_id = r.parent_id
        c.metadata = r.meta or {}
        c.doc_title = r.title or ""
        c.page = (r.meta or {}).get("page")
        c.version_id = r.version_id
        c.version = r.version
        c.effective_from = r.effective_from
        c.effective_to = r.effective_to
        c.publish_status = r.publish_status
        out.append(c)

    _trace(trace, "filter", {
        "candidates": len(candidates),
        "searchable_or_version_dropped": len(candidates) - len(eligible_ids),
        "acl_or_publish_dropped": len(eligible_ids) - len(valid),
        "kept": len(out),
    })
    return out


async def _load_contents(candidates: list[ScoredChunk]) -> list[str]:
    from app.db.session import AsyncSessionLocal
    from app.models.entities import Chunk as ChunkORM

    ids = [c.chunk_id for c in candidates]
    async with AsyncSessionLocal() as session:
        rows = (await session.execute(
            select(ChunkORM.id, ChunkORM.content).where(ChunkORM.id.in_(ids))
        )).all()
    content_map = {r.id: r.content for r in rows}
    for c in candidates:  # 回填内容, 供组装与展示使用
        if c.chunk_id in content_map:
            c.content = content_map[c.chunk_id]
    return [c.content for c in candidates]
