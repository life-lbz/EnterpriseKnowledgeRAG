"""规则检索通道：元数据精确命中（如"《法名》第X条"）→ 命中即直出原文；未命中降级 hybrid。"""
from __future__ import annotations

import logging
import re
from datetime import date

from sqlalchemy import String, cast, or_, select

from app.models.entities import Chunk, Document, DocumentVersion, LawArticle
from app.security.permissions import AuthUser, document_search_condition

logger = logging.getLogger(__name__)

_RULE_PATTERN_STRONG = re.compile(r"《(?P<law>[^》]{2,60})》\s*(?:的\s*)?第(?P<art>[一二三四五六七八九十百千零\d]+)条")


async def rule_lookup(query: str, kb_ids: str | list[str], user: AuthUser | None = None):
    """强模式精确命中：返回 (chunks, law_name)；chunks=None 表示未命中需降级 hybrid。

    kb_ids 支持单库 id 或多库列表（跨库综合问答时用于全库查找同一法条）。
    user 非空时按文档权限/发布/生效期过滤，未授权法条不得直出原文。
    """
    from app.db.session import AsyncSessionLocal
    from app.retrieval.retriever import ScoredChunk

    m = _RULE_PATTERN_STRONG.search(query)
    if not m:
        return None, None
    law_name, article_no = m.group("law"), f"第{m.group('art')}条"
    ids = [kb_ids] if isinstance(kb_ids, str) else list(kb_ids)
    if not ids:
        return None, law_name

    async with AsyncSessionLocal() as session:
        q = (
            select(LawArticle, Chunk, Document.title, DocumentVersion.version,
                   DocumentVersion.effective_from, DocumentVersion.effective_to)
            .join(Document, Document.id == LawArticle.doc_id)
            .join(Chunk, Chunk.doc_id == LawArticle.doc_id)
            .join(DocumentVersion, DocumentVersion.id == Chunk.version_id)
            .where(
                Document.kb_id.in_(ids),
                LawArticle.law_name == law_name,
                LawArticle.article_no == article_no,
                # 只取当前生效版本的法条，避免历史版本重复返回
                LawArticle.version == cast(Document.current_version, String),
                Chunk.meta["article_no"].astext == article_no,
                Chunk.searchable.is_(True),
                DocumentVersion.status.in_(("active", "superseded")),
                or_(DocumentVersion.effective_from.is_(None),
                    DocumentVersion.effective_from <= date.today()),
                or_(DocumentVersion.effective_to.is_(None),
                    DocumentVersion.effective_to >= date.today()),
            )
        )
        if user is not None:
            q = q.where(document_search_condition(user))
        rows = (await session.execute(q.limit(10))).all()

    if not rows:
        return None, law_name

    out = [
        ScoredChunk(
            chunk_id=chunk.id, doc_id=chunk.doc_id, score=1.0, rerank_score=1.0,
            content=chunk.content, doc_title=title, parent_id=chunk.parent_id,
            page=(chunk.meta or {}).get("page"), metadata=chunk.meta or {},
            version_id=chunk.version_id, version=v_no,
            effective_from=eff_from, effective_to=eff_to, publish_status="published",
        )
        for la, chunk, title, v_no, eff_from, eff_to in rows
    ]
    return out, law_name
