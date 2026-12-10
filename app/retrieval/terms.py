"""企业术语表：简称/同义表达 → 正式名称，用于检索改写（保留原问题，合并候选）。"""
from __future__ import annotations

import logging

from sqlalchemy import or_, select

logger = logging.getLogger(__name__)


def _normalize(text: str) -> str:
    return (text or "").strip().lower()


def expand_queries(query: str, terms: list[dict], max_expansions: int = 3) -> tuple[list[str], list[dict]]:
    """返回 (扩展查询列表[不含原问题], 命中的术语)。

    纯规则替换：不做语义扩写，不改变编号/日期/否定词所在片段以外的内容。
    """
    q = query or ""
    q_low = _normalize(q)
    if not q_low or not terms:
        return [], []

    # 长词优先，避免“VPN”先于“企业VPN”匹配导致残留
    candidates: list[tuple[str, dict]] = []
    for t in terms:
        term = str(t.get("term") or "").strip()
        if not term:
            continue
        for phrase in [term, *[str(s) for s in (t.get("synonyms") or [])]]:
            phrase = phrase.strip()
            if phrase and _normalize(phrase) in q_low:
                candidates.append((phrase, t))
    candidates.sort(key=lambda x: -len(x[0]))

    queries: list[str] = []
    hits: list[dict] = []
    seen: set[str] = set()
    for phrase, t in candidates:
        if len(queries) >= max_expansions:
            break
        canonical = str(t.get("canonical") or "").strip()
        if not canonical or canonical in seen:
            continue
        if _normalize(canonical) in q_low and _normalize(canonical) != _normalize(phrase):
            continue
        # 只替换首个命中表达，避免一条查询被多次改写
        rewritten = q.replace(phrase, canonical, 1)
        if _normalize(rewritten) == q_low or rewritten in queries:
            continue
        queries.append(rewritten)
        seen.add(canonical)
        hits.append({
            "term": t.get("term"), "matched": phrase, "canonical": canonical,
            "department": t.get("department"),
        })
    return queries, hits


async def load_terms(department: str | None = None) -> list[dict]:
    """加载启用的术语（全局 + 本部门）。术语表很小，直接查库。"""
    from app.db.session import AsyncSessionLocal
    from app.models.entities import Term

    cond = Term.department.is_(None)
    if department:
        cond = or_(cond, Term.department == department)
    async with AsyncSessionLocal() as session:
        rows = (await session.execute(
            select(Term).where(Term.enabled.is_(True), cond)
        )).scalars().all()
    return [{"term": t.term, "canonical": t.canonical, "synonyms": t.synonyms or [],
             "department": t.department} for t in rows]
