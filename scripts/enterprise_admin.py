"""企业知识库运维命令行（不调用任何模型）。

用途：初始化账号、审核发布、术语导入、工单处理、检索诊断与治理统计。
所有命令直接读写 PostgreSQL；发布/失效逻辑与 API 共用 app.governance.lifecycle。

示例：
  python scripts/enterprise_admin.py init-admin
  python scripts/enterprise_admin.py user-add zhangsan 密码123 --role knowledge_manager --department 行政部
  python scripts/enterprise_admin.py doc-list
  python scripts/enterprise_admin.py doc-review <doc_id> approve --comment "内容核对通过"
  python scripts/enterprise_admin.py doc-publish <doc_id>
  python scripts/enterprise_admin.py publish-due
  python scripts/enterprise_admin.py term-import terms.json
  python scripts/enterprise_admin.py stats
  python scripts/enterprise_admin.py trace <log_id>
"""
from __future__ import annotations

import argparse
import csv
import getpass
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import func, select  # noqa: E402

from app.config import settings  # noqa: E402
from app.db.session import SyncSessionLocal  # noqa: E402
from app.governance import lifecycle  # noqa: E402
from app.models.entities import (  # noqa: E402
    PUBLISH_PENDING,
    ROLES,
    TICKET_STATUSES,
    AuditLog,
    Document,
    DocumentVersion,
    FeedbackTicket,
    QueryLog,
    Term,
    User,
)
from app.security.passwords import hash_password  # noqa: E402
from app.security.permissions import AuthUser  # noqa: E402

CLI_ACTOR = AuthUser(id=None, username="cli", display_name="命令行管理员", role="admin")


def _actor(session, username: str | None) -> AuthUser:
    if not username:
        return CLI_ACTOR
    user = session.execute(select(User).where(User.username == username)).scalar_one_or_none()
    if user is None:
        raise SystemExit(f"用户不存在: {username}")
    return AuthUser(id=user.id, username=user.username,
                    display_name=user.display_name or user.username,
                    role=user.role, department=user.department)


def cmd_init_admin(args) -> None:
    cfg = settings.auth.bootstrap_admin
    username = args.username or cfg.username
    password = args.password or cfg.password
    if not password:
        password = getpass.getpass("初始管理员密码: ")
    if len(password) < 6:
        raise SystemExit("密码至少 6 位")
    with SyncSessionLocal() as session:
        user = session.execute(select(User).where(User.username == username)).scalar_one_or_none()
        if user is None:
            user = User(username=username, display_name=cfg.display_name,
                        role="admin", department=args.department or cfg.department)
            session.add(user)
        user.password_hash = hash_password(password)
        user.role = "admin"
        user.is_active = True
        if args.department or cfg.department:
            user.department = args.department or cfg.department
        session.flush()
        lifecycle.audit(session, CLI_ACTOR, "init_admin", "user", user.id, {"username": username})
        session.commit()
        print(f"管理员已就绪: {username} (id={user.id})")


def cmd_user_add(args) -> None:
    if args.role not in ROLES:
        raise SystemExit(f"role 只能是 {', '.join(ROLES)}")
    with SyncSessionLocal() as session:
        if session.execute(select(User).where(User.username == args.username)).scalar_one_or_none():
            raise SystemExit("用户名已存在")
        user = User(username=args.username, display_name=args.display_name or args.username,
                    password_hash=hash_password(args.password), role=args.role,
                    department=args.department)
        session.add(user)
        session.flush()
        lifecycle.audit(session, CLI_ACTOR, "user_create", "user", user.id,
                        {"username": user.username, "role": user.role})
        session.commit()
        print(f"已创建用户 {user.username} ({user.role}, {user.department or '-'})")


def cmd_user_list(_args) -> None:
    with SyncSessionLocal() as session:
        rows = session.execute(select(User).order_by(User.created_at)).scalars().all()
        for u in rows:
            print(f"{u.id}  {u.username:<20} {u.role:<18} {u.department or '-':<10} "
                  f"{'启用' if u.is_active else '停用'}")


def cmd_user_disable(args) -> None:
    with SyncSessionLocal() as session:
        user = session.execute(select(User).where(User.username == args.username)).scalar_one_or_none()
        if user is None:
            raise SystemExit("用户不存在")
        user.is_active = False
        lifecycle.audit(session, CLI_ACTOR, "user_disable", "user", user.id, {})
        session.commit()
        print(f"已停用 {user.username}")


def cmd_doc_list(args) -> None:
    with SyncSessionLocal() as session:
        q = select(Document).order_by(Document.updated_at.desc()).limit(args.limit)
        if args.kb_id:
            q = q.where(Document.kb_id == args.kb_id)
        rows = session.execute(q).scalars().all()
        for d in rows:
            ready = session.execute(
                select(func.count()).select_from(DocumentVersion).where(
                    DocumentVersion.doc_id == d.id, DocumentVersion.status == "ready")
            ).scalar_one()
            print(f"{d.id}  {d.publish_status:<14} dept={d.department or '-':<10} "
                  f"v{d.current_version:<3} ready={ready}  {d.title}")


def _latest_version(session, doc_id: str, statuses: tuple[str, ...]):
    rows = session.execute(
        select(DocumentVersion).where(DocumentVersion.doc_id == doc_id)
        .order_by(DocumentVersion.version.desc())
    ).scalars().all()
    return next((v for v in rows if v.status in statuses), None)


def cmd_doc_check(args) -> None:
    with SyncSessionLocal() as session:
        doc = session.get(Document, args.doc_id)
        if doc is None:
            raise SystemExit("文档不存在")
        version = _latest_version(session, doc.id, ("ready", "processing", "active"))
        if version is None:
            print("没有可发布的版本")
            return
        issues = lifecycle.validate_publish(session, doc, version)
        print(f"版本 v{version.version} 发布检查: {'通过' if not issues else '未通过'}")
        for i in issues:
            print(" -", i)


def cmd_doc_review(args) -> None:
    with SyncSessionLocal() as session:
        doc = session.get(Document, args.doc_id)
        if doc is None:
            raise SystemExit("文档不存在")
        version = _latest_version(session, doc.id, ("ready", "processing"))
        if version is None:
            raise SystemExit("没有待审核版本")
        actor = _actor(session, args.as_user)
        if args.decision == "approve":
            lifecycle.approve_version(session, doc, version, actor, args.comment)
            result = lifecycle.publish_version(session, doc, version, actor, comment=args.comment)
            session.commit()
            print(json.dumps(result, ensure_ascii=False))
        else:
            lifecycle.reject_version(session, doc, version, actor, args.comment)
            session.commit()
            print(f"已驳回 v{version.version}")


def cmd_doc_publish(args) -> None:
    with SyncSessionLocal() as session:
        doc = session.get(Document, args.doc_id)
        if doc is None:
            raise SystemExit("文档不存在")
        version = _latest_version(session, doc.id, ("ready", "active"))
        if version is None:
            raise SystemExit("没有可发布版本")
        result = lifecycle.publish_version(session, doc, version, _actor(session, args.as_user),
                                           force=args.force, comment=args.comment)
        session.commit()
        print(json.dumps(result, ensure_ascii=False))


def cmd_doc_withdraw(args) -> None:
    with SyncSessionLocal() as session:
        doc = session.get(Document, args.doc_id)
        if doc is None:
            raise SystemExit("文档不存在")
        lifecycle.withdraw_document(session, doc, _actor(session, args.as_user), args.reason)
        session.commit()
        print("已撤回，检索立即停止")


def cmd_publish_due(_args) -> None:
    with SyncSessionLocal() as session:
        result = lifecycle.publish_due_versions(session)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_term_import(args) -> None:
    path = Path(args.path)
    if not path.exists():
        raise SystemExit("文件不存在")
    if path.suffix.lower() == ".json":
        items = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            items = [{"term": r.get("term"), "canonical": r.get("canonical"),
                      "synonyms": (r.get("synonyms") or "").split("|"),
                      "department": r.get("department") or None}
                     for r in csv.DictReader(f)]
    if not isinstance(items, list):
        raise SystemExit("JSON 顶层必须是数组")
    created, updated = 0, 0
    with SyncSessionLocal() as session:
        for item in items:
            term = str(item.get("term") or "").strip()
            canonical = str(item.get("canonical") or "").strip()
            if not term or not canonical:
                continue
            dept = item.get("department") or None
            row = session.execute(
                select(Term).where(Term.term == term, Term.department.is_(None) if dept is None
                                   else Term.department == dept)
            ).scalar_one_or_none()
            if row is None:
                session.add(Term(term=term, canonical=canonical,
                                 synonyms=[s.strip() for s in item.get("synonyms") or [] if s.strip()],
                                 department=dept))
                created += 1
            else:
                row.canonical = canonical
                row.synonyms = [s.strip() for s in item.get("synonyms") or [] if s.strip()]
                row.enabled = True
                updated += 1
        session.commit()
    print(f"术语导入完成: 新增 {created}, 更新 {updated}")


def cmd_tickets(args) -> None:
    with SyncSessionLocal() as session:
        q = select(FeedbackTicket).order_by(FeedbackTicket.created_at.desc()).limit(args.limit)
        if args.status:
            q = q.where(FeedbackTicket.status == args.status)
        for t in session.execute(q).scalars().all():
            print(f"{t.id}  {t.status:<12} dept={t.department or '-':<10} "
                  f"reason={t.reason:<12} {str(t.query)[:40]}")


def cmd_ticket_update(args) -> None:
    if args.status and args.status not in TICKET_STATUSES:
        raise SystemExit(f"status 只能是 {', '.join(TICKET_STATUSES)}")
    with SyncSessionLocal() as session:
        ticket = session.get(FeedbackTicket, args.ticket_id)
        if ticket is None:
            raise SystemExit("工单不存在")
        if args.status:
            ticket.status = args.status
            if args.status == "closed":
                from datetime import datetime, timezone
                ticket.closed_at = datetime.now(timezone.utc)
        if args.resolution:
            ticket.resolution = args.resolution
        lifecycle.audit(session, _actor(session, args.as_user), "ticket_update", "ticket",
                        ticket.id, {"status": ticket.status})
        session.commit()
        print(f"工单 {ticket.id} -> {ticket.status}")


def cmd_stats(args) -> None:
    from datetime import datetime, timedelta, timezone

    since = datetime.now(timezone.utc) - timedelta(days=args.days)
    with SyncSessionLocal() as session:
        docs = session.execute(
            select(Document.publish_status, func.count()).group_by(Document.publish_status)
        ).all()
        ready = session.execute(
            select(func.count()).select_from(DocumentVersion).where(DocumentVersion.status == "ready")
        ).scalar_one()
        pending = session.execute(
            select(func.count()).select_from(Document).where(Document.publish_status == PUBLISH_PENDING)
        ).scalar_one()
        open_tickets = session.execute(
            select(func.count()).select_from(FeedbackTicket).where(
                FeedbackTicket.status.in_(("pending", "processing", "revised", "verifying")))
        ).scalar_one()
        refusals = session.execute(
            select(QueryLog.refusal_reason, func.count()).where(
                QueryLog.created_at >= since, QueryLog.refused.is_(True)
            ).group_by(QueryLog.refusal_reason)
        ).all()
        top = session.execute(
            select(QueryLog.query, func.count().label("n")).where(
                QueryLog.created_at >= since, QueryLog.refused.is_(True)
            ).group_by(QueryLog.query).order_by(func.count().desc()).limit(10)
        ).all()
        expired = session.execute(
            select(func.count()).select_from(Document).where(
                Document.effective_to.isnot(None), Document.effective_to < date.today(),
                Document.publish_status == "published")
        ).scalar_one()

    print("文档发布状态:", {s: n for s, n in docs})
    print(f"待审核文档: {pending}  待发布版本: {ready}  已过失效日未下架: {expired}")
    print(f"未关闭工单: {open_tickets}")
    print("拒答原因:", {r or "unknown": n for r, n in refusals})
    print("高频无答案问题:")
    for q, n in top:
        print(f"  {n:>4}  {q}")


def cmd_trace(args) -> None:
    with SyncSessionLocal() as session:
        log = session.get(QueryLog, args.log_id)
        if log is None:
            raise SystemExit("问答记录不存在")
        print("query:", log.query)
        print("route:", log.route, "refused:", log.refused, "reason:", log.refusal_reason)
        print("trace:", json.dumps(log.trace, ensure_ascii=False, indent=2))
        print("citations:", json.dumps(log.citations, ensure_ascii=False, indent=2))
        print("citation_status:", json.dumps(lifecycle.citation_status(session, log.citations),
                                             ensure_ascii=False, indent=2))


def cmd_audit(args) -> None:
    with SyncSessionLocal() as session:
        q = select(AuditLog).order_by(AuditLog.created_at.desc()).limit(args.limit)
        if args.action:
            q = q.where(AuditLog.action == args.action)
        for a in session.execute(q).scalars().all():
            print(f"{a.created_at}  {a.action:<20} {a.actor_name or '-':<16} {a.target_id or '-'}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EnterpriseKnowledgeRAG 运维命令")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("init-admin", help="创建或重置初始管理员")
    s.add_argument("--username")
    s.add_argument("--password")
    s.add_argument("--department")
    s.set_defaults(func=cmd_init_admin)

    s = sub.add_parser("user-add")
    s.add_argument("username")
    s.add_argument("password")
    s.add_argument("--role", default="employee")
    s.add_argument("--department")
    s.add_argument("--display-name")
    s.set_defaults(func=cmd_user_add)

    s = sub.add_parser("user-list")
    s.set_defaults(func=cmd_user_list)

    s = sub.add_parser("user-disable")
    s.add_argument("username")
    s.set_defaults(func=cmd_user_disable)

    s = sub.add_parser("doc-list")
    s.add_argument("--kb-id")
    s.add_argument("--limit", type=int, default=50)
    s.set_defaults(func=cmd_doc_list)

    s = sub.add_parser("doc-check")
    s.add_argument("doc_id")
    s.set_defaults(func=cmd_doc_check)

    s = sub.add_parser("doc-review")
    s.add_argument("doc_id")
    s.add_argument("decision", choices=["approve", "reject"])
    s.add_argument("--comment")
    s.add_argument("--as-user")
    s.set_defaults(func=cmd_doc_review)

    s = sub.add_parser("doc-publish")
    s.add_argument("doc_id")
    s.add_argument("--force", action="store_true")
    s.add_argument("--comment")
    s.add_argument("--as-user")
    s.set_defaults(func=cmd_doc_publish)

    s = sub.add_parser("doc-withdraw")
    s.add_argument("doc_id")
    s.add_argument("--reason")
    s.add_argument("--as-user")
    s.set_defaults(func=cmd_doc_withdraw)

    s = sub.add_parser("publish-due")
    s.set_defaults(func=cmd_publish_due)

    s = sub.add_parser("term-import")
    s.add_argument("path")
    s.set_defaults(func=cmd_term_import)

    s = sub.add_parser("tickets")
    s.add_argument("--status")
    s.add_argument("--limit", type=int, default=50)
    s.set_defaults(func=cmd_tickets)

    s = sub.add_parser("ticket-update")
    s.add_argument("ticket_id")
    s.add_argument("--status")
    s.add_argument("--resolution")
    s.add_argument("--as-user")
    s.set_defaults(func=cmd_ticket_update)

    s = sub.add_parser("stats")
    s.add_argument("--days", type=int, default=7)
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("trace")
    s.add_argument("log_id")
    s.set_defaults(func=cmd_trace)

    s = sub.add_parser("audit")
    s.add_argument("--action")
    s.add_argument("--limit", type=int, default=50)
    s.set_defaults(func=cmd_audit)
    return p


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
