from sqlalchemy.orm import Session

from backend.models.audit_log import AuditLog


def write_audit_log(
    db: Session,
    action: str,
    user_id: int | None = None,
    tenant_id: str | None = None,
    detail: str = "",
) -> None:
    db.add(
        AuditLog(
            action=action,
            user_id=user_id,
            tenant_id=tenant_id,
            detail=detail[:1000],
        )
    )
    db.commit()
