from fastapi import HTTPException, status

from backend.models.user import User
from backend.security.rbac import get_user_roles


def ensure_document_access(
    user: User, document_tenant_id: str, owner_user_id: int
) -> None:
    # Tenant boundary is checked first; admin role does not bypass tenant isolation.
    if user.tenant_id != document_tenant_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    if user.id != owner_user_id and "admin" not in get_user_roles(user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN, detail="Access denied."
        )
