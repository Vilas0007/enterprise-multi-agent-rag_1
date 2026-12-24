from fastapi import HTTPException, status

from backend.models.user import User


def ensure_same_tenant(user: User, resource_tenant_id: str) -> None:
    if user.tenant_id != resource_tenant_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Resource not found.",
        )
