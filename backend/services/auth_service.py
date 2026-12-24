from uuid import uuid4

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from backend.models.user import Role, User
from backend.security.audit import write_audit_log
from backend.security.jwt_handler import create_access_token
from backend.security.password import hash_password, verify_password
from backend.security.rbac import get_user_roles
from backend.schemas.auth import RegisterRequest


DEFAULT_PERMISSIONS = [
    "chat:use",
    "documents:upload",
    "documents:read",
    "admin:manage_users",
]


def register_user(db: Session, data: RegisterRequest) -> tuple[User, str]:
    existing = db.query(User).filter(User.email == data.email.lower()).first()
    if existing:
        raise HTTPException(
            status_code=409, detail="An account with this email already exists."
        )

    # The first account becomes the local bootstrap administrator.
    existing_users = db.query(User).count()
    role_name = "admin" if existing_users == 0 else "user"

    role = db.query(Role).filter(Role.name == role_name).first()
    if role is None:
        role = Role(name=role_name)
        db.add(role)
        db.flush()

    user = User(
        email=data.email.lower(),
        full_name=data.full_name.strip(),
        hashed_password=hash_password(data.password),
        tenant_id=str(uuid4()),
        is_active=True,
    )
    user.roles.append(role)
    db.add(user)
    db.commit()
    db.refresh(user)

    write_audit_log(db, "user.registered", user.id, user.tenant_id, f"role={role_name}")
    token = create_access_token(str(user.id), user.tenant_id)
    return user, token


def authenticate_user(db: Session, email: str, password: str) -> tuple[User, str]:
    user = db.query(User).filter(User.email == email.lower()).first()
    if user is None or not verify_password(password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password.",
        )
    if not user.is_active:
        raise HTTPException(status_code=403, detail="This account is inactive.")

    write_audit_log(db, "user.login", user.id, user.tenant_id)
    return user, create_access_token(str(user.id), user.tenant_id)


def user_response_data(user: User) -> dict:
    return {
        "id": user.id,
        "email": user.email,
        "full_name": user.full_name,
        "tenant_id": user.tenant_id,
        "roles": sorted(get_user_roles(user)),
    }
