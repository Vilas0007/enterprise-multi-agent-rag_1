from backend.core.database import Base, SessionLocal, engine
import backend.models  # noqa: F401
from backend.models.user import Permission, Role


PERMISSIONS = [
    "chat:use",
    "documents:upload",
    "documents:read",
    "admin:manage_users",
]


def initialize_database() -> None:
    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    try:
        permission_rows = {}
        for permission_name in PERMISSIONS:
            permission = db.query(Permission).filter_by(name=permission_name).first()
            if permission is None:
                permission = Permission(name=permission_name)
                db.add(permission)
                db.flush()
            permission_rows[permission_name] = permission

        admin = db.query(Role).filter_by(name="admin").first()
        if admin is None:
            admin = Role(name="admin")
            db.add(admin)
        admin.permissions = list(permission_rows.values())

        user = db.query(Role).filter_by(name="user").first()
        if user is None:
            user = Role(name="user")
            db.add(user)
        user.permissions = [
            permission_rows["chat:use"],
            permission_rows["documents:upload"],
            permission_rows["documents:read"],
        ]
        db.commit()
    finally:
        db.close()
    print("Database tables and starter roles/permissions are ready.")


if __name__ == "__main__":
    initialize_database()
