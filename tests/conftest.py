import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import backend.models  # noqa: F401
from backend.core.config import settings
from backend.core.database import Base, get_db
from backend.main import app
from backend.models.user import Permission, Role


PERMISSIONS = [
    "chat:use",
    "documents:upload",
    "documents:read",
    "admin:manage_users",
]


@pytest.fixture
def test_database():
    # Create a separate in-memory SQLite database.
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(bind=test_engine)

    TestSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
    )

    # Create the roles and permissions required by authentication.
    db = TestSessionLocal()

    try:
        permission_rows = {}

        for permission_name in PERMISSIONS:
            permission = Permission(name=permission_name)
            db.add(permission)
            permission_rows[permission_name] = permission

        admin = Role(name="admin")
        admin.permissions = list(permission_rows.values())

        user = Role(name="user")
        user.permissions = [
            permission_rows["chat:use"],
            permission_rows["documents:upload"],
            permission_rows["documents:read"],
        ]

        db.add_all([admin, user])
        db.commit()

    finally:
        db.close()

    yield TestSessionLocal

    test_engine.dispose()


@pytest.fixture
def db_session(test_database):
    db = test_database()

    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def client(test_database, monkeypatch, tmp_path):
    # Keep uploaded test files separate from real uploaded files.
    test_upload_dir = tmp_path / "test_uploads"

    monkeypatch.setattr(
        settings,
        "upload_dir",
        str(test_upload_dir),
    )

    # Override the application's database dependency.
    def override_get_db():
        db = test_database()

        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    test_client = TestClient(app)

    yield test_client

    app.dependency_overrides.clear()
