from datetime import datetime, timedelta, timezone

import jwt
from jwt import InvalidTokenError

from backend.core.config import settings


ALGORITHM = "HS256"


def create_access_token(subject: str, tenant_id: str) -> str:
    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=settings.access_token_expire_minutes
    )
    payload = {"sub": subject, "tenant_id": tenant_id, "exp": expires_at}
    return jwt.encode(payload, settings.secret_key, algorithm=ALGORITHM)


def decode_access_token(token: str) -> dict:
    try:
        payload = jwt.decode(token, settings.secret_key, algorithms=[ALGORITHM])
        if not payload.get("sub") or not payload.get("tenant_id"):
            raise InvalidTokenError("Required token claims are missing.")
        return payload
    except InvalidTokenError as exc:
        raise ValueError("Invalid or expired access token.") from exc
