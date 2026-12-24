from backend.security.pii import mask_email, mask_phone
from backend.security.jwt_handler import create_access_token, decode_access_token


def test_email_masking():
    assert mask_email("vilas@example.com") == "v***@example.com"


def test_phone_masking():
    assert mask_phone("+91 9876543210") == "***3210"


def test_jwt_round_trip():
    token = create_access_token("12", "tenant-abc")
    payload = decode_access_token(token)
    assert payload["sub"] == "12"
    assert payload["tenant_id"] == "tenant-abc"
