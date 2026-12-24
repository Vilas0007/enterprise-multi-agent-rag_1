from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.schemas.auth import LoginRequest, RegisterRequest, TokenResponse
from backend.services.auth_service import (
    authenticate_user,
    register_user,
    user_response_data,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/register", response_model=TokenResponse, status_code=201)
def register(data: RegisterRequest, db: Session = Depends(get_db)) -> dict:
    user, token = register_user(db, data)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user_response_data(user),
    }


@router.post("/login", response_model=TokenResponse)
def login(data: LoginRequest, db: Session = Depends(get_db)) -> dict:
    user, token = authenticate_user(db, data.email, data.password)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user_response_data(user),
    }
