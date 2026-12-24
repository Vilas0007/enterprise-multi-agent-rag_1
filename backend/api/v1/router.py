"""Central API router for version 1 endpoints."""

from fastapi import APIRouter

from backend.api.v1.endpoints import auth, chat, documents, health, traces

api_router = APIRouter()

api_router.include_router(health.router)
api_router.include_router(auth.router, prefix="/api/v1")
api_router.include_router(chat.router, prefix="/api/v1")
api_router.include_router(documents.router, prefix="/api/v1")
api_router.include_router(traces.router, prefix="/api/v1")
