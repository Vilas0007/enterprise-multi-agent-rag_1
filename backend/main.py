
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

from backend.api.v1.router import api_router
from backend.core.config import settings
from backend.core.database import Base, engine
import backend.models  # noqa: F401 - registers SQLAlchemy models with Base.metadata


app = FastAPI(title=settings.app_name, version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(api_router)

# Collect HTTP request metrics and expose them at /metrics.
# Prometheus will scrape this endpoint.
Instrumentator().instrument(app).expose(
    app,
    endpoint="/metrics",
    include_in_schema=False,
)


@app.on_event("startup")
def create_tables() -> None:
    # Convenient for this local starter. Production should use Alembic migrations.
    Base.metadata.create_all(bind=engine)


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Enterprise Multi-Agent RAG API", "docs": "/docs"}
