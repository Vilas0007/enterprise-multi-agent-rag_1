
"""Chat API endpoint."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.core.database import get_db
from backend.models.user import User
from backend.schemas.chat import ChatRequest, ChatResponse
from backend.security.audit import write_audit_log
from backend.security.dependencies import require_permission
from backend.services.chat_service import answer_chat

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("/", response_model=ChatResponse)
def chat(
    data: ChatRequest,
    user: User = Depends(require_permission("chat:use")),
    db: Session = Depends(get_db),
) -> dict:
    """Process a chat request for the authenticated user."""

    result = answer_chat(
        question=data.question,
        conversation_id=data.conversation_id,
        user=user,
        db=db,
    )

    # Record the actual processing outcome.
    # Do not store questions, answers, or exception messages in audit logs.
    if isinstance(result, dict) and result.get("status") != "error":
        audit_action = "chat.completed"
        audit_detail = "Chat request completed successfully."
    else:
        audit_action = "chat.failed"
        audit_detail = "Chat request processing failed."

    write_audit_log(
        db,
        audit_action,
        user.id,
        user.tenant_id,
        audit_detail,
    )

    return result
