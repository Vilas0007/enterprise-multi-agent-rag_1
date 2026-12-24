
"""LangGraph node for tenant-safe document management."""

import logging
import re
from typing import Any, Callable

from sqlalchemy.orm import Session

from backend.agents.state import AgentState
from backend.repositories.document_repository import (
    get_document_by_id,
    list_tenant_documents,
)

logger = logging.getLogger(__name__)

UPLOAD_PHRASES = (
    "upload document",
    "upload a document",
    "upload file",
    "upload a file",
)

SUPPORTED_STATUSES = {
    "uploaded",
    "completed",
    "indexed",
    "indexing_failed",
}


def _extract_document_id(question: str) -> int | None:
    """Extract an explicitly mentioned document or file ID."""

    match = re.search(
        r"\b(?:document|file)\s*(?:id\s*)?#?\s*(\d+)\b",
        question,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    return int(match.group(1))


def _extract_status(question: str) -> str | None:
    """Extract a supported ingestion status."""

    normalized = question.lower()

    for status in SUPPORTED_STATUSES:
        if re.search(rf"\b{re.escape(status)}\b", normalized):
            return status

    return None


def _extract_filename_query(question: str) -> str | None:
    """Extract a filename or search term from the request."""

    patterns = (
        r"\b(?:named|called)\s+(.+)$",
        r"\bfilename\s+(?:is\s+)?(.+)$",
        r"\bsearch\s+(?:my\s+)?documents?\s+for\s+(.+)$",
        r"\bfind\s+(?:my\s+)?documents?\s+for\s+(.+)$",
    )

    for pattern in patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)

        if match:
            value = match.group(1).strip().strip("\"'.,!?")

            if value:
                return value

    return None


def _document_summary(document: Any) -> dict[str, Any]:
    """Convert a database document into a safe API response."""

    return {
        "document_id": document.id,
        "filename": document.filename,
        "size_bytes": document.size_bytes,
        "content_type": document.content_type,
        "ingestion_status": document.ingestion_status,
        "created_at": document.created_at.isoformat(),
    }


def create_document_node(
    *,
    db: Session,
) -> Callable[[AgentState], dict[str, Any]]:
    """Create a LangGraph node for document-management requests."""

    def document_node(state: AgentState) -> dict[str, Any]:
        question = state.get("question", "")

        if not isinstance(question, str) or not question.strip():
            return {
                "agent_output": {
                    "status": "error",
                    "message": "A valid document request is required.",
                    "documents": [],
                }
            }

        tenant_id = state.get("tenant_id")
        permissions = state.get("permissions", [])

        if not isinstance(tenant_id, str) or not tenant_id.strip():
            return {
                "agent_output": {
                    "status": "error",
                    "message": "A valid tenant is required.",
                    "documents": [],
                }
            }

        if not isinstance(permissions, list) or not all(
            isinstance(permission, str)
            for permission in permissions
        ):
            return {
                "agent_output": {
                    "status": "error",
                    "message": "Invalid permission information.",
                    "documents": [],
                }
            }

        normalized_question = question.lower().strip()

        # Upload remains the responsibility of the existing upload API.
        is_upload_request = any(
            phrase in normalized_question
            for phrase in UPLOAD_PHRASES
        )

        if is_upload_request:
            if "documents:upload" not in permissions:
                return {
                    "agent_output": {
                        "status": "permission_denied",
                        "message": (
                            "You do not have permission to upload documents."
                        ),
                        "documents": [],
                    }
                }

            return {
                "agent_output": {
                    "status": "upload_required",
                    "message": (
                        "Please use the document upload endpoint "
                        "to upload your file."
                    ),
                    "documents": [],
                }
            }

        # All document-reading operations require this permission.
        if "documents:read" not in permissions:
            return {
                "agent_output": {
                    "status": "permission_denied",
                    "message": "You do not have permission to view documents.",
                    "documents": [],
                }
            }

        try:
            # Document detail lookup.
            document_id = _extract_document_id(question)

            if document_id is not None:
                document = get_document_by_id(
                    db,
                    document_id=document_id,
                    tenant_id=tenant_id,
                )

                if document is None:
                    return {
                        "agent_output": {
                            "status": "not_found",
                            "message": (
                                "The requested document was not found."
                            ),
                            "documents": [],
                        }
                    }

                summary = _document_summary(document)

                return {
                    "agent_output": {
                        "status": "success",
                        "message": "Document details retrieved successfully.",
                        "documents": [summary],
                    }
                }

            # Extract optional search and filtering parameters.
            filename_query = _extract_filename_query(question)
            ingestion_status = _extract_status(question)

            limit_match = re.search(
                r"\blimit\s+(\d+)\b",
                normalized_question,
            )
            offset_match = re.search(
                r"\boffset\s+(\d+)\b",
                normalized_question,
            )

            limit = int(limit_match.group(1)) if limit_match else 50
            offset = int(offset_match.group(1)) if offset_match else 0

            # Keep the requested page size within a safe maximum.
            if limit < 1 or limit > 100 or offset < 0:
                return {
                    "agent_output": {
                        "status": "invalid_request",
                        "message": (
                            "Limit must be between 1 and 100, "
                            "and offset cannot be negative."
                        ),
                        "documents": [],
                    }
                }

            # Build repository filters only when they are provided.
            repository_options = {}

            if filename_query is not None:
                repository_options["filename_query"] = filename_query

            if ingestion_status is not None:
                repository_options["ingestion_status"] = ingestion_status

            # Repository query is always restricted to this tenant.
            documents = list_tenant_documents(
                db,
                tenant_id=tenant_id,
                limit=limit,
                offset=offset,
                **repository_options,
            )

            document_summaries = [
                _document_summary(document)
                for document in documents
            ]

            # Handle empty results without breaking existing tests.
            if not document_summaries:
                if filename_query is None and ingestion_status is None:
                    message = (
                        "No matching documents were found because "
                        "you have not uploaded any documents yet."
                    )
                else:
                    message = "No matching documents were found."
            else:
                message = (
                    f"Found {len(document_summaries)} document(s) "
                    "belonging to your organization."
                )

            return {
                "agent_output": {
                    "status": "success",
                    "message": message,
                    "documents": document_summaries,
                }
            }

        except Exception:
            logger.exception(
                "Document management operation failed for tenant %s",
                tenant_id,
            )

            return {
                "agent_output": {
                    "status": "error",
                    "message": "Unable to retrieve documents at this time.",
                    "documents": [],
                }
            }

    return document_node
