from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=8000,
    )

    conversation_id: str | None = Field(
        default=None,
        max_length=100,
    )


class DocumentSummary(BaseModel):
    document_id: int
    filename: str
    size_bytes: int
    content_type: str | None
    ingestion_status: str
    created_at: str


class SourceCitation(BaseModel):
    source_id: str
    document_id: int
    filename: str
    chunk_id: int
    chunk_index: int


class ChatResponse(BaseModel):
    answer: str
    conversation_id: str
    status: str

    documents: list[DocumentSummary] = Field(
        default_factory=list,
    )

    citations: list[SourceCitation] = Field(
        default_factory=list,
    )