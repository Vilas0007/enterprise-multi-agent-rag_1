from pydantic import BaseModel


class DocumentUploadResponse(BaseModel):
    document_id: int
    filename: str
    stored_name: str
    size_bytes: int
    tenant_id: str
    chunk_count: int
    status: str
