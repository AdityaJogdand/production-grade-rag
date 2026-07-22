import os
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.logger import logger
from app.db.models import Document, DocumentStatus
from app.db.session import get_db
from app.worker.tasks import ingest_document

router = APIRouter(prefix="/documents", tags=["Documents"])

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


@router.post("/upload", status_code=202)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """
    Accept a document upload and enqueue it for background ingestion.
    Returns immediately with the document ID and 'pending' status.
    Poll GET /documents/{id} to track progress.
    """
    # ── 1. Validate extension ─────────────────────────────
    filename = file.filename or ""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    file_type = ext.lstrip(".")

    # ── 2. Validate file size ────────────────────────────
    # Stream-read in 1 MB chunks to avoid loading entire file into RAM
    max_bytes = settings.max_file_size_mb * 1024 * 1024
    uploads_dir = os.path.abspath(settings.uploads_dir)
    os.makedirs(uploads_dir, exist_ok=True)
    tmp_path = os.path.join(uploads_dir, f"{uuid.uuid4().hex}_{filename}")

    total_bytes = 0
    try:
        with open(tmp_path, "wb") as out:
            while chunk := await file.read(1024 * 1024):  # 1 MB chunks
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed size of {settings.max_file_size_mb} MB",
                    )
                out.write(chunk)
    except HTTPException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise

    size_mb = round(total_bytes / (1024 * 1024), 3)

    # ── 3. Create Document record (status=pending) ────────
    doc = Document(
        filename=filename,
        file_type=file_type,
        file_size_mb=size_mb,
        status=DocumentStatus.pending,
        chunk_count=0,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    logger.info(f"Document created: id={doc.id} filename={filename} size={size_mb:.2f}MB → queued")

    # ── 4. Dispatch Celery task ────────────────────────────
    ingest_document.delay(doc.id, tmp_path, file_type)

    return {
        "id": doc.id,
        "filename": doc.filename,
        "file_type": doc.file_type,
        "size_mb": doc.file_size_mb,
        "status": doc.status,
        "created_at": doc.created_at.isoformat(),
        "message": "Document queued for ingestion. Poll GET /documents/{id} for status.",
    }


@router.get("/{document_id}", status_code=200)
def get_document_status(
    document_id: int,
    db: Session = Depends(get_db),
):
    """Return the current ingestion status and chunk count for a document."""
    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document {document_id} not found")

    return {
        "id": doc.id,
        "filename": doc.filename,
        "file_type": doc.file_type,
        "size_mb": doc.file_size_mb,
        "status": doc.status,
        "chunk_count": doc.chunk_count,
        "created_at": doc.created_at.isoformat(),
        "updated_at": doc.updated_at.isoformat(),
    }
