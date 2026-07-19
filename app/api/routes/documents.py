from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.logger import logger
from app.db.models import Document
from app.db.session import get_db

router = APIRouter(prefix="/documents", tags=["Documents"])

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_FILE_SIZE_MB = 50


@router.post("/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Upload a document (PDF, DOCX, TXT, MD)."""

    # Validate file extension
    filename = file.filename or ""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    # Validate file size
    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)

    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Max allowed: {MAX_FILE_SIZE_MB} MB",
        )

    # Save metadata to DB
    doc = Document(filename=filename)
    db.add(doc)
    db.commit()
    db.refresh(doc)

    logger.info(f"Document uploaded: id={doc.id} filename={doc.filename} size={size_mb:.2f}MB")

    return {
        "id": doc.id,
        "filename": doc.filename,
        "size_mb": round(size_mb, 3),
        "created_at": doc.created_at.isoformat(),
        "message": "Document uploaded successfully",
    }
