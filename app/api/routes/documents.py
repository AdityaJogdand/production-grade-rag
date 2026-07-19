from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session

from app.core.logger import logger
from app.db.models import Chunk, Document, DocumentStatus
from app.db.session import get_db
from app.embeddings.embedder import embed_texts
from app.ingestion.chunker import chunk_text
from app.ingestion.parsers import parse_document

router = APIRouter(prefix="/documents", tags=["Documents"])

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}
MAX_FILE_SIZE_MB = 50


@router.post("/upload", status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Upload and fully ingest a document (PDF, DOCX, TXT, MD)."""

    # ── 1. Validate file extension ────────────────────────
    filename = file.filename or ""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    file_type = ext.lstrip(".")

    # ── 2. Read and validate file size ───────────────────
    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)

    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({size_mb:.1f} MB). Max allowed: {MAX_FILE_SIZE_MB} MB",
        )

    # ── 3. Create Document record (status=pending) ───────
    doc = Document(
        filename=filename,
        file_type=file_type,
        file_size_mb=round(size_mb, 3),
        status=DocumentStatus.pending,
        chunk_count=0,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    logger.info(f"Document created: id={doc.id} filename={doc.filename} size={size_mb:.2f}MB")

    try:
        # ── 4. Parse raw text from file ──────────────────
        doc.status = DocumentStatus.processing
        db.commit()

        text = parse_document(contents, file_type)
        logger.info(f"Document id={doc.id} parsed: {len(text)} characters")

        # ── 5. Chunk the text ────────────────────────────
        chunks = chunk_text(text)
        logger.info(f"Document id={doc.id} chunked: {len(chunks)} chunks")

        if not chunks:
            raise ValueError("No chunks produced from document")

        # ── 6. Embed all chunks ──────────────────────────
        embeddings = embed_texts(chunks)
        logger.info(f"Document id={doc.id} embedded: {len(embeddings)} vectors")

        # ── 7. Save chunks to DB ─────────────────────────
        chunk_rows = [
            Chunk(
                document_id=doc.id,
                chunk_index=i,
                content=chunk,
                embedding=embedding,
            )
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]
        db.bulk_save_objects(chunk_rows)

        # ── 8. Mark document as completed ────────────────
        doc.status = DocumentStatus.completed
        doc.chunk_count = len(chunks)
        db.commit()
        logger.info(f"Document id={doc.id} ingestion complete: {len(chunks)} chunks stored")

    except Exception as e:
        doc.status = DocumentStatus.failed
        db.commit()
        logger.error(f"Document id={doc.id} ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

    return {
        "id": doc.id,
        "filename": doc.filename,
        "file_type": doc.file_type,
        "size_mb": doc.file_size_mb,
        "status": doc.status,
        "chunk_count": doc.chunk_count,
        "created_at": doc.created_at.isoformat(),
        "message": "Document uploaded and ingested successfully",
    }
