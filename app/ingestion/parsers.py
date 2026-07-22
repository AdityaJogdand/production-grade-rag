import io

import fitz  # PyMuPDF
import docx

from app.core.logger import logger


def parse_pdf(content: bytes) -> str:
    """Extract text from a PDF file."""
    text_parts = []

    with fitz.open(stream=content, filetype="pdf") as doc:
        page_count = doc.page_count
        for page_num, page in enumerate(doc, start=1):
            page_text = page.get_text().strip()
            if page_text:
                text_parts.append(page_text)
            logger.debug(f"PDF page {page_num}/{page_count} parsed")

    extracted = "\n\n".join(text_parts)
    logger.info(f"PDF parsed: {page_count} pages, {len(extracted)} characters")
    return extracted


def parse_docx(content: bytes) -> str:
    """Extract text from a DOCX file."""
    doc = docx.Document(io.BytesIO(content))

    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    extracted = "\n\n".join(paragraphs)

    logger.info(f"DOCX parsed: {len(doc.paragraphs)} paragraphs, {len(extracted)} characters")
    return extracted


def parse_txt(content: bytes) -> str:
    """Extract text from a TXT or MD file."""
    extracted = content.decode("utf-8", errors="replace").strip()
    logger.info(f"TXT/MD parsed: {len(extracted)} characters")
    return extracted


def parse_document(content: bytes, file_type: str) -> str:
    """
    Route to the correct parser based on file type.
    Returns the extracted plain text.
    """
    parsers = {
        "pdf":  parse_pdf,
        "docx": parse_docx,
        "txt":  parse_txt,
        "md":   parse_txt,
    }

    parser = parsers.get(file_type)
    if not parser:
        raise ValueError(f"No parser available for file type: {file_type}")

    text = parser(content)

    if not text.strip():
        raise ValueError("Document appears to be empty or contains no extractable text")

    return text
