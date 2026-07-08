import logging
import re
from pathlib import Path

import pdfplumber

logger = logging.getLogger(__name__)


class PDFExtractionError(Exception):
    pass

def extract_text_by_page(pdf_path: Path) -> list[dict]:
    
    pages = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            if len(pdf.pages) == 0:
                raise PDFExtractionError(f"{pdf_path.name} has zero pages.")

            for page_number, page in enumerate(pdf.pages, start=1):
                raw_text = page.extract_text()
                cleaned_text = _clean_text(raw_text) if raw_text else ""

                if not cleaned_text:
                    logger.warning(
                        "No extractable text on page %d of %s "
                        "(likely scanned or blank).",
                        page_number, pdf_path.name,
                    )

                pages.append({"page_number": page_number, "text": cleaned_text})

    except PDFExtractionError:
        raise
    except Exception as e:
        raise PDFExtractionError(f"Could not open {pdf_path.name}: {e}") from e

    extracted_pages = [p for p in pages if p["text"]]
    if not extracted_pages:
        raise PDFExtractionError(
            f"{pdf_path.name} contains no extractable text on any page "
            f"(likely a scanned document with no OCR layer)."
        )

    return pages


def _clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def chunk_text_by_page(
    pages: list[dict],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[dict]:
    
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than "
            f"chunk_size ({chunk_size}), or chunking will loop forever."
        )

    chunks = []
    chunk_id = 0

    for page in pages:
        text = page["text"]
        if not text:
            continue

        start = 0
        while start < len(text):
            end = start + chunk_size
            piece = text[start:end].strip()

            if piece:
                chunks.append({
                    "chunk_id": chunk_id,
                    "page_number": page["page_number"],
                    "text": piece,
                })
                chunk_id += 1

            if end >= len(text):
                break
            start = end - chunk_overlap

    return chunks


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python backend/ingest.py <path-to-pdf>")
        sys.exit(1)

    result = extract_text_by_page(Path(sys.argv[1]))
    for page in result:
        preview = page["text"][:80] if page["text"] else "(no text extracted)"
        print(f"Page {page['page_number']}: {preview}")

    print("\n--- Chunks ---")
    chunks = chunk_text_by_page(result, chunk_size=50, chunk_overlap=15)
    for chunk in chunks:
        print(f"Chunk {chunk['chunk_id']} (page {chunk['page_number']}): {chunk['text']}")

