"""PDF text extraction and normalization helpers."""
import re
import pymupdf


def extract_pdf_pages(data: bytes) -> list[str]:
    with pymupdf.open(stream=data, filetype="pdf") as document:
        return [re.sub(r"\s+", " ", page.get_text()).strip() for page in document]
