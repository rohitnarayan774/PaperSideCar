"""
ingest.py — PDF text extraction

WHAT THIS DOES:
    Opens a PDF file and pulls out the text from every page,
    keeping track of which page each piece of text came from.
    Also extracts basic metadata (title, author) from the PDF.

WHY:
    Before we can search a paper, we need its text in a format
    Python can work with. PDFs are complex binary files — this
    module turns them into simple Python dicts.

HOW:
    Uses PyMuPDF (imported as 'fitz') which is fast and handles
    most scientific PDFs well, including two-column layouts.
"""

import re
import fitz  # PyMuPDF


def extract_pages(pdf_path: str) -> list[dict]:
    """
    Extract text from every page of a PDF.

    Parameters:
        pdf_path: path to the PDF file

    Returns:
        List of dicts, each with:
            'page': page number (1-based)
            'text': the extracted text
    """
    doc = fitz.open(pdf_path)
    pages = []

    for i, page in enumerate(doc):
        text = page.get_text()
        if text.strip():
            pages.append({
                "page": i + 1,
                "text": text
            })

    doc.close()
    return pages


def extract_metadata(pdf_path: str) -> dict:
    """
    Pull metadata from PDF properties.

    Returns dict with 'title' and 'author' keys.
    Falls back to filename if title is missing.
    """
    doc = fitz.open(pdf_path)
    meta = doc.metadata or {}
    doc.close()

    title = meta.get("title", "").strip()
    author = meta.get("author", "").strip()

    # Many PDFs have empty or useless titles
    if not title or title.lower() in ("untitled", "microsoft word"):
        # Use filename without extension
        title = pdf_path.rsplit("/", 1)[-1].rsplit(".", 1)[0]

    return {"title": title, "author": author}


def is_section_heading(line: str) -> bool:
    """
    Guess whether a line is a section heading.

    Looks for patterns like:
        1. Introduction
        METHODS
        2.3 Data Analysis
        Results and Discussion
    """
    line = line.strip()

    # Too long for a heading
    if len(line) > 80:
        return False

    # Numbered heading: "1. Introduction" or "2.3 Methods"
    if re.match(r'^\d+[\.\)]\s+[A-Z]', line):
        return True

    # ALL CAPS heading (at least 3 chars, mostly uppercase)
    if len(line) >= 3 and line.isupper():
        return True

    # Common section names
    common = [
        "abstract", "introduction", "background", "methods",
        "methodology", "materials and methods", "results",
        "discussion", "conclusion", "conclusions",
        "results and discussion", "related work",
        "literature review", "experimental", "analysis",
        "data availability", "funding", "author contributions",
    ]
    if line.lower().strip().rstrip('.') in common:
        return True

    return False
