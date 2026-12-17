"""
chunk.py — Section-aware text chunking

WHAT THIS DOES:
    Takes the extracted pages from ingest.py and splits them into
    smaller pieces (chunks) that are the right size for embedding
    and searching. Each chunk carries metadata about which paper,
    section, and page it came from.

WHY CHUNKS:
    Embedding models work best on passages of 400-600 tokens.
    A full paper is thousands of tokens. By splitting into chunks,
    each piece is focused on one idea, and search can find the
    exact paragraph that answers your question.

HOW IT WORKS:
    1. Groups text by section (Introduction, Methods, etc.)
    2. Splits sections into paragraphs
    3. Merges small paragraphs, splits large ones
    4. Adds 2-sentence overlap between chunks for context
    5. Tags each chunk with metadata
"""

import re


# Sections to skip — they add noise, not useful content
SKIP_SECTIONS = {
    "references", "bibliography", "acknowledgements",
    "acknowledgments", "supplementary", "supporting information",
}

# Rough token estimate: 1 token ≈ 4 characters
TARGET_CHUNK_TOKENS = 500
MIN_CHUNK_TOKENS = 100
MAX_CHUNK_TOKENS = 800
OVERLAP_SENTENCES = 2


def estimate_tokens(text: str) -> int:
    """Rough token count: ~4 chars per token."""
    return len(text) // 4


def split_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [s.strip() for s in parts if s.strip()]


def is_citation_heading(line: str) -> bool:
    """
    Reject lines that look like citation strings, not real headings.
    Example: "RNA. 2009; 15:1233-1240" is a journal citation.
    """
    if re.search(r'\d{4}\s*[;:]\s*\d+', line):
        return True
    if re.search(r'\d+\s*[-–]\s*\d+', line):
        return True
    return False


def should_skip_section(section_name: str) -> bool:
    """Check if this section should be excluded from chunks."""
    clean = section_name.strip().lower()
    clean = re.sub(r"^\d+[\.\)]\s*", "", clean).strip()
    for skip in SKIP_SECTIONS:
        if clean.startswith(skip):
            return True
    return False


def chunk_paper(pages: list[dict], paper_id: str,
                metadata: dict = None) -> list[dict]:
    """
    Split extracted pages into search-ready chunks.

    Parameters:
        pages:     Output from ingest.extract_pages()
        paper_id:  Identifier for this paper (e.g. filename)
        metadata:  Optional dict with title, author, etc.

    Returns:
        List of chunk dicts with 'text', 'paper_id', 'section',
        'page', and 'metadata' keys
    """
    if metadata is None:
        metadata = {}

    # Step 1: Group text by section
    section_texts = {}
    current_section = "Unknown"

    for page in pages:
        lines = page["text"].split("\n")
        for line in lines:
            stripped = line.strip()

            if stripped and len(stripped) < 80:
                from papersidecar.ingest import is_section_heading
                if is_section_heading(stripped) and not is_citation_heading(stripped):
                    current_section = stripped

            if should_skip_section(current_section):
                continue

            if current_section not in section_texts:
                section_texts[current_section] = {
                    "text": "",
                    "page": page["page"]
                }
            section_texts[current_section]["text"] += line + "\n"

    # Step 2: Split each section into chunks
    chunks = []

    for section_name, section_data in section_texts.items():
        text = section_data["text"].strip()
        page_num = section_data["page"]

        if not text or estimate_tokens(text) < MIN_CHUNK_TOKENS:
            continue

        paragraphs = re.split(r'\n\s*\n', text)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        current_chunk = ""
        prev_overlap = ""

        for para in paragraphs:
            para_tokens = estimate_tokens(para)

            if para_tokens > MAX_CHUNK_TOKENS:
                if current_chunk:
                    chunks.append(_make_chunk(
                        prev_overlap + current_chunk, paper_id,
                        section_name, page_num, metadata
                    ))
                    prev_overlap = _get_overlap(current_chunk)
                    current_chunk = ""

                sentences = split_sentences(para)
                sent_chunk = ""
                for sent in sentences:
                    if estimate_tokens(sent_chunk + " " + sent) > TARGET_CHUNK_TOKENS and sent_chunk:
                        chunks.append(_make_chunk(
                            prev_overlap + sent_chunk, paper_id,
                            section_name, page_num, metadata
                        ))
                        prev_overlap = _get_overlap(sent_chunk)
                        sent_chunk = sent
                    else:
                        sent_chunk = (sent_chunk + " " + sent).strip()
                if sent_chunk:
                    current_chunk = sent_chunk
                continue

            combined = (current_chunk + "\n\n" + para).strip()
            if estimate_tokens(combined) > TARGET_CHUNK_TOKENS and current_chunk:
                chunks.append(_make_chunk(
                    prev_overlap + current_chunk, paper_id,
                    section_name, page_num, metadata
                ))
                prev_overlap = _get_overlap(current_chunk)
                current_chunk = para
            else:
                current_chunk = combined

        if current_chunk and estimate_tokens(current_chunk) >= MIN_CHUNK_TOKENS:
            chunks.append(_make_chunk(
                prev_overlap + current_chunk, paper_id,
                section_name, page_num, metadata
            ))

    return chunks


def _make_chunk(text: str, paper_id: str, section: str,
                page: int, metadata: dict) -> dict:
    """Create a chunk dict with all metadata."""
    return {
        "text": text.strip(),
        "paper_id": paper_id,
        "section": section,
        "page": page,
        "metadata": {
            "paper_id": paper_id,
            "section": section,
            "page": str(page),
            "title": metadata.get("title", ""),
            "author": metadata.get("author", ""),
        }
    }


def _get_overlap(text: str) -> str:
    """Get the last N sentences for overlap with the next chunk."""
    sentences = split_sentences(text)
    if len(sentences) <= OVERLAP_SENTENCES:
        return ""
    overlap = " ".join(sentences[-OVERLAP_SENTENCES:])
    return overlap + "\n\n"
