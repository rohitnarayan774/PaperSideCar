"""
index_papers.py — Batch PDF indexer

WHAT THIS DOES:
    Processes all PDF files in a folder and indexes them into
    ChromaDB. This is how you build your searchable collection.

    Point it at a folder of PDFs and it will:
    1. Extract text from each PDF
    2. Split into chunks
    3. Embed and store in ChromaDB

USAGE:
    python scripts/index_papers.py /path/to/pdfs/
    python scripts/index_papers.py /path/to/pdfs/ --collection mypapers
    python scripts/index_papers.py /path/to/pdfs/ --skip-errors --timeout 120
"""

import os
import sys
import signal
import argparse

# Add project root to path so we can import papersidecar
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from papersidecar.ingest import extract_pages, extract_metadata
from papersidecar.chunk import chunk_paper
from papersidecar.embed import Embedder
from papersidecar.store import VectorStore


class PaperTimeout(Exception):
    """Raised when a single paper takes too long to process."""
    pass


def timeout_handler(signum, frame):
    raise PaperTimeout("Processing timed out")


def index_folder(folder_path: str, collection: str = "papers",
                 skip_errors: bool = False,
                 timeout: int = 0) -> dict:
    """
    Index all PDFs in a folder.

    Parameters:
        folder_path:  path to folder containing PDFs
        collection:   ChromaDB collection name
        skip_errors:  if True, continue on errors
        timeout:      per-paper timeout in seconds (0 = no limit)

    Returns:
        Dict with 'processed', 'failed', 'total_chunks' counts
    """
    # Find all PDFs
    pdf_files = sorted([
        f for f in os.listdir(folder_path)
        if f.lower().endswith(".pdf")
    ])

    if not pdf_files:
        print(f"No PDF files found in {folder_path}")
        return {"processed": 0, "failed": 0, "total_chunks": 0}

    print(f"Found {len(pdf_files)} PDFs in {folder_path}")
    print(f"Collection: {collection}")
    print(f"Timeout: {timeout}s per paper" if timeout else "No timeout")
    print("-" * 50)

    # Load models once (not per paper — much faster)
    embedder = Embedder()
    store = VectorStore()

    stats = {"processed": 0, "failed": 0, "total_chunks": 0}
    failed_papers = []

    for i, filename in enumerate(pdf_files, 1):
        pdf_path = os.path.join(folder_path, filename)
        paper_id = filename.rsplit(".", 1)[0]

        print(f"\n[{i}/{len(pdf_files)}] {filename}")

        # Set timeout if requested (Unix only)
        if timeout > 0:
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout)

        try:
            # Extract
            pages = extract_pages(pdf_path)
            if not pages:
                print(f"  WARNING: No text extracted, skipping")
                stats["failed"] += 1
                failed_papers.append(filename)
                continue

            metadata = extract_metadata(pdf_path)
            print(f"  Title: {metadata.get('title', 'unknown')}")
            print(f"  Pages: {len(pages)}")

            # Chunk
            chunks = chunk_paper(pages, paper_id, metadata)
            print(f"  Chunks: {len(chunks)}")

            if not chunks:
                print(f"  WARNING: No chunks produced, skipping")
                stats["failed"] += 1
                failed_papers.append(filename)
                continue

            # Store
            store.add_chunks(collection, chunks, embedder)
            stats["processed"] += 1
            stats["total_chunks"] += len(chunks)
            print(f"  ✓ Done")

        except PaperTimeout:
            print(f"  TIMEOUT: Skipped after {timeout}s")
            stats["failed"] += 1
            failed_papers.append(filename)
            if not skip_errors:
                print("Use --skip-errors to continue past failures")
                break

        except Exception as e:
            print(f"  ERROR: {e}")
            stats["failed"] += 1
            failed_papers.append(filename)
            if not skip_errors:
                print("Use --skip-errors to continue past failures")
                raise

        finally:
            # Cancel any pending alarm
            if timeout > 0:
                signal.alarm(0)

    # Summary
    print(f"\n{'='*50}")
    print(f"Indexing complete!")
    print(f"  Processed: {stats['processed']}/{len(pdf_files)}")
    print(f"  Total chunks: {stats['total_chunks']}")
    if failed_papers:
        print(f"  Failed ({len(failed_papers)}):")
        for f in failed_papers:
            print(f"    - {f}")

    return stats


def main():
    parser = argparse.ArgumentParser(
        description="PaperSidecar — Index PDFs for search"
    )
    parser.add_argument("folder",
                        help="Path to folder containing PDFs")
    parser.add_argument("--collection", default="papers",
                        help="ChromaDB collection name (default: papers)")
    parser.add_argument("--skip-errors", action="store_true",
                        help="Continue processing if a paper fails")
    parser.add_argument("--timeout", type=int, default=0,
                        help="Per-paper timeout in seconds (default: no limit)")

    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        print(f"Error: '{args.folder}' is not a directory")
        sys.exit(1)

    index_folder(args.folder, args.collection,
                 args.skip_errors, args.timeout)


if __name__ == "__main__":
    main()
