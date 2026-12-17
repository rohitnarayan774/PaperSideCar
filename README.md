# 📚 PaperSidecar

**Your local research paper assistant — query your research article collection using any LLM.**

PaperSidecar is a lightweight RAG (Retrieval-Augmented Generation) system built for researchers. Drop in your PDFs, index them, and ask questions — answers come grounded in your actual papers, with citations.

## Why PaperSidecar?

A **sidecar** is the little one-wheeled car bolted to the side of a motorbike: it rides alongside and carries the extra load. PaperSidecar works the same way: your main machine handles search and embeddings, while the LLM runs on a secondary device (a tablet, an old laptop, a phone) over your local Wi-Fi.

**Built for researchers on low-spec hardware.** If your laptop can't run a 4B-parameter model comfortably, offload it to any secondary device running [llama.cpp](https://github.com/ggerganov/llama.cpp). Your laptop does the lightweight work (PDF extraction, embeddings, search), and the sidecar device does the heavy lifting (LLM inference).

## Features

- 🔍 **Semantic search** over your paper collection using sentence-transformers
- 📄 **Section-aware chunking** that respects paper structure (Introduction, Methods, Results, etc.)
- 💬 **Streaming answers** with paper citations and page numbers
- 🌐 **Web interface** (Gradio) for easy interaction
- 📱 **Sidecar architecture** — run the LLM on a secondary device over local Wi-Fi
- 🗄️ **Persistent storage** with ChromaDB (file-based, no server needed)
- ⏱️ **Batch indexing** with per-paper timeout and error recovery

## Architecture

```
┌─────────────────────────────────┐     HTTP (Wi-Fi)     ┌──────────────────┐
│  Your Laptop / Desktop          │ ◄──────────────────► │  Sidecar Device  │
│                                 │                      │  (tablet/phone/  │
│  PDFs → Extract → Chunk → Embed │                      │   old laptop)    │
│           │                     │                      │                  │
│      ChromaDB (search)          │  ── prompt ──►       │  llama.cpp       │
│           │                     │  ◄── tokens ──       │  + GGUF model    │
│      Gradio UI (browser)        │                      │                  │
└─────────────────────────────────┘                      └──────────────────┘
```

**Also works on a single machine** — just run llama.cpp on the same machine and point to `localhost:8080`.

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/rohitnarayan774/PaperSidecar.git
cd PaperSidecar

# Create a conda environment (recommended)
conda create -n papersidecar python=3.11 -y
conda activate papersidecar

pip install -r requirements.txt
```

### 2. Start your LLM server

On your sidecar device (or the same machine), start llama.cpp with any GGUF model:

```bash
./llama-server -m your-model.gguf -c 4096 --host 0.0.0.0 --port 8080
```

**Recommended model:** Qwen3 4B Q4_K_M (~2.5 GB) — good quality, runs on 8 GB RAM.

### 3. Index your papers

```bash
python scripts/index_papers.py /path/to/your/pdfs/ --collection mypapers
```

Options:
| Flag | Description | Default |
|------|-------------|---------|
| `--collection` | Collection name in ChromaDB | `papers` |
| `--skip-errors` | Continue if a paper fails | off |
| `--timeout` | Per-paper timeout in seconds | no limit |

### 4. Ask questions

**Web interface (recommended):**
```bash
python app.py --server http://DEVICE_IP:8080 --collection mypapers
```
Then open `http://localhost:7860` in your browser.

**Terminal (interactive):**
```bash
python -m papersidecar.ask --server http://DEVICE_IP:8080 --collection mypapers --interactive
```

**Single question:**
```bash
python -m papersidecar.ask "What methods were used?" --server http://DEVICE_IP:8080
```

## Project Structure

```
PaperSidecar/
├── app.py                      # Gradio web interface
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── papersidecar/               # Core library
│   ├── __init__.py
│   ├── ingest.py               # PDF text extraction (PyMuPDF)
│   ├── chunk.py                # Section-aware text chunking
│   ├── embed.py                # Text → vectors (all-MiniLM-L6-v2)
│   ├── store.py                # ChromaDB vector store
│   ├── generate.py             # llama.cpp streaming client
│   └── ask.py                  # RAG pipeline + CLI
├── scripts/
│   └── index_papers.py         # Batch PDF indexer
└── data/                       # Created at runtime (gitignored)
    └── chroma/                 # ChromaDB database files
```

## How It Works

1. **Ingest** — PyMuPDF extracts text from each PDF page
2. **Chunk** — Text is split into ~500-token sections, respecting paper structure. References and acknowledgements are skipped. Chunks overlap by 2 sentences for continuity.
3. **Embed** — Each chunk is converted to a 384-dimensional vector using `all-MiniLM-L6-v2`
4. **Store** — Vectors and metadata go into ChromaDB (persistent, file-based)
5. **Search** — Your question is embedded and matched against stored chunks
6. **Generate** — Top chunks become context for the LLM, which produces a cited answer

## Requirements

- Python 3.10+
- ~500 MB disk for the embedding model + ChromaDB
- A running llama.cpp server (local or on another device)
- Any GGUF model (Q4_K_M quantization recommended for low RAM)

## Tested With

- **LLM:** Qwen3 4B Q4_K_M on Android (Termux + llama.cpp)
- **Embeddings:** all-MiniLM-L6-v2 on a laptop with 8 GB RAM
- **Papers:** 60+ scientific PDFs (~4000 chunks)
- **OS:** WSL2 (Ubuntu 24.04) on Windows

## License

MIT — see [LICENSE](LICENSE)
