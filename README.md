# DocuChat — Local-First Hybrid RAG AI Chatbot

A modular, CPU-friendly **Hybrid RAG + General AI** chatbot built with **FastAPI**, **Streamlit**, **ChromaDB**, **FastEmbed**, **PyMuPDF**, **SQLite**, and the **Google Gemini API**.

Upload PDFs to ask document-grounded questions with exact `[Filename, Page X]` citations, scope conversations to specific PDFs, or switch seamlessly to General AI chat—with persistent multi-session history.

---

## Features

- **Local CPU PDF Ingestion & Vector Search**
  - Extracts PDF text page-by-page using **PyMuPDF** (`pymupdf`).
  - Splits text on paragraph/sentence boundaries (~500-character chunks with ~60-character overlap) and stores `source` + 1-indexed `page` metadata.
  - Generates embeddings locally on CPU using **FastEmbed** (`BAAI/bge-small-en-v1.5`) and persists vectors in **ChromaDB** (`knowledge_base`).
- **Hybrid RAG + General AI Routing**
  - Filters retrieved chunks by relevance distance (`0.88`, with `1.05` threshold and expanded `top_k=6` for document/summary queries) so unrelated PDF text is ignored.
  - Supports **per-PDF scoping** (chat with a single PDF, multiple selected PDFs, all PDFs, or pause PDFs for pure General AI).
  - Streams answers in real time via **Gemini** (`google-genai`) with automatic fallback across `gemini-3.1-flash-lite`, `gemini-flash-lite-latest`, and `gemini-3-flash-preview`.
- **Multi-Session SQLite Memory**
  - Persists sessions and full message histories in **SQLite** (`chat.db`), auto-titling new chats from the first user prompt (35 chars).
  - Sends only the **last 6 messages** to the LLM to keep token usage and latency low.
- **Interactive Streamlit UI**
  - Tabbed sidebar (`Chats` and `PDFs`) so long chat lists never bury document controls.
  - Inline **Active PDF(s)** selector, `Use PDFs` toggle, and `📎 Upload PDF` popover right inside the chat workspace (auto-activating newly uploaded PDFs).
  - Live mode/source indicator (`📄 Using PDF` vs `🌐 Answered from General AI`) and real-time token streaming.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| Backend API | FastAPI, Uvicorn, Pydantic |
| Frontend UI | Streamlit, Requests |
| PDF Parsing | PyMuPDF |
| Local Embeddings | FastEmbed (`BAAI/bge-small-en-v1.5`) |
| Vector Store | ChromaDB (persistent local storage) |
| Chat Memory | SQLite (`sqlite3`) |
| LLM | Google Gemini (`google-genai`) |

---

## Project Structure

```text
CiteFlow/
├── app/
│   ├── config.py      # Loads .env settings (GEMINI_API_KEY, LLM_MODEL, paths)
│   ├── ingest.py      # DocumentIngestor: PDF extraction, chunking, embeddings, ChromaDB
│   ├── memory.py      # ChatMemory: SQLite multi-session & sliding-window history
│   ├── rag.py         # RAGEngine: hybrid retrieval, Gemini streaming, model fallback
│   └── main.py        # FastAPI app & REST/streaming endpoints
├── ui.py              # Streamlit chatbot interface
├── requirements.txt   # Python dependencies
├── .env.example       # Environment variable template
└── README.md
```

---

## Quick Start

### 1. Clone & create a virtual environment

```powershell
git clone <your-repo-url>
cd CiteFlow
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(On macOS/Linux: `python3 -m venv .venv && source .venv/bin/activate`)*

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
LLM_MODEL=gemini-3.1-flash-lite
CHROMA_PATH=./chroma_db
SQLITE_PATH=./chat.db
```

### 4. Run the FastAPI backend (Terminal 1)

```powershell
uvicorn app.main:app --reload
```

- Health check: `http://localhost:8000/health`
- Interactive API docs: `http://localhost:8000/docs`

*(First startup downloads the `BAAI/bge-small-en-v1.5` embedding model locally.)*

### 5. Run the Streamlit UI (Terminal 2)

```powershell
streamlit run ui.py
```

Open `http://localhost:8501` in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | Health check (`{"status": "ok"}`) |
| `POST` | `/upload` | Upload and index a PDF (`multipart/form-data`) |
| `GET` | `/documents` | List indexed PDFs and chunk counts |
| `DELETE` | `/documents/{filename}` | Delete all chunks for a PDF |
| `GET` | `/sessions` | List chat sessions (newest first) |
| `POST` | `/sessions` | Create a new chat session |
| `DELETE` | `/sessions/{session_id}` | Delete a session and its messages |
| `GET` | `/sessions/{session_id}/messages` | Get full message history for a session |
| `POST` | `/chat` | Standard JSON chat response with `sources` |
| `POST` | `/chat/stream` | Real-time streaming response (`X-RAG-Mode`, `X-RAG-Sources` headers) |
