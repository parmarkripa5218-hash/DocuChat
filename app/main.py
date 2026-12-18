import json
import os
from pathlib import Path
import tempfile
from typing import Any
import uuid

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.ingest import DocumentIngestor
from app.memory import ChatMemory
from app.rag import RAGEngine

app = FastAPI(title="DocuChat")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-RAG-Mode", "X-RAG-Sources"],
)

ingestor = DocumentIngestor()
memory = ChatMemory()
rag_engine = RAGEngine(
    memory=memory,
    collection=ingestor.collection,
    embedder=ingestor.embedder,
)


class CreateSessionRequest(BaseModel):
    session_id: str | None = None
    title: str = Field(default="New Chat", min_length=1, max_length=100)


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    selected_sources: list[str] | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    tmp_path: Path | None = None
    try:
        content = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)

        chunks_stored = ingestor.ingest_pdf(tmp_path, filename=file.filename)
        if chunks_stored == 0:
            raise HTTPException(
                status_code=400,
                detail="No extractable text found in this PDF (it may be scanned or image-only).",
            )
        return {"filename": file.filename, "chunks": chunks_stored}
    finally:
        if tmp_path and tmp_path.exists():
            os.unlink(tmp_path)


@app.get("/documents")
def list_documents() -> dict[str, Any]:
    details = ingestor.list_document_details()
    return {
        "documents": [str(item["filename"]) for item in details],
        "details": details,
    }


@app.delete("/documents/{filename}")
def delete_document(filename: str) -> dict[str, Any]:
    deleted = ingestor.delete_document(filename)
    return {"filename": filename, "deleted_chunks": deleted}


@app.get("/sessions")
def list_sessions() -> dict[str, list[dict[str, Any]]]:
    return {"sessions": memory.list_sessions()}


@app.post("/sessions")
def create_session(
    payload: CreateSessionRequest = Body(default_factory=CreateSessionRequest),
) -> dict[str, str]:
    session_id = payload.session_id or str(uuid.uuid4())
    memory.create_session(session_id, title=payload.title)
    return {"session_id": session_id, "title": payload.title}


@app.delete("/sessions/{session_id}")
def delete_session(session_id: str) -> dict[str, str]:
    memory.delete_session(session_id)
    return {"status": "deleted", "session_id": session_id}


@app.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str) -> dict[str, Any]:
    return {"session_id": session_id, "messages": memory.get_full_history(session_id)}


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    result = rag_engine.ask(
        payload.session_id,
        payload.question,
        selected_sources=payload.selected_sources,
    )
    return ChatResponse(**result)


@app.post("/chat/stream")
def chat_stream(payload: ChatRequest) -> StreamingResponse:
    sources, stream = rag_engine.prepare_stream(
        payload.session_id,
        payload.question,
        selected_sources=payload.selected_sources,
    )
    headers = {
        "X-RAG-Mode": "pdf" if sources else "general",
        "X-RAG-Sources": json.dumps(sources),
    }
    return StreamingResponse(
        stream,
        media_type="text/plain",
        headers=headers,
    )
