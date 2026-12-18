from collections.abc import Iterator
import re
from typing import Any

import chromadb
from fastembed import TextEmbedding
from google import genai
from google.genai import types

from app.config import CHROMA_PATH, GEMINI_API_KEY, LLM_MODEL
from app.memory import ChatMemory

_RAG_SYSTEM_INSTRUCTION = (
    "You are DocuChat, a helpful AI assistant. "
    "Excerpts from the user's uploaded PDF documents are provided below. "
    "If they are relevant to the user's question, answer primarily using those excerpts "
    "and cite them inline or at the end using the exact format [Filename, Page X]. "
    "If the excerpts are unrelated to the question, ignore them and answer naturally "
    "from general knowledge without mentioning the documents."
)

_DOC_QUERY_RE = re.compile(
    r"\b(pdf|doc|document|docs|file|slides?|presentation|paper|report|"
    r"summari[sz]e|summary|overview|analyze|analyse|key\s*points|main\s*points|"
    r"highlights|takeaways|explain\s+this)\b",
    re.IGNORECASE,
)

_SUMMARY_QUERY_RE = re.compile(
    r"\b(summari[sz]e|summary|overview|analyze|analyse|key\s*points|main\s*points|highlights|takeaways)\b",
    re.IGNORECASE,
)

_GENERAL_SYSTEM_INSTRUCTION = (
    "You are DocuChat, a helpful, concise general AI assistant. "
    "No relevant PDF excerpts matched this query, so answer naturally from your general knowledge."
)

_FALLBACK_MODELS = (
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3-flash-preview",
)


def _is_retryable_model_error(exc: Exception) -> bool:
    msg = str(exc)
    return any(code in msg for code in ("429", "RESOURCE_EXHAUSTED", "404", "NOT_FOUND", "504", "DEADLINE_EXCEEDED"))


class RAGEngine:
    """Hybrid RAG + General AI chat engine backed by ChromaDB, fastembed, SQLite, and Gemini."""

    def __init__(
        self,
        chroma_path: str = CHROMA_PATH,
        collection_name: str = "knowledge_base",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        api_key: str = GEMINI_API_KEY,
        llm_model: str = LLM_MODEL,
        memory: ChatMemory | None = None,
        top_k: int = 3,
        distance_threshold: float = 0.88,
        collection: Any | None = None,
        embedder: TextEmbedding | None = None,
    ) -> None:
        if collection is not None:
            self.chroma_client = None
            self.collection = collection
        else:
            self.chroma_client = chromadb.PersistentClient(path=chroma_path)
            self.collection = self.chroma_client.get_or_create_collection(name=collection_name)
        self.embedder = embedder if embedder is not None else TextEmbedding(model_name=embedding_model)
        self.genai_client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=60_000),
        )
        self.llm_model = llm_model
        self.memory = memory or ChatMemory()
        self.top_k = top_k
        self.distance_threshold = distance_threshold

    def _retrieve_relevant_chunks(
        self,
        question: str,
        selected_sources: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Embed the question and return closest ChromaDB chunks filtered by source & distance."""
        if selected_sources is not None and len(selected_sources) == 0:
            return []

        count = self.collection.count()
        if count == 0:
            return []

        where: dict[str, Any] | None = None
        if selected_sources:
            if len(selected_sources) == 1:
                where = {"source": selected_sources[0]}
            else:
                where = {"source": {"$in": selected_sources}}

        desired_k = max(self.top_k, 6) if _SUMMARY_QUERY_RE.search(question) else self.top_k
        n_results = min(desired_k, count)

        query_embedding = next(self.embedder.embed([question])).tolist()
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            query_kwargs["where"] = where

        results = self.collection.query(**query_kwargs)

        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]

        if not docs:
            return []

        is_doc_query = bool(_DOC_QUERY_RE.search(question))
        threshold = max(self.distance_threshold, 1.05) if is_doc_query else self.distance_threshold

        candidates = [
            {
                "text": doc,
                "source": str((meta or {}).get("source", "Unknown")),
                "page": (meta or {}).get("page", "?"),
                "distance": float(dist) if dist is not None else 999.0,
            }
            for doc, meta, dist in zip(docs, metas, dists)
        ]

        relevant = [c for c in candidates if c["distance"] <= threshold]
        if not relevant and selected_sources and is_doc_query:
            relevant = candidates[: self.top_k]

        return relevant

    @staticmethod
    def _dedupe_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return unique {source, page} dicts preserving retrieval order."""
        seen: set[tuple[str, Any]] = set()
        sources: list[dict[str, Any]] = []
        for chunk in chunks:
            key = (chunk["source"], chunk["page"])
            if key not in seen:
                seen.add(key)
                sources.append({"source": chunk["source"], "page": chunk["page"]})
        return sources

    def _build_prompt(
        self,
        session_id: str,
        question: str,
        chunks: list[dict[str, Any]],
    ) -> tuple[str, str]:
        """Build (system_instruction, prompt_text) using recent history and retrieved chunks."""
        history = self.memory.get_recent_history(session_id, limit=6)
        parts: list[str] = []

        if history:
            history_lines = [f"{msg['role'].capitalize()}: {msg['content']}" for msg in history]
            parts.append("Conversation History:\n" + "\n".join(history_lines))

        if chunks:
            context_blocks = [
                f"[{c['source']}, Page {c['page']}]\n{c['text']}" for c in chunks
            ]
            parts.append("Document Excerpts:\n" + "\n\n".join(context_blocks))
            system_instruction = _RAG_SYSTEM_INSTRUCTION
        else:
            system_instruction = _GENERAL_SYSTEM_INSTRUCTION

        parts.append(f"User Question:\n{question}")
        return system_instruction, "\n\n".join(parts)

    def _candidate_models(self) -> list[str]:
        return [self.llm_model] + [m for m in _FALLBACK_MODELS if m != self.llm_model]

    def ask(
        self,
        session_id: str,
        question: str,
        selected_sources: list[str] | None = None,
    ) -> dict[str, Any]:
        """Answer a question in Hybrid Mode and return {'answer': str, 'sources': list}."""
        chunks = self._retrieve_relevant_chunks(question, selected_sources=selected_sources)
        sources = self._dedupe_sources(chunks)
        system_instruction, prompt = self._build_prompt(session_id, question, chunks)

        last_exc: Exception | None = None
        response = None
        for model_name in self._candidate_models():
            try:
                response = self.genai_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(system_instruction=system_instruction),
                )
                break
            except Exception as exc:
                last_exc = exc
                if not _is_retryable_model_error(exc):
                    raise
        if response is None and last_exc is not None:
            raise last_exc

        answer = (getattr(response, "text", None) or "").strip()

        self.memory.add_message(session_id, "user", question)
        self.memory.add_message(session_id, "assistant", answer)
        return {"answer": answer, "sources": sources}

    def prepare_stream(
        self,
        session_id: str,
        question: str,
        selected_sources: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], Iterator[str]]:
        """Resolve RAG sources upfront and return (sources, text_stream_iterator)."""
        chunks = self._retrieve_relevant_chunks(question, selected_sources=selected_sources)
        sources = self._dedupe_sources(chunks)
        system_instruction, prompt = self._build_prompt(session_id, question, chunks)

        def _stream() -> Iterator[str]:
            collected: list[str] = []
            last_exc: Exception | None = None

            for model_name in self._candidate_models():
                try:
                    stream = self.genai_client.models.generate_content_stream(
                        model=model_name,
                        contents=prompt,
                        config=types.GenerateContentConfig(system_instruction=system_instruction),
                    )
                    for event in stream:
                        text = getattr(event, "text", None)
                        if text:
                            collected.append(text)
                            yield text
                    last_exc = None
                    break
                except Exception as exc:
                    last_exc = exc
                    if collected or not _is_retryable_model_error(exc):
                        break

            if last_exc is not None:
                if "429" in str(last_exc) or "RESOURCE_EXHAUSTED" in str(last_exc):
                    yield "[Error generating response: Gemini Free Tier quota exceeded across available models. Wait a bit or update GEMINI_API_KEY in .env.]"
                else:
                    yield f"[Error generating response: {last_exc}]"
                return

            if sources:
                citation_line = "\n\nSources: " + ", ".join(
                    f"[{s['source']}, Page {s['page']}]" for s in sources
                )
                collected.append(citation_line)
                yield citation_line

            full_answer = "".join(collected).strip()
            if full_answer:
                self.memory.add_message(session_id, "user", question)
                self.memory.add_message(session_id, "assistant", full_answer)

        return sources, _stream()

    def ask_stream(
        self,
        session_id: str,
        question: str,
        selected_sources: list[str] | None = None,
    ) -> Iterator[str]:
        """Stream answer chunks in real time and append citations when PDFs were used."""
        _, stream = self.prepare_stream(
            session_id,
            question,
            selected_sources=selected_sources,
        )
        yield from stream
