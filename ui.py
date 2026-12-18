import json
import uuid

import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="DocuChat", page_icon="💬", layout="wide")
st.markdown(
    "<style>.stAppDeployButton, [data-testid='stAppDeployButton'] { display: none; }</style>",
    unsafe_allow_html=True,
)


def _check_backend() -> bool:
    try:
        resp = requests.get(f"{API_URL}/health", timeout=3)
        return resp.ok
    except requests.RequestException:
        return False


def _new_session() -> str:
    session_id = str(uuid.uuid4())
    try:
        requests.post(
            f"{API_URL}/sessions",
            json={"session_id": session_id, "title": "New Chat"},
            timeout=10,
        )
    except requests.RequestException:
        pass
    st.session_state.session_id = session_id
    return session_id


def _fetch_sessions() -> list[dict]:
    try:
        resp = requests.get(f"{API_URL}/sessions", timeout=10)
        resp.raise_for_status()
        return resp.json().get("sessions", [])
    except requests.RequestException:
        return []


def _fetch_messages(session_id: str) -> list[dict]:
    try:
        resp = requests.get(f"{API_URL}/sessions/{session_id}/messages", timeout=10)
        resp.raise_for_status()
        return resp.json().get("messages", [])
    except requests.RequestException:
        return []


def _fetch_document_details() -> list[dict]:
    try:
        resp = requests.get(f"{API_URL}/documents", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        details = data.get("details")
        if isinstance(details, list):
            return details
        return [{"filename": name, "chunks": "?"} for name in data.get("documents", [])]
    except requests.RequestException:
        return []


def _upload_pdf(uploaded_file) -> tuple[bool, str]:
    try:
        resp = requests.post(
            f"{API_URL}/upload",
            files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
            timeout=120,
        )
        if not resp.ok:
            detail = resp.json().get("detail", resp.text) if resp.content else resp.reason
            return False, f"Upload failed: {detail}"
        data = resp.json()
        filename = data.get("filename", uploaded_file.name)
        chunks = data.get("chunks", 0)
        st.session_state.pending_active_pdf = filename
        st.session_state.uploader_nonce = st.session_state.get("uploader_nonce", 0) + 1
        st.session_state.flash_success = f"Loaded '{filename}' ({chunks} chunks) — now active in chat."
        return True, st.session_state.flash_success
    except requests.RequestException as exc:
        return False, f"Upload failed: {exc}"


def _delete_pdf(filename: str) -> None:
    try:
        resp = requests.delete(f"{API_URL}/documents/{filename}", timeout=10)
        resp.raise_for_status()
        st.session_state.pending_remove_pdf = filename
        st.session_state.flash_success = f"Deleted '{filename}'."
    except requests.RequestException as exc:
        st.session_state.flash_error = f"Delete failed: {exc}"


def _format_sources_badge(sources: list[dict]) -> str:
    if not sources:
        return "🌐 Answered from General AI (no PDF excerpts used)"
    parts = [f"`{s.get('source', 'PDF')}` (p. {s.get('page', '?')})" for s in sources]
    return "📄 Using PDF: " + ", ".join(parts)


def _truncate(text: str, max_len: int = 22) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= max_len else clean[: max_len - 1] + "…"


def _render_assistant_message(content: str) -> None:
    marker = "\n\nSources: "
    if marker in content:
        body, src = content.rsplit(marker, 1)
        st.markdown(body)
        st.caption(f"📄 Sources: {src}")
    else:
        st.markdown(content)


# Initialize session state
if "session_id" not in st.session_state:
    existing = _fetch_sessions()
    if existing:
        st.session_state.session_id = existing[0]["session_id"]
    else:
        _new_session()

if "use_pdfs" not in st.session_state:
    st.session_state.use_pdfs = True

if "selected_pdfs" not in st.session_state:
    st.session_state.selected_pdfs = []

if "sidebar_view" not in st.session_state:
    st.session_state.sidebar_view = "Chats"

if "uploader_nonce" not in st.session_state:
    st.session_state.uploader_nonce = 0

active_session_id: str = st.session_state.session_id
backend_ok = _check_backend()
sessions = _fetch_sessions() if backend_ok else []
doc_details = _fetch_document_details() if backend_ok else []
doc_names = [str(d["filename"]) for d in doc_details]

# Apply queued PDF selection updates before any widgets with those keys render
if "pending_active_pdf" in st.session_state:
    target_pdf = st.session_state.pop("pending_active_pdf")
    st.session_state.use_pdfs = True
    st.session_state.selected_pdfs = [target_pdf] if target_pdf in doc_names else []

if "pending_remove_pdf" in st.session_state:
    removed_pdf = st.session_state.pop("pending_remove_pdf")
    st.session_state.selected_pdfs = [
        name for name in st.session_state.selected_pdfs if name != removed_pdf
    ]

# Keep selected_pdfs valid if any PDF was deleted externally
st.session_state.selected_pdfs = [
    name for name in st.session_state.selected_pdfs if name in doc_names
]

# Surface any post-rerun notifications
if "flash_success" in st.session_state:
    st.toast(st.session_state.pop("flash_success"), icon="✅")
if "flash_error" in st.session_state:
    st.toast(st.session_state.pop("flash_error"), icon="⚠️")

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 💬 DocuChat")
    if backend_ok:
        st.caption("🟢 Backend connected (`localhost:8000`)")
    else:
        st.error("🔴 Backend offline at `http://localhost:8000`")

    if st.button("＋ New Chat", use_container_width=True, type="primary"):
        _new_session()
        st.session_state.sidebar_view = "Chats"
        st.rerun()

    sidebar_view = st.radio(
        "Sidebar section",
        options=["Chats", "PDFs"],
        key="sidebar_view",
        horizontal=True,
        label_visibility="collapsed",
        format_func=lambda v: f"💬 Chats ({len(sessions)})" if v == "Chats" else f"📚 PDFs ({len(doc_names)})",
    )

    st.divider()

    if sidebar_view == "Chats":
        if not sessions:
            st.caption("No saved conversations yet.")
        else:
            with st.container(height=460, border=False):
                for sess in sessions:
                    sid = sess["session_id"]
                    raw_title = sess.get("title") or "New Chat"
                    is_active = sid == active_session_id
                    col1, col2 = st.columns([4, 1.3], vertical_alignment="center")
                    with col1:
                        if st.button(
                            _truncate(raw_title),
                            key=f"select_{sid}",
                            use_container_width=True,
                            type="primary" if is_active else "secondary",
                            help=raw_title,
                        ):
                            st.session_state.session_id = sid
                            st.rerun()
                    with col2:
                        if st.button(
                            "🗑️",
                            key=f"del_{sid}",
                            use_container_width=True,
                            help=f"Delete '{raw_title}'",
                        ):
                            try:
                                requests.delete(f"{API_URL}/sessions/{sid}", timeout=10)
                            except requests.RequestException:
                                pass
                            if is_active:
                                remaining = [s for s in sessions if s["session_id"] != sid]
                                if remaining:
                                    st.session_state.session_id = remaining[0]["session_id"]
                                else:
                                    _new_session()
                            st.rerun()
    else:
        side_upload = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            key=f"sidebar_pdf_uploader_{st.session_state.uploader_nonce}",
        )
        if side_upload is not None and st.button(
            "Upload & Use PDF",
            key="sidebar_upload_btn",
            use_container_width=True,
            type="primary",
        ):
            with st.spinner(f"Indexing {side_upload.name}..."):
                ok, msg = _upload_pdf(side_upload)
            if ok:
                st.rerun()
            else:
                st.error(msg)

        st.divider()
        if not doc_details:
            st.caption("No PDFs uploaded yet.")
        else:
            with st.container(height=360, border=False):
                for doc in doc_details:
                    name = str(doc["filename"])
                    chunks = doc.get("chunks", "?")
                    is_selected = st.session_state.use_pdfs and name in st.session_state.selected_pdfs
                    with st.container(border=True):
                        badge = "✅ Active" if is_selected else "📄 Indexed"
                        st.markdown(f"**{name}**")
                        st.caption(f"{badge} · {chunks} chunks")
                        bcol1, bcol2 = st.columns(2)
                        with bcol1:
                            if st.button(
                                "Using" if is_selected else "Use PDF",
                                key=f"focus_doc_{name}",
                                use_container_width=True,
                                type="primary" if is_selected else "secondary",
                                help=f"Scope chat to {name}",
                            ):
                                st.session_state.pending_active_pdf = name
                                st.rerun()
                        with bcol2:
                            if st.button(
                                "🗑️ Delete",
                                key=f"del_doc_{name}",
                                use_container_width=True,
                                help=f"Delete {name}",
                            ):
                                _delete_pdf(name)
                                st.rerun()

# ---------------- MAIN CHAT AREA ----------------
st.markdown("### DocuChat — Hybrid RAG Assistant")

with st.container(border=True):
    bar_col1, bar_col2, bar_col3 = st.columns([1.2, 4.3, 1.5], vertical_alignment="bottom")

    with bar_col1:
        use_pdfs = st.toggle(
            "Use PDFs",
            key="use_pdfs",
            help="Turn off to chat using General AI only without searching PDFs.",
        )

    with bar_col2:
        if doc_names:
            selected_pdfs = st.multiselect(
                "Active PDF(s) for this chat",
                options=doc_names,
                key="selected_pdfs",
                disabled=not use_pdfs,
                placeholder="All uploaded PDFs (or pick specific PDF)",
            )
        else:
            selected_pdfs = []
            st.caption("No PDFs uploaded yet — click **📎 Upload PDF** to add one.")

    with bar_col3:
        with st.popover("📎 Upload PDF", use_container_width=True):
            chat_upload = st.file_uploader(
                "Choose a PDF to chat with",
                type=["pdf"],
                key=f"chat_pdf_uploader_{st.session_state.uploader_nonce}",
            )
            if chat_upload is not None:
                if st.button(
                    "Upload & Use Now",
                    key="chat_upload_btn",
                    use_container_width=True,
                    type="primary",
                ):
                    with st.spinner(f"Indexing {chat_upload.name}..."):
                        ok, msg = _upload_pdf(chat_upload)
                    if ok:
                        st.rerun()
                    else:
                        st.error(msg)

    # Determine effective selected_sources for API
    if not use_pdfs or not doc_names:
        effective_sources: list[str] | None = []
        status_text = (
            "🌐 **Mode:** General AI only (PDF search paused)"
            if doc_names
            else "🌐 **Mode:** General AI (no PDFs uploaded)"
        )
    elif selected_pdfs:
        effective_sources = selected_pdfs
        status_text = "📄 **Active PDF(s):** " + ", ".join(f"`{p}`" for p in selected_pdfs)
    else:
        effective_sources = None
        status_text = (
            f"📚 **Active PDFs:** Searching all {len(doc_names)} PDFs ("
            + ", ".join(f"`{p}`" for p in doc_names)
            + ")"
        )

    st.caption(status_text)

# Display conversation history
messages = _fetch_messages(active_session_id) if backend_ok else []
for msg in messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant":
            _render_assistant_message(msg["content"])
        else:
            st.markdown(msg["content"])

# Chat input & streaming response
if prompt := st.chat_input("Ask about your active PDF(s) or anything else...", disabled=not backend_ok):
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        mode_placeholder = st.empty()
        try:
            with requests.post(
                f"{API_URL}/chat/stream",
                json={
                    "session_id": active_session_id,
                    "question": prompt,
                    "selected_sources": effective_sources,
                },
                stream=True,
                timeout=(10, 90),
            ) as resp:
                resp.raise_for_status()

                rag_mode = resp.headers.get("X-RAG-Mode", "")
                raw_sources = resp.headers.get("X-RAG-Sources", "[]")
                try:
                    used_sources = json.loads(raw_sources)
                except json.JSONDecodeError:
                    used_sources = []

                if rag_mode == "pdf" or used_sources:
                    mode_placeholder.caption(_format_sources_badge(used_sources))
                elif rag_mode == "general":
                    mode_placeholder.caption("🌐 Answered from General AI (no PDF excerpts matched)")

                def _chunk_iter():
                    for chunk in resp.iter_content(chunk_size=None, decode_unicode=True):
                        if chunk:
                            yield chunk.decode("utf-8", errors="replace") if isinstance(chunk, bytes) else chunk

                full_reply = st.write_stream(_chunk_iter())

            if isinstance(full_reply, str) and "[Error generating response:" in full_reply:
                st.error("The backend returned an error above. Check your .env API key and model.")
            else:
                st.rerun()
        except requests.RequestException as exc:
            st.error(f"Failed to reach backend at {API_URL}: {exc}")
