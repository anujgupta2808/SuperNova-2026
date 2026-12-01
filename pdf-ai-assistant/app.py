from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from rag import (
    answer_question,
    build_faiss_index,
    chunk_pages,
    create_gemini_client,
    extract_pages_from_pdf,
    generate_embeddings,
    get_config,
    get_pdf_hash,
    load_vector_store,
    save_vector_store,
)

VECTOR_STORE_DIR = Path(__file__).parent / "vector_store"

st.set_page_config(
    page_title="PDF Intelligence AI",
    page_icon="🤖",
    layout="centered",
)


def init_session_state() -> None:
    """Initialize Streamlit session state variables."""
    defaults: Dict[str, Any] = {
        "chat_history": [],
        "pdf_hash": None,
        "pdf_name": None,
        "total_pages": 0,
        "total_chunks": 0,
        "faiss_index": None,
        "chunks": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_pdf_state() -> None:
    """Clear active PDF and index state when no valid PDF is loaded."""
    st.session_state.pdf_hash = None
    st.session_state.pdf_name = None
    st.session_state.total_pages = 0
    st.session_state.total_chunks = 0
    st.session_state.faiss_index = None
    st.session_state.chunks = []


def format_sources(pages: List[int]) -> str:
    """Format unique page numbers into a clean citation string."""
    if not pages:
        return ""
    if len(pages) == 1:
        return f"Page {pages[0]}"
    return "Pages " + ", ".join(str(p) for p in pages)


def process_uploaded_pdf(pdf_bytes: bytes, file_name: str) -> None:
    """Extract, chunk, embed, and index an uploaded PDF once per unique document."""
    pdf_hash = get_pdf_hash(pdf_bytes)

    # Skip reprocessing if the same PDF is already active in session
    if st.session_state.pdf_hash == pdf_hash and st.session_state.faiss_index is not None:
        return

    # Check if a cached vector store already exists on disk for this PDF
    cached = load_vector_store(VECTOR_STORE_DIR, pdf_hash)
    if cached is not None:
        index, chunks, total_pages, source_name = cached
        st.session_state.pdf_hash = pdf_hash
        st.session_state.pdf_name = source_name
        st.session_state.total_pages = total_pages
        st.session_state.total_chunks = len(chunks)
        st.session_state.faiss_index = index
        st.session_state.chunks = chunks
        st.session_state.chat_history = []
        return

    with st.spinner("Extracting text and chunking PDF..."):
        pages, total_pages = extract_pages_from_pdf(pdf_bytes, source_name=file_name)
        if total_pages > 120:
            chunks = chunk_pages(pages, chunk_size=1800, chunk_overlap=250)
        else:
            chunks = chunk_pages(pages, chunk_size=1000, chunk_overlap=200)

    cfg = get_config()
    client = create_gemini_client()

    progress_state = {"pct": 0.0}
    total_chunks = len(chunks)
    progress_bar = st.progress(
        0.0, text=f"Generating embeddings for {total_chunks} PDF chunks..."
    )

    def _on_progress(pct: float) -> None:
        progress_state["pct"] = pct
        progress_bar.progress(
            pct, text=f"Generating embeddings... {int(pct * 100)}% ({total_chunks} chunks)"
        )

    def _on_status(msg: str) -> None:
        progress_bar.progress(progress_state["pct"], text=msg)

    try:
        embeddings = generate_embeddings(
            texts=[c["text"] for c in chunks],
            client=client,
            model=cfg["embedding_model"],
            task_type="RETRIEVAL_DOCUMENT",
            progress_callback=_on_progress,
            status_callback=_on_status,
        )
    finally:
        progress_bar.empty()

    with st.spinner("Building FAISS vector index..."):
        index = build_faiss_index(embeddings)
        save_vector_store(
            store_dir=VECTOR_STORE_DIR,
            pdf_hash=pdf_hash,
            index=index,
            chunks=chunks,
            total_pages=total_pages,
            source_name=file_name,
        )

    st.session_state.pdf_hash = pdf_hash
    st.session_state.pdf_name = file_name
    st.session_state.total_pages = total_pages
    st.session_state.total_chunks = len(chunks)
    st.session_state.faiss_index = index
    st.session_state.chunks = chunks
    st.session_state.chat_history = []


def render_chat_history() -> None:
    """Display the user/AI conversation history with source page citations."""
    for entry in st.session_state.chat_history:
        with st.chat_message("user", avatar="👤"):
            st.markdown("**You**")
            st.write(entry["question"])

        with st.chat_message("assistant", avatar="🤖"):
            st.markdown("**AI**")
            st.write(entry["answer"])
            sources = entry.get("sources") or []
            if sources:
                st.markdown(f"**📚 Sources**\n\n{format_sources(sources)}")


def main() -> None:
    init_session_state()
    cfg = get_config()

    # Header
    st.title("🤖 PDF Intelligence AI")
    st.caption("Ask questions from your document")

    # Sidebar settings & actions
    with st.sidebar:
        st.header("Settings")
        top_k = st.slider(
            "Top-K Retrieved Chunks",
            min_value=1,
            max_value=8,
            value=min(max(cfg["top_k"], 1), 8),
            help="Number of most relevant PDF chunks sent to the AI.",
        )
        min_similarity = st.slider(
            "Minimum Relevance Score",
            min_value=0.0,
            max_value=0.8,
            value=min(max(cfg["min_similarity"], 0.0), 0.8),
            step=0.02,
            help="Chunks below this similarity score are ignored to prevent hallucination.",
        )

        st.divider()
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

        if not cfg["api_key"] or cfg["api_key"] in (
            "your_actual_api_key",
            "your_api_key_here",
        ):
            st.warning(
                "No valid `GEMINI_API_KEY` found in `.env` (needed for embeddings). "
                "Add your Gemini API key to `.env`."
            )

        if not cfg["llm_api_key"] or cfg["llm_api_key"] in (
            "freellmapi-...",
            "freellmapi-your_key_here",
        ):
            st.warning(
                "No valid `LLM_API_KEY` found in `.env`. "
                "Add your FreeLLMAPI key (`freellmapi-...`) to `.env`."
            )

    # PDF Upload
    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
        help="Upload a PDF document (up to 1 GB / 1024 MB).",
    )

    if uploaded_file is not None:
        if not uploaded_file.name.lower().endswith(".pdf"):
            reset_pdf_state()
            st.error("Please upload a valid PDF file.")
        else:
            try:
                pdf_bytes = uploaded_file.getvalue()
                process_uploaded_pdf(pdf_bytes, uploaded_file.name)
            except ValueError as exc:
                reset_pdf_state()
                st.error(str(exc))
            except RuntimeError as exc:
                reset_pdf_state()
                st.error(str(exc))
            except Exception:
                reset_pdf_state()
                st.error("Failed to process the uploaded PDF. Please try another file.")
    else:
        reset_pdf_state()
        st.info("Please upload a PDF first.")

    # Processing summary
    if st.session_state.faiss_index is not None:
        st.success(
            f"✅ PDF processed successfully\n\n"
            f"📄 Pages: {st.session_state.total_pages}\n\n"
            f"🧩 Chunks: {st.session_state.total_chunks}"
        )

    st.divider()

    # Render existing chat messages
    render_chat_history()

    # Question input
    question = st.chat_input("Ask a question about your PDF...")
    if question is not None:
        if not question.strip():
            st.warning("Please enter a question.")
            return

        if st.session_state.faiss_index is None:
            st.warning("Please upload a PDF first.")
            return

        try:
            with st.spinner("Searching PDF and generating grounded answer..."):
                result = answer_question(
                    question=question,
                    index=st.session_state.faiss_index,
                    chunks=st.session_state.chunks,
                    top_k=top_k,
                    min_similarity=min_similarity,
                )
            st.session_state.chat_history.append(
                {
                    "question": question.strip(),
                    "answer": result["answer"],
                    "sources": result["sources"],
                }
            )
            st.rerun()
        except ValueError as exc:
            st.warning(str(exc))
        except RuntimeError as exc:
            st.error(str(exc))
        except Exception:
            st.error("An unexpected error occurred while answering your question.")


if __name__ == "__main__":
    main()
