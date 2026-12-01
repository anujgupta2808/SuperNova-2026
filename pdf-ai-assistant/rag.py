import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import faiss
import fitz  # PyMuPDF
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from openai import (
    APIConnectionError as OpenAIConnectionError,
    APIError as OpenAIAPIError,
    AuthenticationError as OpenAIAuthError,
    OpenAI,
    RateLimitError as OpenAIRateLimitError,
)

ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

NOT_FOUND_MESSAGE = "This information is not available in the provided PDF."

STRICT_SYSTEM_PROMPT = """You are a PDF Question Answering Assistant.

Your knowledge source is ONLY the provided PDF context.

You must answer the user's question using ONLY the information contained in the provided PDF context.

STRICT RULES:

1. Never use your general knowledge.
2. Never use outside information.
3. Never browse the internet.
4. Never guess.
5. Never invent facts.
6. Never fill missing information using assumptions.
7. Do not add facts that are not supported by the PDF.
8. If the answer cannot be found or reasonably derived from the provided PDF context, respond exactly:

   "This information is not available in the provided PDF."

9. If the PDF partially answers the question, clearly state what information is available and what information is missing.
10. When possible, provide the relevant PDF page number.
11. Answer ONLY the specific question asked. Keep the answer concise and focused—do NOT include extra sections, unrelated bullet points, or surrounding information from the PDF context that the user did not ask for.
12. If asked to explain something, simplify the information from the PDF without introducing new facts.

The PDF is the ONLY authoritative source."""


def get_config() -> Dict[str, Any]:
    """Load configuration from the project .env file and environment variables."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=True)
    return {
        "api_key": os.getenv("GEMINI_API_KEY", "").strip(),
        "embedding_model": os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip()
        or "gemini-embedding-001",
        "llm_base_url": os.getenv("LLM_BASE_URL", "http://localhost:3001/v1").strip()
        or "http://localhost:3001/v1",
        "llm_api_key": os.getenv("LLM_API_KEY", "").strip(),
        "llm_model": os.getenv("LLM_MODEL", "auto").strip() or "auto",
        "top_k": int(os.getenv("TOP_K", "4")),
        "min_similarity": float(os.getenv("MIN_SIMILARITY_SCORE", "0.60")),
    }


def create_gemini_client(api_key: Optional[str] = None) -> genai.Client:
    """Create a Google GenAI client for embeddings after validating GEMINI_API_KEY."""
    cfg = get_config()
    resolved_key = (api_key if api_key is not None else cfg["api_key"]).strip()

    if not resolved_key or resolved_key in ("your_actual_api_key", "your_api_key_here"):
        raise RuntimeError(
            "Embedding API key is not configured. Please add a valid GEMINI_API_KEY to your .env file."
        )

    return genai.Client(api_key=resolved_key)


def create_llm_client(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> OpenAI:
    """Create an OpenAI-compatible client (e.g. local FreeLLMAPI) for answer generation."""
    cfg = get_config()
    resolved_key = (api_key if api_key is not None else cfg["llm_api_key"]).strip()
    resolved_base_url = (
        base_url if base_url is not None else cfg["llm_base_url"]
    ).strip()

    if not resolved_key or resolved_key in ("freellmapi-...", "freellmapi-your_key_here"):
        raise RuntimeError(
            "LLM API key is not configured. Please add your FreeLLMAPI key (LLM_API_KEY) to your .env file."
        )

    return OpenAI(base_url=resolved_base_url, api_key=resolved_key)


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph structure and bullet lists."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    # Join standalone bullet markers (e.g. "•\nItem") onto the same line
    cleaned = re.sub(r"([•●▪◦])\s*\n+\s*", r"\1 ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pages_from_pdf(
    pdf_bytes: bytes,
    source_name: str = "uploaded_document.pdf",
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Validate and extract cleaned text per page from PDF bytes using PyMuPDF.

    Returns:
        (pages, total_page_count)
        where each item in `pages` has keys: {"text", "page", "source"}.
    """
    if not pdf_bytes or not pdf_bytes.lstrip().startswith(b"%PDF"):
        raise ValueError("Please upload a valid PDF file.")

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError("Please upload a valid PDF file.") from exc

    pages: List[Dict[str, Any]] = []
    total_alnum_chars = 0

    try:
        total_pages = len(doc)
        if total_pages == 0:
            raise ValueError(
                "The PDF does not contain extractable text. "
                "OCR support may be required for scanned documents."
            )

        for idx in range(total_pages):
            raw_text = doc[idx].get_text("text") or ""
            cleaned = clean_text(raw_text)
            if cleaned:
                total_alnum_chars += sum(ch.isalnum() for ch in cleaned)
                pages.append(
                    {
                        "text": cleaned,
                        "page": idx + 1,
                        "source": source_name,
                    }
                )
    finally:
        doc.close()

    if total_alnum_chars < 30 or not pages:
        raise ValueError(
            "The PDF does not contain extractable text. "
            "OCR support may be required for scanned documents."
        )

    return pages, total_pages


def _split_single_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[str]:
    """Split a single page's text into overlapping chunks along natural boundaries."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    chunks: List[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)

        if end < text_len:
            search_start = start + max(chunk_size // 2, 1)
            best_split = -1
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                pos = text.rfind(sep, search_start, end)
                if pos != -1:
                    best_split = pos + len(sep)
                    break
            if best_split > start:
                end = best_split

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[Dict[str, Any]]:
    """
    Split extracted pages into overlapping chunks while strictly preserving
    each chunk's original page number and document source.
    """
    all_chunks: List[Dict[str, Any]] = []
    chunk_id = 0

    for page_item in pages:
        page_num = int(page_item["page"])
        source = str(page_item["source"])
        sub_chunks = _split_single_text(
            page_item["text"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for text_piece in sub_chunks:
            all_chunks.append(
                {
                    "text": text_piece,
                    "page": page_num,
                    "source": source,
                    "chunk_id": chunk_id,
                }
            )
            chunk_id += 1

    return all_chunks


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 2D float32 array for cosine similarity via IndexFlatIP."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


_QUERY_EMBED_CACHE: Dict[Tuple[str, str, int], np.ndarray] = {}


def _parse_retry_delay_seconds(exc: Exception, default: float = 12.0) -> float:
    """Extract retry delay in seconds from a Gemini 429 error if provided."""
    msg = str(exc)
    m = re.search(r"retry in\s+(\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if m:
        return min(max(float(m.group(1)) + 1.0, 2.0), 65.0)
    m2 = re.search(r"retryDelay['\"]?\s*:\s*['\"](\d+)s", msg)
    if m2:
        return min(max(float(m2.group(1)) + 1.0, 2.0), 65.0)
    return default


def _is_rate_limit_error(exc: Exception) -> bool:
    """Return True if exception is a 429 / quota / rate-limit error."""
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        msg = (getattr(exc, "message", "") or str(exc)).lower()
        return code == 429 or "resource_exhausted" in msg or "quota" in msg or "rate" in msg
    return False


def generate_embeddings(
    texts: List[str],
    client: genai.Client,
    model: str = "gemini-embedding-001",
    task_type: str = "RETRIEVAL_DOCUMENT",
    batch_size: int = 50,
    progress_callback: Optional[Callable[[float], None]] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> np.ndarray:
    """Generate embeddings in batches with automatic 429 rate-limit retry."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    all_embeddings: List[List[float]] = []
    total = len(texts)
    max_retries = 5 if task_type == "RETRIEVAL_DOCUMENT" else 1

    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        response = None
        for attempt in range(max_retries + 1):
            try:
                response = client.models.embed_content(
                    model=model,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                break
            except Exception as exc:
                if _is_rate_limit_error(exc) and attempt < max_retries:
                    delay = _parse_retry_delay_seconds(exc, default=12.0 * (attempt + 1))
                    if task_type != "RETRIEVAL_DOCUMENT" and delay > 15.0:
                        raise RuntimeError(_format_api_error(exc)) from exc
                    if status_callback is not None:
                        whole_secs = int(delay)
                        remainder = delay - whole_secs
                        for remaining in range(whole_secs, 0, -1):
                            status_callback(
                                f"Rate-limit pause ({remaining}s left) — embedding chunk "
                                f"{i + 1}-{min(i + len(batch), total)} of {total}..."
                            )
                            time.sleep(1)
                        if remainder > 0:
                            time.sleep(remainder)
                    else:
                        time.sleep(delay)
                    continue
                raise RuntimeError(_format_api_error(exc)) from exc

        all_embeddings.extend(item.values for item in response.embeddings)

        if progress_callback is not None:
            progress_callback(min((i + len(batch)) / total, 1.0))

    return np.asarray(all_embeddings, dtype=np.float32)


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Create a cosine-similarity FAISS index from embedding vectors."""
    if embeddings.size == 0:
        raise ValueError("Cannot build FAISS index from empty embeddings.")

    normalized = _normalize_vectors(embeddings)
    dim = normalized.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(normalized)
    return index


def get_pdf_hash(pdf_bytes: bytes) -> str:
    """Compute a short deterministic hash of the uploaded PDF bytes."""
    return hashlib.sha256(pdf_bytes).hexdigest()[:16]


def save_vector_store(
    store_dir: Path,
    pdf_hash: str,
    index: faiss.Index,
    chunks: List[Dict[str, Any]],
    total_pages: int,
    source_name: str,
) -> None:
    """Persist FAISS index and chunk metadata to disk."""
    target_dir = Path(store_dir) / pdf_hash
    target_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(target_dir / "index.faiss"))
    payload = {
        "source_name": source_name,
        "total_pages": total_pages,
        "chunks": chunks,
    }
    (target_dir / "metadata.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_vector_store(
    store_dir: Path,
    pdf_hash: str,
) -> Optional[Tuple[faiss.Index, List[Dict[str, Any]], int, str]]:
    """Load persisted FAISS index and chunk metadata if present."""
    target_dir = Path(store_dir) / pdf_hash
    index_path = target_dir / "index.faiss"
    meta_path = target_dir / "metadata.json"
    if not index_path.exists() or not meta_path.exists():
        return None

    try:
        index = faiss.read_index(str(index_path))
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        return (
            index,
            payload["chunks"],
            int(payload["total_pages"]),
            str(payload["source_name"]),
        )
    except Exception:
        return None


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "what",
    "when", "where", "which", "who", "why", "with", "explain", "describe",
    "tell", "me", "about", "give", "list",
}


def _lexical_boost(question: str, chunk_text: str) -> float:
    """Compute a small lexical match boost for exact phrases and key terms."""
    q_lower = question.lower().strip()
    t_lower = chunk_text.lower()
    boost = 0.0

    # Strip leading question words for phrase check (e.g. "what are the core features")
    tokens = [w for w in re.findall(r"[a-z0-9]+", q_lower) if w not in _STOPWORDS and len(w) > 1]
    if not tokens:
        return 0.0

    matched = sum(1 for tok in tokens if tok in t_lower)
    boost += 0.08 * (matched / len(tokens))

    # Bonus if the meaningful query phrase appears verbatim (e.g. "product concept", "core features")
    clean_phrase = " ".join(tokens)
    if len(tokens) >= 2 and clean_phrase in t_lower:
        boost += 0.08

    # Slight penalty for Table of Contents chunks so body sections win ties
    first_lines = "\n".join(t_lower.splitlines()[:4])
    if "contents" in first_lines and t_lower.count("\n") >= 6:
        boost -= 0.05

    return boost


def _strip_page_header_lines(text: str) -> List[str]:
    """Return non-empty lines with repeating running headers/page labels skipped."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    idx = 0
    while idx < min(3, len(lines)):
        low = lines[idx].lower()
        if re.match(r"^page\s+\d+(\s+of\s+\d+)?$", low) or "|" in lines[idx]:
            idx += 1
        else:
            break
    return lines[idx:]


def _starts_unrelated_section(question: str, chunk_text: str) -> bool:
    """Return True if chunk starts with Contents or a numbered heading unrelated to the query."""
    content_lines = _strip_page_header_lines(chunk_text)
    if not content_lines:
        return False
    first_line = content_lines[0]
    if re.match(r"^contents\b", first_line, re.IGNORECASE):
        return True
    heading_match = re.match(r"^\d+(?:\.\d+)?\.\s+(.+)$", first_line)
    if not heading_match:
        return False
    heading_tokens = {
        w for w in re.findall(r"[a-z0-9]+", heading_match.group(1).lower())
        if w not in _STOPWORDS and len(w) > 1
    }
    q_tokens = {
        w for w in re.findall(r"[a-z0-9]+", question.lower())
        if w not in _STOPWORDS and len(w) > 1
    }
    return bool(heading_tokens) and not bool(heading_tokens & q_tokens)


def _ends_in_unrelated_section(question: str, chunk_text: str) -> bool:
    """Return True if the tail of a chunk introduces a new numbered section unrelated to query."""
    lines = [ln.strip() for ln in chunk_text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False
    q_tokens = {
        w for w in re.findall(r"[a-z0-9]+", question.lower())
        if w not in _STOPWORDS and len(w) > 1
    }
    # Check headings in the second half of the chunk
    tail_lines = lines[len(lines) // 2 :]
    for ln in tail_lines:
        m = re.match(r"^\d+\.\s+([A-Z].+)$", ln)
        if m:
            h_tokens = {
                w for w in re.findall(r"[a-z0-9]+", m.group(1).lower())
                if w not in _STOPWORDS and len(w) > 1
            }
            if h_tokens and not (h_tokens & q_tokens):
                return True
    return False


def search_relevant_chunks(
    question: str,
    index: faiss.Index,
    chunks: List[Dict[str, Any]],
    client: genai.Client,
    embedding_model: str = "gemini-embedding-001",
    top_k: int = 4,
    min_similarity: float = 0.60,
) -> List[Dict[str, Any]]:
    """
    Embed the user's question, search FAISS, rerank with lexical signals,
    and expand adjacent continuation chunks so multi-page sections stay intact.
    """
    if not chunks or index.ntotal == 0:
        return []

    cache_key = (question.strip(), embedding_model, index.d)
    cached_vec = _QUERY_EMBED_CACHE.get(cache_key)
    if cached_vec is not None:
        query_vec = cached_vec
    else:
        query_vec = generate_embeddings(
            [question],
            client=client,
            model=embedding_model,
            task_type="RETRIEVAL_QUERY",
        )
        query_vec = _normalize_vectors(query_vec)
        if len(_QUERY_EMBED_CACHE) >= 64:
            _QUERY_EMBED_CACHE.clear()
        _QUERY_EMBED_CACHE[cache_key] = query_vec

    k = min(max(1, top_k), len(chunks))
    candidate_k = min(max(k * 3, 12), len(chunks))
    scores, indices = index.search(query_vec, candidate_k)

    candidates: List[Tuple[float, int, Dict[str, Any]]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(chunks):
            continue
        sim_score = float(score)
        if sim_score < min_similarity:
            continue
        chunk_copy = dict(chunks[idx])
        chunk_copy["score"] = sim_score
        rank_score = sim_score + _lexical_boost(question, chunk_copy["text"])
        candidates.append((rank_score, int(idx), chunk_copy))

    if not candidates:
        return []

    # Pick top-k anchor chunks after hybrid reranking
    candidates.sort(key=lambda item: item[0], reverse=True)
    selected_map: Dict[int, Dict[str, Any]] = {}
    anchor_indices: List[int] = []
    for _, idx, chunk_copy in candidates[:k]:
        selected_map[idx] = chunk_copy
        anchor_indices.append(idx)

    # Follow cross-page/cross-chunk continuations from the top matching anchors
    # so sections split across page breaks are never cut off at 90%.
    max_total = min(k + 4, len(chunks))
    for anchor_idx in anchor_indices[:2]:
        curr_idx = anchor_idx
        steps = 0
        while len(selected_map) < max_total and steps < 3:
            if _ends_in_unrelated_section(question, chunks[curr_idx]["text"]):
                break
            next_idx = curr_idx + 1
            if next_idx >= len(chunks):
                break
            curr_page = int(chunks[curr_idx]["page"])
            next_page = int(chunks[next_idx]["page"])
            if next_page not in (curr_page, curr_page + 1):
                break
            if _starts_unrelated_section(question, chunks[next_idx]["text"]):
                break
            if next_idx not in selected_map:
                cont_chunk = dict(chunks[next_idx])
                cont_chunk["score"] = selected_map[anchor_idx]["score"]
                selected_map[next_idx] = cont_chunk
            curr_idx = next_idx
            steps += 1

    # Return in natural document reading order (page, chunk_id)
    results = sorted(
        selected_map.values(),
        key=lambda c: (int(c["page"]), int(c.get("chunk_id", 0))),
    )
    return results


def _build_context_block(retrieved_chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks with explicit page and source labels."""
    sections = []
    for i, chunk in enumerate(retrieved_chunks, start=1):
        sections.append(
            f"[Excerpt {i} | Document: {chunk['source']} | Page {chunk['page']}]\n"
            f"{chunk['text']}"
        )
    return "\n\n---\n\n".join(sections)


def _is_refusal(answer_text: str) -> bool:
    """Check whether the LLM returned the mandatory not-available refusal."""
    normalized = answer_text.strip().strip('"').strip("'").lower()
    target = NOT_FOUND_MESSAGE.lower().rstrip(".")
    return normalized == NOT_FOUND_MESSAGE.lower() or normalized == target


def _extract_cited_pages(answer_text: str, retrieved_pages: set[int]) -> List[int]:
    """
    Extract page numbers explicitly cited in the answer when they exist in
    retrieved chunk metadata; otherwise fall back to all retrieved pages.
    """
    cited: set[int] = set()
    for match in re.finditer(r"\bPages?\s+([0-9,\s&and–-]+)", answer_text, re.IGNORECASE):
        segment = match.group(1)
        # Handle simple ranges like "2–3" or "2-3"
        for range_m in re.finditer(r"(\d+)\s*[–-]\s*(\d+)", segment):
            start_p, end_p = int(range_m.group(1)), int(range_m.group(2))
            if start_p <= end_p and (end_p - start_p) <= 10:
                for p in range(start_p, end_p + 1):
                    if p in retrieved_pages:
                        cited.add(p)
        for num_m in re.finditer(r"\d+", segment):
            p = int(num_m.group(0))
            if p in retrieved_pages:
                cited.add(p)

    return sorted(cited) if cited else sorted(retrieved_pages)


def answer_question(
    question: str,
    index: faiss.Index,
    chunks: List[Dict[str, Any]],
    embedding_client: Optional[genai.Client] = None,
    llm_client: Optional[OpenAI] = None,
    top_k: Optional[int] = None,
    min_similarity: Optional[float] = None,
    embedding_model: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Retrieve relevant PDF chunks using Gemini embeddings + FAISS and generate
    a strictly PDF-grounded answer via the configured OpenAI-compatible LLM.

    Returns:
        {
            "answer": str,
            "sources": List[int],
            "retrieved_chunks": List[Dict[str, Any]],
        }
    """
    clean_question = (question or "").strip()
    if not clean_question:
        raise ValueError("Please enter a question.")

    cfg = get_config()
    resolved_embed_client = embedding_client or create_gemini_client()
    resolved_llm_client = llm_client or create_llm_client()
    resolved_top_k = top_k if top_k is not None else cfg["top_k"]
    resolved_min_sim = (
        min_similarity if min_similarity is not None else cfg["min_similarity"]
    )
    resolved_embed_model = embedding_model or cfg["embedding_model"]
    resolved_llm_model = llm_model or cfg["llm_model"]

    retrieved = search_relevant_chunks(
        question=clean_question,
        index=index,
        chunks=chunks,
        client=resolved_embed_client,
        embedding_model=resolved_embed_model,
        top_k=resolved_top_k,
        min_similarity=resolved_min_sim,
    )

    # Guard: do NOT call LLM if retrieval found insufficient context
    if not retrieved:
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "retrieved_chunks": [],
        }

    context_block = _build_context_block(retrieved)
    user_prompt = (
        f"PDF CONTEXT:\n{context_block}\n\n"
        f"USER QUESTION:\n{clean_question}\n\n"
        "Give ONLY the specific information requested in the USER QUESTION using ONLY the PDF CONTEXT above. "
        "Include the COMPLETE data for that requested topic even if it continues across a page break, "
        "and STOP before any different/unrelated section. "
        "Cite the PDF page number(s) used. "
        f'If the answer is not in the PDF CONTEXT, respond with exactly:\n"{NOT_FOUND_MESSAGE}"'
    )

    try:
        completion = resolved_llm_client.chat.completions.create(
            model=resolved_llm_model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": STRICT_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
    except Exception as exc:
        raise RuntimeError(_format_api_error(exc)) from exc

    answer_text = (completion.choices[0].message.content or "").strip()
    if not answer_text or _is_refusal(answer_text):
        return {
            "answer": NOT_FOUND_MESSAGE,
            "sources": [],
            "retrieved_chunks": retrieved,
        }

    retrieved_pages = {int(chunk["page"]) for chunk in retrieved}
    unique_pages = _extract_cited_pages(answer_text, retrieved_pages)
    return {
        "answer": answer_text,
        "sources": unique_pages,
        "retrieved_chunks": retrieved,
    }


def _format_api_error(exc: Exception) -> str:
    """Return a user-friendly API error without exposing keys or sensitive info."""
    if isinstance(exc, OpenAIAuthError):
        return "LLM authentication failed. Please check your LLM_API_KEY in the .env file."
    if isinstance(exc, OpenAIRateLimitError):
        return "LLM rate limit or quota exceeded. Please wait a moment and try again."
    if isinstance(exc, OpenAIConnectionError):
        return (
            "Unable to reach the local FreeLLMAPI server. "
            "Make sure FreeLLMAPI is running at your configured LLM_BASE_URL."
        )
    if isinstance(exc, OpenAIAPIError):
        return "The LLM service returned an error. Please check LLM_MODEL and LLM_BASE_URL in .env."

    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        msg = (getattr(exc, "message", "") or "").lower()
        if code in (401, 403) or "api key" in msg or "api_key" in msg or "permission" in msg:
            return "Embedding authentication failed. Please check your GEMINI_API_KEY in the .env file."
        if code == 429 or "quota" in msg or "rate" in msg:
            return "Gemini embedding rate limit or quota exceeded. Please wait a moment and try again."
        if code is not None and code >= 500:
            return "The Gemini embedding service is temporarily busy. Please try again in a few seconds."
        return "The Gemini embedding service returned an error. Please check EMBEDDING_MODEL in .env."

    err_name = type(exc).__name__.lower()
    if "connect" in err_name or "timeout" in err_name:
        return "Unable to reach the AI API. Please check your network or local server."
    return "An unexpected error occurred while communicating with the AI service."
