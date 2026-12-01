# 🤖 PDF Intelligence AI

A fast, strictly grounded **PDF-Only AI Assistant** built with Python, Streamlit, PyMuPDF, FAISS, **Gemini Embeddings** (`google-genai`), and **FreeLLMAPI** (`openai`-compatible endpoint).

> **Core Principle:** *"If the PDF doesn't say it, the AI doesn't say it."*  
> If a question cannot be answered from the uploaded PDF, the assistant responds:  
> `"This information is not available in the provided PDF."`

## Features

- **Page-Preserving PDF Extraction**: Extracts and cleans text page-by-page using PyMuPDF (`fitz`), keeping exact 1-based page numbers on every chunk.
- **Overlapping Text Chunking**: Splits long pages along natural boundaries with configurable overlap without losing page attribution.
- **Gemini Embeddings + FAISS Vector Search**: Uses `gemini-embedding-001` (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) and stores L2-normalized vectors in a local FAISS index (`vector_store/`).
- **Local FreeLLMAPI Generation**: Sends only the top retrieved PDF chunks to FreeLLMAPI (`LLM_MODEL=auto` by default, or any configured model) via `http://localhost:3001/v1`.
- **Hallucination Guard**:
  - Rejects queries below the minimum similarity threshold before calling the LLM.
  - Uses a strict system prompt (`temperature=0.0`) forbidding general knowledge or guessing.
- **Source Citations**: Displays deduplicated page numbers from retrieved chunks (`Pages 12, 13`).

## Setup & Run

1. **Configure `.env`** (do not commit `.env` to GitHub):

   ```env
   GEMINI_API_KEY=your_gemini_api_key
   EMBEDDING_MODEL=gemini-embedding-001
   LLM_BASE_URL=http://localhost:3001/v1
   LLM_API_KEY=freellmapi-your_key_here
   LLM_MODEL=auto
   TOP_K=4
   MIN_SIMILARITY_SCORE=0.60
   ```

2. **Start FreeLLMAPI** locally on `http://localhost:3001/v1`.

3. **Run the Streamlit app**:

   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```

4. **Upload `data/sample.pdf`** (or any ~80-page PDF) and ask questions!
