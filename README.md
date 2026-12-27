<div align="center">

# 🧠 RAGenius AI

**Hybrid Retrieval-Augmented Document Q&A System**

Upload multiple PDFs, combine **FAISS semantic search** (`all-MiniLM-L6-v2`) with **BM25 keyword retrieval** (`rank-bm25`), and get grounded, source-cited answers from **Google Gemini (`gemini-3.6-flash`)** — built to survive corrupt PDFs, scanned pages, and punctuation-only chunks without crashing.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-0284C7?style=for-the-badge)](https://github.com/facebookresearch/faiss)
[![BM25](https://img.shields.io/badge/BM25-Hybrid_Keyword-FFD93D?style=for-the-badge&logoColor=18181b)](https://github.com/dorianbrown/rank_bm25)
[![Gemini](https://img.shields.io/badge/Gemini-3.6_Flash-4285F4?style=for-the-badge&logo=google&logoColor=white)](https://ai.google.dev/)
[![Pytest](https://img.shields.io/badge/Tests-12_Suites-10B981?style=for-the-badge&logo=pytest&logoColor=white)](https://pytest.org/)

<br />

<img src="./assets/ragenius_demo.gif" alt="RAGenius AI playful showcase — 2 AM PDF panic, chunking & bad-PDF survival, FAISS + BM25 hybrid retrieval, and Gemini anti-hallucination patrol" width="100%" />

<sub><em>Watch the full video file: <a href="./assets/ragenius_demo.webm">assets/ragenius_demo.webm</a></em></sub>

</div>

---

## 📌 Overview

**RAGenius AI** is a resilient **Streamlit** multi-PDF research assistant built on **LangChain**. Instead of relying on semantic search alone (which can miss exact rare terms) or keyword search alone (which misses meaning), it runs a custom **`HybridRetriever`** that interleaves **FAISS dense vectors** with **BM25Okapi keyword hits**, deduplicates cleanly on `(content, source, page)`, and grounds **Gemini (`gemini-3.6-flash`)** responses strictly in the retrieved context with expandable **`📚 View Sources`** citations.

---

## ✨ Key Features

- **⚡ Hybrid Retrieval (`src/vector_store.py`):**
  - **Semantic Leg:** **`FAISS`** (`faiss-cpu`) + Hugging Face **`sentence-transformers/all-MiniLM-L6-v2`**.
  - **Keyword Leg:** **`BM25Okapi`** (`rank-bm25`) with punctuation-stripping tokenization (`re.findall(r"\w+", text.lower())`), filtering out punctuation-only chunks so IDF isn't skewed, dropping zero-score documents, and gracefully falling back to semantic-only when no searchable words exist.
  - **Interleaved Deduplication:** Merges both legs by `(page_content, source, page)` so repeated clauses on different pages preserve every citation.
- **📄 Resilient PDF Processing (`src/document_processor.py`):** Loads PDFs via `PyPDFLoader`, splits with `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)`, skips corrupt PDFs cleanly, warns on scanned/image-only PDFs with zero text, and keeps the previous knowledge base intact if an upload fails.
- **🛡️ Grounded Gemini Generation (`src/rag_chain.py`):** Uses **`gemini-3.6-flash`** (`langchain-google-genai`) with `GOOGLE_API_KEY` (explicitly omitting deprecated `temperature`/`top_p`/`top_k` params), strict anti-hallucination prompting (*"I couldn't find this information in the uploaded document."*), and defensive parsing across `str | list[str | dict] | None` responses.
- **💬 Interactive Streamlit Chat UI (`app.py`):** Multi-PDF sidebar uploader with progress bar, `Documents` / `Chunks` metrics (counting only PDFs that yielded text), chat history, `Clear Chat`, and expandable **`📚 View Sources`** (`source` + `page + 1`).
- **🧪 12 Targeted Edge-Case Test Suites (`tests/`):** Covers corrupt uploads, document counts, empty/punctuation-only BM25 corpora, zero-score filtering, tokenization, hybrid interleaving, vector store failure, LLM failure, empty/list responses, and deprecated sampling params.

---

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    U["Multi-PDF Upload (Streamlit Sidebar)"] --> P["PyPDFLoader + Recursive Splitter\nchunk_size=800 · overlap=150"]
    P --> F["FAISS Semantic Search\n(all-MiniLM-L6-v2)"]
    P --> B["BM25Okapi Keyword Search\n(regex tokens · filtered corpus)"]
    F --> H["HybridRetriever.invoke()\nInterleave + Dedupe (content, source, page)"]
    B --> H
    Q["User Question"] --> H
    H --> G["Gemini (gemini-3.6-flash)\nGrounded Context Prompt"]
    G --> A["Answer + 📚 View Sources\n(file name · page number)"]
```

---

## 📂 Project Structure

```text
RAGenius-AI/
├── app.py                              # Streamlit chat UI, batch upload & defensive error handling
├── requirements.txt                    # Python dependencies
├── src/
│   ├── document_processor.py           # PyPDFLoader + RecursiveCharacterTextSplitter (800 / 150)
│   ├── vector_store.py                 # HybridRetriever (FAISS + BM25Okapi + interleaving)
│   └── rag_chain.py                    # Gemini 3.6 Flash chain & safe response parsing
├── tests/                              # 12 focused edge-case pytest suites
│   ├── test_answer_list_content.py
│   ├── test_bm25_empty_chunks.py
│   ├── test_bm25_no_tokens.py
│   ├── test_bm25_tokenization.py
│   ├── test_bm25_zero_scores.py
│   ├── test_corrupt_pdf_upload.py
│   ├── test_document_count.py
│   ├── test_empty_answer.py
│   ├── test_hybrid_retriever.py
│   ├── test_llm_failure.py
│   ├── test_llm_sampling_params.py
│   └── test_vector_store_failure.py
└── assets/
    ├── ragenius_demo.gif               # Playful comic-style README showcase (autoplay)
    └── ragenius_demo.webm              # Full-resolution showcase video
```

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/tanisha162/RAGenius-AI.git
cd RAGenius-AI
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure `.env`
Create a `.env` file in the repository root:
```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

### 3. Launch the App
```bash
streamlit run app.py
```

### 4. Run the Test Suite
```bash
pytest
```

---

## 👩‍💻 Author

**Tanisha Gupta** — Computer Science Undergraduate (2027) · AI & LLM Engineering  
- **GitHub:** [@tanisha162](https://github.com/tanisha162)  
- **LinkedIn:** [linkedin.com/in/tanisha-gupta162](https://www.linkedin.com/in/tanisha-gupta162/)  
- **LeetCode:** [leetcode.com/u/tanisha162](https://leetcode.com/u/tanisha162/)  
- **Email:** [gtanisha162@gmail.com](mailto:gtanisha162@gmail.com)
