# Jurisight 2.0 — Legal AI & Endee RAG

A Streamlit + Flask prototype for legal document summarization, major clause highlighting, and Endee-backed Retrieval-Augmented Generation (RAG) Q&A using the Groq API.

## Key Capabilities
- **Endee Vector Database + Automatic Qdrant Fallback**: Document chunks are embedded with `sentence-transformers/all-MiniLM-L6-v2` and indexed into **Endee** (`endeeio/endee-server` or Endee Cloud) with per-document metadata filtering (`doc_id`). If Endee is unavailable, Jurisight automatically falls back to **Qdrant** (`qdrant-client`, embedded `:memory:` by default or `QDRANT_URL` / `QDRANT_PATH`), and then to in-memory cosine or keyword search if needed.
- **Clause-Aware Executive Summary**: Automatically detects major legal clauses (Termination, Confidentiality, Liability, Penalty, Indemnity, Force Majeure, Auto Renewal, Governing Law, Payment & Fees, Dispute Resolution, Intellectual Property, Non-Compete / Exclusivity) and feeds those signals into the executive summary so major clauses and risk levels are explicitly pointed out.
- **Post-Summary RAG Q&A**: Ask follow-up questions immediately below the generated summary (or in the dedicated RAG Assistant view) with multi-turn context, adjustable `top_k` retrieval, starter legal prompts, and retrieved passage citations with similarity scores.

## Local Setup (Windows)
Python 3.10 or 3.11 is recommended.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Add your Groq API key to `.env` (`GROQ_API_KEY=...`). Never commit `.env`.

### Start Endee Vector Database (Docker)
```powershell
docker run -p 8080:8080 -v ./endee-data:/data --name endee-server endeeio/endee-server:latest
```
Or point `ENDEE_BASE_URL` / `ENDEE_TOKEN` in `.env` to your hosted Endee instance.

### Start Backend & Frontend
Terminal 1:
```powershell
python run_backend.py
```
Terminal 2:
```powershell
streamlit run app.py
```
Open `http://localhost:8501`.

## Environment Variables
- `AI_PROVIDER`: AI API provider, `groq` by default; set to `gemini` to use Gemini instead.
- `GROQ_API_KEY`: Required Groq API key when `AI_PROVIDER=groq`.
- `GROQ_MODEL`: Groq model (default: `openai/gpt-oss-20b`).
- `GEMINI_API_KEY`: Required only when `AI_PROVIDER=gemini`.
- `GEMINI_MODEL`: Gemini model name (default: `gemini-3.8-flash`).
- `USE_BART`: `true` (default) for fast local BART summarization; set `false` to summarize via the configured AI provider instead.
- `BART_MODEL`: Local HuggingFace BART model (default: `sshleifer/distilbart-cnn-6-6`; also supports `facebook/bart-large-cnn`).
- `USE_EMBEDDINGS`: `true` (default) to generate SentenceTransformer embeddings and index into Endee/Qdrant.
- `EMBEDDING_MODEL`: SentenceTransformer model (default: `sentence-transformers/all-MiniLM-L6-v2`).
- `ENDEE_BASE_URL`: Endee server API URL (default: `http://127.0.0.1:8080/api/v1`).
- `ENDEE_TOKEN`: Optional Endee auth token (leave empty for unauthenticated local Docker server).
- `ENDEE_INDEX_NAME`: Base Endee index name (default: `jurisight_documents`, suffixed with vector dimension).
- `BACKEND_URL`: Flask API URL used by Streamlit (default: `http://localhost:5000`).

## Architecture
- **Streamlit (`app.py`)**: Modern legal workspace with upload, executive summary + major clause highlights, Plotly risk visualizations, and inline/full-screen RAG chat.
- **Flask (`backend/api.py`)**: Document ingestion, clause detection, Endee indexing, and RAG endpoints.
- **Endee + SentenceTransformers (`backend/retrieval.py`)**: Dense embeddings, Endee index creation/upserts/filtered cosine queries, and automatic cosine/keyword fallback.
- **Groq + Regex Clause Engine (`backend/analysis.py`, `backend/chat.py`)**: Clause detection, clause-aware executive summarization, and multi-turn document-grounded RAG responses. Gemini remains available by setting `AI_PROVIDER=gemini`.

## API Endpoints
- `GET /api/health` — Backend, configured AI provider, and Endee connection status.
- `POST /api/documents` — Extract PDF/DOCX text, detect clauses, index chunks in Endee, and generate a clause-aware executive summary.
- `GET /api/documents/<document_id>/clauses` — Retrieve detected clauses and risk summary.
- `POST /api/chat` — Run Endee semantic retrieval + multi-turn Groq RAG Q&A.
