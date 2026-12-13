# Jurisight — Legal AI & Qdrant RAG

A Streamlit + Flask prototype for legal document summarization, major clause highlighting, and Qdrant-backed Retrieval-Augmented Generation (RAG) Q&A using the Groq API.

## Key Capabilities
- **Qdrant Vector Database**: Document chunks are embedded with `sentence-transformers/all-MiniLM-L6-v2` and indexed in **Qdrant** (`qdrant-client`, embedded `:memory:` by default or configured with `QDRANT_URL` / `QDRANT_PATH`) with per-document metadata filtering (`doc_id`). If Qdrant is unavailable, Jurisight falls back to in-memory cosine or keyword search.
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

### Qdrant Configuration
Qdrant uses embedded in-memory storage by default, so no separate service is required. To use a remote Qdrant instance, set `QDRANT_URL` and optionally `QDRANT_API_KEY` in `.env`. Set `QDRANT_PATH` to use local persistent storage instead.

## Cloud Deployment
Streamlit Community Cloud runs the frontend only. Deploy the Flask API separately using the repository's `render.yaml` blueprint, then configure:

1. On the Render API service, set `GROQ_API_KEY`, `QDRANT_URL`, and `QDRANT_API_KEY`. Use a Qdrant Cloud cluster for persistent vector storage; the default in-memory Qdrant database is lost when the backend restarts.
2. In the Streamlit Community Cloud app's **Settings → Secrets**, add the public URL of the deployed API:

   ```toml
   BACKEND_URL = "https://your-api-service.onrender.com"
   ```

3. Restart or redeploy the Streamlit app. Check `https://your-api-service.onrender.com/api/health`; the app should show **Backend Online** and **Qdrant Active (url)**.

The Render free plan may spin down an idle API, causing a delay on its first request after inactivity.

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
- `USE_EMBEDDINGS`: `true` (default) to generate SentenceTransformer embeddings and index into Qdrant.
- `EMBEDDING_MODEL`: SentenceTransformer model (default: `sentence-transformers/all-MiniLM-L6-v2`).
- `QDRANT_URL`: Optional remote Qdrant server URL.
- `QDRANT_API_KEY`: Optional API key for a remote Qdrant server.
- `QDRANT_PATH`: Optional local path for persistent Qdrant storage; in-memory storage is used when neither `QDRANT_URL` nor `QDRANT_PATH` is set.
- `QDRANT_COLLECTION_NAME`: Qdrant collection name (default: `jurisight_documents`, suffixed with vector dimension).
- `BACKEND_URL`: Flask API URL used by Streamlit (default: `http://localhost:5000`).

## Architecture
- **Streamlit (`app.py`)**: Modern legal workspace with upload, executive summary + major clause highlights, Plotly risk visualizations, and inline/full-screen RAG chat.
- **Flask (`backend/api.py`)**: Document ingestion, clause detection, Qdrant indexing, and RAG endpoints.
- **Qdrant + SentenceTransformers (`backend/retrieval.py`)**: Dense embeddings, Qdrant collection creation/upserts/filtered similarity queries, and automatic cosine/keyword fallback.
- **Groq + Regex Clause Engine (`backend/analysis.py`, `backend/chat.py`)**: Clause detection, clause-aware executive summarization, and multi-turn document-grounded RAG responses. Gemini remains available by setting `AI_PROVIDER=gemini`.

## API Endpoints
- `GET /api/health` — Backend, configured AI provider, and Qdrant connection status.
- `POST /api/documents` — Extract PDF/DOCX text, detect clauses, index chunks in Qdrant, and generate a clause-aware executive summary.
- `GET /api/documents/<document_id>/clauses` — Retrieve detected clauses and risk summary.
- `POST /api/chat` — Run Qdrant semantic retrieval + multi-turn Groq RAG Q&A.
