import json
import os
import re
import sys
import tempfile
import threading
import uuid
from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename

from backend.analysis import (
    DEFAULT_AI_RULES,
    DEFAULT_BART_MODEL,
    AIRateLimitError,
    _normalize_extra_rules,
    detect_clauses,
    get_bart_model,
    get_ai_model,
    get_ai_provider,
    is_ai_configured,
    make_chunks,
    review_clauses_with_ai,
    summarize_from_index,
)
from backend.chat import answer_question
from backend.document import extract_text
from backend.retrieval import (
    DEFAULT_EMBEDDING_MODEL,
    DocumentIndex,
    _get_embedding_model,
    check_endee_status,
    check_qdrant_status,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024
DOCS = {}
DEFAULT_CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ".jurisight_cache",
)


def _get_cache_path(doc_id: str) -> str | None:
    if not doc_id or not re.fullmatch(r"[a-fA-F0-9]{16,64}", doc_id):
        return None
    cache_dir = os.getenv("DOC_CACHE_DIR", DEFAULT_CACHE_DIR)
    return os.path.join(cache_dir, f"{doc_id}.json")


def _save_doc_cache(doc_id: str, doc_record: dict):
    path = _get_cache_path(doc_id)
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        serializable = {
            "name": doc_record["name"],
            "text": doc_record["text"],
            "chunks": doc_record["chunks"],
            "clauses": doc_record["clauses"],
            "summary": doc_record["summary"],
            "extra_rules": doc_record.get("extra_rules", []),
        }
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(serializable, fh)
    except OSError as exc:
        print(f"[Jurisight] Could not write doc cache for {doc_id}: {exc}")


def _get_doc(doc_id: str):
    if doc_id in DOCS:
        return DOCS[doc_id]
    path = _get_cache_path(doc_id)
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        chunks = data.get("chunks") or make_chunks(data.get("text", ""))
        index = DocumentIndex(doc_id=doc_id, doc_name=data.get("name", "document"))
        index.build(chunks)
        record = {
            "name": data.get("name", "document"),
            "text": data.get("text", ""),
            "chunks": chunks,
            "index": index,
            "clauses": data.get("clauses", []),
            "summary": data.get("summary", ""),
            "extra_rules": data.get("extra_rules", []),
        }
        DOCS[doc_id] = record
        print(f"[Jurisight] Rehydrated document {doc_id} from local cache.")
        return record
    except Exception as exc:
        print(f"[Jurisight] Failed to rehydrate document {doc_id}: {exc}")
        return None


def _warmup_models():
    try:
        if os.getenv("USE_EMBEDDINGS", "true").lower() not in ("false", "0", "no"):
            _get_embedding_model(os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL))
        if os.getenv("USE_BART", "true").lower() in ("true", "1", "yes"):
            get_bart_model(os.getenv("BART_MODEL", DEFAULT_BART_MODEL))
        print("[Jurisight] Model warmup complete.")
    except Exception as exc:
        print(f"[Jurisight] Model warmup skipped: {exc}")


if "unittest" not in sys.modules and os.getenv("PRELOAD_MODELS", "true").lower() == "true":
    threading.Thread(target=_warmup_models, daemon=True).start()


def _build_risk_summary(clauses):
    summary = {"High": 0, "Medium": 0, "Low": 0}
    for clause in clauses:
        risk = clause.get("risk", "Medium")
        summary[risk] = summary.get(risk, 0) + 1
    return summary


def _parse_extra_rules(raw_value):
    if not raw_value:
        return []
    if isinstance(raw_value, list):
        return _normalize_extra_rules(raw_value)
    if isinstance(raw_value, str):
        stripped = raw_value.strip()
        if stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return _normalize_extra_rules(parsed)
            except json.JSONDecodeError:
                pass
        return _normalize_extra_rules(stripped)
    return []


@app.get("/api/health")
def health():
    endee_status = check_endee_status()
    qdrant_status = check_qdrant_status()
    active_vector_db = "endee" if endee_status.get("connected") else (
        "qdrant" if qdrant_status.get("connected") else "numpy_cosine"
    )
    use_bart = os.getenv("USE_BART", "true").lower() in ("true", "1", "yes")
    ai_provider = get_ai_provider()
    return jsonify(
        {
            "status": "ok",
            "active_vector_db": active_vector_db,
            "summarizer": "bart" if use_bart else ai_provider,
            "bart_model": os.getenv("BART_MODEL", DEFAULT_BART_MODEL),
            "ai_provider": ai_provider,
            "ai_model": get_ai_model(ai_provider),
            "ai_configured": is_ai_configured(ai_provider),
            "endee": endee_status,
            "qdrant": qdrant_status,
            "default_ai_rules": DEFAULT_AI_RULES,
        }
    )


@app.post("/api/documents")
def upload():
    f = request.files.get("file")
    if not f:
        return jsonify({"error": "No file supplied"}), 400

    name = secure_filename(f.filename or "")
    ext = os.path.splitext(name)[1].lower()
    if ext not in [".pdf", ".docx"]:
        return jsonify({"error": "Only PDF and DOCX supported"}), 400

    extra_rules = _parse_extra_rules(request.form.get("extra_rules"))

    fd, path = tempfile.mkstemp(suffix=ext)
    os.close(fd)
    try:
        f.save(path)
        text = extract_text(path, ext)
    except Exception as e:
        return jsonify({"error": f"Extraction failed: {e}"}), 422
    finally:
        try:
            os.remove(path)
        except OSError:
            pass

    if not text.strip():
        return jsonify({"error": "No selectable text found. Scanned PDFs require OCR."}), 422

    doc_id = uuid.uuid4().hex
    chunks = make_chunks(text)
    clauses = detect_clauses(text)

    index = DocumentIndex(doc_id=doc_id, doc_name=name)
    index.build(chunks)

    summary = summarize_from_index(index, clauses=clauses, extra_rules=extra_rules)
    risk_summary = _build_risk_summary(clauses)

    DOCS[doc_id] = {
        "name": name,
        "text": text,
        "chunks": chunks,
        "index": index,
        "clauses": clauses,
        "summary": summary,
        "extra_rules": extra_rules,
    }
    _save_doc_cache(doc_id, DOCS[doc_id])

    use_bart = os.getenv("USE_BART", "true").lower() in ("true", "1", "yes")
    return jsonify(
        {
            "document_id": doc_id,
            "document_name": name,
            "summary": summary,
            "summarizer": "bart" if use_bart else get_ai_provider(),
            "clauses": clauses,
            "key_points": list(dict.fromkeys(c["name"] for c in clauses)),
            "risk_summary": risk_summary,
            "extra_rules": extra_rules,
            "chunk_count": len(chunks),
            "word_count": len(text.split()),
            "retrieval_backend": index.backend,
            "endee_index_name": index.endee_index_name,
            "endee_error": index.endee_error,
            "qdrant_collection_name": index.qdrant_collection_name,
            "qdrant_error": index.qdrant_error,
            "text_preview": text[:10000],
        }
    )


@app.get("/api/documents/<doc_id>/clauses")
def clauses(doc_id):
    doc = _get_doc(doc_id)
    if not doc:
        return jsonify({"error": "Document not found"}), 404
    doc_clauses = doc["clauses"]
    return jsonify(
        {
            "clauses": doc_clauses,
            "risk_summary": _build_risk_summary(doc_clauses),
            "extra_rules": doc.get("extra_rules", []),
        }
    )


@app.post("/api/documents/<doc_id>/clauses/review")
def review_clauses(doc_id):
    doc = _get_doc(doc_id)
    if not doc:
        return jsonify({"error": "Document not found"}), 404

    payload = request.get_json(silent=True) or {}
    extra_rules = (
        _parse_extra_rules(payload.get("extra_rules"))
        if "extra_rules" in payload
        else doc.get("extra_rules", [])
    )
    doc["extra_rules"] = extra_rules
    _save_doc_cache(doc_id, doc)

    review = review_clauses_with_ai(
        doc["index"],
        doc["clauses"],
        extra_rules=extra_rules,
        doc_name=doc["name"],
    )
    return jsonify(
        {
            "review": review,
            "extra_rules": extra_rules,
            "retrieval_backend": doc["index"].backend,
        }
    )


@app.post("/api/chat")
def chat():
    d = request.get_json(force=True) or {}
    doc_id = d.get("document_id")
    q = (d.get("question") or "").strip()
    history = d.get("history") or []
    try:
        top_k = max(1, min(int(d.get("top_k", 4)), 8))
    except (TypeError, ValueError):
        top_k = 4

    doc = _get_doc(doc_id)
    if not doc:
        return jsonify({"error": "Document not found; please re-upload the document."}), 404
    if not q:
        return jsonify({"error": "Question required"}), 400

    extra_rules = (
        _parse_extra_rules(d.get("extra_rules"))
        if "extra_rules" in d
        else doc.get("extra_rules", [])
    )
    retrieved = doc["index"].search_with_scores(q, k=top_k)
    answer = answer_question(
        q,
        retrieved,
        doc["name"],
        history=history,
        clauses=doc["clauses"],
        extra_rules=extra_rules,
    )

    return jsonify(
        {
            "answer": answer,
            "retrieval_backend": doc["index"].backend,
            "sources": [
                {
                    "text": item["text"][:450],
                    "chunk_index": item["chunk_index"],
                    "score": item["score"],
                    "backend": item["backend"],
                }
                for item in retrieved
            ],
        }
    )


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "Maximum upload size is 15 MB"}), 413


@app.errorhandler(AIRateLimitError)
def ai_rate_limit(e):
    return (
        jsonify(
            {
                "error": f"{get_ai_provider().capitalize()} rate limit reached.",
                "detail": str(e),
                "retryable": True,
            }
        ),
        429,
    )


@app.errorhandler(RuntimeError)
def ai_runtime_error(e):
    message = str(e)
    if "missing" in message.lower() or "invalid" in message.lower():
        status = 503
    else:
        status = 502
    return jsonify({"error": message, "retryable": status == 502}), status
