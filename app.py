import html
import json
import os
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

st.set_page_config(
    page_title="Jurisight — Legal AI & RAG",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Custom Theme & Glassmorphic Legal-Tech Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 12% 0%, rgba(124, 92, 255, 0.18) 0%, transparent 42%),
        radial-gradient(circle at 88% 10%, rgba(59, 130, 246, 0.14) 0%, transparent 38%),
        linear-gradient(180deg, #0a0d16 0%, #0e1220 100%);
    color: #f3f4f6;
}

[data-testid="stSidebar"] {
    background: #0d101b;
    border-right: 1px solid #22273c;
}

.block-container {
    padding-top: 1.4rem;
    padding-bottom: 3rem;
    max-width: 1460px;
}

div[data-testid="stMetric"] {
    background: rgba(25, 29, 46, 0.85);
    border: 1px solid #2a304a;
    padding: 14px 18px;
    border-radius: 14px;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22);
}

.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    border-radius: 10px;
    background: linear-gradient(135deg, #7c5cff 0%, #3b82f6 100%);
    color: #ffffff;
    border: 0;
    font-weight: 600;
    transition: transform 0.12s ease, opacity 0.15s ease;
}

.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    opacity: 0.94;
    transform: translateY(-1px);
}

.j-hero {
    background: linear-gradient(135deg, rgba(124, 92, 255, 0.15), rgba(59, 130, 246, 0.10));
    border: 1px solid #2d3556;
    border-radius: 18px;
    padding: 18px 24px;
    margin-bottom: 16px;
}

.j-card {
    background: rgba(22, 26, 42, 0.90);
    border: 1px solid #2a304a;
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.22);
}

.j-section-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.j-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    border: 1px solid transparent;
}

.badge-primary {
    background: rgba(16, 185, 129, 0.16);
    color: #34d399;
    border-color: rgba(16, 185, 129, 0.35);
}

.badge-fallback {
    background: rgba(245, 158, 11, 0.16);
    color: #fbbf24;
    border-color: rgba(245, 158, 11, 0.35);
}

.badge-offline {
    background: rgba(239, 68, 68, 0.16);
    color: #f87171;
    border-color: rgba(239, 68, 68, 0.35);
}

.clause-chip {
    background: rgba(28, 33, 54, 0.95);
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 10px;
    border-left: 4px solid #7c5cff;
    border-top: 1px solid #2b324d;
    border-right: 1px solid #2b324d;
    border-bottom: 1px solid #2b324d;
}

.clause-high { border-left-color: #ef4444; }
.clause-medium { border-left-color: #f59e0b; }
.clause-low { border-left-color: #10b981; }

.risk-pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
}

.risk-High { background: rgba(239, 68, 68, 0.18); color: #fca5a5; }
.risk-Medium { background: rgba(245, 158, 11, 0.18); color: #fcd34d; }
.risk-Low { background: rgba(16, 185, 129, 0.18); color: #6ee7b7; }

.source-box {
    background: rgba(15, 18, 30, 0.9);
    border: 1px solid #262d47;
    border-radius: 10px;
    padding: 10px 12px;
    margin-bottom: 8px;
    font-size: 0.85rem;
    color: #d1d5db;
}
</style>
""",
    unsafe_allow_html=True,
)

PRESET_EXTRA_RULES = [
    "Flag hidden fees, late penalties, or auto-renewal traps",
    "Check whether termination/exit rights are fair for both sides",
    "Highlight one-sided liability, broad indemnity, or non-compete limits",
    "Point out missing dates, blank fields, or vague payment timelines",
]

# -----------------------------------------------------------------------------
# Session State Defaults
# -----------------------------------------------------------------------------
def get_backend_url() -> str:
    backend_url = os.getenv("BACKEND_URL")
    if backend_url:
        return backend_url.strip()

    try:
        return str(st.secrets["BACKEND_URL"]).strip()
    except (FileNotFoundError, KeyError):
        return "http://localhost:5000"


DEFAULT_API_URL = get_backend_url()
if "api_url" not in st.session_state:
    st.session_state.api_url = DEFAULT_API_URL
if "doc_id" not in st.session_state:
    st.session_state.doc_id = None
if "doc_name" not in st.session_state:
    st.session_state.doc_name = None
if "chat" not in st.session_state:
    st.session_state.chat = []
if "analysis" not in st.session_state:
    st.session_state.analysis = None
if "top_k" not in st.session_state:
    st.session_state.top_k = 4
if "selected_preset_rules" not in st.session_state:
    st.session_state.selected_preset_rules = list(PRESET_EXTRA_RULES[:2])
if "custom_rules_text" not in st.session_state:
    st.session_state.custom_rules_text = ""
if "clause_ai_review" not in st.session_state:
    st.session_state.clause_ai_review = None


def get_active_extra_rules() -> list[str]:
    custom = [
        line.strip(" -*\t")
        for line in (st.session_state.custom_rules_text or "").splitlines()
        if line.strip()
    ]
    combined = list(dict.fromkeys(list(st.session_state.selected_preset_rules) + custom))
    return combined


@st.cache_data(ttl=15, show_spinner=False)
def fetch_health(api_url: str) -> dict | None:
    try:
        resp = requests.get(f"{api_url.rstrip('/')}/api/health", timeout=8)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def extract_api_error(exc: Exception) -> str:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        try:
            payload = exc.response.json()
            if payload.get("error"):
                detail = f" ({payload['detail']})" if payload.get("detail") else ""
                return f"{payload['error']}{detail}"
        except Exception:
            pass
    return str(exc)


def api_error(exc: Exception):
    st.error(f"Request failed: {extract_api_error(exc)}. Verify the backend URL and API keys.")


def backend_badge(backend_name: str | None) -> str:
    if backend_name == "qdrant":
        return '<span class="j-badge badge-primary">Qdrant Vector DB</span>'
    if backend_name == "numpy_cosine":
        return '<span class="j-badge badge-fallback">In-Memory Cosine Fallback</span>'
    if backend_name == "keyword":
        return '<span class="j-badge badge-fallback">Keyword Search</span>'
    if backend_name:
        return '<span class="j-badge badge-primary">Vector Search</span>'
    return '<span class="j-badge badge-offline">Not Indexed</span>'


def run_rag_question(api_url: str, question: str, top_k: int = 4):
    """Send a RAG query to the backend and append user + assistant turns to session state."""
    history = [
        {"role": msg["role"], "content": msg["content"]}
        for msg in st.session_state.chat[-6:]
    ]
    st.session_state.chat.append({"role": "user", "content": question})

    try:
        resp = requests.post(
            f"{api_url.rstrip('/')}/api/chat",
            json={
                "document_id": st.session_state.doc_id,
                "question": question,
                "history": history,
                "top_k": top_k,
                "extra_rules": get_active_extra_rules(),
            },
            timeout=180,
        )
        resp.raise_for_status()
        data = resp.json()
        st.session_state.chat.append(
            {
                "role": "assistant",
                "content": data["answer"],
                "sources": data.get("sources", []),
                "backend": data.get("retrieval_backend"),
            }
        )
    except Exception as exc:
        st.session_state.chat.append(
            {
                "role": "assistant",
                "content": f"⚠️ Error generating answer: {extract_api_error(exc)}",
                "sources": [],
                "backend": None,
            }
        )


def render_chat_message(msg: dict):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        sources = msg.get("sources") or []
        if msg["role"] == "assistant" and sources:
            backend = msg.get("backend") or "vector"
            with st.expander(f"Sources fetched from RAG ({len(sources)} • {backend})"):
                for idx, src in enumerate(sources, start=1):
                    if isinstance(src, dict):
                        chunk_idx = src.get("chunk_index", -1)
                        score = src.get("score")
                        chunk_str = f"Chunk #{chunk_idx + 1}" if isinstance(chunk_idx, int) and chunk_idx >= 0 else "Excerpt"
                        score_str = f" • Similarity {score:.2f}" if isinstance(score, (int, float)) else ""
                        text = html.escape(src.get("text", ""))
                        st.markdown(
                            f'<div class="source-box"><strong>Passage {idx} ({chunk_str}{score_str})</strong><br/>{text}</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(f"- {src}")


def render_inline_chatbox(api_url: str, key_prefix: str, height: int = 440):
    """Render a clearly visible bordered RAG chatbox with inline input form and starter prompts."""
    analysis = st.session_state.analysis or {}
    retrieval_backend = analysis.get("retrieval_backend")

    head_col, clear_col = st.columns([4, 1.3])
    with head_col:
        st.markdown(
            f'<div class="j-section-title">💬 Document RAG Chatbox {backend_badge(retrieval_backend)}</div>',
            unsafe_allow_html=True,
        )
    with clear_col:
        if st.button("Clear", key=f"{key_prefix}_clear", use_container_width=True):
            st.session_state.chat = []
            st.rerun()

    st.caption("Ask questions in plain language and get answers grounded in relevant document passages.")

    st.session_state.top_k = st.slider(
        "RAG passages to fetch (top-k)",
        min_value=2,
        max_value=8,
        value=st.session_state.top_k,
        key=f"{key_prefix}_topk",
    )

    chat_box = st.container(height=height, border=True)
    with chat_box:
        if not st.session_state.chat:
            st.info(
                f"Ready! Ask anything about **{st.session_state.doc_name}** below or click a quick question."
            )
        else:
            for msg in st.session_state.chat:
                render_chat_message(msg)

    with st.form(f"{key_prefix}_rag_form", clear_on_submit=True):
        in_col, send_col = st.columns([4, 1.2])
        with in_col:
            user_question = st.text_input(
                "Ask a question",
                placeholder="e.g., What happens if I cancel early? Explain in easy words.",
                label_visibility="collapsed",
            )
        with send_col:
            submitted = st.form_submit_button("Ask RAG", use_container_width=True)

    if submitted and user_question.strip():
        with st.spinner("Retrieving passages and explaining in easy words..."):
            run_rag_question(api_url, user_question.strip(), top_k=st.session_state.top_k)
        st.rerun()

    starter_questions = [
        "Explain the riskiest clauses in easy words",
        "How can either side cancel or terminate?",
        "What payments, fees, or penalties apply?",
        "Check if anything important is missing",
    ]
    st.caption("Quick questions:")
    q_cols = st.columns(2)
    for idx, starter in enumerate(starter_questions):
        if q_cols[idx % 2].button(starter, key=f"{key_prefix}_starter_{idx}", use_container_width=True):
            with st.spinner("Retrieving passages and explaining in easy words..."):
                run_rag_question(api_url, starter, top_k=st.session_state.top_k)
            st.rerun()


def render_major_clauses_strip(clauses: list[dict]):
    """Render concise grouped major clause cards right alongside the summary."""
    if not clauses:
        st.info("No predefined clause patterns were flagged; check the summary and AI Clause Review for details.")
        return

    grouped = {}
    for clause in clauses:
        name = clause.get("name", "Clause")
        if name not in grouped:
            grouped[name] = {
                "name": name,
                "risk": clause.get("risk", "Medium"),
                "explanation": clause.get("explanation", ""),
                "snippets": [],
            }
        grouped[name]["snippets"].append(clause.get("text", ""))

    risk_order = {"High": 0, "Medium": 1, "Low": 2}
    ordered = sorted(grouped.values(), key=lambda c: risk_order.get(c["risk"], 3))

    cols = st.columns(2)
    for idx, item in enumerate(ordered):
        risk = item["risk"]
        name_esc = html.escape(item["name"])
        expl_esc = html.escape(item["explanation"])
        count = len(item["snippets"])
        preview = html.escape((item["snippets"][0] or "")[:190])
        if len(item["snippets"][0] or "") > 190:
            preview += "..."

        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="clause-chip clause-{html.escape(risk.lower())}">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                        <strong>{name_esc}</strong>
                        <span class="risk-pill risk-{html.escape(risk)}">{html.escape(risk)} Risk • {count} match{"es" if count > 1 else ""}</span>
                    </div>
                    <div style="font-size:0.83rem;color:#9ca3af;margin-bottom:6px;">{expl_esc}</div>
                    <div style="font-size:0.80rem;color:#e5e7eb;font-style:italic;">"{preview}"</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_extra_rules_editor(key_prefix: str):
    """Render AI API extra rules controls (preset toggles + custom rules input)."""
    st.session_state.selected_preset_rules = st.multiselect(
        "Built-in extra AI checks",
        options=PRESET_EXTRA_RULES,
        default=st.session_state.selected_preset_rules,
        key=f"{key_prefix}_preset_rules",
        help="These rules are sent to the configured AI API during summarization, clause review, and RAG chat.",
    )
    st.session_state.custom_rules_text = st.text_area(
        "Custom AI rules or concerns (one per line)",
        value=st.session_state.custom_rules_text,
        key=f"{key_prefix}_custom_rules",
        height=85,
        placeholder="Example:\nCheck if cancellation requires 30 days notice\nCheck who owns the code or deliverables",
    )


# -----------------------------------------------------------------------------
# Sidebar Navigation & Live Telemetry
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚖️ Jurisight")
    st.caption("Easy-Words Legal AI • Document RAG")

    page = st.radio(
        "WORKSPACE",
        ["Workspace & Summary", "Clause & Risk Explorer", "RAG Assistant"],
        label_visibility="collapsed",
    )

    st.divider()
    health = fetch_health(st.session_state.api_url)
    qdrant_info = (health or {}).get("qdrant") or {}

    if health:
        st.markdown('<span class="j-badge badge-primary">Backend Online</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="j-badge badge-offline">Backend Offline</span>', unsafe_allow_html=True)

    if qdrant_info.get("connected"):
        st.markdown(
            f'<div style="margin-top:6px;"><span class="j-badge badge-primary">Qdrant Active ({qdrant_info.get("mode", "memory")})</span></div>',
            unsafe_allow_html=True,
        )
    elif health and health.get("active_vector_db") in ("numpy_cosine", "keyword"):
        st.markdown(
            '<div style="margin-top:6px;"><span class="j-badge badge-primary">Vector Search Active</span></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="margin-top:6px;"><span class="j-badge badge-fallback">Vector DB Fallback Mode</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown("")
    if st.session_state.doc_name:
        st.info(f"📄 Active: **{st.session_state.doc_name}**")
        if st.button("Reset active document", use_container_width=True):
            st.session_state.doc_id = None
            st.session_state.doc_name = None
            st.session_state.analysis = None
            st.session_state.chat = []
            st.session_state.clause_ai_review = None
            st.rerun()
    else:
        st.caption("No document uploaded yet.")

    with st.expander("Connection settings"):
        st.session_state.api_url = st.text_input(
            "Backend API URL",
            value=st.session_state.api_url,
        )

API = st.session_state.api_url

# -----------------------------------------------------------------------------
# Hero Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="j-hero">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;">
            <div>
                <h2 style="margin:0;color:#ffffff;">⚖️ Jurisight</h2>
                <p style="margin:4px 0 0 0;color:#cbd5e1;font-size:0.95rem;">
                    Plain-English legal summaries, major clause checks &amp; custom AI rules, and a live <strong>Document RAG Chatbox</strong>.
                </p>
            </div>
            <div>
                <span class="j-badge badge-primary">Easy Words + Document RAG</span>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Page 1: Workspace & Summary (Upload + Extra Rules -> Easy Summary + RAG Chatbox)
# -----------------------------------------------------------------------------
if page == "Workspace & Summary":
    with st.expander(
        "📤 Upload Legal Document & Configure Extra AI Rules",
        expanded=(st.session_state.analysis is None),
    ):
        col_up, col_btn = st.columns([4, 1.4])
        with col_up:
            uploaded = st.file_uploader(
                "Upload a PDF or DOCX legal document (max 15 MB)",
                type=["pdf", "docx"],
                label_visibility="collapsed",
            )
        with col_btn:
            analyze_clicked = st.button(
                "Analyze & Index",
                use_container_width=True,
                disabled=uploaded is None,
            )

        render_extra_rules_editor("upload")

        if uploaded and analyze_clicked:
            with st.spinner("Extracting text, indexing for semantic search, and summarizing with BART..."):
                try:
                    active_rules = get_active_extra_rules()
                    resp = requests.post(
                        f"{API.rstrip('/')}/api/documents",
                        files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                        data={"extra_rules": json.dumps(active_rules)},
                        timeout=600,
                    )
                    resp.raise_for_status()
                    result = resp.json()
                    st.session_state.doc_id = result["document_id"]
                    st.session_state.doc_name = uploaded.name
                    st.session_state.analysis = result
                    st.session_state.chat = []
                    st.session_state.clause_ai_review = None
                    st.success(f"Processed '{uploaded.name}' successfully.")
                    st.rerun()
                except Exception as exc:
                    api_error(exc)

    if st.session_state.analysis:
        res = st.session_state.analysis
        risk_summary = res.get("risk_summary") or {}
        clauses = res.get("clauses") or []
        retrieval_backend = res.get("retrieval_backend")

        if retrieval_backend == "qdrant":
            st.info(
                "**Qdrant Vector DB** is handling document embeddings and semantic search."
            )
        elif retrieval_backend in ("numpy_cosine", "keyword") and res.get("qdrant_error"):
            st.warning(
                f"Qdrant was unavailable ({res['qdrant_error']}). "
                f"Semantic search is running via `{retrieval_backend}` fallback."
            )

        store_label = {
            "qdrant": "Qdrant",
            "numpy_cosine": "In-memory cosine",
            "keyword": "Keyword search",
        }.get(retrieval_backend, "Vector DB" if retrieval_backend else "Fallback")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Word Count", f"{res.get('word_count', 0):,}")
        m2.metric("Chunks Indexed", res.get('chunk_count', 0))
        m3.metric("Major Clauses", len(res.get('key_points', [])))
        m4.metric("High-Risk Signals", risk_summary.get("High", 0))
        m5.metric("Vector Store", store_label)

        st.markdown("")
        col_main, col_chat = st.columns([1.35, 1.0], gap="large")

        with col_main:
            tab_summary, tab_clauses, tab_preview = st.tabs(
                ["📝 Summary in Easy Words", "🛡️ Major Clauses", "📄 Extracted Text"]
            )

            with tab_summary:
                h_col, dl_col = st.columns([3.5, 1.3])
                with h_col:
                    st.markdown('<div class="j-section-title">Plain-English Summary &amp; Clause Highlights</div>', unsafe_allow_html=True)
                with dl_col:
                    st.download_button(
                        "Download Summary",
                        res.get("summary", ""),
                        file_name=f"{os.path.splitext(st.session_state.doc_name or 'document')[0]}_summary.md",
                        use_container_width=True,
                    )

                st.markdown('<div class="j-card">', unsafe_allow_html=True)
                st.markdown(res.get("summary", "Summary unavailable."))
                st.markdown("</div>", unsafe_allow_html=True)

                st.markdown('<div class="j-section-title">Major Clauses Flagged</div>', unsafe_allow_html=True)
                render_major_clauses_strip(clauses)

            with tab_clauses:
                render_major_clauses_strip(clauses)

            with tab_preview:
                st.text_area(
                    "Extracted text preview (first 10,000 characters)",
                    value=res.get("text_preview", ""),
                    height=440,
                    disabled=True,
                )

        with col_chat:
            render_inline_chatbox(API, key_prefix="workspace", height=450)
    else:
        st.markdown(
            """
            <div class="j-card">
                <h4 style="margin-top:0;">How Jurisight Works</h4>
                <ol style="color:#cbd5e1;line-height:1.7;margin-bottom:0;">
                    <li><strong>Upload a PDF or DOCX &amp; set extra AI rules</strong> — Pick preset checks or add your own custom concerns.</li>
                    <li><strong>Document Indexing</strong> — Document chunks are embedded to support semantic search.</li>
                    <li><strong>Summary in Easy Words + Major Clauses</strong> — Explains everything in simple everyday language and highlights risky clauses &amp; extra rule results.</li>
                    <li><strong>Live RAG Chatbox</strong> — Ask follow-up questions beside the summary and inspect the retrieved passages.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Jurisight is an educational decision-support prototype, not legal advice. Always verify critical terms against the original agreement.")

# -----------------------------------------------------------------------------
# Page 2: Clause & Risk Explorer (with AI Clause & Extra Rules Review)
# -----------------------------------------------------------------------------
elif page == "Clause & Risk Explorer":
    if not st.session_state.doc_id:
        st.info("Upload and analyze a document in **Workspace & Summary** first.")
    else:
        try:
            resp = requests.get(f"{API.rstrip('/')}/api/documents/{st.session_state.doc_id}/clauses", timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            clauses = payload.get("clauses", [])
            risk_summary = payload.get("risk_summary") or {}

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Total Clause Matches", len(clauses))
            k2.metric("High Risk", risk_summary.get("High", 0))
            k3.metric("Medium Risk", risk_summary.get("Medium", 0))
            k4.metric("Low Risk", risk_summary.get("Low", 0))

            with st.expander("🤖 Run AI Clause & Extra Rules Check (Easy Words)", expanded=True):
                render_extra_rules_editor("explorer")
                if st.button("Check Clauses & Extra Rules with AI API", use_container_width=True):
                    with st.spinner("Retrieving document passages for AI clause and rules review..."):
                        try:
                            rev_resp = requests.post(
                                f"{API.rstrip('/')}/api/documents/{st.session_state.doc_id}/clauses/review",
                                json={"extra_rules": get_active_extra_rules()},
                                timeout=180,
                            )
                            rev_resp.raise_for_status()
                            st.session_state.clause_ai_review = rev_resp.json().get("review")
                        except Exception as exc:
                            api_error(exc)
                if st.session_state.clause_ai_review:
                    st.markdown('<div class="j-card">', unsafe_allow_html=True)
                    st.markdown(st.session_state.clause_ai_review)
                    st.markdown("</div>", unsafe_allow_html=True)

            if clauses:
                df = pd.DataFrame(clauses)
                c_chart1, c_chart2 = st.columns(2)
                with c_chart1:
                    counts = df["risk"].value_counts().rename_axis("Risk").reset_index(name="Count")
                    fig_pie = px.pie(
                        counts,
                        values="Count",
                        names="Risk",
                        hole=0.58,
                        title="Clause Risk Distribution",
                        color="Risk",
                        color_discrete_map={"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"},
                    )
                    fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e5e7eb")
                    st.plotly_chart(fig_pie, use_container_width=True)

                with c_chart2:
                    cat_counts = df.groupby(["name", "risk"]).size().reset_index(name="Matches")
                    fig_bar = px.bar(
                        cat_counts,
                        x="Matches",
                        y="name",
                        color="risk",
                        orientation="h",
                        title="Matches by Clause Category",
                        color_discrete_map={"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"},
                    )
                    fig_bar.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e5e7eb",
                        yaxis_title="",
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)

                selected_risk = st.radio(
                    "Filter by risk level",
                    ["All", "High", "Medium", "Low"],
                    horizontal=True,
                )
                filtered = clauses if selected_risk == "All" else [c for c in clauses if c["risk"] == selected_risk]

                for item in filtered:
                    risk = item["risk"]
                    icon = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}.get(risk, "⚪")
                    with st.expander(f"{icon} {item['name']} — {risk} Risk Indicator", expanded=(risk == "High")):
                        st.markdown(f"**Matched Clause Text**\n\n> {item['text']}")
                        st.caption(f"Plain-English Guidance: {item['explanation']}")
            else:
                st.info("No supported regex clause patterns detected. Use the AI Clause & Extra Rules Check above for deeper inspection.")
        except Exception as exc:
            api_error(exc)

# -----------------------------------------------------------------------------
# Page 3: Dedicated Full-Screen RAG Assistant
# -----------------------------------------------------------------------------
elif page == "RAG Assistant":
    if not st.session_state.doc_id:
        st.info("Upload and analyze a document in **Workspace & Summary** first.")
    else:
        res = st.session_state.analysis or {}
        with st.expander(f"📄 Active Document Summary & Rules ({st.session_state.doc_name})", expanded=False):
            st.write("**Major Clauses Detected:**", ", ".join(res.get("key_points", [])) or "None")
            render_extra_rules_editor("assistant_rules")
            st.markdown(res.get("summary", ""))
        render_inline_chatbox(API, key_prefix="assistant", height=500)
