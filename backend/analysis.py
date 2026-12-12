
import os
import re
import requests
import threading
import time

DEFAULT_BART_MODEL = "sshleifer/distilbart-cnn-6-6"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
_BART_LOCK = threading.Lock()
_BART_CACHE = {}


class AIRateLimitError(RuntimeError):
    pass


GeminiRateLimitError = AIRateLimitError


# ============================================================
# 1. DOCUMENT CHUNKING
# ============================================================

def make_chunks(text, size=750, overlap=100):
    """
    Existing word-based chunking used by document retrieval.
    Kept unchanged for chatbot compatibility.
    """
    words = text.split()
    out = []
    start = 0

    while start < len(words):
        end = min(start + size, len(words))
        out.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap

    return out


def make_summary_chunks(text, max_words=1800):
    """
    Split the complete document into manageable sections.

    Prefer paragraph boundaries. Split oversized paragraphs
    into smaller pieces so no document content is skipped.
    """
    paragraphs = [
        p.strip() for p in text.splitlines()
        if p.strip()
    ]

    chunks = []
    current = []
    current_words = 0

    for paragraph in paragraphs:

        words = paragraph.split()

        if len(words) > max_words:
            if current:
                chunks.append("\n\n".join(current))
                current = []
                current_words = 0

            for start in range(0, len(words), max_words):
                piece = " ".join(
                    words[start:start + max_words]
                )
                chunks.append(piece)

            continue

        if current_words + len(words) > max_words:
            chunks.append("\n\n".join(current))
            current = []
            current_words = 0

        current.append(paragraph)
        current_words += len(words)

    if current:
        chunks.append("\n\n".join(current))

    return chunks


# ============================================================
# 2. AI API HELPERS
# ============================================================

def get_ai_provider():
    return os.getenv("AI_PROVIDER", "groq").strip().lower()


def get_ai_model(provider=None):
    provider = provider or get_ai_provider()
    if provider == "groq":
        return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    if provider == "gemini":
        return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    return ""


def is_ai_configured(provider=None):
    provider = provider or get_ai_provider()
    key_name = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}.get(provider)
    return bool(key_name and os.getenv(key_name))


def call_ai(messages, max_tokens=600):
    """Send a chat prompt to the configured AI provider."""
    provider = get_ai_provider()
    if provider == "groq":
        return call_groq(messages, max_tokens=max_tokens)
    if provider == "gemini":
        return call_gemini(messages, max_tokens=max_tokens)
    raise RuntimeError("AI_PROVIDER must be either 'groq' or 'gemini'.")


def call_groq(messages, max_tokens=600):
    """Send a prompt to Groq's OpenAI-compatible chat completions API."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")

    model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
        "max_completion_tokens": max_tokens,
    }
    if model.startswith("openai/gpt-oss-"):
        payload["reasoning_effort"] = "low"

    max_attempts = 4
    for attempt in range(max_attempts):
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=120,
            )

            if response.status_code in (401, 403):
                raise RuntimeError("Groq API key is invalid.")
            if response.status_code == 404:
                raise RuntimeError("Groq model was not found. Check GROQ_MODEL.")

            if response.status_code == 429:
                if attempt < max_attempts - 1:
                    retry_after = response.headers.get("Retry-After")
                    try:
                        delay = float(retry_after) if retry_after else 2 ** attempt
                    except (TypeError, ValueError):
                        delay = 2 ** attempt
                    print(
                        f"[Jurisight] Groq rate limit reached; "
                        f"retrying in {delay:g} seconds."
                    )
                    time.sleep(delay)
                    continue
                raise AIRateLimitError(
                    "Groq rate limit reached. Please wait and retry."
                )

            if 500 <= response.status_code < 600:
                if attempt < max_attempts - 1:
                    time.sleep(2 ** attempt)
                    continue
                response.raise_for_status()

            response.raise_for_status()
            result = response.json()
            content = (
                result.get("choices", [{}])[0]
                .get("message", {})
                .get("content")
            )
            if not content:
                raise RuntimeError("Groq returned an empty response.")
            return content.strip()

        except requests.Timeout:
            if attempt < max_attempts - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError("Groq request timed out. Please try again.")
        except requests.RequestException as exc:
            if attempt < max_attempts - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"Groq API request failed: {exc}")


def call_gemini(messages, max_tokens=600):
    """
    Sends a prompt to Gemini and returns the generated response.
    """

    api_key = os.getenv("GEMINI_API_KEY")
    model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Check your .env file."
        )

    url = (
        "https://generativelanguage.googleapis.com/v1beta/"
        f"models/{model}:generateContent"
    )

    headers = {
        "Content-Type": "application/json"
    }

    system_parts = [
        message["content"]
        for message in messages
        if message.get("role") == "system"
    ]
    contents = []
    for message in messages:
        role = message.get("role")
        if role == "system":
            continue
        contents.append({
            "role": "model" if role == "assistant" else "user",
            "parts": [{"text": message["content"]}],
        })

    payload = {
        "contents": contents,
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": max_tokens,
        },
    }
    if system_parts:
        payload["systemInstruction"] = {
            "parts": [{"text": "\n\n".join(system_parts)}]
        }

    max_attempts = 4

    for attempt in range(max_attempts):
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                params={"key": api_key},
                timeout=120
            )

            if response.status_code in (401, 403):
                raise RuntimeError("Gemini API key is invalid.")

            if response.status_code == 404:
                raise RuntimeError(
                    "Gemini model was not found. Check GEMINI_MODEL."
                )

            if response.status_code == 429:
                if attempt < max_attempts - 1:
                    retry_after = response.headers.get("Retry-After")
                    try:
                        delay = float(retry_after) if retry_after else 2 ** attempt
                    except (TypeError, ValueError):
                        delay = 2 ** attempt
                    print(
                        f"[Jurisight] Gemini rate limit reached; "
                        f"retrying in {delay:g} seconds."
                    )
                    time.sleep(delay)
                    continue

                raise AIRateLimitError(
                    "Gemini rate limit reached. Please wait and retry."
                )

            if 500 <= response.status_code < 600:
                if attempt < max_attempts - 1:
                    time.sleep(2 ** attempt)
                    continue
                response.raise_for_status()

            response.raise_for_status()

            result = response.json()
            content = (
                result.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text")
            )
            if not content:
                raise RuntimeError("Gemini returned an empty response.")

            return content.strip()

        except requests.Timeout:
            if attempt < max_attempts - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(
                "Gemini request timed out. Please try again."
            )

        except requests.RequestException as e:
            if attempt < max_attempts - 1:
                time.sleep(2 ** attempt)
                continue
            raise RuntimeError(f"Gemini API request failed: {e}")


# ============================================================
# 3. FIRST STAGE: SUMMARIZE EACH DOCUMENT SECTION
# ============================================================

def summarize_section(section, section_number, total_sections):
    """
    Generates a summary of one section of the document.
    """

    system_prompt = """
You are Jurisight, an expert legal document summarization assistant.

Your task is to summarize the supplied section of a legal document.

RULES:

1. Use only information present in the supplied section.
2. Preserve important facts, dates, names and monetary amounts.
3. Never invent missing information.
4. Preserve obligations of each party.
5. Identify payment conditions and deadlines.
6. Identify termination and renewal conditions.
7. Identify penalties, liabilities and indemnities.
8. Identify dispute resolution and governing law provisions.
9. Mention blank fields or incomplete information.
10. Explain legal language in simple English.
11. Do not omit important exceptions or conditions.
12. Clearly distinguish facts from interpretations.

Return a concise but informative section summary.
Do not claim that this section represents the entire agreement.
"""

    user_prompt = f"""
Document section: {section_number} of {total_sections}

Analyze and summarize the following content:

{section}
"""

    return call_ai(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=700
    )


# ============================================================
# 4. SECOND STAGE: COMBINE SECTION SUMMARIES
# ============================================================

def combine_summaries(summaries):
    """
    Combines section summaries into a complete document summary.

    If the combined text is too large, summarizes groups
    recursively before generating the final summary.
    """

    while True:

        combined_text = "\n\n".join(summaries)

        if len(combined_text.split()) <= 3500:
            break

        groups = []

        for i in range(0, len(summaries), 5):
            groups.append(summaries[i:i + 5])

        reduced = []

        for group in groups:

            group_text = "\n\n".join(group)

            result = call_ai(
                [
                    {
                        "role": "system",
                        "content": """
You are a legal document summarization assistant.

Combine these section summaries without losing important
facts, obligations, dates, amounts, exceptions or conditions.

Do not introduce information that is not present.
Keep the result concise but comprehensive.
"""
                    },
                    {
                        "role": "user",
                        "content": group_text
                    }
                ],
                max_tokens=900
            )

            reduced.append(result)

        if len(reduced) >= len(summaries):
            raise RuntimeError(
                "Unable to reduce summaries further."
            )

        summaries = reduced

    final_prompt = f"""
Prepare a complete executive summary of the legal document
using all the section summaries below.

DOCUMENT SUMMARY STRUCTURE:

## 1. Document Overview
Explain the purpose and type of agreement.

## 2. Parties Involved
Identify the parties and their roles.

## 3. Property / Subject Details
Describe the property or subject of the agreement, if present.

## 4. Financial Terms
Include amounts, deposits, payments, fees and penalties.
Never invent missing amounts.

## 5. Rights and Obligations
Explain the important responsibilities of each party.

## 6. Important Legal Clauses
Summarize termination, liability, indemnity, confidentiality,
force majeure, renewal and governing law provisions where present.

## 7. Important Dates and Deadlines
Include relevant dates and notice periods.

## 8. Missing or Incomplete Information
Mention blank fields, placeholders and information not specified.

## 9. Points Requiring Attention
List important conditions that the reader should review carefully.

IMPORTANT RULES:

- Consider ALL supplied section summaries.
- Do not focus only on the beginning of the document.
- Preserve important facts and numerical values accurately.
- Never invent an amount, date, name or legal condition.
- If information is absent, write "Not specified in the document."
- Avoid repeating the same point.
- Use clear, simple English.
- Do not provide definitive legal advice.

SECTION SUMMARIES:

{combined_text}
"""

    return call_ai(
        [
            {
                "role": "system",
                "content": (
                    "You are Jurisight, a careful legal "
                    "document summarization assistant."
                )
            },
            {
                "role": "user",
                "content": final_prompt
            }
        ],
        max_tokens=1800
    )


# ============================================================
# 5. COMPLETE DOCUMENT SUMMARIZATION
# ============================================================

def summarize(text):
    """
    Hierarchical abstractive summarization using the configured AI provider.

    Stage 1: Summarize every document section.
    Stage 2: Combine section summaries.
    Stage 3: Produce the final executive summary.
    """

    if not text or not text.strip():
        return "No document text is available to summarize."

    chunks = make_summary_chunks(text, max_words=1800)

    if not chunks:
        return "No document sections were available."

    print(
        f"[Jurisight] Starting AI summarization "
        f"for {len(chunks)} sections."
    )

    section_summaries = []

    for i, chunk in enumerate(chunks, start=1):

        print(
            f"[Jurisight] Summarizing section "
            f"{i}/{len(chunks)}..."
        )

        section_summary = summarize_section(
            chunk,
            i,
            len(chunks)
        )

        section_summaries.append(section_summary)

    print("[Jurisight] Generating final executive summary...")

    final_summary = combine_summaries(section_summaries)

    print("[Jurisight] Document summarization completed.")

    return final_summary


DEFAULT_AI_RULES = [
    "Use simple, everyday words. Whenever a legal term appears (like indemnity, liquidated damages, or arbitration), explain it in plain English.",
    "Flag one-sided or risky terms such as hidden fees, automatic renewals with short cancellation windows, uncapped liability, or steep penalties.",
    "Point out missing dates, blank fields, placeholders, or vague obligations.",
    "Cite only facts present in the document; never guess or invent amounts, dates, or clauses.",
]


def _normalize_extra_rules(extra_rules):
    """Normalize user-supplied extra rules into a clean list of strings."""
    if not extra_rules:
        return []
    if isinstance(extra_rules, str):
        lines = [line.strip(" -*\t") for line in extra_rules.splitlines()]
        return [line for line in lines if line]
    if isinstance(extra_rules, (list, tuple)):
        return [str(rule).strip() for rule in extra_rules if str(rule).strip()]
    return []


def _format_extra_rules(extra_rules):
    """Format built-in and user-supplied AI rules for prompt injection."""
    user_rules = _normalize_extra_rules(extra_rules)
    lines = ["Built-in Review Rules:"]
    for idx, rule in enumerate(DEFAULT_AI_RULES, start=1):
        lines.append(f"{idx}. {rule}")

    if user_rules:
        lines.append("\nUser-Specified Extra Rules to Check:")
        for idx, rule in enumerate(user_rules, start=1):
            lines.append(f"{idx}. {rule}")
    return "\n".join(lines)


def _format_clause_highlights(clauses):
    """Format detected clauses into a concise prompt block for summarization."""
    if not clauses:
        return "No predefined regex clause patterns were flagged; still extract any major clauses visible in the passages."

    seen = {}
    for clause in clauses:
        name = clause.get("name", "Clause")
        if name not in seen:
            seen[name] = clause

    lines = []
    for name, clause in seen.items():
        risk = clause.get("risk", "Medium")
        explanation = clause.get("explanation", "")
        snippet = (clause.get("text") or "").replace("\n", " ").strip()[:240]
        lines.append(f"- **{name}** (Risk: {risk}) — {explanation} | Excerpt: \"{snippet}\"")
    return "\n".join(lines)


def get_bart_model(model_name=None):
    """Load and cache the BART tokenizer and seq2seq model per process."""
    target = model_name or os.getenv("BART_MODEL", DEFAULT_BART_MODEL)
    with _BART_LOCK:
        if target not in _BART_CACHE:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            print(f"[Jurisight] Loading BART summarization model: {target}...")
            try:
                tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
                model = AutoModelForSeq2SeqLM.from_pretrained(target, local_files_only=True)
            except Exception:
                tokenizer = AutoTokenizer.from_pretrained(target)
                model = AutoModelForSeq2SeqLM.from_pretrained(target)
            model.eval()
            _BART_CACHE[target] = (tokenizer, model)
        return _BART_CACHE[target]


def _clean_bart_text(text: str) -> str:
    text = re.sub(r"\s+([.,;:?!])", r"\1", (text or "").strip())
    return re.sub(r"\s{2,}", " ", text)


def _select_representative_passages(index, max_chunks=4):
    """Pick up to max_chunks diverse passages quickly without unnecessary queries."""
    chunks = getattr(index, "chunks", None)
    if chunks and len(chunks) <= max_chunks:
        return [c.strip() for c in chunks if c and c.strip()]

    queries = (
        "document purpose parties payment fees termination renewal",
        "rights obligations liability penalty indemnity governing law",
    )
    retrieved = []
    seen = set()

    if chunks and chunks[0].strip():
        first = chunks[0].strip()
        seen.add(first)
        retrieved.append(first)

    for query in queries:
        for chunk in index.search(query, k=3):
            normalized = chunk.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                retrieved.append(normalized)
                if len(retrieved) >= max_chunks:
                    return retrieved
    return retrieved


def _bart_summarize_texts(texts, max_new_tokens=95):
    """Run one batched greedy BART generation pass for fast CPU summarization."""
    import torch

    if not texts:
        return []

    tokenizer, model = get_bart_model()
    inputs = tokenizer(
        texts,
        max_length=640,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=20,
            num_beams=1,
            do_sample=False,
        )
    return [
        _clean_bart_text(tokenizer.decode(ids, skip_special_tokens=True))
        for ids in output_ids
    ]


def _format_clauses_markdown(clauses):
    if not clauses:
        return "- No predefined high-risk clause keywords were triggered; check the full text or ask the RAG chatbox for details."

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
        snippet = (clause.get("text") or "").replace("\n", " ").strip()
        if snippet:
            grouped[name]["snippets"].append(snippet)

    risk_order = {"High": 0, "Medium": 1, "Low": 2}
    ordered = sorted(grouped.values(), key=lambda c: risk_order.get(c["risk"], 3))

    lines = []
    for item in ordered:
        risk = item["risk"]
        badge = {"High": "🔴 High Risk", "Medium": "🟡 Medium Risk", "Low": "🟢 Low Risk"}.get(risk, risk)
        snippet = (item["snippets"][0][:180] + "...") if item["snippets"] and len(item["snippets"][0]) > 180 else (item["snippets"][0] if item["snippets"] else "")
        lines.append(
            f"- **{item['name']}** ({badge}) — {item['explanation']}\n"
            + (f"  - *From document:* \"{snippet}\"" if snippet else "")
        )
    return "\n".join(lines)


def _format_extra_rule_checks_fast(index, clauses, extra_rules):
    user_rules = _normalize_extra_rules(extra_rules)
    if not user_rules:
        return "- Standard safety checks active (clauses, penalties, and missing details). Add custom rules above to verify specific terms."

    lines = []
    has_scored_search = hasattr(index, "search_with_scores")
    for rule in user_rules:
        match_text = ""
        score_str = ""
        if has_scored_search:
            hits = index.search_with_scores(rule, k=1)
            if hits:
                snippet = (hits[0].get("text") or "").replace("\n", " ").strip()
                match_text = (snippet[:200] + "...") if len(snippet) > 200 else snippet
                score = hits[0].get("score")
                if isinstance(score, (int, float)):
                    score_str = f" (match score: {score:.2f})"
        else:
            hits = index.search(rule, k=1)
            if hits:
                snippet = hits[0].replace("\n", " ").strip()
                match_text = (snippet[:200] + "...") if len(snippet) > 200 else snippet

        if match_text:
            lines.append(f"- **Rule:** {rule}{score_str}\n  - *Closest section:* \"{match_text}\"")
        else:
            lines.append(f"- **Rule:** {rule}\n  - *Status:* No clear matching section found.")
    return "\n".join(lines)


def summarize_with_bart(index, max_chunks=4, clauses=None, extra_rules=None):
    """
    Fast local BART abstractive summarization paired with major clause highlights
    and semantic extra-rule checks.
    """
    passages = _select_representative_passages(index, max_chunks=max_chunks)
    if not passages:
        return "No document text is available to summarize."

    t0 = time.time()
    bart_bullets = _bart_summarize_texts(passages, max_new_tokens=95)
    elapsed = time.time() - t0
    print(f"[Jurisight] BART summarized {len(passages)} passages in {elapsed:.2f}s.")

    bullet_lines = "\n".join(f"- {b}" for b in bart_bullets if b)
    if not bullet_lines:
        bullet_lines = "- Unable to extract abstractive highlights; review the clauses below."

    clause_md = _format_clauses_markdown(clauses)
    rules_md = _format_extra_rule_checks_fast(index, clauses, extra_rules)

    return (
        "## 1. Quick Summary in Easy Words (BART AI)\n"
        f"{bullet_lines}\n\n"
        "## 2. Major Clauses & Risk Highlights\n"
        f"{clause_md}\n\n"
        "## 3. Extra Rules & Quick Checks\n"
        f"{rules_md}\n\n"
        "## 4. Need More Detail?\n"
        "Use the **Document RAG Chatbox** on the right to ask specific questions (e.g., deadlines, fees, or exit options) — "
        "answers are fetched from your vector database and explained in plain English."
    )


def _summarize_with_ai_from_index(index, max_chunks=12, clauses=None, extra_rules=None):
    """
    Produce an easy-to-read document overview using retrieved passages
    and detected clauses + extra AI rules.
    """

    queries = (
        "document purpose parties parties involved",
        "payments fees penalties financial terms",
        "rights obligations duties responsibilities",
        "termination renewal notice cancellation",
        "liability indemnity confidentiality governing law disputes",
        "dates deadlines missing incomplete information",
    )

    retrieved = []
    seen = set()

    for query in queries:
        for chunk in index.search(query, k=4):
            normalized = chunk.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                retrieved.append(normalized)
                if len(retrieved) >= max_chunks:
                    break
        if len(retrieved) >= max_chunks:
            break

    if not retrieved:
        return "No document text is available to summarize."

    combined_text = "\n\n--- SECTION ---\n\n".join(retrieved)
    clause_block = _format_clause_highlights(clauses)
    rules_block = _format_extra_rules(extra_rules)

    prompt = f"""
Prepare a clear, easy-to-read summary of this legal document using the retrieved
passages, detected clause signals, and review rules below.

WRITING STYLE (VERY IMPORTANT):
- Write in **simple, everyday English** that anyone without a legal background can easily understand.
- Keep sentences short and use bullet points where helpful.
- Avoid heavy legal jargon. If you mention a legal word (such as "indemnify", "arbitration", "force majeure", or "liquidated damages"), immediately explain what it means in plain words.

DOCUMENT SUMMARY STRUCTURE:
## 1. Quick Summary in Easy Words
Give 3 to 5 short bullet points explaining what this document is, what each side gets, and the biggest takeaways.

## 2. Who Is Involved & What It Covers
Identify the parties and explain the property, service, or subject in plain language.

## 3. Money, Fees & Penalties
List payment amounts, deposits, schedules, and any late fees or penalties. Never guess missing numbers.

## 4. What Each Party Must Do (Rights & Responsibilities)
Explain the key duties and rights of each party in simple terms.

## 5. Major Clauses & Risk Highlights
Clearly point out every major clause found in the document (such as Termination, Liability, Penalty, Indemnity, Confidentiality, Auto Renewal, Force Majeure, Governing Law, Payment & Fees, Dispute Resolution, Intellectual Property, Non-Compete, plus any other important clause visible in the text). For each clause:
- State its risk level (**High**, **Medium**, or **Low**)
- Explain what it means in everyday words
- Note any key deadlines, limits, or exceptions

## 6. Important Dates & Exit Rules
List start dates, end dates, notice periods, and how either side can cancel or renew.

## 7. Missing or Blank Information
Point out blank lines, placeholders, or important details that are not filled in.

## 8. Extra Rules & Things to Watch Out For
Evaluate the document against every rule in the REVIEW RULES section below. Clearly mark each check as **Covered**, **Concern / Risk**, or **Not Mentioned** in simple words.

STRICT AI API RULES:
- Use ONLY facts from the supplied passages and clause excerpts.
- Never invent an amount, date, name, or condition.
- If something is missing, write "Not specified in the document."
- This is informational help, not formal legal advice.

{rules_block}

DETECTED CLAUSE SIGNALS:
{clause_block}

RETRIEVED PASSAGES:

{combined_text}
"""

    return call_ai(
        [
            {
                "role": "system",
                "content": (
                    "You are Jurisight, a helpful legal document explainer. "
                    "You always translate complex legal language into easy, everyday words "
                    "while remaining strictly faithful to the document."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        max_tokens=2200,
    )


def summarize_from_index(index, max_chunks=12, clauses=None, extra_rules=None):
    """
    Summarize an indexed document using fast local BART by default (USE_BART=true),
    or the configured AI provider when USE_BART=false.
    """
    use_bart = os.getenv("USE_BART", "true").lower() in ("true", "1", "yes")
    if use_bart:
        try:
            return summarize_with_bart(
                index,
                max_chunks=min(max_chunks, 4),
                clauses=clauses,
                extra_rules=extra_rules,
            )
        except Exception as exc:
            print(f"[Jurisight] BART summarization failed ({exc}); falling back to the configured AI provider.")

    return _summarize_with_ai_from_index(
        index,
        max_chunks=max_chunks,
        clauses=clauses,
        extra_rules=extra_rules,
    )


def review_clauses_with_ai(index, clauses, extra_rules=None, doc_name="document", max_chunks=8):
    """
    Run an AI-powered review of clauses and custom user rules using passages
    retrieved from the Endee vector index.
    """
    user_rules = _normalize_extra_rules(extra_rules)
    queries = [
        "termination penalty liability indemnity auto renewal",
        "payment fees confidential governing law dispute arbitration",
    ] + user_rules[:4]

    retrieved = []
    seen = set()
    for query in queries:
        for chunk in index.search(query, k=3):
            normalized = chunk.strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                retrieved.append(normalized)
                if len(retrieved) >= max_chunks:
                    break
        if len(retrieved) >= max_chunks:
            break

    if not retrieved and not clauses:
        return "No document passages or clauses are available to review."

    clause_block = _format_clause_highlights(clauses)
    rules_block = _format_extra_rules(extra_rules)
    passages_block = "\n\n--- PASSAGE ---\n\n".join(retrieved) if retrieved else "None retrieved."

    prompt = f"""
Review the clauses and check every rule below for the document "{doc_name}".

OUTPUT FORMAT (in easy, everyday English):
### A. Clause-by-Clause Plain-English Breakdown
For each major clause found (both in the detected list and in the passages), explain:
- What the clause says in simple words
- Why it matters (Risk: High / Medium / Low)
- Any unfair, one-sided, or tricky condition to watch out for

### B. Extra Rules Check
Go through each review rule (built-in and user-specified) one by one and state:
- Status (**Pass / Safe**, **Warning / Risk**, or **Missing / Unclear**)
- Plain-English explanation backed by the document text

### C. Recommended Questions to Ask Before Signing
List 3 short, practical questions the user should clarify.

{rules_block}

DETECTED CLAUSE SIGNALS:
{clause_block}

RETRIEVED PASSAGES:
{passages_block}
"""

    return call_ai(
        [
            {
                "role": "system",
                "content": (
                    "You are Jurisight, a careful legal clause reviewer. "
                    "Explain everything in simple, easy words without legal jargon, "
                    "and rely strictly on the supplied document text."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        max_tokens=1800,
    )


# ============================================================
# 6. LEGAL CLAUSE DETECTION
# ============================================================

PATTERNS = {
    "Termination": (
        r"\b(termination|terminate|notice period|early termination)\b",
        "Review exit conditions and notice requirements."
    ),

    "Confidentiality": (
        r"\b(confidentiality|confidential|non-disclosure)\b",
        "Review restrictions on sharing protected information."
    ),

    "Liability": (
        r"\b(liability|liable|limitation of liability)\b",
        "Review responsibility for losses and liability limits."
    ),

    "Penalty": (
        r"\b(penalty|penalties|liquidated damages|late fee)\b",
        "Review monetary consequences and when they apply."
    ),

    "Indemnity": (
        r"\b(indemnity|indemnify|hold harmless)\b",
        "Review obligations to compensate another party."
    ),

    "Force Majeure": (
        r"\b(force majeure|act of god)\b",
        "Review events that may excuse or delay performance."
    ),

    "Auto Renewal": (
        r"\b(auto.?renewal|automatically renew|renewal term)\b",
        "Review renewal and cancellation deadlines."
    ),

    "Governing Law": (
        r"\b(governing law|jurisdiction|applicable law)\b",
        "Review applicable law and dispute forum."
    ),

    "Payment & Fees": (
        r"\b(payment terms|invoice|retainer|compensation|salary|rent|royalty|fee schedule)\b",
        "Review payment obligations, amounts, and due dates."
    ),

    "Dispute Resolution": (
        r"\b(arbitration|mediation|dispute resolution|litigation|venue)\b",
        "Review how disputes are resolved and whether arbitration is mandatory."
    ),

    "Intellectual Property": (
        r"\b(intellectual property|copyright|patent|trademark|work for hire|ownership of deliverables)\b",
        "Review ownership and licensing of intellectual property."
    ),

    "Non-Compete / Exclusivity": (
        r"\b(non-compete|non-solicitation|exclusivity|exclusive rights|restrictive covenant)\b",
        "Review restrictions on competing activities, hiring, or exclusivity."
    ),
}


def detect_clauses(text):

    out = []

    for name, (pattern, explanation) in PATTERNS.items():

        for match in list(
            re.finditer(pattern, text, re.I)
        )[:3]:

            start = max(
                0,
                text.rfind(".", 0, match.start()) + 1
            )

            end = text.find(".", match.end())

            if end < 0:
                end = min(
                    len(text),
                    match.end() + 400
                )

            risk = "Medium"

            if name in ("Penalty", "Liability", "Indemnity", "Non-Compete / Exclusivity"):
                risk = "High"

            if name in ("Governing Law", "Force Majeure"):
                risk = "Low"

            out.append({
                "name": name,
                "risk": risk,
                "text": text[
                    start:min(end + 1, start + 650)
                ].strip(),
                "explanation": explanation
            })

    return out
