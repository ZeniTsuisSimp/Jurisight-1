from backend.analysis import _format_extra_rules, call_ai


def _format_contexts(contexts):
    """Format retrieved chunks (plain strings or scored dicts) for the RAG prompt."""
    formatted = []
    for idx, item in enumerate(contexts, start=1):
        if isinstance(item, dict):
            text = (item.get("text") or "").strip()
            chunk_idx = item.get("chunk_index", -1)
            score = item.get("score")
            chunk_label = f"Chunk #{chunk_idx + 1}" if isinstance(chunk_idx, int) and chunk_idx >= 0 else "Chunk"
            score_label = f" | Relevance: {score:.2f}" if isinstance(score, (int, float)) else ""
            formatted.append(f"[Excerpt {idx} | {chunk_label}{score_label}]\n{text}")
        else:
            formatted.append(f"[Excerpt {idx}]\n{str(item).strip()}")
    return "\n\n".join(formatted)


def _format_clause_overview(clauses):
    if not clauses:
        return ""
    seen = {}
    for c in clauses:
        name = c.get("name")
        if name and name not in seen:
            seen[name] = c.get("risk", "Medium")
    if not seen:
        return ""
    return "Detected major clauses: " + ", ".join(f"{name} ({risk})" for name, risk in seen.items())


def answer_question(question, contexts, doc_name, history=None, clauses=None, extra_rules=None):
    """Generate a plain-English RAG answer grounded in retrieved Endee vector excerpts."""
    if not contexts:
        return "I could not find relevant information in the uploaded document."

    context_block = _format_contexts(contexts)
    clause_overview = _format_clause_overview(clauses)
    rules_block = _format_extra_rules(extra_rules)

    messages = [
        {
            "role": "system",
            "content": (
                "You are Jurisight, a friendly document-grounded legal RAG assistant. "
                "Always answer in **easy, simple, everyday English** that anyone can understand. "
                "If a legal term appears in the document, briefly explain what it means in plain words. "
                "Answer ONLY using the supplied document excerpts and detected clause signals. "
                "Cite the relevant excerpt numbers (e.g., Excerpt 1) when stating facts. "
                "Do not invent clauses, dates, monetary amounts, obligations, or legal conclusions. "
                "If the excerpts do not contain enough information to answer, say so clearly. "
                "Follow all review rules provided below. This is informational assistance, not formal legal advice."
            ),
        }
    ]

    if history:
        for turn in history[-6:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content[:1500]})

    user_parts = [f"Document: {doc_name}", rules_block]
    if clause_overview:
        user_parts.append(clause_overview)
    user_parts.append(f"Retrieved excerpts from RAG:\n{context_block}")
    user_parts.append(f"User question: {question}")

    messages.append({"role": "user", "content": "\n\n".join(user_parts)})
    return call_ai(messages, max_tokens=1000)
