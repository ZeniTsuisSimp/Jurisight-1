def extract_text(path,ext):
    if ext==".pdf":
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return "\n\n".join(f"[Page {i+1}]\n{p.extract_text() or ''}" for i,p in enumerate(pdf.pages))
    if ext==".docx":
        from docx import Document
        return "\n".join(p.text for p in Document(path).paragraphs if p.text.strip())
    raise ValueError("Unsupported document")
