import os
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

import io
from typing import List, Tuple
import docx
import fitz  # PyMuPDF
import re
import glob
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_BREAK

load_dotenv()  # reads .env if present
st.write("DEBUG: Key loaded?", bool(os.getenv("OPENAI_API_KEY")))

# ---------- Helpers: read & chunk ----------
def read_docx_filelike(filelike) -> str:
    """Extract text from an uploaded .docx (file-like object)."""
    d = docx.Document(filelike)
    parts = []
    for p in d.paragraphs:
        txt = (p.text or "").strip()
        if txt:
            parts.append(txt)
    return "\n".join(parts)

def read_pdf_filelike(filelike) -> str:
    """Extract text from an uploaded .pdf (file-like object) using PyMuPDF."""
    # Save to a temp in-memory buffer then open with fitz
    data = filelike.read()
    doc = fitz.open(stream=data, filetype="pdf")
    pages = []
    for i in range(len(doc)):
        pages.append(doc.load_page(i).get_text("text"))
    return "\n".join(pages)

def chunk_text(text: str, max_chars: int = 4000) -> List[str]:
    """Chunk text at paragraph boundaries where possible, otherwise by length."""
    paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(cur) + len(p) + 1 <= max_chars:
            cur += (("\n\n" if cur else "") + p)
        else:
            if cur:
                chunks.append(cur)
            # very long single paragraph
            for i in range(0, len(p), max_chars):
                seg = p[i:i+max_chars]
                if len(seg) == max_chars:
                    chunks.append(seg)
                else:
                    cur = seg
            if cur and len(cur) >= max_chars:
                chunks.append(cur)
                cur = ""
    if cur:
        chunks.append(cur)
    return chunks

# ---------- Question extraction from current RFP ----------
def extract_questions_from_text(text: str) -> List[str]:
    """
    Heuristics:
      - Lines ending with '?' (common in RFPs)
      - Lines starting with 'Q:' or bold-style markers that survive as text
    """
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    qs = []
    for ln in lines:
        if ln.endswith("?") and len(ln) > 10:
            qs.append(ln)
        elif re.match(r"^(Q:|Question\b)", ln, flags=re.IGNORECASE) and len(ln) > 3:
            # strip leading marker
            qs.append(re.sub(r"^(Q:|Question:?)\s*", "", ln, flags=re.IGNORECASE))
    # de-duplicate while keeping order
    seen = set()
    out = []
    for q in qs:
        if q not in seen:
            out.append(q)
            seen.add(q)
    return out

# ---------- Build a simple TF-IDF index over library in rfp_docs/ ----------
def load_library_texts(folder: str = "rfp_docs") -> List[Tuple[str, str]]:
    """
    Returns list of (cid, chunk_text). cid is filename with chunk index.
    Scans .docx/.pdf/.txt under folder.
    """
    paths = glob.glob(f"{folder}/**/*.docx", recursive=True) \
          + glob.glob(f"{folder}/**/*.pdf", recursive=True) \
          + glob.glob(f"{folder}/**/*.txt", recursive=True)
    all_chunks: List[Tuple[str,str]] = []
    for p in paths:
        try:
            if p.lower().endswith(".docx"):
                t = read_docx_filelike(p)
            elif p.lower().endswith(".pdf"):
                with open(p, "rb") as fh:
                    # reuse filelike pdf reader via memory
                    t = read_pdf_filelike(io.BytesIO(fh.read()))
            else:
                with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                    t = fh.read()
            for i, ch in enumerate(chunk_text(t, 4000), start=1):
                cid = f"{os.path.basename(p)}:c{i}"
                all_chunks.append((cid, ch))
        except Exception:
            continue
    return all_chunks

def read_docx_filelike(path_or_filelike):
    """Overload to accept path strings too (for library loading)."""
    if isinstance(path_or_filelike, (str, bytes, os.PathLike)):
        d = docx.Document(path_or_filelike)
    else:
        d = docx.Document(path_or_filelike)
    parts = []
    for p in d.paragraphs:
        txt = (p.text or "").strip()
        if txt:
            parts.append(txt)
    return "\n".join(parts)

def build_tfidf_index(chunks: List[Tuple[str,str]]):
    """Build and return (vectorizer, matrix, ids, texts)."""
    if not chunks:
        return None
    ids = [cid for cid,_ in chunks]
    texts = [txt for _,txt in chunks]
    vec = TfidfVectorizer(stop_words="english", max_features=40000)
    X = vec.fit_transform(texts)
    return vec, X, ids, texts

def search_top_k(question: str, vec, X, ids, texts, k: int = 5) -> List[Tuple[str,str,float]]:
    if not question or vec is None:
        return []
    qv = vec.transform([question])
    sims = cosine_similarity(qv, X).ravel()
    order = np.argsort(-sims)[:k]
    results = []
    for i in order:
        results.append((ids[i], texts[i], float(sims[i])))
    return results

# ---------- Build a DOCX export ----------
def render_docx(qa_rows: List[Tuple[str, str, List[str]]]) -> bytes:
    """
    qa_rows: list of (question, answer, citations_str_list)
    Returns in-memory .docx bytes.
    """
    doc = Document()
    doc.add_heading("RFP Draft Answers", level=1)
    for q, a, cits in qa_rows:
        doc.add_heading("Question", level=2)
        doc.add_paragraph(q)
        doc.add_heading("Draft Answer", level=2)
        doc.add_paragraph(a)
        if cits:
            doc.add_paragraph("Citations: " + "; ".join(cits))
        # page break between items
        doc.paragraphs[-1].runs[-1].add_break(WD_BREAK.PAGE)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()

st.title("Hello Streamlit + ChatGPT 🤖")

api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    st.error("OPENAI_API_KEY not set. Create .env with OPENAI_API_KEY=sk-... or export it in the terminal.")
    st.stop()

client = OpenAI(api_key=api_key)

question = st.text_input("Ask ChatGPT something")
if st.button("Get Answer") and question:
    with st.spinner("Thinking..."):
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": question}
            ],
            temperature=0.2,
        )
        st.write("**Answer:**")
        st.write(resp.choices[0].message.content)

st.sidebar.success("✅ Streamlit running")
if api_key:
    st.sidebar.success("✅ API key loaded")
else:
    st.sidebar.error("❌ No API key")

st.markdown("---")
st.header("📄 Fill an entire RFP (DOCX) from your library")

# Upload the current RFP to fill
current_rfp = st.file_uploader("Upload current RFP (.docx)", type=["docx"], key="current_rfp_upl")

# Optionally rebuild a quick in-memory index from rfp_docs/ on each run
build_index_btn = st.button("Build/Refresh Library Index (from rfp_docs/)")
if "LIB_INDEX" not in st.session_state:
    st.session_state.LIB_INDEX = None

if build_index_btn:
    with st.spinner("Loading rfp_docs/ and building TF-IDF index…"):
        lib_chunks = load_library_texts("rfp_docs")
        idx = build_tfidf_index(lib_chunks)
        st.session_state.LIB_INDEX = idx
    if st.session_state.LIB_INDEX:
        st.success("Library index ready.")
    else:
        st.warning("No readable documents found in rfp_docs/. Add .docx/.pdf/.txt files and try again.")

# If a current RFP was uploaded, parse questions
questions = []
if current_rfp is not None:
    with st.spinner("Extracting questions from current RFP…"):
        text = read_docx_filelike(current_rfp)
        questions = extract_questions_from_text(text)
    st.write(f"Found **{len(questions)}** questions.")
    if len(questions) > 0:
        st.dataframe(pd.DataFrame({"question": questions}).head(10))

# Generate answers button
if st.button("Generate Draft Answers", disabled=not (questions and st.session_state.LIB_INDEX)):
    vec, X, ids, texts = st.session_state.LIB_INDEX
    drafts = []
    for q in questions:
        # Retrieve evidence
        hits = search_top_k(q, vec, X, ids, texts, k=5)
        # Format evidence for prompt and citations
        evidence_blocks = []
        cit_ids = []
        for cid, snippet, score in hits[:3]:
            short = snippet[:900]
            evidence_blocks.append(f"[{cid}] {short}")
            cit_ids.append(f"[{cid}]")
        evidence = "\n\n".join(evidence_blocks)

        # Ask the model to synthesize from evidence only
        user_prompt = f"""Question: {q}

Evidence (use ONLY this; include bracket citations):
{evidence}

Task: Draft a concise answer (≤150 words). If evidence is insufficient, reply exactly:
"Insufficient approved language. Needs SME input."
"""
        try:
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role":"system","content":"Answer ONLY from provided evidence. Keep placeholders like <CLIENT_NAME>. Include bracket citations like [file:cN]. Max 150 words."},
                    {"role":"user","content": user_prompt}
                ],
                temperature=0.2
            )
            ans = resp.choices[0].message.content.strip()
        except Exception as e:
            ans = f"[Model error] {e}"

        drafts.append((q, ans, cit_ids))

    # Show table and provide downloads
    out_df = pd.DataFrame([{"question": q, "answer": a, "citations": "; ".join(c)} for q,a,c in drafts])
    st.success("Drafts generated.")
    st.dataframe(out_df, use_container_width=True)

    # CSV download
    st.download_button(
        "⬇️ Download CSV",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name="rfp_drafts.csv",
        mime="text/csv"
    )

    # DOCX download
    docx_bytes = render_docx(drafts)
    st.download_button(
        "⬇️ Download DOCX",
        data=docx_bytes,
        file_name="rfp_drafts.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
