"""Interactive Streamlit RAG Assistant UI for StudyMate."""

from pathlib import Path
import sys
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from rag_engine import StudyMateRAG

st.set_page_config(page_title="StudyMate — Placement RAG", layout="wide")
st.title("StudyMate — Placement-Prep RAG Assistant")

rag = StudyMateRAG(ROOT)

if st.sidebar.button("Re-Index Placement Corpus & Project READMEs"):
    res = rag.ingest()
    st.sidebar.success(f"Indexed {res['files_indexed']} files ({res['chunks_indexed']} chunks)")

if not (ROOT / "data" / "studymate_index.joblib").exists():
    rag.ingest()

q = st.text_input("Ask about your resume, projects, or interview talking points:", "What is my strongest project for an ML Engineer interview?")
top_k = st.slider("Top-K Evidence Chunks", 2, 6, 4)

if st.button("Ask StudyMate", type="primary") and q.strip():
    out = rag.ask(q, top_k=top_k)
    st.caption(f"Mode: {out['mode']}")
    st.subheader("Grounded Answer")
    st.write(out["answer"])
    st.subheader("Retrieved Source Citations")
    for ch in out["retrieved_chunks"]:
        with st.expander(f"{ch['chunk_id']} — similarity {ch['score']}"):
            st.write(ch["text"])
