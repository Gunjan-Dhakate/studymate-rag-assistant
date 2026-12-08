"""FastAPI server for StudyMate Placement-Prep RAG."""

from __future__ import annotations

from pathlib import Path
import sys
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_engine import StudyMateRAG

app = FastAPI(title="StudyMate — Placement-Prep RAG API", version="1.0.0")
rag = StudyMateRAG(ROOT)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["What is my strongest project for an ML Engineer interview?"])
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "index_ready": (ROOT / "data" / "studymate_index.joblib").exists()}


@app.post("/ingest")
def ingest_corpus():
    return rag.ingest()


@app.post("/ask")
def ask_question(payload: AskRequest):
    try:
        return rag.ask(payload.question, top_k=payload.top_k)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
