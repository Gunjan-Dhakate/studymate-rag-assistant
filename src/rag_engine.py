"""Grounded RAG answer synthesis with Groq LLaMA 3.1 support and offline citation fallback."""

from __future__ import annotations

import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest import chunk_documents, collect_source_files
from vector_store import LocalVectorStore


class StudyMateRAG:
    def __init__(self, project_root: Path):
        self.project_root = project_root
        self.store = LocalVectorStore(
            db_path=project_root / "data" / "studymate_vectors.db",
            index_path=project_root / "data" / "studymate_index.joblib",
        )

    def ingest(self) -> dict:
        files = collect_source_files(self.project_root)
        chunks = chunk_documents(files)
        count = self.store.build_index(chunks)
        return {"files_indexed": len(files), "chunks_indexed": count}

    def ask(self, question: str, top_k: int = 4) -> dict:
        hits = self.store.search(question, top_k=top_k)
        if not hits or hits[0]["score"] < 0.05:
            return {
                "question": question,
                "answer": "I could not find strong evidence in your indexed placement documents to answer that confidently.",
                "citations": [],
                "retrieved_chunks": hits,
                "mode": "abstained",
            }

        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if api_key:
            try:
                from groq import Groq

                client = Groq(api_key=api_key)
                context_block = "\n\n".join(
                    f"[{h['chunk_id']}] (score={h['score']}):\n{h['text']}" for h in hits
                )
                completion = client.chat.completions.create(
                    model="llama-3.1-8b-instant",
                    temperature=0.2,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You are StudyMate, Gunjan Dhakate's placement-prep assistant. "
                                "Answer strictly from the provided context and cite chunk IDs like [source#chunk-1]."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Question: {question}\n\nContext:\n{context_block}",
                        },
                    ],
                )
                answer = completion.choices[0].message.content.strip()
                mode = "groq-llama-3.1"
            except Exception:
                answer = self._synthesize_offline(question, hits)
                mode = "offline-extractive-fallback"
        else:
            answer = self._synthesize_offline(question, hits)
            mode = "offline-extractive"

        citations = [
            {"chunk_id": h["chunk_id"], "source_name": h["source_name"], "score": h["score"]}
            for h in hits
        ]
        return {
            "question": question,
            "answer": answer,
            "citations": citations,
            "retrieved_chunks": hits,
            "mode": mode,
        }

    @staticmethod
    def _synthesize_offline(question: str, hits: list[dict]) -> str:
        lines = [f"Grounded answer for: '{question}'", ""]
        for i, h in enumerate(hits, start=1):
            snippet = " ".join(h["text"].splitlines()[:4]).strip()
            if len(snippet) > 260:
                snippet = snippet[:257] + "..."
            lines.append(f"{i}. {snippet} [{h['chunk_id']}]")
        return "\n".join(lines)
