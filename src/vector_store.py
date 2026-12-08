"""Local persistent vector store using TF-IDF + SVD dense embeddings stored in SQLite + joblib."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ingest import DocumentChunk


class LocalVectorStore:
    def __init__(self, db_path: Path, index_path: Path):
        self.db_path = db_path
        self.index_path = index_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def build_index(self, chunks: list[DocumentChunk]) -> int:
        if not chunks:
            raise ValueError("Cannot build index from empty chunk list.")

        texts = [c.text for c in chunks]
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=4000)
        tfidf_matrix = vectorizer.fit_transform(texts)

        n_samples, n_features = tfidf_matrix.shape
        n_components = min(48, max(2, min(n_samples, n_features) - 1))
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        dense_vectors = normalize(svd.fit_transform(tfidf_matrix), norm="l2")

        if self.db_path.exists():
            self.db_path.unlink()

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE chunks (
                    idx INTEGER PRIMARY KEY,
                    chunk_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    text TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                )
                """
            )
            rows = [
                (
                    i,
                    c.chunk_id,
                    c.source_name,
                    c.source_path,
                    c.text,
                    json.dumps(dense_vectors[i].tolist()),
                )
                for i, c in enumerate(chunks)
            ]
            conn.executemany(
                "INSERT INTO chunks (idx, chunk_id, source_name, source_path, text, embedding_json) VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )

        joblib.dump(
            {
                "vectorizer": vectorizer,
                "svd": svd,
                "tfidf_matrix": tfidf_matrix,
                "dense_vectors": dense_vectors,
            },
            self.index_path,
        )
        return len(chunks)

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        if not self.db_path.exists() or not self.index_path.exists():
            raise FileNotFoundError("Vector index not built yet. Run ingestion first.")

        bundle = joblib.load(self.index_path)
        vectorizer: TfidfVectorizer = bundle["vectorizer"]
        svd: TruncatedSVD = bundle["svd"]
        tfidf_matrix = bundle["tfidf_matrix"]
        dense_vectors = bundle["dense_vectors"]

        q_tfidf = vectorizer.transform([query])
        q_dense = normalize(svd.transform(q_tfidf), norm="l2")

        # Hybrid score: 65% dense semantic SVD cosine + 35% exact lexical TF-IDF cosine
        dense_scores = (dense_vectors @ q_dense.T).ravel()
        sparse_scores = (tfidf_matrix @ q_tfidf.T).toarray().ravel()
        hybrid_scores = 0.65 * dense_scores + 0.35 * sparse_scores

        top_indices = np.argsort(hybrid_scores)[::-1][:top_k]

        with sqlite3.connect(self.db_path) as conn:
            results = []
            for idx in top_indices:
                row = conn.execute(
                    "SELECT chunk_id, source_name, source_path, text FROM chunks WHERE idx = ?",
                    (int(idx),),
                ).fetchone()
                if row:
                    results.append(
                        {
                            "chunk_id": row[0],
                            "source_name": row[1],
                            "source_path": row[2],
                            "text": row[3],
                            "score": round(float(hybrid_scores[idx]), 4),
                        }
                    )
        return results
