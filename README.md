# StudyMate — Placement-Prep RAG Assistant with Grounded Citations

**Target Roles:** GenAI Engineer, AI Application Developer, LLM/RAG Intern  
**Purpose:** A Retrieval-Augmented Generation (RAG) assistant indexed over Gunjan Dhakate's actual resume, project READMEs, 120-day roadmap, and interview prep notes — answering placement questions with verifiable source citations.

## Architecture
1. **Ingestion (`src/ingest.py`):** Loads markdown/text documents from `data/corpus/` plus all portfolio project `README.md` files.
2. **Chunking (`RecursiveCharacterTextSplitter`):** Splits documents with section metadata, chunk IDs, and overlap.
3. **Vector Index (`src/vector_store.py`):** Builds L2-normalized semantic embeddings (`TfidfVectorizer` + `TruncatedSVD` LSI vector space) + keyword scoring persisted in SQLite (`data/studymate_vectors.db`).
4. **RAG + Citations (`src/rag_engine.py`):** Supports **Groq API (LLaMA 3.1)** when `GROQ_API_KEY` is provided and **offline grounded synthesis** when running locally without API keys.
5. **FastAPI (`app/main.py`):** `POST /ingest`, `POST /ask`, `GET /health`.

## Quickstart
```bash
pip install -r requirements.txt
python -m src.cli --ingest --ask "Which project demonstrates data leakage prevention and FastAPI?"
uvicorn app.main:app --reload
pytest
```
