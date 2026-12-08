from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from app.main import AskRequest, ask_question, health, ingest_corpus


def test_study_mate_ingest_and_grounded_qa():
    ingest_data = ingest_corpus()
    assert ingest_data["files_indexed"] >= 4
    assert ingest_data["chunks_indexed"] >= 8
    assert health()["index_ready"] is True

    body = ask_question(
        AskRequest(question="What is my strongest project for an ML Engineer interview?", top_k=4)
    )
    assert len(body["citations"]) >= 1
    assert "DropoutGuard" in body["answer"] or "Sugarcane" in body["answer"]

    c_body = ask_question(
        AskRequest(question="Which Pune datasets are used in Civic Pulse?", top_k=3)
    )
    assert "CPCB" in c_body["answer"] or "Pune" in c_body["answer"]
