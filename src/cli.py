"""CLI entrypoint for StudyMate RAG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_engine import StudyMateRAG


def main() -> None:
    parser = argparse.ArgumentParser(description="StudyMate Placement RAG Assistant")
    parser.add_argument("--ingest", action="store_true", help="Re-index placement corpus and portfolio READMEs")
    parser.add_argument("--ask", type=str, default="", help="Question to ask StudyMate")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    rag = StudyMateRAG(root)
    if args.ingest:
        print("Ingest:", json.dumps(rag.ingest(), indent=2))
    if args.ask:
        print("Response:", json.dumps(rag.ask(args.ask, top_k=args.top_k), indent=2))


if __name__ == "__main__":
    main()
