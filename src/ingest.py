"""Document ingestion and chunking for StudyMate RAG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class DocumentChunk:
    chunk_id: str
    source_name: str
    source_path: str
    text: str


def collect_source_files(project_root: Path) -> list[Path]:
    """Collect corpus markdown files plus sibling portfolio READMEs and roadmap summary."""
    files: list[Path] = []
    corpus_dir = project_root / "data" / "corpus"
    if corpus_dir.exists():
        files.extend(sorted(corpus_dir.glob("*.md")))
        files.extend(sorted(corpus_dir.glob("*.txt")))

    portfolio_root = project_root.parent
    roadmap_summary = portfolio_root / "ROADMAP_SUMMARY.md"
    if roadmap_summary.exists():
        files.append(roadmap_summary)

    for readme in sorted(portfolio_root.glob("*/README.md")):
        files.append(readme)

    # Deduplicate preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for f in files:
        resolved = f.resolve()
        if resolved not in seen and resolved.is_file():
            seen.add(resolved)
            unique.append(resolved)
    return unique


def chunk_documents(
    files: list[Path],
    chunk_size: int = 550,
    chunk_overlap: int = 80,
) -> list[DocumentChunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks: list[DocumentChunk] = []
    for path in files:
        content = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not content:
            continue
        rel_name = f"{path.parent.name}/{path.name}"
        pieces = splitter.split_text(content)
        for idx, piece in enumerate(pieces, start=1):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{rel_name}#chunk-{idx}",
                    source_name=rel_name,
                    source_path=str(path),
                    text=piece.strip(),
                )
            )
    return chunks
