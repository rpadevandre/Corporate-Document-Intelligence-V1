import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List


@dataclass
class Chunk:
    source: str
    kind: str
    chunk_id: int
    text: str


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 100) -> List[str]:
    text = text.strip()
    if not text:
        return []
    chunks: List[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(text), step):
        end = start + chunk_size
        part = text[start:end].strip()
        if part:
            chunks.append(part)
    return chunks


def build_chunks(docs, chunk_size: int, chunk_overlap: int) -> List[Chunk]:
    results: List[Chunk] = []
    for doc in docs:
        parts = chunk_text(doc.text, chunk_size=chunk_size, overlap=chunk_overlap)
        for i, part in enumerate(parts):
            results.append(
                Chunk(source=doc.source, kind=doc.kind, chunk_id=i, text=part)
            )
    return results


def save_chunks(chunks: List[Chunk], index_dir: Path) -> Path:
    index_dir.mkdir(parents=True, exist_ok=True)
    out = index_dir / "chunks.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
    return out


def load_chunks(index_dir: Path) -> List[Chunk]:
    path = index_dir / "chunks.jsonl"
    if not path.exists():
        return []
    items: List[Chunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            items.append(Chunk(**obj))
    return items
