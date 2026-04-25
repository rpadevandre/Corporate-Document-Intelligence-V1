from collections import Counter
from typing import List

from src.indexing.store import Chunk


def _tokenize(text: str) -> List[str]:
    return [t for t in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if t]


def _score(query_tokens: List[str], text: str) -> int:
    text_tokens = _tokenize(text)
    counts = Counter(text_tokens)
    return sum(counts[t] for t in query_tokens)


def retrieve(chunks: List[Chunk], question: str, top_k: int = 5) -> List[Chunk]:
    q = _tokenize(question)
    ranked = sorted(chunks, key=lambda c: _score(q, c.text), reverse=True)
    return [c for c in ranked[:top_k] if c.text.strip()]


def answer_from_chunks(question: str, selected: List[Chunk]) -> str:
    if not selected:
        return "No encontre evidencia suficiente en los documentos cargados."
    lines = ["Respuesta basada en documentos:", ""]
    lines.append(f"Pregunta: {question}")
    lines.append("")
    lines.append("Contexto relevante:")
    for i, c in enumerate(selected, start=1):
        excerpt = c.text[:300].replace("\n", " ").strip()
        lines.append(f"{i}. {excerpt}")
        lines.append(f"   Fuente: {c.source}")
    return "\n".join(lines)
