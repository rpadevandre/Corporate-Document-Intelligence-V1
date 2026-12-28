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
    """Rank lexical matches, preserving document order for ties.

    A zero-overlap result must not become a citation just to fill top_k.
    This is a lexical filter, not a semantic relevance guarantee.
    """
    tokens = _tokenize(question)
    if not tokens or top_k <= 0:
        return []
    scored = [(_score(tokens, chunk.text), chunk) for chunk in chunks]
    matches = [(score, chunk) for score, chunk in scored if score > 0]
    matches.sort(key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in matches[:top_k]]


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
