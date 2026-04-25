from pathlib import Path
from typing import List

from src.indexing.store import Chunk


def _to_langchain_documents(chunks: List[Chunk]):
    from langchain_core.documents import Document

    docs = []
    for c in chunks:
        docs.append(
            Document(
                page_content=c.text,
                metadata={
                    "source": c.source,
                    "kind": c.kind,
                    "chunk_id": c.chunk_id,
                },
            )
        )
    return docs


def build_faiss_index(
    chunks: List[Chunk],
    index_dir: Path,
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
) -> bool:
    if not chunks:
        return False
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_huggingface import HuggingFaceEmbeddings
    except Exception:
        return False

    docs = _to_langchain_documents(chunks)
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    store = FAISS.from_documents(docs, embeddings)
    index_dir.mkdir(parents=True, exist_ok=True)
    store.save_local(str(index_dir / "faiss"))
    return True


def search_faiss(
    index_dir: Path,
    question: str,
    top_k: int = 5,
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
):
    try:
        from langchain_community.vectorstores import FAISS
        from langchain_huggingface import HuggingFaceEmbeddings
    except Exception:
        return None
    faiss_path = index_dir / "faiss"
    if not faiss_path.exists():
        return None

    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    store = FAISS.load_local(
        str(faiss_path),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return store.similarity_search(question, k=top_k)
