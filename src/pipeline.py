from pathlib import Path
from difflib import SequenceMatcher

from src.config import AppConfig
from src.generation.llm import (
    generate_answer_local_adapter,
    generate_answer_ollama,
    generate_answer_openai_compatible,
)
from src.indexing.store import build_chunks, load_chunks, save_chunks
from src.indexing.vectorstore import build_faiss_index, search_faiss
from src.ingestion.incremental import (
    build_current_manifest,
    changed_paths,
    load_manifest,
    save_manifest,
)
from src.ingestion.loaders import load_directory
from src.retrieval.engine import answer_from_chunks, retrieve


def _is_smalltalk(question: str) -> bool:
    q = question.strip().lower()
    if not q:
        return False
    words = q.split()
    first_word = words[0] if words else ""
    smalltalk_tokens = {
        "hola",
        "buenas",
        "hello",
        "que tal",
        "cómo estás",
        "como estas",
        "quien eres",
        "qué eres",
        "gracias",
        "ok",
        "vale",
    }
    # Fuzzy tolerance for typos like "holo", "holaa", "holi".
    if first_word:
        for greeting in ("hola", "buenas", "hello", "holi"):
            if SequenceMatcher(None, first_word, greeting).ratio() >= 0.72:
                return True
    if len(words) <= 8 and any(token in q for token in smalltalk_tokens):
        return True
    return False


def _looks_like_document_query(question: str) -> bool:
    q = question.strip().lower()
    if not q:
        return False
    words = q.split()
    # Short casual messages should never go through heavy doc route.
    if len(words) <= 5:
        return False
    doc_tokens = {
        "documento",
        "documentos",
        "archivo",
        "archivos",
        "fuente",
        "fuentes",
        "pdf",
        "docx",
        "xlsx",
        "pptx",
        "json",
        "csv",
        "empresa",
        "servicio",
        "garantia",
        "métrica",
        "metricas",
        "datos",
    }
    if any(token in q for token in doc_tokens):
        return True
    # If user asks a longer factual question, prefer document pipeline.
    if "?" in q and len(words) >= 7:
        return True
    return False


def ingest_pipeline(
    input_dir: Path,
    index_dir: Path,
    config: AppConfig,
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
) -> tuple[int, bool, int]:
    previous = load_manifest(index_dir)
    current = build_current_manifest(input_dir)
    changed = changed_paths(previous, current)
    docs = load_directory(input_dir, allowed_paths=changed if previous else None)
    chunks = build_chunks(docs, config.chunk_size, config.chunk_overlap)
    # Keep a full index for simplicity and consistency.
    if previous:
        all_docs = load_directory(input_dir)
        chunks = build_chunks(all_docs, config.chunk_size, config.chunk_overlap)
    save_chunks(chunks, index_dir)
    faiss_ok = build_faiss_index(chunks, index_dir, embedding_model=embedding_model)
    save_manifest(index_dir, current)
    return len(chunks), faiss_ok, len(changed)


def ask_pipeline(
    index_dir: Path,
    question: str,
    top_k: int = 5,
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    use_llm: bool = False,
    llm_provider: str = "openai",
    llm_model: str = "gpt-4o-mini",
    llm_base_model: str = "",
    llm_adapter_dir: str = "",
) -> str:
    if use_llm and not _looks_like_document_query(question):
        if llm_provider == "ollama":
            llm_answer = generate_answer_ollama(
                question=question,
                contexts=[],
                model=llm_model,
            )
        elif llm_provider == "adapter":
            llm_answer = (
                generate_answer_local_adapter(
                    question=question,
                    contexts=[],
                    base_model=llm_base_model,
                    adapter_dir=llm_adapter_dir,
                )
                if llm_base_model and llm_adapter_dir
                else None
            )
        else:
            llm_answer = generate_answer_openai_compatible(
                question=question,
                contexts=[],
                model=llm_model,
            )
        if llm_answer:
            return llm_answer

    selected = []
    sem_results = search_faiss(
        index_dir=index_dir,
        question=question,
        top_k=top_k,
        embedding_model=embedding_model,
    )
    if sem_results is not None:
        # Convert LangChain docs to expected answer format.
        class _C:
            def __init__(self, text, source):
                self.text = text
                self.source = source

        selected = []
        for d in sem_results:
            source = d.metadata.get("source", "unknown")
            selected.append(_C(d.page_content, source))
    else:
        chunks = load_chunks(index_dir)
        selected = retrieve(chunks, question=question, top_k=top_k)

    if use_llm and selected:
        contexts = [(i + 1, c.text[:1200], c.source) for i, c in enumerate(selected)]
        if llm_provider == "ollama":
            llm_answer = generate_answer_ollama(
                question=question,
                contexts=contexts,
                model=llm_model,
            )
        elif llm_provider == "adapter":
            if llm_base_model and llm_adapter_dir:
                llm_answer = generate_answer_local_adapter(
                    question=question,
                    contexts=contexts,
                    base_model=llm_base_model,
                    adapter_dir=llm_adapter_dir,
                )
            else:
                llm_answer = None
        else:
            llm_answer = generate_answer_openai_compatible(
                question=question,
                contexts=contexts,
                model=llm_model,
            )
        if llm_answer:
            return llm_answer

    return answer_from_chunks(question, selected)
