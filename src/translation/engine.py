from pathlib import Path
from typing import List
import os

from docx import Document as DocxDocument
from pypdf import PdfReader


def extract_pages(input_path: Path, max_pages: int = 50) -> list[str]:
    ext = input_path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(input_path))
        pages: List[str] = []
        for page in reader.pages[:max_pages]:
            pages.append((page.extract_text() or "").strip())
        return pages

    if ext == ".docx":
        # DOCX does not expose reliable rendered pages without Word layout engine.
        # We approximate by splitting on explicit page breaks and capping chunks.
        doc = DocxDocument(str(input_path))
        text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        chunks = [c.strip() for c in text.split("\f") if c.strip()]
        if not chunks and text.strip():
            chunks = _chunk_text(text, chunk_size=3500)
        return chunks[:max_pages]

    if ext in {".txt", ".md"}:
        text = input_path.read_text(encoding="utf-8", errors="ignore")
        return _chunk_text(text, chunk_size=3500)[:max_pages]

    raise ValueError(f"Formato no soportado para traduccion paginada: {ext}")


def _chunk_text(text: str, chunk_size: int = 3500) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        start = end
    return chunks


def translate_text(
    text: str,
    source_lang: str,
    target_lang: str,
    provider: str,
    model: str,
    base_model: str = "",
    adapter_dir: str = "",
) -> str:
    if not text.strip():
        return ""
    if provider == "openai":
        return _translate_openai(text, source_lang, target_lang, model) or text
    if provider == "ollama":
        return _translate_ollama(text, source_lang, target_lang, model) or text
    if provider == "adapter":
        return _translate_adapter(text, source_lang, target_lang, base_model, adapter_dir) or text
    return text


def _prompt(text: str, source_lang: str, target_lang: str) -> str:
    return (
        f"Eres traductor profesional de {source_lang} a {target_lang}.\n"
        "Traduce fielmente, preserva sentido, tono y formato de parrafos.\n"
        "No agregues explicaciones.\n\n"
        "Texto:\n"
        f"{text}\n\n"
        "Traduccion:"
    )


def _translate_openai(text: str, source_lang: str, target_lang: str, model: str) -> str | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    base_url = os.getenv("OPENAI_BASE_URL")
    try:
        from langchain_openai import ChatOpenAI
    except Exception:
        return None
    llm = ChatOpenAI(
        api_key=api_key,
        base_url=base_url if base_url else None,
        model=model,
        temperature=0.0,
    )
    try:
        response = llm.invoke(_prompt(text, source_lang, target_lang))
        content = getattr(response, "content", "")
        if isinstance(content, str) and content.strip():
            return content.strip()
    except Exception:
        return None
    return None


def _translate_ollama(text: str, source_lang: str, target_lang: str, model: str) -> str | None:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        from langchain_ollama import ChatOllama
    except Exception:
        return None
    llm = ChatOllama(model=model, base_url=base_url, temperature=0.0)
    try:
        response = llm.invoke(_prompt(text, source_lang, target_lang))
        content = getattr(response, "content", "")
        if isinstance(content, str) and content.strip():
            return content.strip()
    except Exception:
        return None
    return None


def _translate_adapter(
    text: str,
    source_lang: str,
    target_lang: str,
    base_model: str,
    adapter_dir: str,
) -> str | None:
    if not base_model or not adapter_dir:
        return None
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except Exception:
        return None
    try:
        prompt = _prompt(text, source_lang, target_lang)
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
        inputs = tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=900,
                do_sample=False,
                repetition_penalty=1.1,
            )
        text_out = tokenizer.decode(output[0], skip_special_tokens=True).strip()
        if text_out.startswith(prompt):
            text_out = text_out[len(prompt) :].strip()
        return text_out or None
    except Exception:
        return None

