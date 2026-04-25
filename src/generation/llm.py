import os
import re
from functools import lru_cache
from typing import Iterable


def build_grounded_prompt(question: str, contexts: Iterable[tuple[int, str, str]]) -> str:
    lines = [
        "Eres un asistente corporativo en espanol.",
        "Responde solo con base en el contexto entregado.",
        "Si no hay evidencia suficiente, dilo explicitamente.",
        "Incluye una seccion final llamada Fuentes con [n] y ruta del archivo.",
        "",
        f"Pregunta: {question}",
        "",
        "Contexto:",
    ]
    for idx, text, source in contexts:
        excerpt = text.replace("\n", " ").strip()
        lines.append(f"[{idx}] {excerpt}")
        lines.append(f"source={source}")
    lines.append("")
    lines.append("Respuesta:")
    return "\n".join(lines)


def build_casual_prompt(question: str) -> str:
    return "\n".join(
        [
            "Eres un asistente conversacional en espanol.",
            "Responde en 1-3 frases cortas, de forma natural y sin repetir ideas.",
            "No incluyas etiquetas internas, ni secciones de fuentes.",
            "",
            f"Usuario: {question}",
            "Asistente:",
        ]
    )


def _cleanup_repetition(text: str) -> str:
    cleaned = " ".join(text.split()).replace("\ufffd", "")
    # Drop repeated bracket variants if they leak from old data.
    cleaned = re.sub(r"\s*\[variant:\d+\]\.?", "", cleaned, flags=re.IGNORECASE)
    parts = [p.strip() for p in re.split(r"(?<=[\.\!\?])\s+", cleaned) if p.strip()]
    deduped: list[str] = []
    si_quieres_seen = False
    for part in parts:
        low = part.lower()
        if "si quieres" in low:
            if si_quieres_seen:
                continue
            si_quieres_seen = True
        if part not in deduped:
            deduped.append(part)
    return " ".join(deduped).strip()


def _limit_sentences(text: str, max_sentences: int = 2) -> str:
    parts = [p.strip() for p in re.split(r"(?<=[\.\!\?])\s+", text) if p.strip()]
    limited = parts[:max_sentences]
    return " ".join(limited).strip()


@lru_cache(maxsize=2)
def _load_adapter_bundle(base_model: str, adapter_dir: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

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
    return tokenizer, model


def generate_answer_openai_compatible(
    question: str,
    contexts: Iterable[tuple[int, str, str]],
    model: str = "gpt-4o-mini",
    temperature: float = 0.1,
) -> str | None:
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
        temperature=temperature,
    )
    prompt = build_grounded_prompt(question, contexts)
    try:
        response = llm.invoke(prompt)
        text = getattr(response, "content", "")
        if isinstance(text, str) and text.strip():
            return text.strip()
        return None
    except Exception:
        return None


def generate_answer_ollama(
    question: str,
    contexts: Iterable[tuple[int, str, str]],
    model: str = "llama3.1:8b-instruct-q4_K_M",
    temperature: float = 0.1,
) -> str | None:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    try:
        from langchain_ollama import ChatOllama
    except Exception:
        return None

    llm = ChatOllama(
        model=model,
        base_url=base_url,
        temperature=temperature,
    )
    prompt = build_grounded_prompt(question, contexts)
    try:
        response = llm.invoke(prompt)
        text = getattr(response, "content", "")
        if isinstance(text, str) and text.strip():
            return text.strip()
        return None
    except Exception:
        return None


def generate_answer_local_adapter(
    question: str,
    contexts: Iterable[tuple[int, str, str]],
    base_model: str,
    adapter_dir: str,
    max_new_tokens: int = 160,
    temperature: float = 0.2,
) -> str | None:
    try:
        import torch
    except Exception:
        return None

    contexts_list = list(contexts)
    prompt = build_grounded_prompt(question, contexts_list) if contexts_list else build_casual_prompt(question)
    try:
        tokenizer, model = _load_adapter_bundle(base_model, adapter_dir)

        inputs = tokenizer(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=64 if not contexts_list else max_new_tokens,
                do_sample=False,
                repetition_penalty=1.2,
                no_repeat_ngram_size=4,
            )
        text = tokenizer.decode(out[0], skip_special_tokens=True).strip()
        if not text:
            return None
        # Return only new completion if possible.
        if text.startswith(prompt):
            text = text[len(prompt) :].strip()
        text = _cleanup_repetition(text)
        if not contexts_list:
            text = _limit_sentences(text, max_sentences=2)
        return text or None
    except Exception:
        return None
