import json
from pathlib import Path

from src.pipeline import ask_pipeline


def run_eval(
    index_dir: Path,
    qa_file: Path,
    embedding_model: str,
    use_llm: bool,
    llm_provider: str,
    llm_model: str,
    llm_base_model: str = "",
    llm_adapter_dir: str = "",
) -> dict:
    items = []
    with qa_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))

    total = len(items)
    hits = 0
    details = []
    for item in items:
        q = item.get("question", "")
        expected_keywords = [k.lower() for k in item.get("expected_keywords", [])]
        answer = ask_pipeline(
            index_dir=index_dir,
            question=q,
            embedding_model=embedding_model,
            use_llm=use_llm,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_model=llm_base_model,
            llm_adapter_dir=llm_adapter_dir,
        )
        low = answer.lower()
        matched = sum(1 for k in expected_keywords if k in low)
        ok = matched >= max(1, len(expected_keywords) // 2) if expected_keywords else bool(answer.strip())
        if ok:
            hits += 1
        details.append({"question": q, "ok": ok, "matched": matched, "answer_preview": answer[:280]})
    score = (hits / total * 100.0) if total else 0.0
    return {"total": total, "hits": hits, "score_percent": round(score, 2), "details": details}
