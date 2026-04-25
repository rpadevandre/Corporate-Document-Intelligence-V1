import json
from pathlib import Path

from src.pipeline import ask_pipeline


def _read_jsonl(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def run_ragas_eval(
    index_dir: Path,
    qa_file: Path,
    embedding_model: str,
    use_llm: bool,
    llm_provider: str,
    llm_model: str,
    llm_base_model: str = "",
    llm_adapter_dir: str = "",
) -> dict:
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, faithfulness
    except Exception as exc:
        return {
            "ok": False,
            "error": f"ragas not available: {exc}",
            "hint": "pip install ragas",
        }

    rows = _read_jsonl(qa_file)
    questions: list[str] = []
    answers: list[str] = []
    contexts: list[list[str]] = []
    gt: list[str] = []
    for item in rows:
        q = item.get("question", "")
        if not q:
            continue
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
        questions.append(q)
        answers.append(answer)
        contexts.append([item.get("context", "")])
        gt.append(item.get("ground_truth", item.get("answer", "")))

    ds = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": gt,
        }
    )
    result = evaluate(ds, metrics=[faithfulness, answer_relevancy])
    return {"ok": True, "rows": len(questions), "scores": result.as_dict()}


def run_deepeval_eval(
    index_dir: Path,
    qa_file: Path,
    embedding_model: str,
    use_llm: bool,
    llm_provider: str,
    llm_model: str,
    llm_base_model: str = "",
    llm_adapter_dir: str = "",
) -> dict:
    try:
        from deepeval.metrics import GEval
        from deepeval.test_case import LLMTestCase
    except Exception as exc:
        return {
            "ok": False,
            "error": f"deepeval not available: {exc}",
            "hint": "pip install deepeval",
        }

    rows = _read_jsonl(qa_file)
    passed = 0
    details = []
    metric = GEval(
        name="Correctness",
        criteria="The answer should be factually correct and aligned with the expected answer.",
        evaluation_steps=[
            "Check if answer addresses the question.",
            "Compare answer against expected output.",
            "Penalize hallucinations or unrelated claims.",
        ],
    )
    for item in rows:
        q = item.get("question", "")
        expected = item.get("answer", item.get("ground_truth", ""))
        if not q:
            continue
        actual = ask_pipeline(
            index_dir=index_dir,
            question=q,
            embedding_model=embedding_model,
            use_llm=use_llm,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_model=llm_base_model,
            llm_adapter_dir=llm_adapter_dir,
        )
        tc = LLMTestCase(input=q, actual_output=actual, expected_output=expected)
        metric.measure(tc)
        ok = metric.score >= 0.5
        if ok:
            passed += 1
        details.append(
            {
                "question": q,
                "score": round(float(metric.score), 4),
                "passed": ok,
                "reason": metric.reason,
            }
        )

    total = len(details)
    score = (passed / total * 100.0) if total else 0.0
    return {"ok": True, "total": total, "passed": passed, "score_percent": round(score, 2), "details": details}
