import argparse
import json
from pathlib import Path
from typing import Iterable


def _format_example(item: dict, mode: str) -> dict | None:
    question = (item.get("question") or "").strip()
    answer = (item.get("answer") or "").strip()
    context = (item.get("context") or "").strip()
    if not question or not answer:
        return None

    source = (item.get("source") or "").strip()
    if mode == "casual":
        prompt_lines = [
            "Eres un asistente conversacional en espanol.",
            "Habla natural, amigable y breve.",
            "Evita repetir frases y evita etiquetas internas.",
            "",
            f"Usuario: {question}",
        ]
    else:
        prompt_lines = [
            "Eres un asistente corporativo en espanol.",
            "Responde de forma clara y precisa con base en el contexto.",
            "",
            f"Pregunta: {question}",
        ]
    if context:
        prompt_lines.extend(["", f"Contexto: {context}"])
    if source:
        prompt_lines.append(f"Fuente: {source}")

    prompt_lines.append("")
    prompt_lines.append("Respuesta:")
    prompt = "\n".join(prompt_lines)
    text = f"{prompt} {answer}"
    return {
        "prompt": prompt,
        "completion": answer,
        "text": text,
        "meta": {"source": source},
    }


def _iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue


def build_training_jsonl(input_path: Path, output_path: Path, mode: str = "corporate") -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with output_path.open("w", encoding="utf-8") as out:
        for item in _iter_jsonl(input_path):
            formatted = _format_example(item, mode=mode)
            if not formatted:
                continue
            out.write(json.dumps(formatted, ensure_ascii=False) + "\n")
            total += 1
    return total


def main():
    parser = argparse.ArgumentParser(description="Prepare fine-tuning dataset JSONL")
    parser.add_argument("--input", type=Path, required=True, help="Raw JSONL with question/answer/context/source")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL for SFT")
    parser.add_argument("--mode", choices=["corporate", "casual"], default="corporate")
    args = parser.parse_args()

    count = build_training_jsonl(args.input, args.output, mode=args.mode)
    print(f"Prepared examples: {count}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
