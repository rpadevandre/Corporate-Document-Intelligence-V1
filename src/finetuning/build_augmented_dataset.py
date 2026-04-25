import argparse
import json
import random
from pathlib import Path


QUESTION_PREFIXES = [
    "Necesito que respondas:",
    "Por favor responde:",
    "Como asistente corporativo, responde:",
    "Ayudame con esta consulta:",
    "Analiza y responde:",
]

ANSWER_STYLES = [
    "Respuesta breve",
    "Respuesta ejecutiva",
    "Respuesta clara",
    "Respuesta orientada a negocio",
    "Respuesta concreta",
]


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def augment_row(base: dict, variant_id: int, rng: random.Random) -> dict:
    question = (base.get("question") or "").strip()
    context = (base.get("context") or "").strip()
    answer = (base.get("answer") or "").strip()
    source = (base.get("source") or "synthetic/source").strip()

    pref = rng.choice(QUESTION_PREFIXES)
    style = rng.choice(ANSWER_STYLES)

    # Light paraphrase wrappers while preserving factual core.
    q2 = f"{pref} {question}"
    c2 = context
    if c2:
        c2 = f"{c2} [variant:{variant_id}]"
    a2 = f"{answer} ({style.lower()})."

    return {
        "question": q2,
        "context": c2,
        "answer": a2,
        "source": source,
    }


def build_dataset(input_file: Path, output_file: Path, target_size: int, seed: int) -> int:
    base_rows = read_jsonl(input_file)
    if not base_rows:
        raise ValueError("Input dataset is empty")

    rng = random.Random(seed)
    out_rows: list[dict] = []
    variant_id = 1
    while len(out_rows) < target_size:
        base = rng.choice(base_rows)
        out_rows.append(augment_row(base, variant_id=variant_id, rng=rng))
        variant_id += 1

    write_jsonl(output_file, out_rows)
    return len(out_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build augmented JSONL dataset")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target_size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    total = build_dataset(args.input, args.output, args.target_size, args.seed)
    print(f"Generated rows: {total}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
