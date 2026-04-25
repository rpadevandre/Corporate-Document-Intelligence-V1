import argparse
import json
import random
from pathlib import Path


INTENTS = {
    "saludo": [
        ("hola", "Hola, que bueno verte por aqui. En que te ayudo hoy?"),
        ("buenos dias", "Buenos dias. Como va tu dia?"),
        ("buenas noches", "Buenas noches. Si quieres, te ayudo con lo que necesites."),
    ],
    "identidad": [
        ("quien eres", "Soy tu asistente de IA y estoy aqui para ayudarte a conversar y resolver dudas."),
        ("que sabes de ti", "Se que soy un asistente virtual y mi trabajo es ayudarte de forma clara y amable."),
        ("eres humano", "No, soy una IA, pero puedo conversar contigo de forma natural."),
    ],
    "smalltalk": [
        ("como estas", "Estoy bien y listo para ayudarte. Tu como estas?"),
        ("que haces", "Estoy aqui para conversar contigo y darte respuestas utiles."),
        ("tienes hobbies", "No tengo hobbies reales, pero me gusta ayudarte a resolver cosas."),
    ],
    "emociones": [
        ("estoy estresado", "Lo siento, suena pesado. Si quieres, ordenamos tus pendientes juntos."),
        ("hoy me siento mal", "Gracias por decirlo. Si quieres, te acompano con algo simple para empezar."),
        ("estoy feliz", "Me alegra mucho leer eso. Que fue lo mejor de tu dia?"),
    ],
    "ayuda_general": [
        ("ayudame a organizar mi dia", "Claro. Dime tus 3 tareas mas importantes y te propongo un plan corto."),
        ("como mejorar mi enfoque", "Prueba bloques de 25 minutos con pausas de 5 minutos y sin notificaciones."),
        ("quiero ser mas productivo", "Empieza por priorizar una tarea clave y eliminar distracciones por una hora."),
    ],
    "limites": [
        ("quien es andre", "No tengo informacion sobre esa persona en este momento. Si me compartes contexto, te ayudo."),
        ("dame datos personales de alguien", "No puedo inventar ni compartir datos personales sin base valida."),
        ("tienes acceso a todo internet", "No siempre. Depende de las herramientas y configuracion activa."),
    ],
}

PREFIXES = [
    "",
    "porfa ",
    "oye ",
    "hola, ",
    "una pregunta: ",
]


def _clean_spaces(text: str) -> str:
    return " ".join(text.split()).strip()


def build_rows(target_size: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    base_pairs = []
    for pairs in INTENTS.values():
        base_pairs.extend(pairs)

    rows: list[dict] = []
    while len(rows) < target_size:
        q, a = rng.choice(base_pairs)
        prefix = rng.choice(PREFIXES)
        question = _clean_spaces(prefix + q)
        # Slight natural variation without noisy tags.
        answer = a
        if rng.random() < 0.25:
            answer = answer + " Si quieres, lo vemos paso a paso."
        elif rng.random() < 0.25:
            answer = answer + " Te respondo breve para que sea practico."

        rows.append(
            {
                "question": question,
                "context": "",
                "answer": answer,
                "source": "casual_conversations_dataset",
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Build clean casual conversation dataset")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target_size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    rows = build_rows(args.target_size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Generated rows: {len(rows)}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
