"""Small synthetic retrieval benchmark. No model calls, documents or credentials."""
import unittest
from src.indexing.store import Chunk
from src.retrieval.engine import retrieve, answer_from_chunks


def corpus():
    rows = [
        ("launch", "Launch owner Alice reviews the campaign."),
        ("spend", "Budget ceiling 300 dollars per campaign."),
        ("video", "El video requiere revisión creativa."),
        ("invoice", "Finanzas recibe la factura firmada."),
        ("returns", "Returns window is seven days."),
        ("support", "Support hours are Monday through Friday."),
        ("retention", "Retention policy covers archived files."),
        ("backup", "Backup runs nightly."),
        ("delivery", "La entrega incluye dos piezas."),
        ("access", "Acceso limitado al equipo de cuentas."),
        ("pause", "Pausar anuncios cuando se agote el saldo."),
        ("audit", "Auditoría registra los cambios."),
    ]
    docs = [Chunk(key, "txt", 0, text) for key, text in rows]
    for key in ["Print", "Dispatch", "Catalog", "Licencia", "Contrato", "Garantía"]:
        for rev in [1, 2]:
            docs.append(Chunk(f"{key}-{rev}", "txt", 0, f"{key} v{rev} / {key} / {rev*10}"))
    return docs


CASES = {
    "single": [(q, {k}) for q, k in zip(
        ["Who reviews the launch?", "Budget ceiling", "Revisión creativa",
         "Factura firmada", "Returns window", "Support hours", "Retention policy",
         "Nightly backup", "Entrega piezas", "Acceso limitado", "Pausar anuncios",
         "Auditoría cambios"],
        "launch spend video invoice returns support retention backup delivery access pause audit".split())],
    "pair": [("launch budget", {"launch", "spend"}), ("video factura", {"video", "invoice"}),
             ("returns support", {"returns", "support"}), ("retention backup", {"retention", "backup"}),
             ("entrega acceso", {"delivery", "access"}), ("anuncios auditoría", {"pause", "audit"})],
    "unmatched": [(q, set()) for q in ["¿Dónde queda Bogotá?", "internship stipend",
                  "patentes", "rentabilidad neta", "parking location", "hotel discount"]],
    "version": [(f"{key} v2", {f"{key}-2"}) for key in
                ["Print", "Dispatch", "Catalog", "Licencia", "Contrato", "Garantía"]],
}


class RetrievalContract(unittest.TestCase):
    def test_expected_sources(self):
        docs = corpus()
        for group, cases in CASES.items():
            for question, required in cases:
                with self.subTest(group=group, question=question):
                    selected = retrieve(docs, question, top_k=1 if group == "version" else 3)
                    if required:
                        self.assertTrue(required <= {c.source for c in selected})
                    else:
                        self.assertEqual([], selected)
                        self.assertIn("evidencia suficiente", answer_from_chunks(question, selected))

    def test_empty_requests(self):
        self.assertEqual([], retrieve(corpus(), "!?"))
        self.assertEqual([], retrieve(corpus(), "budget", top_k=0))
        self.assertEqual([], retrieve(corpus(), "budget", top_k=-1))
