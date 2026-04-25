from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.config import AppConfig
from src.env import load_env
from src.evaluation.runner import run_eval
from src.logging_utils import log_event
from src.output.exporters import (
    export_canva_json,
    export_canva_text,
    export_docx,
    export_pptx,
    export_xlsx,
)
from src.output.theme import CorporateTheme
from src.pipeline import ask_pipeline, ingest_pipeline
from src.profiles import resolve_profile


class IngestRequest(BaseModel):
    input_dir: str = Field(default="data/raw")
    index_dir: str = Field(default="data/index")
    embedding_model: str = Field(default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")


class AskRequest(BaseModel):
    index_dir: str = Field(default="data/index")
    question: str
    top_k: int = 5
    embedding_model: str = Field(default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    profile: str | None = None
    use_llm: bool = False
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_base_model: str = ""
    llm_adapter_dir: str = ""


class EvaluateRequest(BaseModel):
    index_dir: str = Field(default="data/index")
    qa_file: str = Field(default="data/eval/qa.jsonl")
    embedding_model: str = Field(default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    profile: str | None = None
    use_llm: bool = False
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    llm_base_model: str = ""
    llm_adapter_dir: str = ""


class ExportRequest(BaseModel):
    format: str = Field(default="docx", pattern="^(docx|pptx|xlsx|canva|canva_json)$")
    output: str
    title: str = "Generated Report"
    text: str = "Contenido generado de ejemplo."


load_env()
app = FastAPI(title="Corporate Document Intelligence API", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(req: IngestRequest):
    cfg = AppConfig()
    total, faiss_ok, changed_count = ingest_pipeline(
        input_dir=Path(req.input_dir),
        index_dir=Path(req.index_dir),
        config=cfg,
        embedding_model=req.embedding_model,
    )
    payload = {
        "chunks_indexed": total,
        "semantic_faiss": faiss_ok,
        "changed_files_detected": changed_count,
    }
    log_event("api_ingest", {"input_dir": req.input_dir, "index_dir": req.index_dir, **payload})
    return payload


@app.post("/ask")
def ask(req: AskRequest):
    prof = resolve_profile(req.profile)
    top_k = prof.top_k if prof else req.top_k
    use_llm = prof.use_llm if prof else req.use_llm
    llm_provider = prof.llm_provider if prof else req.llm_provider
    llm_model = prof.llm_model if prof else req.llm_model
    llm_base_model = prof.llm_base_model if prof else req.llm_base_model
    llm_adapter_dir = prof.llm_adapter_dir if prof else req.llm_adapter_dir

    answer = ask_pipeline(
        index_dir=Path(req.index_dir),
        question=req.question,
        top_k=top_k,
        embedding_model=req.embedding_model,
        use_llm=use_llm,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_model=llm_base_model,
        llm_adapter_dir=llm_adapter_dir,
    )
    payload = {"answer": answer, "profile_used": prof.name if prof else None}
    log_event(
        "api_ask",
        {
            "index_dir": req.index_dir,
            "question": req.question[:200],
            "profile": req.profile,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
        },
    )
    return payload


@app.post("/evaluate")
def evaluate(req: EvaluateRequest):
    prof = resolve_profile(req.profile)
    use_llm = prof.use_llm if prof else req.use_llm
    llm_provider = prof.llm_provider if prof else req.llm_provider
    llm_model = prof.llm_model if prof else req.llm_model
    llm_base_model = prof.llm_base_model if prof else req.llm_base_model
    llm_adapter_dir = prof.llm_adapter_dir if prof else req.llm_adapter_dir

    result = run_eval(
        index_dir=Path(req.index_dir),
        qa_file=Path(req.qa_file),
        embedding_model=req.embedding_model,
        use_llm=use_llm,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_model=llm_base_model,
        llm_adapter_dir=llm_adapter_dir,
    )
    log_event(
        "api_evaluate",
        {
            "index_dir": req.index_dir,
            "qa_file": req.qa_file,
            "profile": req.profile,
            "score_percent": result.get("score_percent"),
            "total": result.get("total"),
        },
    )
    return result


@app.post("/export")
def export(req: ExportRequest):
    theme = CorporateTheme()
    output_path = Path(req.output)
    parts = [p.strip() for p in req.text.split("|") if p.strip()]
    if not parts:
        parts = ["Sin contenido"]

    if req.format == "docx":
        export_docx(output_path, req.title, parts, theme)
    elif req.format == "pptx":
        export_pptx(output_path, req.title, parts, theme)
    elif req.format == "xlsx":
        rows = [{"item": i + 1, "text": t} for i, t in enumerate(parts)]
        export_xlsx(output_path, rows)
    elif req.format == "canva":
        export_canva_text(output_path, req.title, parts)
    else:
        export_canva_json(output_path, req.title, parts)

    payload = {"ok": True, "format": req.format, "output": str(output_path), "parts_count": len(parts)}
    log_event("api_export", payload)
    return payload
