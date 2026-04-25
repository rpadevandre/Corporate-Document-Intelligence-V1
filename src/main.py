import argparse
import json
from pathlib import Path

from src.config import AppConfig
from src.env import load_env
from src.evaluation.advanced import run_deepeval_eval, run_ragas_eval
from src.evaluation.runner import run_eval
from src.logging_utils import log_event
from src.output.exporters import (
    export_canva_json,
    export_canva_text,
    export_docx,
    export_docx_translated_pages,
    export_pptx,
    export_xlsx,
)
from src.output.theme import CorporateTheme
from src.pipeline import ask_pipeline, ingest_pipeline
from src.profiles import PROFILES, resolve_profile
from src.translation.engine import extract_pages, translate_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Corporate document assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Load files and build index")
    ingest.add_argument("--input_dir", type=Path, required=True)
    ingest.add_argument("--index_dir", type=Path, required=True)
    ingest.add_argument(
        "--embedding_model",
        type=str,
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )

    ask = sub.add_parser("ask", help="Query indexed documents")
    ask.add_argument("--index_dir", type=Path, required=True)
    ask.add_argument("--question", type=str, required=True)
    ask.add_argument("--top_k", type=int, default=5)
    ask.add_argument(
        "--embedding_model",
        type=str,
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    ask.add_argument("--use_llm", action="store_true")
    ask.add_argument("--llm_provider", choices=["openai", "ollama", "adapter"], default="openai")
    ask.add_argument("--llm_model", type=str, default="gpt-4o-mini")
    ask.add_argument("--llm_base_model", type=str, default="")
    ask.add_argument("--llm_adapter_dir", type=str, default="")
    ask.add_argument("--profile", choices=list(PROFILES.keys()), default=None)

    export = sub.add_parser("export", help="Create output files")
    export.add_argument("--format", choices=["docx", "pptx", "xlsx", "canva", "canva_json"], required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--title", type=str, default="Generated Report")
    export.add_argument("--text", type=str, default="Contenido generado de ejemplo.")

    evaluate = sub.add_parser("evaluate", help="Run quick QA benchmark")
    evaluate.add_argument("--index_dir", type=Path, required=True)
    evaluate.add_argument("--qa_file", type=Path, required=True)
    evaluate.add_argument(
        "--embedding_model",
        type=str,
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    evaluate.add_argument("--use_llm", action="store_true")
    evaluate.add_argument("--llm_provider", choices=["openai", "ollama", "adapter"], default="openai")
    evaluate.add_argument("--llm_model", type=str, default="gpt-4o-mini")
    evaluate.add_argument("--llm_base_model", type=str, default="")
    evaluate.add_argument("--llm_adapter_dir", type=str, default="")
    evaluate.add_argument("--profile", choices=list(PROFILES.keys()), default=None)

    evaluate_adv = sub.add_parser("evaluate-advanced", help="Run RAGAS or DeepEval benchmark")
    evaluate_adv.add_argument("--framework", choices=["ragas", "deepeval"], required=True)
    evaluate_adv.add_argument("--index_dir", type=Path, required=True)
    evaluate_adv.add_argument("--qa_file", type=Path, required=True)
    evaluate_adv.add_argument(
        "--embedding_model",
        type=str,
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    )
    evaluate_adv.add_argument("--use_llm", action="store_true")
    evaluate_adv.add_argument("--llm_provider", choices=["openai", "ollama", "adapter"], default="openai")
    evaluate_adv.add_argument("--llm_model", type=str, default="gpt-4o-mini")
    evaluate_adv.add_argument("--llm_base_model", type=str, default="")
    evaluate_adv.add_argument("--llm_adapter_dir", type=str, default="")
    evaluate_adv.add_argument("--profile", choices=list(PROFILES.keys()), default=None)

    serve = sub.add_parser("serve", help="Run FastAPI server")
    serve.add_argument("--host", type=str, default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    translate = sub.add_parser("translate-docx", help="Translate document page-by-page to DOCX")
    translate.add_argument("--input", type=Path, required=True, help="Input file (.pdf/.docx/.txt/.md)")
    translate.add_argument("--output", type=Path, required=True, help="Output .docx path")
    translate.add_argument("--source_lang", type=str, default="espanol")
    translate.add_argument("--target_lang", type=str, default="ingles")
    translate.add_argument("--max_pages", type=int, default=50)
    translate.add_argument("--llm_provider", choices=["openai", "ollama", "adapter"], default="openai")
    translate.add_argument("--llm_model", type=str, default="gpt-4o-mini")
    translate.add_argument("--llm_base_model", type=str, default="")
    translate.add_argument("--llm_adapter_dir", type=str, default="")
    return parser


def run_ingest(args):
    cfg = AppConfig()
    total, faiss_ok, changed_count = ingest_pipeline(
        args.input_dir,
        args.index_dir,
        cfg,
        embedding_model=args.embedding_model,
    )
    print(f"Chunks indexed: {total}")
    print(f"Changed files detected: {changed_count}")
    print(f"Semantic FAISS index: {'OK' if faiss_ok else 'fallback lexical only'}")
    log_event(
        "ingest",
        {
            "input_dir": str(args.input_dir),
            "index_dir": str(args.index_dir),
            "chunks_indexed": total,
            "changed_files_detected": changed_count,
            "semantic_faiss": faiss_ok,
        },
    )


def run_ask(args):
    profile = resolve_profile(args.profile)
    top_k = profile.top_k if profile else args.top_k
    use_llm = profile.use_llm if profile else args.use_llm
    llm_provider = profile.llm_provider if profile else args.llm_provider
    llm_model = profile.llm_model if profile else args.llm_model
    llm_base_model = profile.llm_base_model if profile else args.llm_base_model
    llm_adapter_dir = profile.llm_adapter_dir if profile else args.llm_adapter_dir
    response = ask_pipeline(
        args.index_dir,
        args.question,
        top_k=top_k,
        embedding_model=args.embedding_model,
        use_llm=use_llm,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_model=llm_base_model,
        llm_adapter_dir=llm_adapter_dir,
    )
    print(response)
    log_event(
        "ask",
        {
            "index_dir": str(args.index_dir),
            "question": args.question[:200],
            "profile": args.profile,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
        },
    )


def run_export(args):
    theme = CorporateTheme()
    parts = [p.strip() for p in args.text.split("|") if p.strip()]
    if not parts:
        parts = ["Sin contenido"]
    if args.format == "docx":
        export_docx(args.output, args.title, parts, theme)
    elif args.format == "pptx":
        export_pptx(args.output, args.title, parts, theme)
    elif args.format == "xlsx":
        rows = [{"item": i + 1, "text": t} for i, t in enumerate(parts)]
        export_xlsx(args.output, rows)
    elif args.format == "canva":
        export_canva_text(args.output, args.title, parts)
    else:
        export_canva_json(args.output, args.title, parts)
    print(f"File exported: {args.output}")
    log_event(
        "export",
        {
            "format": args.format,
            "output": str(args.output),
            "title": args.title,
            "parts_count": len(parts),
        },
    )


def run_evaluate(args):
    profile = resolve_profile(args.profile)
    use_llm = profile.use_llm if profile else args.use_llm
    llm_provider = profile.llm_provider if profile else args.llm_provider
    llm_model = profile.llm_model if profile else args.llm_model
    llm_base_model = profile.llm_base_model if profile else args.llm_base_model
    llm_adapter_dir = profile.llm_adapter_dir if profile else args.llm_adapter_dir
    result = run_eval(
        index_dir=args.index_dir,
        qa_file=args.qa_file,
        embedding_model=args.embedding_model,
        use_llm=use_llm,
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_base_model=llm_base_model,
        llm_adapter_dir=llm_adapter_dir,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    log_event(
        "evaluate",
        {
            "index_dir": str(args.index_dir),
            "qa_file": str(args.qa_file),
            "profile": args.profile,
            "score_percent": result.get("score_percent"),
            "total": result.get("total"),
        },
    )


def run_evaluate_advanced(args):
    profile = resolve_profile(args.profile)
    use_llm = profile.use_llm if profile else args.use_llm
    llm_provider = profile.llm_provider if profile else args.llm_provider
    llm_model = profile.llm_model if profile else args.llm_model
    llm_base_model = profile.llm_base_model if profile else args.llm_base_model
    llm_adapter_dir = profile.llm_adapter_dir if profile else args.llm_adapter_dir

    if args.framework == "ragas":
        result = run_ragas_eval(
            index_dir=args.index_dir,
            qa_file=args.qa_file,
            embedding_model=args.embedding_model,
            use_llm=use_llm,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_model=llm_base_model,
            llm_adapter_dir=llm_adapter_dir,
        )
    else:
        result = run_deepeval_eval(
            index_dir=args.index_dir,
            qa_file=args.qa_file,
            embedding_model=args.embedding_model,
            use_llm=use_llm,
            llm_provider=llm_provider,
            llm_model=llm_model,
            llm_base_model=llm_base_model,
            llm_adapter_dir=llm_adapter_dir,
        )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    log_event(
        "evaluate_advanced",
        {
            "framework": args.framework,
            "index_dir": str(args.index_dir),
            "qa_file": str(args.qa_file),
            "profile": args.profile,
            "ok": result.get("ok"),
        },
    )


def run_serve(args):
    import uvicorn

    uvicorn.run("src.api.app:app", host=args.host, port=args.port, reload=False)


def run_translate_docx(args):
    theme = CorporateTheme()
    pages = extract_pages(args.input, max_pages=args.max_pages)
    if not pages:
        raise RuntimeError("No se encontro contenido para traducir.")

    translated: list[tuple[int, str, str]] = []
    total = len(pages)
    for i, page_text in enumerate(pages, start=1):
        print(f"Traduciendo pagina {i}/{total}...")
        out = translate_text(
            text=page_text,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            provider=args.llm_provider,
            model=args.llm_model,
            base_model=args.llm_base_model,
            adapter_dir=args.llm_adapter_dir,
        )
        translated.append((i, page_text, out))

    export_docx_translated_pages(
        output_path=args.output,
        title=f"Traduccion paginada - {args.input.name}",
        translated_pages=translated,
        theme=theme,
        source_path=str(args.input),
        target_lang=args.target_lang,
    )
    print(f"Archivo traducido exportado: {args.output}")
    log_event(
        "translate_docx",
        {
            "input": str(args.input),
            "output": str(args.output),
            "source_lang": args.source_lang,
            "target_lang": args.target_lang,
            "pages_processed": len(translated),
            "provider": args.llm_provider,
            "model": args.llm_model,
        },
    )


def main():
    load_env()
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "ingest":
        run_ingest(args)
    elif args.command == "ask":
        run_ask(args)
    elif args.command == "export":
        run_export(args)
    elif args.command == "evaluate":
        run_evaluate(args)
    elif args.command == "evaluate-advanced":
        run_evaluate_advanced(args)
    elif args.command == "serve":
        run_serve(args)
    elif args.command == "translate-docx":
        run_translate_docx(args)


if __name__ == "__main__":
    main()
