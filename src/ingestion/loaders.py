import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

import pandas as pd
from docx import Document as DocxDocument
from PIL import Image
from pypdf import PdfReader
from pptx import Presentation
import pytesseract


@dataclass
class LoadedDocument:
    source: str
    kind: str
    text: str


def _load_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join([p for p in pages if p])


def _load_docx(path: Path) -> str:
    doc = DocxDocument(str(path))
    return "\n".join([p.text.strip() for p in doc.paragraphs if p.text.strip()])


def _load_pptx(path: Path) -> str:
    prs = Presentation(str(path))
    lines: List[str] = []
    for i, slide in enumerate(prs.slides, start=1):
        lines.append(f"Slide {i}")
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text:
                t = shape.text.strip()
                if t:
                    lines.append(t)
    return "\n".join(lines)


def _load_xlsx(path: Path) -> str:
    excel = pd.ExcelFile(path)
    parts: List[str] = []
    for sheet in excel.sheet_names:
        df = excel.parse(sheet)
        parts.append(f"[Sheet: {sheet}]")
        parts.append(df.fillna("").astype(str).to_csv(index=False))
    return "\n".join(parts)


def _load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _load_csv(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.reader(f)
        return "\n".join([", ".join(row) for row in reader])


def _load_json(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
    return json.dumps(data, ensure_ascii=False, indent=2)


def _load_image_ocr(path: Path) -> str:
    img = Image.open(path)
    text = pytesseract.image_to_string(img)
    return (text or "").strip()


def load_path(path: Path) -> LoadedDocument | None:
    ext = path.suffix.lower()
    try:
        if ext == ".pdf":
            return LoadedDocument(str(path), "pdf", _load_pdf(path))
        if ext == ".docx":
            return LoadedDocument(str(path), "docx", _load_docx(path))
        if ext == ".pptx":
            return LoadedDocument(str(path), "pptx", _load_pptx(path))
        if ext in {".xls", ".xlsx"}:
            return LoadedDocument(str(path), "xlsx", _load_xlsx(path))
        if ext in {".txt", ".md"}:
            return LoadedDocument(str(path), "text", _load_txt(path))
        if ext == ".csv":
            return LoadedDocument(str(path), "csv", _load_csv(path))
        if ext == ".json":
            return LoadedDocument(str(path), "json", _load_json(path))
        if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff"}:
            return LoadedDocument(str(path), "image", _load_image_ocr(path))
    except Exception as exc:  # pragma: no cover
        return LoadedDocument(str(path), "error", f"ERROR loading file: {exc}")
    return None


def load_directory(input_dir: Path, allowed_paths: set[str] | None = None) -> List[LoadedDocument]:
    docs: List[LoadedDocument] = []
    for p in input_dir.rglob("*"):
        if not p.is_file():
            continue
        if allowed_paths is not None and str(p) not in allowed_paths:
            continue
        loaded = load_path(p)
        if loaded and loaded.text.strip():
            docs.append(loaded)
    return docs
