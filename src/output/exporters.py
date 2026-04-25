from pathlib import Path
import json
from typing import Iterable

import pandas as pd
from docx import Document as DocxDocument
from docx.shared import Pt, RGBColor
from openpyxl.styles import Alignment, Font, PatternFill
from pptx import Presentation
from pptx.dml.color import RGBColor as PptRGBColor

from src.output.theme import CorporateTheme


def _hex_to_rgb(hex_color: str):
    s = hex_color.lstrip("#")
    return tuple(int(s[i : i + 2], 16) for i in (0, 2, 4))


def export_docx(output_path: Path, title: str, paragraphs: Iterable[str], theme: CorporateTheme):
    doc = DocxDocument()
    heading = doc.add_heading(title, level=1)
    for run in heading.runs:
        r, g, b = _hex_to_rgb(theme.primary_color_hex)
        run.font.color.rgb = RGBColor(r, g, b)
        run.font.size = Pt(20)
    for p in paragraphs:
        par = doc.add_paragraph(p)
        for run in par.runs:
            r, g, b = _hex_to_rgb(theme.text_dark_hex)
            run.font.color.rgb = RGBColor(r, g, b)
            run.font.size = Pt(11)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))


def export_docx_translated_pages(
    output_path: Path,
    title: str,
    translated_pages: list[tuple[int, str, str]],
    theme: CorporateTheme,
    source_path: str,
    target_lang: str,
):
    doc = DocxDocument()
    heading = doc.add_heading(title, level=1)
    for run in heading.runs:
        r, g, b = _hex_to_rgb(theme.primary_color_hex)
        run.font.color.rgb = RGBColor(r, g, b)
        run.font.size = Pt(20)

    subtitle = doc.add_paragraph(f"Fuente: {source_path} | Idioma destino: {target_lang}")
    for run in subtitle.runs:
        r, g, b = _hex_to_rgb(theme.text_dark_hex)
        run.font.color.rgb = RGBColor(r, g, b)
        run.font.size = Pt(10)

    for page_num, original, translated in translated_pages:
        page_title = doc.add_heading(f"Pagina {page_num}", level=2)
        for run in page_title.runs:
            r, g, b = _hex_to_rgb(theme.primary_color_hex)
            run.font.color.rgb = RGBColor(r, g, b)
            run.font.size = Pt(14)

        label_o = doc.add_paragraph("Texto original")
        for run in label_o.runs:
            run.bold = True
            r, g, b = _hex_to_rgb(theme.text_dark_hex)
            run.font.color.rgb = RGBColor(r, g, b)
            run.font.size = Pt(10)
        for block in [p.strip() for p in original.split("\n") if p.strip()]:
            doc.add_paragraph(block)

        label_t = doc.add_paragraph(f"Traduccion ({target_lang})")
        for run in label_t.runs:
            run.bold = True
            r, g, b = _hex_to_rgb(theme.text_dark_hex)
            run.font.color.rgb = RGBColor(r, g, b)
            run.font.size = Pt(10)
        for block in [p.strip() for p in translated.split("\n") if p.strip()]:
            par = doc.add_paragraph(block)
            for run in par.runs:
                r, g, b = _hex_to_rgb(theme.text_dark_hex)
                run.font.color.rgb = RGBColor(r, g, b)
                run.font.size = Pt(11)

        doc.add_page_break()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))


def export_pptx(output_path: Path, title: str, bullets: Iterable[str], theme: CorporateTheme):
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = title
    body = slide.placeholders[1].text_frame
    body.clear()
    for b in bullets:
        p = body.add_paragraph()
        p.text = b
        p.level = 0
    # Apply corporate title color
    title_shape = slide.shapes.title
    if title_shape and title_shape.text_frame and title_shape.text_frame.paragraphs:
        run = title_shape.text_frame.paragraphs[0].runs[0]
        r, g, bl = _hex_to_rgb(theme.primary_color_hex)
        run.font.color.rgb = PptRGBColor(r, g, bl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))


def export_xlsx(output_path: Path, rows: list[dict]):
    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="summary", index=False)
        ws = writer.book["summary"]
        header_fill = PatternFill(start_color="4B3F99", end_color="4B3F99", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        for col in ws.columns:
            max_len = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(12, max_len + 2), 50)


def export_canva_text(output_path: Path, title: str, blocks: Iterable[str]):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    for i, block in enumerate(blocks, start=1):
        lines.append(f"## Slide {i}")
        lines.append(block.strip())
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def export_canva_json(output_path: Path, title: str, blocks: Iterable[str]):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pages = []
    for i, block in enumerate(blocks, start=1):
        pages.append(
            {
                "page": i,
                "title": f"Slide {i}",
                "body": block.strip(),
            }
        )
    payload = {"document_title": title, "pages": pages}
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
