"""Finalize Node — DOCX export using python-docx."""

from __future__ import annotations

import os

from docx import Document as DocxDocument
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from src.state import DeviationDataState, PhaseStatus

# Piramal brand colors
NAVY = RGBColor(0x24, 0x37, 0x46)
DEEP_BLUE = RGBColor(0x16, 0x4E, 0x78)
ORANGE = RGBColor(0xFA, 0x46, 0x16)


def _set_cell_shading(cell, color_hex: str):
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), color_hex)
    shading.set(qn("w:val"), "clear")
    cell._tc.get_or_add_tcPr().append(shading)


def _add_heading(doc, text: str, level: int = 1):
    heading = doc.add_heading(text, level=level)
    for run in heading.runs:
        run.font.color.rgb = NAVY if level == 1 else DEEP_BLUE
        run.font.name = "Arial"
    return heading


def _add_body_text(doc, text: str):
    if not text or text == "N/A":
        doc.add_paragraph("N/A")
        return
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if " | " in line:
            for part in line.split(" | "):
                p = doc.add_paragraph(part.strip())
                for run in p.runs:
                    run.font.name = "Arial"
                    run.font.size = Pt(11)
        else:
            p = doc.add_paragraph(line)
            for run in p.runs:
                run.font.name = "Arial"
                run.font.size = Pt(11)


def generate_deviation_docx(state: dict, output_path: str) -> str:
    doc = DocxDocument()

    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    style = doc.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(11)

    # Title
    title = doc.add_heading("GMP Deviation Investigation Report", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in title.runs:
        run.font.color.rgb = NAVY
        run.font.name = "Arial"

    accent = doc.add_paragraph()
    accent.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = accent.add_run("━" * 60)
    run.font.color.rgb = ORANGE
    run.font.size = Pt(8)

    doc.add_paragraph()

    # Details table
    _add_heading(doc, "Deviation Details", level=1)
    rows = [
        ("Deviation Type", state.get("deviation_type", "N/A")),
        ("Product", state.get("product", "N/A")),
        ("Batch Number", state.get("batch_number", "N/A")),
        ("Site", state.get("site", "N/A")),
        ("Area", state.get("area", "N/A")),
        ("Process Step", state.get("process_step", "N/A")),
    ]
    table = doc.add_table(rows=len(rows), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for i, (label, value) in enumerate(rows):
        cell_label = table.cell(i, 0)
        cell_label.text = ""
        r = cell_label.paragraphs[0].add_run(label)
        r.bold = True
        r.font.name = "Arial"
        r.font.size = Pt(11)
        _set_cell_shading(cell_label, "D5E8F0")
        cell_value = table.cell(i, 1)
        cell_value.text = ""
        r = cell_value.paragraphs[0].add_run(value or "N/A")
        r.font.name = "Arial"
        r.font.size = Pt(11)
    for row in table.rows:
        row.cells[0].width = Inches(2.0)
        row.cells[1].width = Inches(4.5)

    doc.add_paragraph()

    # Event
    _add_heading(doc, "Event Description", level=1)
    _add_body_text(doc, state.get("event_description", "N/A"))
    _add_heading(doc, "Event Details", level=2)
    _add_body_text(doc, state.get("event_details", "N/A"))
    doc.add_paragraph()

    # Report content
    full_draft = state.get("full_draft")
    if full_draft and full_draft != "Not assembled.":
        _add_heading(doc, "Investigation Report", level=1)
        _add_body_text(doc, full_draft)
    else:
        _add_heading(doc, "Root Cause Analysis", level=1)
        _add_body_text(doc, state.get("rca_draft", "Not drafted."))
        doc.add_paragraph()
        _add_heading(doc, "Impact Assessment", level=1)
        _add_body_text(doc, state.get("impact_draft", "Not drafted."))
        doc.add_paragraph()
        _add_heading(doc, "Corrective and Preventive Actions", level=1)
        _add_body_text(doc, state.get("capa_draft", "Not drafted."))

    # References
    retrieved = state.get("retrieved_documents", [])
    pr_ids = sorted(set(d.get("pr_id", "") for d in retrieved if d.get("pr_id")))
    if pr_ids:
        doc.add_paragraph()
        _add_heading(doc, "References", level=1)
        _add_body_text(doc, "Historical deviations referenced: " + ", ".join(f"PR-{pr}" for pr in pr_ids))

    # Signature block
    doc.add_paragraph()
    _add_heading(doc, "Approvals", level=1)
    sig_table = doc.add_table(rows=4, cols=3)
    sig_table.style = "Table Grid"
    sig_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, header in enumerate(["Role", "Signature", "Date"]):
        cell = sig_table.cell(0, j)
        cell.text = ""
        r = cell.paragraphs[0].add_run(header)
        r.bold = True
        r.font.name = "Arial"
        r.font.size = Pt(10)
        _set_cell_shading(cell, "D5E8F0")
    for i, role in enumerate(["Investigator", "QA Reviewer", "Site Quality Head"]):
        cell = sig_table.cell(i + 1, 0)
        cell.text = ""
        r = cell.paragraphs[0].add_run(role)
        r.font.name = "Arial"
        r.font.size = Pt(10)
        for j in [1, 2]:
            sig_table.cell(i + 1, j).text = ""

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    doc.save(output_path)
    return output_path


def finalize_node(state: DeviationDataState, config: RunnableConfig) -> dict:
    output_path = os.path.join(os.getcwd(), f"deviation_report_{state.get('batch_number', 'unknown')}.docx")

    try:
        generated_path = generate_deviation_docx(state, output_path)
        message = f"Deviation report finalized and exported to: {generated_path}"
    except Exception as e:
        message = f"Report approved but DOCX export failed: {e}"

    return {
        "current_phase": PhaseStatus.FINALIZE,
        "approved": True,
        "messages": [AIMessage(content=message)],
    }
