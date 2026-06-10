"""Word document export for EasyStatResult objects."""
from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._core import EasyStatResult


def _export_to_word(result: "EasyStatResult", filename: str) -> None:
    """Write an EasyStatResult to a nicely formatted .docx file."""
    try:
        from docx import Document
        from docx.shared import Pt, RGBColor, Inches
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml.ns import qn
        from docx.oxml import OxmlElement
    except ImportError as e:
        raise ImportError(
            "python-docx is required for Word export.  "
            "Install it with:  pip install python-docx"
        ) from e

    doc = Document()

    # Page margins (2 cm)
    for section in doc.sections:
        section.top_margin    = Inches(0.9)
        section.bottom_margin = Inches(0.9)
        section.left_margin   = Inches(1.0)
        section.right_margin  = Inches(1.0)

    # ── Title ─────────────────────────────────────────────────────────────────
    h = doc.add_heading(result.title, level=1)
    h.runs[0].font.color.rgb = RGBColor(0x15, 0x58, 0xD6)

    if result.subtitle:
        sub = doc.add_paragraph(result.subtitle)
        sub.runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)
        sub.runs[0].font.size = Pt(10)

    doc.add_paragraph()

    # ── Primary table ─────────────────────────────────────────────────────────
    if result.table is not None and not result.table.empty:
        _add_df_table(doc, result.table, include_index=True)
        doc.add_paragraph()

    # ── Extra tables ──────────────────────────────────────────────────────────
    for label, df in result.extra_tables:
        lbl_para = doc.add_heading(label, level=3)
        lbl_para.runs[0].font.color.rgb = RGBColor(0x33, 0x33, 0x33)
        _add_df_table(doc, df, include_index=True)
        doc.add_paragraph()

    # ── Narrative ─────────────────────────────────────────────────────────────
    if result.narrative:
        doc.add_heading("Interpretation", level=3)
        narr_para = doc.add_paragraph(result.narrative)
        narr_para.runs[0].font.italic = True
        narr_para.runs[0].font.size   = Pt(10)

    doc.save(filename)


def _add_df_table(doc, df, include_index: bool = True):
    from docx.shared import Pt, RGBColor
    from docx.oxml.ns import qn

    has_named_index = (
        bool(df.index.name)
        or not _is_range_index(df)
    )

    n_cols = len(df.columns) + (1 if (include_index and has_named_index) else 0)
    n_rows = len(df) + 1  # +1 for header

    table = doc.add_table(rows=n_rows, cols=n_cols)
    table.style = "Table Grid"

    # Header row
    hdr = table.rows[0].cells
    col_offset = 0
    if include_index and has_named_index:
        _cell_text(hdr[0], str(df.index.name or ""), bold=True, header=True)
        col_offset = 1
    for j, col in enumerate(df.columns):
        _cell_text(hdr[j + col_offset], str(col), bold=True, header=True)

    # Data rows
    for i, (idx, row) in enumerate(df.iterrows()):
        cells = table.rows[i + 1].cells
        if include_index and has_named_index:
            _cell_text(cells[0], str(idx), bold=True)
            for j, v in enumerate(row.values):
                _cell_text(cells[j + 1], str(v))
        else:
            for j, v in enumerate(row.values):
                _cell_text(cells[j], str(v))


def _cell_text(cell, text: str, bold: bool = False, header: bool = False):
    from docx.shared import Pt, RGBColor

    para = cell.paragraphs[0]
    run  = para.add_run(text)
    run.bold = bold
    run.font.size = Pt(9)
    if header:
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        # Set cell background
        _set_cell_bg(cell, "1558D6")


def _set_cell_bg(cell, hex_color: str):
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    tc_pr = cell._tc.get_or_add_tcPr()
    shd   = OxmlElement("w:shd")
    shd.set(qn("w:val"),   "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"),  hex_color)
    tc_pr.append(shd)


def _is_range_index(df) -> bool:
    import pandas as pd
    return isinstance(df.index, pd.RangeIndex)


def export_to_word(result: "EasyStatResult", filename: str = "easystat_results.docx"):
    """Public wrapper — export an EasyStatResult to a Word document.

    Parameters
    ----------
    result   : EasyStatResult returned by any easystat function
    filename : output path (default 'easystat_results.docx')
    """
    _export_to_word(result, filename)
    print(f"Exported → '{filename}'")
