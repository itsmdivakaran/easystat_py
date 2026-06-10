"""EasyStatResult container and Rich / plain-text / HTML renderers."""
from __future__ import annotations

import io
import textwrap
from typing import Any, Optional

import pandas as pd


# ── Environment detection ─────────────────────────────────────────────────────

def _in_jupyter() -> bool:
    try:
        from IPython import get_ipython  # type: ignore
        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ == "ZMQInteractiveShell"
    except (ImportError, NameError):
        return False


# ── Result container ──────────────────────────────────────────────────────────

class EasyStatResult:
    """Holds every output produced by a single easystat call.

    Attributes
    ----------
    title        : bold heading shown in all output modes
    subtitle     : secondary line (variable names, sample sizes, etc.)
    table        : primary results DataFrame
    narrative    : plain-language interpretation string
    raw          : original scipy / statsmodels model object
    extra_tables : list of (label, DataFrame) for secondary tables
    """

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        table: Optional[pd.DataFrame] = None,
        narrative: str = "",
        raw: Any = None,
        extra_tables: Optional[list] = None,
    ):
        self.title = title
        self.subtitle = subtitle
        self.table = table
        self.narrative = narrative
        self.raw = raw
        self.extra_tables = extra_tables or []

    # ── Auto-display in Jupyter (HTML) or terminal (Rich) ─────────────────────

    def __repr__(self) -> str:
        try:
            from rich.console import Console
            buf = io.StringIO()
            c = Console(file=buf, width=82, highlight=False,
                        markup=True, force_terminal=False,
                        legacy_windows=False)
            _render_rich(c, self)
            return buf.getvalue()
        except ImportError:
            return _render_plain(self)

    def _repr_html_(self) -> str:
        return _render_html(self)

    def show(self):
        """Force console display (Rich if available, otherwise plain text)."""
        try:
            from rich.console import Console
            c = Console(width=82, highlight=False, markup=True,
                        legacy_windows=False)
            _render_rich(c, self)
        except ImportError:
            print(_render_plain(self))

    def export_to_word(self, filename: str = "easystat_results.docx"):
        """Write results to a Word (.docx) file."""
        from .export import _export_to_word
        _export_to_word(self, filename)
        print(f"Exported → '{filename}'")


# ── Rich renderer ─────────────────────────────────────────────────────────────

def _render_rich(console, result: EasyStatResult) -> None:
    from rich.table import Table
    from rich import box

    console.print()
    console.rule(f"[bold cyan]{result.title}[/bold cyan]")
    if result.subtitle:
        console.print(f"  [dim]{result.subtitle}[/dim]")
    console.print()

    if result.table is not None and not result.table.empty:
        console.print(_df_to_rich(result.table))

    for label, df in result.extra_tables:
        console.print(f"\n  [bold yellow]{label}[/bold yellow]")
        console.print(_df_to_rich(df))

    if result.narrative:
        wrapped = textwrap.fill(result.narrative, width=76)
        console.print(f"\n  [italic]{wrapped}[/italic]")

    console.rule()
    console.print()


def _df_to_rich(df: pd.DataFrame):
    from rich.table import Table
    from rich import box

    t = Table(box=box.SIMPLE_HEAD, show_header=True,
              header_style="bold white", padding=(0, 1))

    has_named_index = (
        bool(df.index.name)
        or not isinstance(df.index, pd.RangeIndex)
    )

    if has_named_index:
        t.add_column(str(df.index.name or ""), style="bold", no_wrap=True)

    for col in df.columns:
        numeric = pd.api.types.is_numeric_dtype(df[col])
        t.add_column(str(col), justify="right" if numeric else "left")

    for idx, row in df.iterrows():
        cells = [str(v) for v in row.values]
        if has_named_index:
            t.add_row(str(idx), *cells)
        else:
            t.add_row(*cells)

    return t


# ── Plain-text renderer (fallback) ────────────────────────────────────────────

def _render_plain(result: EasyStatResult) -> str:
    try:
        from tabulate import tabulate

        SEP = "─" * 72
        lines = ["", SEP, f"  {result.title}"]
        if result.subtitle:
            lines.append(f"  {result.subtitle}")
        lines += [SEP, ""]

        if result.table is not None and not result.table.empty:
            lines.append(
                tabulate(result.table, headers="keys",
                         tablefmt="simple", showindex=True)
            )

        for label, df in result.extra_tables:
            lines += ["", f"  {label}", ""]
            lines.append(
                tabulate(df, headers="keys",
                         tablefmt="simple", showindex=True)
            )

        if result.narrative:
            lines.append("")
            for line in textwrap.wrap(result.narrative, width=70):
                lines.append(f"  {line}")

        lines += ["", SEP, ""]
        return "\n".join(lines)

    except ImportError:
        parts = [result.title]
        if result.subtitle:
            parts.append(result.subtitle)
        if result.table is not None:
            parts.append(result.table.to_string())
        if result.narrative:
            parts.append(result.narrative)
        return "\n".join(parts)


# ── HTML renderer (Jupyter) ───────────────────────────────────────────────────

_CSS = """
<style>
.es-box{font-family:Arial,sans-serif;font-size:14px;max-width:780px;
        border:1px solid #ddd;border-radius:8px;padding:18px 22px;margin:10px 0}
.es-title{font-size:17px;font-weight:700;color:#1558d6;
          border-bottom:2px solid #1558d6;padding-bottom:5px;margin-bottom:6px}
.es-sub{color:#666;font-size:13px;margin-bottom:14px}
.es-tbl{border-collapse:collapse;width:100%;margin-bottom:14px;font-size:13px}
.es-tbl th{background:#1558d6;color:#fff;padding:7px 12px;text-align:left;
           white-space:nowrap}
.es-tbl td{padding:5px 12px;border-bottom:1px solid #eee;vertical-align:top}
.es-tbl tr:nth-child(even) td{background:#f5f8ff}
.es-tbl tr:hover td{background:#e8f0fe}
.es-tbl td:first-child{font-weight:600;color:#333;white-space:nowrap}
.es-extra-lbl{font-weight:700;color:#444;margin:14px 0 5px}
.es-narr{background:#f0f5ff;border-left:4px solid #1558d6;
         padding:10px 16px;font-style:italic;color:#333;
         border-radius:0 6px 6px 0;margin-top:14px;line-height:1.6}
</style>
"""


def _df_to_html_table(df: pd.DataFrame) -> str:
    has_named_index = (
        bool(df.index.name)
        or not isinstance(df.index, pd.RangeIndex)
    )

    idx_header = f"<th>{df.index.name or ''}</th>" if has_named_index else ""
    col_headers = "".join(f"<th>{c}</th>" for c in df.columns)
    thead = f"<thead><tr>{idx_header}{col_headers}</tr></thead>"

    rows = []
    for idx, row in df.iterrows():
        idx_cell = f"<td>{idx}</td>" if has_named_index else ""
        cells = "".join(f"<td>{v}</td>" for v in row.values)
        rows.append(f"<tr>{idx_cell}{cells}</tr>")

    tbody = "<tbody>" + "".join(rows) + "</tbody>"
    return f'<table class="es-tbl">{thead}{tbody}</table>'


def _render_html(result: EasyStatResult) -> str:
    parts = [_CSS, '<div class="es-box">',
             f'<div class="es-title">{result.title}</div>']

    if result.subtitle:
        parts.append(f'<div class="es-sub">{result.subtitle}</div>')

    if result.table is not None and not result.table.empty:
        parts.append(_df_to_html_table(result.table))

    for label, df in result.extra_tables:
        parts.append(f'<div class="es-extra-lbl">{label}</div>')
        parts.append(_df_to_html_table(df))

    if result.narrative:
        parts.append(f'<div class="es-narr">{result.narrative}</div>')

    parts.append("</div>")
    return "".join(parts)
