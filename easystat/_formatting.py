"""Formatting utilities: p-values, effect sizes, numeric output."""
from __future__ import annotations
import math


# ── P-value ───────────────────────────────────────────────────────────────────

def fmt_p(p: float, digits: int = 4) -> str:
    """Format a p-value in 0-1 range to `digits` decimal places.
    Values smaller than 10^(-digits) are shown as '< 0.0001'."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "NA"
    threshold = 10 ** (-digits)
    if p < threshold:
        return f"< {threshold:.{digits}f}"
    return f"{p:.{digits}f}"


def sig_stars(p: float) -> str:
    """Return APA-style significance stars."""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def sig_label(p: float) -> str:
    """Plain-language significance word for narratives."""
    return "statistically significant" if p < 0.05 else "not statistically significant"


# ── Effect sizes ──────────────────────────────────────────────────────────────

def cohend_label(d: float) -> str:
    a = abs(d)
    if a < 0.20:
        return "negligible"
    if a < 0.50:
        return "small"
    if a < 0.80:
        return "medium"
    return "large"


def etasq_label(eta2: float) -> str:
    if eta2 < 0.01:
        return "negligible"
    if eta2 < 0.06:
        return "small"
    if eta2 < 0.14:
        return "medium"
    return "large"


def cramersv_label(v: float) -> str:
    if v < 0.10:
        return "negligible"
    if v < 0.30:
        return "small"
    if v < 0.50:
        return "medium"
    return "large"


def r_label(r: float) -> str:
    a = abs(r)
    if a < 0.10:
        return "negligible"
    if a < 0.30:
        return "small"
    if a < 0.50:
        return "medium"
    return "large"


def r2_label(r2: float) -> str:
    if r2 < 0.02:
        return "negligible"
    if r2 < 0.13:
        return "small"
    if r2 < 0.26:
        return "medium"
    return "large"


# ── General number formatting ─────────────────────────────────────────────────

def fv(x, digits: int = 4) -> str:
    """Format a float; returns 'NA' for None/NaN."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    return f"{x:.{digits}f}"
