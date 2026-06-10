"""Correlation analysis: easy_correlation()."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations

from ._core import EasyStatResult
from ._formatting import fmt_p, fv, sig_stars, sig_label, r_label


def easy_correlation(
    data: pd.DataFrame,
    vars: list[str] | None = None,
    method: str = "pearson",
    conf_level: float = 0.95,
    digits: int = 4,
) -> EasyStatResult:
    """Pairwise correlations with p-values and confidence intervals.

    Parameters
    ----------
    data       : pandas DataFrame
    vars       : numeric column names to correlate (default: all numeric)
    method     : 'pearson' | 'spearman' | 'kendall'
    conf_level : confidence level for Pearson CIs (Fisher z-transformation)
    digits     : decimal places
    """
    method = method.lower()
    if method not in ("pearson", "spearman", "kendall"):
        raise ValueError("method must be 'pearson', 'spearman', or 'kendall'.")

    if vars is None:
        vars = list(data.select_dtypes(include=np.number).columns)
    else:
        missing = [v for v in vars if v not in data.columns]
        if missing:
            raise ValueError(f"Columns not found: {missing}")

    if len(vars) < 2:
        raise ValueError("At least 2 variables required for correlation.")

    # ── Pairwise table ────────────────────────────────────────────────────────
    pairs = list(combinations(vars, 2))
    rows  = []
    alpha = 1 - conf_level

    for v1, v2 in pairs:
        xy = data[[v1, v2]].dropna()
        n  = len(xy)
        if n < 3:
            rows.append(_na_row(v1, v2, n, conf_level, digits))
            continue

        x, y = xy[v1].values, xy[v2].values

        if method == "pearson":
            r, p = stats.pearsonr(x, y)
            # Fisher z CI
            if n > 3:
                z_r   = math.atanh(r)
                se_z  = 1 / math.sqrt(n - 3)
                z_crit = stats.norm.ppf(1 - alpha / 2)
                ci_lo = math.tanh(z_r - z_crit * se_z)
                ci_hi = math.tanh(z_r + z_crit * se_z)
            else:
                ci_lo = ci_hi = float("nan")
        elif method == "spearman":
            r, p = stats.spearmanr(x, y)
            ci_lo = ci_hi = float("nan")
        else:  # kendall
            r, p = stats.kendalltau(x, y)
            ci_lo = ci_hi = float("nan")

        r = float(r)
        p = float(p)
        rows.append({
            "Variable 1":   v1,
            "Variable 2":   v2,
            "n":            str(n),
            "r":            fv(r, digits),
            "p-value":      fmt_p(p),
            "Sig":          sig_stars(p),
            f"{int(conf_level*100)}% CI Lower": fv(ci_lo, digits) if method == "pearson" else "—",
            f"{int(conf_level*100)}% CI Upper": fv(ci_hi, digits) if method == "pearson" else "—",
            "Effect Size":  r_label(r),
        })

    pair_df = pd.DataFrame(rows)
    pair_df.index = range(1, len(pair_df) + 1)

    # ── Correlation matrix ────────────────────────────────────────────────────
    clean = data[vars].dropna()
    if method == "pearson":
        corr_mat = clean.corr(method="pearson")
    elif method == "spearman":
        corr_mat = clean.corr(method="spearman")
    else:
        corr_mat = clean.corr(method="kendall")

    corr_display = corr_mat.round(digits)

    # P-value matrix
    p_mat = pd.DataFrame(index=vars, columns=vars, dtype=float)
    for v1, v2 in combinations(vars, 2):
        xy = data[[v1, v2]].dropna()
        if len(xy) < 3:
            p_mat.loc[v1, v2] = float("nan")
            p_mat.loc[v2, v1] = float("nan")
        else:
            x_a, y_a = xy[v1].values, xy[v2].values
            if method == "pearson":
                _, p = stats.pearsonr(x_a, y_a)
            elif method == "spearman":
                _, p = stats.spearmanr(x_a, y_a)
            else:
                _, p = stats.kendalltau(x_a, y_a)
            p_mat.loc[v1, v2] = float(p)
            p_mat.loc[v2, v1] = float(p)
    for v in vars:
        p_mat.loc[v, v] = float("nan")

    p_display = p_mat.map(
        lambda v: fmt_p(v) if not (isinstance(v, float) and math.isnan(v)) else "—"
    )

    # ── Narrative ─────────────────────────────────────────────────────────────
    method_names = {"pearson": "Pearson", "spearman": "Spearman", "kendall": "Kendall's τ"}
    sig_pairs = [
        f"{r['Variable 1']}–{r['Variable 2']}"
        for _, r in pair_df.iterrows()
        if r["Sig"] in ("*", "**", "***")
    ]

    narr = (
        f"{method_names[method]} correlations were computed for {len(vars)} variable(s) "
        f"({', '.join(vars)}).  "
    )
    if sig_pairs:
        narr += (
            f"{len(sig_pairs)} significant pair(s) were identified: {'; '.join(sig_pairs)}.  "
        )
    else:
        narr += "No statistically significant correlations were found.  "

    if method == "pearson":
        narr += f"{int(conf_level*100)}% confidence intervals were computed using the Fisher z-transformation."
    else:
        narr += f"Confidence intervals are not provided for {method_names[method]} correlations."

    return EasyStatResult(
        title=f"{method_names[method]} Correlation Analysis",
        subtitle=f"Variables: {', '.join(vars)}  |  Method: {method_names[method]}",
        table=pair_df,
        narrative=narr,
        raw=corr_mat,
        extra_tables=[
            ("Correlation Matrix", corr_display),
            ("p-value Matrix", p_display),
        ],
    )


def _na_row(v1: str, v2: str, n: int, conf_level: float, digits: int) -> dict:
    ci_col = f"{int(conf_level*100)}% CI"
    return {
        "Variable 1": v1, "Variable 2": v2, "n": str(n),
        "r": "NA", "p-value": "NA", "Sig": "NA",
        f"{int(conf_level*100)}% CI Lower": "NA",
        f"{int(conf_level*100)}% CI Upper": "NA",
        "Effect Size": "NA",
    }
