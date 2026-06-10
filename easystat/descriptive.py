"""Descriptive statistics: easy_describe(), easy_group_summary()."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from ._core import EasyStatResult
from ._formatting import fmt_p, fv


def easy_describe(
    data: pd.DataFrame,
    vars: list[str] | None = None,
    digits: int = 4,
) -> EasyStatResult:
    """Compute a 21-statistic descriptive summary for numeric variables.

    Parameters
    ----------
    data   : pandas DataFrame
    vars   : column names to summarise (default: all numeric columns)
    digits : decimal places for display
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")

    if vars is None:
        vars = list(data.select_dtypes(include=np.number).columns)
    else:
        missing = [v for v in vars if v not in data.columns]
        if missing:
            raise ValueError(f"Columns not found in data: {missing}")
        vars = [v for v in vars if pd.api.types.is_numeric_dtype(data[v])]

    if not vars:
        raise ValueError("No numeric columns found to describe.")

    STAT_NAMES = [
        "n", "Missing", "Mean", "SD", "SE",
        "95% CI Lower", "95% CI Upper",
        "Median", "IQR", "Min", "Max", "Range",
        "Q1", "Q3", "Skewness", "Kurtosis", "CV (%)",
        "Shapiro-Wilk W", "Shapiro-Wilk p", "Normality",
        "Outliers (IQR)",
    ]

    col_data: dict[str, list[str]] = {}

    for var in vars:
        x = data[var].dropna().values.astype(float)
        n = len(x)
        n_miss = int(data[var].isna().sum())

        mn  = float(np.mean(x))
        sd  = float(np.std(x, ddof=1))  if n > 1 else float("nan")
        se  = sd / math.sqrt(n)          if n > 1 else float("nan")
        ci_lo = mn - 1.96 * se           if n > 1 else float("nan")
        ci_hi = mn + 1.96 * se           if n > 1 else float("nan")
        med = float(np.median(x))
        q1  = float(np.percentile(x, 25))
        q3  = float(np.percentile(x, 75))
        iqr = q3 - q1
        mn_val = float(np.min(x))
        mx_val = float(np.max(x))
        rng    = mx_val - mn_val
        skew   = float(stats.skew(x))      if n > 2 else float("nan")
        kurt   = float(stats.kurtosis(x))  if n > 3 else float("nan")
        cv     = (sd / abs(mn)) * 100      if abs(mn) > 1e-10 else float("nan")

        if 3 <= n <= 5000:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sw_w, sw_p = stats.shapiro(x)
        else:
            sw_w, sw_p = float("nan"), float("nan")

        if not math.isnan(sw_p):
            normality = "Normal" if sw_p >= 0.05 else "Non-normal"
        else:
            normality = "NA"

        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        n_outliers  = int(np.sum((x < lower_fence) | (x > upper_fence)))

        col_data[var] = [
            str(n),
            str(n_miss),
            fv(mn, digits),
            fv(sd, digits),
            fv(se, digits),
            fv(ci_lo, digits),
            fv(ci_hi, digits),
            fv(med, digits),
            fv(iqr, digits),
            fv(mn_val, digits),
            fv(mx_val, digits),
            fv(rng, digits),
            fv(q1, digits),
            fv(q3, digits),
            fv(skew, digits),
            fv(kurt, digits),
            fv(cv, digits),
            fv(sw_w, digits),
            fmt_p(sw_p) if not math.isnan(sw_p) else "NA",
            normality,
            str(n_outliers),
        ]

    table = pd.DataFrame(col_data, index=STAT_NAMES)
    table.index.name = "Statistic"

    # Narrative
    n_obs = len(data)
    narr = [
        f"Descriptive statistics were computed for {len(vars)} numeric "
        f"variable(s) across {n_obs} observation(s)."
    ]
    for var in vars:
        x = data[var].dropna().values.astype(float)
        n = len(x)
        mn = float(np.mean(x))
        sd = float(np.std(x, ddof=1)) if n > 1 else float("nan")
        if 3 <= n <= 5000:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, sw_p = stats.shapiro(x)
            norm_str = (
                "appeared normally distributed (Shapiro-Wilk p >= 0.05)"
                if sw_p >= 0.05
                else "did not appear normally distributed (Shapiro-Wilk p < 0.05)"
            )
        else:
            norm_str = ""
        narr.append(
            f"'{var}': M = {fv(mn, digits)}, SD = {fv(sd, digits)}"
            + (f"; {norm_str}." if norm_str else ".")
        )

    return EasyStatResult(
        title="Descriptive Statistics",
        subtitle=f"Variables: {', '.join(vars)}  |  N = {n_obs}",
        table=table,
        narrative="  ".join(narr),
        raw=None,
    )


def easy_group_summary(
    data: pd.DataFrame,
    var: str,
    group: str,
    digits: int = 4,
) -> EasyStatResult:
    """Stratified descriptive statistics by a grouping factor.

    Parameters
    ----------
    data   : pandas DataFrame
    var    : numeric outcome variable
    group  : categorical grouping column
    digits : decimal places
    """
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame")
    if var not in data.columns:
        raise ValueError(f"Column '{var}' not found in data.")
    if group not in data.columns:
        raise ValueError(f"Column '{group}' not found in data.")
    if not pd.api.types.is_numeric_dtype(data[var]):
        raise TypeError(f"Column '{var}' must be numeric.")

    groups = sorted(data[group].dropna().unique(), key=str)
    rows = []
    for g in groups:
        sub = data.loc[data[group] == g, var].dropna()
        n   = len(sub)
        if n == 0:
            continue
        mn  = float(sub.mean())
        sd  = float(sub.std(ddof=1)) if n > 1 else float("nan")
        se  = sd / math.sqrt(n)       if n > 1 else float("nan")
        med = float(sub.median())
        q1  = float(sub.quantile(0.25))
        q3  = float(sub.quantile(0.75))
        rows.append({
            "Group":  str(g),
            "n":      n,
            "Mean":   fv(mn, digits),
            "SD":     fv(sd, digits),
            "SE":     fv(se, digits),
            "Median": fv(med, digits),
            "IQR":    fv(q3 - q1, digits),
            "Min":    fv(float(sub.min()), digits),
            "Max":    fv(float(sub.max()), digits),
        })

    table = pd.DataFrame(rows).set_index("Group")
    n_total = table["n"].sum()

    narr = (
        f"Stratified descriptive statistics for '{var}' across "
        f"{len(groups)} group(s) (total N = {n_total}).  "
        + "  ".join(
            f"'{r.name}': M = {r['Mean']}, SD = {r['SD']} (n = {r['n']})."
            for _, r in table.iterrows()
        )
    )

    return EasyStatResult(
        title="Grouped Descriptive Statistics",
        subtitle=f"Variable: {var}  |  Group: {group}  |  N = {n_total}",
        table=table,
        narrative=narr,
        raw=None,
    )
