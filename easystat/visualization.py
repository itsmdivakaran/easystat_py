"""Visualization functions for EasyStat.

All functions return a matplotlib Figure and call plt.show() automatically
when not in a headless environment.

Functions
---------
theme_easystat()          – apply the EasyStat plot theme globally
easy_histogram()          – histogram with optional KDE
easy_boxplot()            – box-and-whisker plot
easy_scatter()            – scatter plot with optional regression line
easy_barplot()            – bar chart with error bars (mean ± SE)
easy_qqplot()             – Q-Q normal probability plot
easy_density()            – kernel density plot
easy_correlation_heatmap() – annotated correlation heatmap
easy_regression_diagnostics() – 4-panel regression diagnostics
easy_odds_ratio_plot()    – forest plot for logistic regression odds ratios
easy_autoplot()           – smart dispatch based on data type
"""
from __future__ import annotations

from typing import Optional
import numpy as np
import pandas as pd
from scipy import stats


# ── Palette ───────────────────────────────────────────────────────────────────

_PALETTE = [
    "#1558d6", "#e34234", "#2daa4f", "#f5a623",
    "#9b59b6", "#17becf", "#8c564b", "#e377c2",
]


# ── Theme ─────────────────────────────────────────────────────────────────────

def theme_easystat():
    """Apply a clean, publication-ready EasyStat theme to all future plots."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor":    "white",
        "axes.facecolor":      "white",
        "axes.edgecolor":      "#cccccc",
        "axes.linewidth":      0.8,
        "axes.grid":           True,
        "grid.color":          "#eeeeee",
        "grid.linewidth":      0.6,
        "axes.spines.top":     False,
        "axes.spines.right":   False,
        "font.family":         "sans-serif",
        "font.size":           11,
        "axes.titlesize":      13,
        "axes.titleweight":    "bold",
        "axes.labelsize":      11,
        "xtick.labelsize":     9,
        "ytick.labelsize":     9,
        "legend.fontsize":     9,
        "legend.framealpha":   0.9,
        "figure.dpi":          100,
        "savefig.dpi":         150,
        "savefig.bbox":        "tight",
    })


def _apply_theme(ax, title: str = "", xlabel: str = "", ylabel: str = ""):
    """Apply minimal EasyStat styling to an Axes object."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.grid(True, color="#eeeeee", linewidth=0.6, zorder=0)
    if title:
        ax.set_title(title, fontweight="bold", fontsize=13, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11)


def _show_fig(fig):
    import matplotlib.pyplot as plt
    plt.tight_layout()
    try:
        from IPython import get_ipython
        shell = get_ipython()
        if shell and shell.__class__.__name__ == "ZMQInteractiveShell":
            return fig  # Jupyter auto-displays
    except (ImportError, NameError):
        pass
    plt.show()
    return fig


# ── Histogram ─────────────────────────────────────────────────────────────────

def easy_histogram(
    data: pd.DataFrame,
    var: str,
    group: Optional[str] = None,
    bins: int | str = "auto",
    kde: bool = True,
    title: Optional[str] = None,
    save_as: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """Histogram with optional KDE overlay.

    Parameters
    ----------
    data    : DataFrame
    var     : numeric column to plot
    group   : optional grouping column for overlapping histograms
    bins    : number of bins or 'auto'
    kde     : overlay kernel density estimate
    title   : plot title (auto-generated if None)
    save_as : file path to save the figure (optional)
    """
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    fig, ax = plt.subplots(figsize=(7, 4.5))
    title = title or f"Distribution of {var}"

    if group is not None:
        groups = sorted(data[group].dropna().unique(), key=str)
        for i, g in enumerate(groups):
            vals = data.loc[data[group] == g, var].dropna().values
            ax.hist(vals, bins=bins, alpha=0.55, color=_PALETTE[i % len(_PALETTE)],
                    edgecolor="white", label=str(g), density=kde)
            if kde and len(vals) > 2:
                xs = np.linspace(vals.min(), vals.max(), 300)
                ax.plot(xs, gaussian_kde(vals)(xs), color=_PALETTE[i % len(_PALETTE)],
                        linewidth=2)
        ax.legend()
    else:
        vals = data[var].dropna().values
        ax.hist(vals, bins=bins, color=_PALETTE[0], edgecolor="white",
                alpha=0.8, density=kde)
        if kde and len(vals) > 2:
            xs = np.linspace(vals.min(), vals.max(), 300)
            ax.plot(xs, gaussian_kde(vals)(xs), color=_PALETTE[1], linewidth=2)

    _apply_theme(ax, title=title, xlabel=var, ylabel="Density" if kde else "Frequency")
    if save_as:
        fig.savefig(save_as)
    return _show_fig(fig)


# ── Boxplot ───────────────────────────────────────────────────────────────────

def easy_boxplot(
    data: pd.DataFrame,
    var: str,
    group: Optional[str] = None,
    notch: bool = False,
    show_points: bool = True,
    title: Optional[str] = None,
    save_as: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """Box-and-whisker plot, optionally grouped.

    Parameters
    ----------
    data        : DataFrame
    var         : numeric variable
    group       : grouping column
    notch       : show confidence notch
    show_points : overlay individual data points (jitter)
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    title = title or f"Boxplot of {var}" + (f" by {group}" if group else "")

    if group is not None:
        groups  = sorted(data[group].dropna().unique(), key=str)
        box_data = [data.loc[data[group] == g, var].dropna().values for g in groups]
        bp = ax.boxplot(box_data, labels=[str(g) for g in groups],
                        notch=notch, patch_artist=True, widths=0.5)
        for patch, color in zip(bp["boxes"], _PALETTE):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        if show_points:
            for i, (vals, color) in enumerate(zip(box_data, _PALETTE)):
                jitter = np.random.uniform(-0.15, 0.15, size=len(vals))
                ax.scatter(np.full(len(vals), i + 1) + jitter, vals,
                           alpha=0.35, s=18, color=color, zorder=3)
        ax.set_xlabel(str(group))
    else:
        vals = data[var].dropna().values
        bp = ax.boxplot([vals], labels=[var], notch=notch,
                        patch_artist=True, widths=0.4)
        bp["boxes"][0].set_facecolor(_PALETTE[0])
        bp["boxes"][0].set_alpha(0.7)
        if show_points:
            jitter = np.random.uniform(-0.12, 0.12, size=len(vals))
            ax.scatter(np.ones(len(vals)) + jitter, vals,
                       alpha=0.35, s=18, color=_PALETTE[0], zorder=3)

    _apply_theme(ax, title=title, ylabel=var)
    if save_as:
        fig.savefig(save_as)
    return _show_fig(fig)


# ── Scatter ───────────────────────────────────────────────────────────────────

def easy_scatter(
    data: pd.DataFrame,
    x: str,
    y: str,
    group: Optional[str] = None,
    regression_line: bool = True,
    title: Optional[str] = None,
    save_as: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """Scatter plot with optional regression line.

    Parameters
    ----------
    data            : DataFrame
    x, y            : numeric columns for axes
    group           : optional grouping column (separate colours per group)
    regression_line : overlay OLS regression line (overall, or per group)
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    title = title or f"{y} vs {x}"

    def _reg_line(xv, yv, color):
        if len(xv) > 1:
            m, b, *_ = stats.linregress(xv, yv)
            xs = np.linspace(xv.min(), xv.max(), 200)
            ax.plot(xs, m * xs + b, color=color, linewidth=1.8, linestyle="--", alpha=0.8)

    if group is not None:
        groups = sorted(data[group].dropna().unique(), key=str)
        for i, g in enumerate(groups):
            sub = data.loc[data[group] == g, [x, y]].dropna()
            xv, yv = sub[x].values, sub[y].values
            ax.scatter(xv, yv, color=_PALETTE[i % len(_PALETTE)],
                       s=40, alpha=0.65, label=str(g), zorder=3)
            if regression_line:
                _reg_line(xv, yv, _PALETTE[i % len(_PALETTE)])
        ax.legend()
    else:
        sub = data[[x, y]].dropna()
        xv, yv = sub[x].values, sub[y].values
        ax.scatter(xv, yv, color=_PALETTE[0], s=40, alpha=0.65, zorder=3)
        if regression_line:
            _reg_line(xv, yv, _PALETTE[1])

    _apply_theme(ax, title=title, xlabel=x, ylabel=y)
    if save_as:
        fig.savefig(save_as)
    return _show_fig(fig)


# ── Bar plot ──────────────────────────────────────────────────────────────────

def easy_barplot(
    data: pd.DataFrame,
    var: str,
    group: str,
    error_bars: str = "se",
    title: Optional[str] = None,
    save_as: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """Bar chart of group means with error bars.

    Parameters
    ----------
    data       : DataFrame
    var        : numeric variable (y-axis)
    group      : grouping column (x-axis)
    error_bars : 'se' (standard error) | 'sd' (standard deviation) | '95ci'
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.5))
    title = title or f"Mean {var} by {group}"
    groups = sorted(data[group].dropna().unique(), key=str)

    means, errors = [], []
    for g in groups:
        vals = data.loc[data[group] == g, var].dropna().values
        mn   = float(np.mean(vals))
        n    = len(vals)
        sd   = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        if error_bars == "se":
            err = sd / np.sqrt(n) if n > 0 else 0.0
        elif error_bars == "sd":
            err = sd
        else:  # 95ci
            err = 1.96 * sd / np.sqrt(n) if n > 0 else 0.0
        means.append(mn)
        errors.append(err)

    x_pos = np.arange(len(groups))
    bars  = ax.bar(x_pos, means, yerr=errors, color=_PALETTE[:len(groups)],
                   edgecolor="white", alpha=0.85, capsize=5, error_kw={"linewidth": 1.5})
    ax.set_xticks(x_pos)
    ax.set_xticklabels([str(g) for g in groups])

    err_label = {"se": "±SE", "sd": "±SD", "95ci": "±95% CI"}.get(error_bars, "")
    _apply_theme(ax, title=title, xlabel=str(group), ylabel=f"Mean {var} ({err_label})")
    if save_as:
        fig.savefig(save_as)
    return _show_fig(fig)


# ── Q-Q plot ──────────────────────────────────────────────────────────────────

def easy_qqplot(
    data: pd.DataFrame,
    var: str,
    title: Optional[str] = None,
    save_as: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """Normal Q-Q probability plot.

    Parameters
    ----------
    data  : DataFrame
    var   : numeric variable
    """
    import matplotlib.pyplot as plt

    vals = data[var].dropna().values
    fig, ax = plt.subplots(figsize=(6, 5))
    title = title or f"Normal Q-Q Plot: {var}"

    (osm, osr), (slope, intercept, r) = stats.probplot(vals, dist="norm")
    ax.scatter(osm, osr, color=_PALETTE[0], s=28, alpha=0.7, zorder=3, label="Observed")
    ref_x = np.array([osm.min(), osm.max()])
    ax.plot(ref_x, slope * ref_x + intercept, color=_PALETTE[1],
            linewidth=2, linestyle="--", label="Reference line")
    ax.legend()
    _apply_theme(ax, title=title,
                 xlabel="Theoretical Quantiles",
                 ylabel="Sample Quantiles")
    if save_as:
        fig.savefig(save_as)
    return _show_fig(fig)


# ── Density plot ──────────────────────────────────────────────────────────────

def easy_density(
    data: pd.DataFrame,
    vars: list[str] | str,
    title: Optional[str] = None,
    save_as: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """Kernel density plot for one or several variables.

    Parameters
    ----------
    data  : DataFrame
    vars  : column name or list of column names
    """
    import matplotlib.pyplot as plt
    from scipy.stats import gaussian_kde

    if isinstance(vars, str):
        vars = [vars]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    title = title or "Density Plot"

    for i, v in enumerate(vars):
        vals = data[v].dropna().values
        if len(vals) < 2:
            continue
        xs = np.linspace(vals.min() - vals.std(), vals.max() + vals.std(), 400)
        ys = gaussian_kde(vals)(xs)
        color = _PALETTE[i % len(_PALETTE)]
        ax.plot(xs, ys, color=color, linewidth=2.2, label=v)
        ax.fill_between(xs, ys, alpha=0.15, color=color)

    if len(vars) > 1:
        ax.legend()
    _apply_theme(ax, title=title, xlabel="Value", ylabel="Density")
    if save_as:
        fig.savefig(save_as)
    return _show_fig(fig)


# ── Correlation heatmap ───────────────────────────────────────────────────────

def easy_correlation_heatmap(
    data: pd.DataFrame,
    vars: list[str] | None = None,
    method: str = "pearson",
    title: Optional[str] = None,
    save_as: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """Annotated correlation matrix heatmap.

    Parameters
    ----------
    data   : DataFrame
    vars   : columns to include (default: all numeric)
    method : 'pearson' | 'spearman' | 'kendall'
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    if vars is None:
        vars = list(data.select_dtypes(include=np.number).columns)

    corr = data[vars].corr(method=method)
    n    = len(vars)
    title = title or f"{method.capitalize()} Correlation Heatmap"

    fig, ax = plt.subplots(figsize=(max(5, n * 0.8 + 1), max(4, n * 0.8)))

    cmap = plt.get_cmap("RdBu_r")
    im   = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(vars, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(vars, fontsize=9)

    for i in range(n):
        for j in range(n):
            val = corr.iloc[i, j]
            txt_color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=8, color=txt_color, fontweight="bold")

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("r", fontsize=10)

    ax.set_title(title, fontweight="bold", fontsize=13, pad=10)
    ax.spines[:].set_visible(False)

    if save_as:
        fig.savefig(save_as)
    return _show_fig(fig)


# ── Regression diagnostics ────────────────────────────────────────────────────

def easy_regression_diagnostics(
    model,
    title: Optional[str] = None,
    save_as: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """Four-panel regression diagnostics plot.

    Parameters
    ----------
    model : a fitted statsmodels OLS result object
    """
    import matplotlib.pyplot as plt

    fitted   = model.fittedvalues
    residuals = model.resid
    std_resid = residuals / (residuals.std() + 1e-10)
    influence = model.get_influence()
    cooks_d   = influence.cooks_distance[0]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    title = title or "Regression Diagnostics"
    fig.suptitle(title, fontweight="bold", fontsize=14, y=1.01)

    # 1) Residuals vs Fitted
    ax = axes[0, 0]
    ax.scatter(fitted, residuals, color=_PALETTE[0], s=25, alpha=0.6)
    ax.axhline(0, color="#999", linewidth=1, linestyle="--")
    _lowess_line(ax, fitted, residuals)
    _apply_theme(ax, title="Residuals vs Fitted",
                 xlabel="Fitted Values", ylabel="Residuals")

    # 2) Normal Q-Q
    ax = axes[0, 1]
    (osm, osr), (slope, intercept, _) = stats.probplot(residuals, dist="norm")
    ax.scatter(osm, osr, color=_PALETTE[0], s=25, alpha=0.6)
    ref_x = np.array([osm.min(), osm.max()])
    ax.plot(ref_x, slope * ref_x + intercept, color=_PALETTE[1],
            linewidth=2, linestyle="--")
    _apply_theme(ax, title="Normal Q-Q",
                 xlabel="Theoretical Quantiles", ylabel="Standardised Residuals")

    # 3) Scale-Location
    ax = axes[1, 0]
    ax.scatter(fitted, np.sqrt(np.abs(std_resid)), color=_PALETTE[0], s=25, alpha=0.6)
    _lowess_line(ax, fitted, np.sqrt(np.abs(std_resid)))
    _apply_theme(ax, title="Scale-Location",
                 xlabel="Fitted Values", ylabel="√|Standardised Residuals|")

    # 4) Cook's Distance
    ax = axes[1, 1]
    n = len(cooks_d)
    ax.stem(range(n), cooks_d, linefmt="C0-", markerfmt="C0o", basefmt="k-")
    ax.axhline(4 / n, color="red", linewidth=1, linestyle="--", label=f"4/n threshold")
    ax.legend(fontsize=8)
    _apply_theme(ax, title="Cook's Distance",
                 xlabel="Observation Index", ylabel="Cook's Distance")

    if save_as:
        fig.savefig(save_as)
    return _show_fig(fig)


def _lowess_line(ax, x, y):
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        idx  = np.argsort(x)
        xs   = np.asarray(x)[idx]
        ys   = np.asarray(y)[idx]
        smth = lowess(ys, xs, frac=0.6, return_sorted=True)
        ax.plot(smth[:, 0], smth[:, 1], color="red", linewidth=1.8, linestyle="-")
    except Exception:
        pass


# ── Odds-ratio forest plot ────────────────────────────────────────────────────

def easy_odds_ratio_plot(
    model,
    conf_level: float = 0.95,
    title: Optional[str] = None,
    save_as: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """Forest plot of odds ratios from a fitted logistic regression.

    Parameters
    ----------
    model      : fitted statsmodels Logit result
    conf_level : confidence level
    """
    import matplotlib.pyplot as plt

    alpha   = 1 - conf_level
    ci      = model.conf_int(alpha=alpha)
    params  = model.params
    names   = list(params.index)
    OR      = np.exp(params.values)
    ci_low  = np.exp(ci.iloc[:, 0].values)
    ci_high = np.exp(ci.iloc[:, 1].values)

    # Exclude intercept
    mask   = [n != "const" for n in names]
    names  = [n for n, m in zip(names, mask) if m]
    OR     = OR[mask]
    ci_low = ci_low[mask]
    ci_high = ci_high[mask]

    n_preds = len(names)
    fig, ax = plt.subplots(figsize=(8, max(3, n_preds * 0.6 + 2)))
    title = title or f"Odds Ratio Plot ({int(conf_level*100)}% CI)"

    y_pos = np.arange(n_preds)
    for i, (name, or_val, lo, hi) in enumerate(zip(names, OR, ci_low, ci_high)):
        color = _PALETTE[0] if or_val >= 1 else _PALETTE[1]
        ax.plot([lo, hi], [i, i], color=color, linewidth=2.5, solid_capstyle="round")
        ax.scatter([or_val], [i], color=color, s=60, zorder=5)

    ax.axvline(1, color="#999", linewidth=1.2, linestyle="--", label="OR = 1 (null)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.set_xscale("log")
    ax.legend(fontsize=8)
    _apply_theme(ax, title=title, xlabel=f"Odds Ratio (log scale, {int(conf_level*100)}% CI)")

    if save_as:
        fig.savefig(save_as)
    return _show_fig(fig)


# ── Auto-plot ─────────────────────────────────────────────────────────────────

def easy_autoplot(
    data: pd.DataFrame,
    x: str,
    y: Optional[str] = None,
    group: Optional[str] = None,
    save_as: Optional[str] = None,
) -> "matplotlib.figure.Figure":
    """Smart dispatch to the most appropriate plot type.

    Rules
    -----
    * numeric x, no y         → histogram
    * numeric x + numeric y   → scatter
    * categorical x + numeric y → boxplot
    * categorical x, no y     → bar chart (counts)
    """
    x_numeric = x in data.columns and pd.api.types.is_numeric_dtype(data[x])
    y_numeric  = (
        y is not None and y in data.columns and pd.api.types.is_numeric_dtype(data[y])
    )
    x_cat = x in data.columns and not pd.api.types.is_numeric_dtype(data[x])

    if x_numeric and not y_numeric:
        return easy_histogram(data, x, group=group, save_as=save_as)
    if x_numeric and y_numeric:
        return easy_scatter(data, x, y, group=group, save_as=save_as)
    if x_cat and y_numeric:
        return easy_boxplot(data, y, group=x, save_as=save_as)

    # Fallback: count bar chart
    import matplotlib.pyplot as plt

    counts = data[x].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(counts)), counts.values,
           color=_PALETTE[:len(counts)], edgecolor="white", alpha=0.85)
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels([str(v) for v in counts.index], rotation=30, ha="right")
    _apply_theme(ax, title=f"Frequency of {x}", xlabel=x, ylabel="Count")
    if save_as:
        fig.savefig(save_as)
    return _show_fig(fig)
