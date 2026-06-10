"""Inferential statistical tests.

Functions
---------
easy_ttest    – independent / paired / one-sample t-test
easy_ztest    – one / two-sample z-test
easy_ftest    – Levene + Bartlett variance-equality tests
easy_anova    – one-way ANOVA with Tukey post-hoc
easy_chisq    – chi-square test of independence
easy_wilcox   – Wilcoxon / Mann-Whitney rank tests
easy_kruskal  – Kruskal-Wallis test with pairwise follow-up
"""
from __future__ import annotations

import math
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from ._core import EasyStatResult
from ._formatting import (
    fmt_p, fv, sig_label, sig_stars,
    cohend_label, etasq_label, cramersv_label,
)


# ═══════════════════════════════════════════════════════════════════════════════
#  t-test
# ═══════════════════════════════════════════════════════════════════════════════

def easy_ttest(
    data: pd.DataFrame,
    x: str | list[str],
    group: str | None = None,
    mu: float = 0.0,
    alternative: str = "two-sided",
    paired: bool = False,
    conf_level: float = 0.95,
    digits: int = 4,
) -> EasyStatResult:
    """Perform a t-test with effect size (Cohen's d) and plain-language narrative.

    Parameters
    ----------
    data       : pandas DataFrame
    x          : column name for the numeric variable (or list of two names for paired)
    group      : grouping column with exactly 2 levels (independent samples test)
    mu         : null hypothesis value (one-sample only, default 0)
    alternative: 'two-sided' | 'less' | 'greater'
    paired     : set True with x=[col1, col2] for paired test
    conf_level : confidence level (default 0.95)
    digits     : decimal places
    """
    _check_alt(alternative)
    alpha = 1 - conf_level

    # ── Paired ──────────────────────────────────────────────────────────────
    if paired:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("Paired t-test: pass x as [col1, col2].")
        col1, col2 = str(x[0]), str(x[1])
        df_clean = data[[col1, col2]].dropna()
        g1, g2 = df_clean[col1].values, df_clean[col2].values
        n = len(g1)
        res = stats.ttest_rel(g1, g2, alternative=alternative)
        t_stat, p_val, df_t = res.statistic, res.pvalue, n - 1

        diff    = g1 - g2
        mdiff   = float(np.mean(diff))
        sd_diff = float(np.std(diff, ddof=1))
        se_diff = sd_diff / math.sqrt(n)
        t_crit  = stats.t.ppf(1 - alpha / 2, df=df_t)
        ci_lo   = mdiff - t_crit * se_diff
        ci_hi   = mdiff + t_crit * se_diff
        d       = mdiff / sd_diff if sd_diff > 0 else float("nan")

        rows = {
            "Variable 1":            col1,
            "Variable 2":            col2,
            "n (pairs)":             str(n),
            f"Mean ({col1})":        fv(float(np.mean(g1)), digits),
            f"SD ({col1})":          fv(float(np.std(g1, ddof=1)), digits),
            f"Mean ({col2})":        fv(float(np.mean(g2)), digits),
            f"SD ({col2})":          fv(float(np.std(g2, ddof=1)), digits),
            "Mean Difference":       fv(mdiff, digits),
            f"{_ci_pct(conf_level)}% CI Lower": fv(ci_lo, digits),
            f"{_ci_pct(conf_level)}% CI Upper": fv(ci_hi, digits),
            "t-statistic":           fv(t_stat, digits),
            "df":                    str(int(df_t)),
            "p-value":               fmt_p(p_val),
            "Significance":          sig_stars(p_val),
            "Cohen's d":             fv(d, digits),
            "Effect Size":           cohend_label(d),
        }
        narr = (
            f"A paired samples t-test compared '{col1}' "
            f"(M = {fv(float(np.mean(g1)), digits)}, SD = {fv(float(np.std(g1,ddof=1)), digits)}) "
            f"with '{col2}' "
            f"(M = {fv(float(np.mean(g2)), digits)}, SD = {fv(float(np.std(g2,ddof=1)), digits)}) "
            f"across {n} pairs.  "
            f"The mean difference was {fv(mdiff, digits)} "
            f"({_ci_pct(conf_level)}% CI [{fv(ci_lo,digits)}, {fv(ci_hi,digits)}]).  "
            f"The result was {sig_label(p_val)} "
            f"(t({int(df_t)}) = {fv(t_stat,digits)}, p = {fmt_p(p_val)}).  "
            f"The effect size was {cohend_label(d)} (Cohen's d = {fv(d,digits)})."
        )
        return EasyStatResult(
            title="Paired Samples t-Test",
            subtitle=f"Variables: {col1} vs {col2}  |  n = {n} pairs",
            table=_kv_table(rows),
            narrative=narr,
            raw=res,
        )

    # ── Independent ─────────────────────────────────────────────────────────
    if group is not None:
        _check_col(data, group)
        lvls = sorted(data[group].dropna().unique(), key=str)
        if len(lvls) != 2:
            raise ValueError(f"'group' must have exactly 2 levels; found: {lvls}")
        g1_lbl, g2_lbl = lvls
        g1 = data.loc[data[group] == g1_lbl, x].dropna().values.astype(float)
        g2 = data.loc[data[group] == g2_lbl, x].dropna().values.astype(float)
        n1, n2 = len(g1), len(g2)

        res    = stats.ttest_ind(g1, g2, equal_var=False, alternative=alternative)
        t_stat, p_val, df_t = float(res.statistic), float(res.pvalue), float(res.df)

        sd1, sd2 = float(np.std(g1, ddof=1)), float(np.std(g2, ddof=1))
        pool_sd  = math.sqrt(((n1-1)*sd1**2 + (n2-1)*sd2**2) / (n1+n2-2))
        d        = (np.mean(g1) - np.mean(g2)) / pool_sd if pool_sd > 0 else float("nan")
        mdiff    = float(np.mean(g1) - np.mean(g2))
        se_diff  = math.sqrt(sd1**2/n1 + sd2**2/n2)
        t_crit   = stats.t.ppf(1 - alpha/2, df=df_t)
        ci_lo    = mdiff - t_crit * se_diff
        ci_hi    = mdiff + t_crit * se_diff

        rows = {
            "Group 1":                   str(g1_lbl),
            "Group 2":                   str(g2_lbl),
            "n (Group 1)":               str(n1),
            "n (Group 2)":               str(n2),
            f"Mean ({g1_lbl})":          fv(float(np.mean(g1)), digits),
            f"SD ({g1_lbl})":            fv(sd1, digits),
            f"Mean ({g2_lbl})":          fv(float(np.mean(g2)), digits),
            f"SD ({g2_lbl})":            fv(sd2, digits),
            "Mean Difference":           fv(mdiff, digits),
            f"{_ci_pct(conf_level)}% CI Lower": fv(ci_lo, digits),
            f"{_ci_pct(conf_level)}% CI Upper": fv(ci_hi, digits),
            "t-statistic":               fv(t_stat, digits),
            "df (Welch)":                fv(df_t, 2),
            "p-value":                   fmt_p(p_val),
            "Significance":              sig_stars(p_val),
            "Cohen's d":                 fv(d, digits),
            "Effect Size":               cohend_label(d),
        }
        narr = (
            f"An independent samples t-test (Welch's) compared '{x}' between "
            f"'{g1_lbl}' (M = {fv(float(np.mean(g1)),digits)}, SD = {fv(sd1,digits)}, n = {n1}) "
            f"and '{g2_lbl}' (M = {fv(float(np.mean(g2)),digits)}, SD = {fv(sd2,digits)}, n = {n2}).  "
            f"The mean difference was {fv(mdiff,digits)} "
            f"({_ci_pct(conf_level)}% CI [{fv(ci_lo,digits)}, {fv(ci_hi,digits)}]).  "
            f"The difference was {sig_label(p_val)} "
            f"(t({fv(df_t,2)}) = {fv(t_stat,digits)}, p = {fmt_p(p_val)}).  "
            f"The effect size was {cohend_label(d)} (Cohen's d = {fv(d,digits)})."
        )
        return EasyStatResult(
            title="Independent Samples t-Test (Welch's)",
            subtitle=f"Variable: {x}  |  Groups: {g1_lbl} vs {g2_lbl}  |  N = {n1+n2}",
            table=_kv_table(rows),
            narrative=narr,
            raw=res,
        )

    # ── One-sample ──────────────────────────────────────────────────────────
    _check_col(data, x)
    g1 = data[x].dropna().values.astype(float)
    n  = len(g1)
    res = stats.ttest_1samp(g1, popmean=mu, alternative=alternative)
    t_stat, p_val, df_t = float(res.statistic), float(res.pvalue), n - 1

    mn   = float(np.mean(g1))
    sd   = float(np.std(g1, ddof=1)) if n > 1 else float("nan")
    se   = sd / math.sqrt(n)          if n > 1 else float("nan")
    t_crit = stats.t.ppf(1 - alpha/2, df=df_t)
    ci_lo  = mn - t_crit * se
    ci_hi  = mn + t_crit * se
    d      = (mn - mu) / sd if sd > 0 else float("nan")

    rows = {
        "Variable":                   str(x),
        "n":                          str(n),
        "Null Mean (mu0)":             fv(mu, digits),
        "Sample Mean":                fv(mn, digits),
        "SD":                         fv(sd, digits),
        "SE":                         fv(se, digits),
        f"{_ci_pct(conf_level)}% CI Lower": fv(ci_lo, digits),
        f"{_ci_pct(conf_level)}% CI Upper": fv(ci_hi, digits),
        "t-statistic":                fv(t_stat, digits),
        "df":                         str(int(df_t)),
        "p-value":                    fmt_p(p_val),
        "Significance":               sig_stars(p_val),
        "Cohen's d":                  fv(d, digits),
        "Effect Size":                cohend_label(d),
    }
    narr = (
        f"A one-sample t-test examined whether the mean of '{x}' "
        f"differed from mu0 = {fv(mu,digits)}.  "
        f"The sample mean was {fv(mn,digits)} (SD = {fv(sd,digits)}, n = {n}, "
        f"{_ci_pct(conf_level)}% CI [{fv(ci_lo,digits)}, {fv(ci_hi,digits)}]).  "
        f"The result was {sig_label(p_val)} "
        f"(t({int(df_t)}) = {fv(t_stat,digits)}, p = {fmt_p(p_val)}).  "
        f"The effect size was {cohend_label(d)} (Cohen's d = {fv(d,digits)})."
    )
    return EasyStatResult(
        title="One-Sample t-Test",
        subtitle=f"Variable: {x}  |  mu0 = {fv(mu,digits)}  |  N = {n}",
        table=_kv_table(rows),
        narrative=narr,
        raw=res,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  z-test
# ═══════════════════════════════════════════════════════════════════════════════

def easy_ztest(
    data: pd.DataFrame,
    x: str,
    group: str | None = None,
    mu: float = 0.0,
    sigma: float | None = None,
    alternative: str = "two-sided",
    conf_level: float = 0.95,
    digits: int = 4,
) -> EasyStatResult:
    """One- or two-sample z-test (assumes known or large-sample variance).

    Parameters
    ----------
    data       : pandas DataFrame
    x          : numeric variable
    group      : optional grouping column (2 levels) for two-sample test
    mu         : null hypothesis mean (one-sample)
    sigma      : known population SD (uses sample SD when None)
    alternative: 'two-sided' | 'less' | 'greater'
    conf_level : confidence level
    digits     : decimal places
    """
    _check_alt(alternative)
    _check_col(data, x)
    alpha = 1 - conf_level

    alt_map = {"two-sided": "two-sided", "less": "smaller", "greater": "larger"}

    try:
        from statsmodels.stats.weightstats import ztest as sm_ztest, CompareMeans, DescrStatsW
        _sm = True
    except ImportError:
        _sm = False

    if group is not None:
        _check_col(data, group)
        lvls = sorted(data[group].dropna().unique(), key=str)
        if len(lvls) != 2:
            raise ValueError(f"'group' must have exactly 2 levels; found: {lvls}")
        g1_lbl, g2_lbl = lvls
        g1 = data.loc[data[group] == g1_lbl, x].dropna().values.astype(float)
        g2 = data.loc[data[group] == g2_lbl, x].dropna().values.astype(float)
        n1, n2 = len(g1), len(g2)
        sd1 = sigma if sigma is not None else float(np.std(g1, ddof=1))
        sd2 = sigma if sigma is not None else float(np.std(g2, ddof=1))

        mdiff   = float(np.mean(g1) - np.mean(g2))
        se_diff = math.sqrt(sd1**2 / n1 + sd2**2 / n2)
        z_stat  = mdiff / se_diff

        p_val = _z_pvalue(z_stat, alternative)
        z_crit = stats.norm.ppf(1 - alpha / 2)
        ci_lo  = mdiff - z_crit * se_diff
        ci_hi  = mdiff + z_crit * se_diff

        pool_sd = math.sqrt(((n1-1)*sd1**2 + (n2-1)*sd2**2) / (n1+n2-2))
        d = mdiff / pool_sd if pool_sd > 0 else float("nan")

        rows = {
            "Group 1":           str(g1_lbl),
            "Group 2":           str(g2_lbl),
            "n (Group 1)":       str(n1),
            "n (Group 2)":       str(n2),
            f"Mean ({g1_lbl})":  fv(float(np.mean(g1)), digits),
            f"Mean ({g2_lbl})":  fv(float(np.mean(g2)), digits),
            "Mean Difference":   fv(mdiff, digits),
            f"{_ci_pct(conf_level)}% CI Lower": fv(ci_lo, digits),
            f"{_ci_pct(conf_level)}% CI Upper": fv(ci_hi, digits),
            "z-statistic":       fv(z_stat, digits),
            "p-value":           fmt_p(p_val),
            "Significance":      sig_stars(p_val),
            "Cohen's d":         fv(d, digits),
            "Effect Size":       cohend_label(d),
        }
        narr = (
            f"A two-sample z-test compared '{x}' between '{g1_lbl}' "
            f"(M = {fv(float(np.mean(g1)),digits)}, n = {n1}) and '{g2_lbl}' "
            f"(M = {fv(float(np.mean(g2)),digits)}, n = {n2}).  "
            f"The mean difference was {fv(mdiff,digits)} "
            f"({_ci_pct(conf_level)}% CI [{fv(ci_lo,digits)}, {fv(ci_hi,digits)}]).  "
            f"The result was {sig_label(p_val)} (z = {fv(z_stat,digits)}, p = {fmt_p(p_val)}).  "
            f"The effect size was {cohend_label(d)} (Cohen's d = {fv(d,digits)})."
        )
        return EasyStatResult(
            title="Two-Sample z-Test",
            subtitle=f"Variable: {x}  |  Groups: {g1_lbl} vs {g2_lbl}",
            table=_kv_table(rows),
            narrative=narr,
            raw=None,
        )

    # One-sample
    g1 = data[x].dropna().values.astype(float)
    n  = len(g1)
    mn = float(np.mean(g1))
    sd = sigma if sigma is not None else float(np.std(g1, ddof=1))
    se = sd / math.sqrt(n)
    z_stat = (mn - mu) / se
    p_val  = _z_pvalue(z_stat, alternative)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    ci_lo  = mn - z_crit * se
    ci_hi  = mn + z_crit * se
    d      = (mn - mu) / sd if sd > 0 else float("nan")

    rows = {
        "Variable":    str(x),
        "n":           str(n),
        "Null Mean (mu0)": fv(mu, digits),
        "Sample Mean": fv(mn, digits),
        "SD (used)":   fv(sd, digits),
        "SE":          fv(se, digits),
        f"{_ci_pct(conf_level)}% CI Lower": fv(ci_lo, digits),
        f"{_ci_pct(conf_level)}% CI Upper": fv(ci_hi, digits),
        "z-statistic": fv(z_stat, digits),
        "p-value":     fmt_p(p_val),
        "Significance": sig_stars(p_val),
        "Cohen's d":   fv(d, digits),
        "Effect Size": cohend_label(d),
    }
    narr = (
        f"A one-sample z-test examined whether the mean of '{x}' differed from mu0 = {fv(mu,digits)}.  "
        f"The sample mean was {fv(mn,digits)} (SD = {fv(sd,digits)}, n = {n}, "
        f"{_ci_pct(conf_level)}% CI [{fv(ci_lo,digits)}, {fv(ci_hi,digits)}]).  "
        f"The result was {sig_label(p_val)} (z = {fv(z_stat,digits)}, p = {fmt_p(p_val)})."
    )
    return EasyStatResult(
        title="One-Sample z-Test",
        subtitle=f"Variable: {x}  |  mu0 = {fv(mu,digits)}  |  N = {n}",
        table=_kv_table(rows),
        narrative=narr,
        raw=None,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  F-test (variance equality)
# ═══════════════════════════════════════════════════════════════════════════════

def easy_ftest(
    data: pd.DataFrame,
    x: str,
    group: str,
    digits: int = 4,
) -> EasyStatResult:
    """Test equality of variances across groups (Levene + Bartlett).

    Parameters
    ----------
    data   : pandas DataFrame
    x      : numeric variable
    group  : grouping column (2+ levels)
    digits : decimal places
    """
    _check_col(data, x)
    _check_col(data, group)

    groups = sorted(data[group].dropna().unique(), key=str)
    samples = [
        data.loc[data[group] == g, x].dropna().values.astype(float)
        for g in groups
    ]
    sizes = [len(s) for s in samples]
    variances = [float(np.var(s, ddof=1)) for s in samples]

    lev_stat, lev_p   = stats.levene(*samples)
    bart_stat, bart_p = stats.bartlett(*samples)

    group_rows = {str(g): {"n": str(sizes[i]), "Variance": fv(variances[i], digits),
                            "SD": fv(math.sqrt(variances[i]), digits)}
                  for i, g in enumerate(groups)}
    group_df = pd.DataFrame(group_rows).T
    group_df.index.name = "Group"

    rows = {
        "Test":                "Levene's Test",
        "Levene Statistic":    fv(lev_stat, digits),
        "Levene p-value":      fmt_p(lev_p),
        "Levene Significance": sig_stars(lev_p),
        "Bartlett Statistic":  fv(bart_stat, digits),
        "Bartlett p-value":    fmt_p(bart_p),
        "Bartlett Significance": sig_stars(bart_p),
        "Equal Variances":     "Yes" if lev_p >= 0.05 else "No",
    }

    lev_interp  = sig_label(lev_p)
    bart_interp = sig_label(bart_p)
    conclusion  = (
        "Variances are homogeneous (equal variances assumed)."
        if lev_p >= 0.05
        else "Variances are heterogeneous (equal variances not assumed)."
    )
    narr = (
        f"Variance-equality tests were conducted for '{x}' across {len(groups)} groups.  "
        f"Levene's test was {lev_interp} (W = {fv(lev_stat,digits)}, p = {fmt_p(lev_p)}).  "
        f"Bartlett's test was {bart_interp} (Chi-sq = {fv(bart_stat,digits)}, p = {fmt_p(bart_p)}).  "
        f"{conclusion}"
    )

    return EasyStatResult(
        title="Variance Equality Tests",
        subtitle=f"Variable: {x}  |  Group: {group}  |  k = {len(groups)}",
        table=_kv_table(rows),
        narrative=narr,
        raw={"levene": (lev_stat, lev_p), "bartlett": (bart_stat, bart_p)},
        extra_tables=[("Group Summaries", group_df)],
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  One-way ANOVA
# ═══════════════════════════════════════════════════════════════════════════════

def easy_anova(
    data: pd.DataFrame,
    dep_var: str,
    factor: str,
    post_hoc: bool = True,
    conf_level: float = 0.95,
    digits: int = 4,
) -> EasyStatResult:
    """One-way ANOVA with eta-squared effect size and optional Tukey post-hoc.

    Parameters
    ----------
    data      : pandas DataFrame
    dep_var   : numeric dependent variable
    factor    : categorical factor column
    post_hoc  : include Tukey HSD post-hoc table (default True)
    conf_level: confidence level
    digits    : decimal places
    """
    _check_col(data, dep_var)
    _check_col(data, factor)

    from statsmodels.formula.api import ols
    from statsmodels.stats.anova import anova_lm
    from statsmodels.stats.multicomp import pairwise_tukeyhsd

    clean = data[[dep_var, factor]].dropna()
    groups = sorted(clean[factor].unique(), key=str)
    k  = len(groups)
    N  = len(clean)

    safe_dep = dep_var.replace(" ", "_").replace("-", "_")
    safe_fac = factor.replace(" ", "_").replace("-", "_")
    tmp = clean.rename(columns={dep_var: safe_dep, factor: safe_fac})

    model     = ols(f"{safe_dep} ~ C({safe_fac})", data=tmp).fit()
    anova_tbl = anova_lm(model, typ=1)

    ss_between = float(anova_tbl.loc[f"C({safe_fac})", "sum_sq"])
    ss_within  = float(anova_tbl.loc["Residual",        "sum_sq"])
    ss_total   = ss_between + ss_within
    df_between = int(anova_tbl.loc[f"C({safe_fac})", "df"])
    df_within  = int(anova_tbl.loc["Residual",        "df"])
    ms_between = ss_between / df_between
    ms_within  = ss_within  / df_within
    F_stat     = ms_between / ms_within
    p_val      = float(anova_tbl.loc[f"C({safe_fac})", "PR(>F)"])
    eta2       = ss_between / ss_total

    rows = {
        "Dependent Variable":   dep_var,
        "Factor":               factor,
        "k (groups)":           str(k),
        "N (total)":            str(N),
        "SS Between":           fv(ss_between, digits),
        "SS Within":            fv(ss_within, digits),
        "SS Total":             fv(ss_total, digits),
        "df Between":           str(df_between),
        "df Within":            str(df_within),
        "MS Between":           fv(ms_between, digits),
        "MS Within":            fv(ms_within, digits),
        "F-statistic":          fv(F_stat, digits),
        "p-value":              fmt_p(p_val),
        "Significance":         sig_stars(p_val),
        "Eta-Sq (Eta-Squared)":     fv(eta2, digits),
        "Effect Size":          etasq_label(eta2),
    }

    extra = []

    # Group means
    gm_rows = []
    for g in groups:
        sub = clean.loc[clean[factor] == g, dep_var]
        gm_rows.append({
            "Group":  str(g),
            "n":      len(sub),
            "Mean":   fv(float(sub.mean()), digits),
            "SD":     fv(float(sub.std(ddof=1)) if len(sub) > 1 else float("nan"), digits),
        })
    gm_df = pd.DataFrame(gm_rows).set_index("Group")
    extra.append(("Group Means", gm_df))

    # Post-hoc
    if post_hoc and k > 2:
        tukey = pairwise_tukeyhsd(
            endog=clean[dep_var], groups=clean[factor], alpha=1 - conf_level
        )
        ph_df = pd.DataFrame(
            data={
                "Group 1":    tukey.groupsunique[tukey.pairindices[:, 0]],
                "Group 2":    tukey.groupsunique[tukey.pairindices[:, 1]],
                "Mean Diff":  [fv(float(v), digits) for v in tukey.meandiffs],
                "p-adj":      [fmt_p(float(v)) for v in tukey.pvalues],
                "Sig":        [sig_stars(float(v)) for v in tukey.pvalues],
                f"{_ci_pct(conf_level)}% CI Lower": [fv(float(v), digits) for v in tukey.confint[:, 0]],
                f"{_ci_pct(conf_level)}% CI Upper": [fv(float(v), digits) for v in tukey.confint[:, 1]],
                "Reject H0":  ["Yes" if r else "No" for r in tukey.reject],
            }
        )
        ph_df.index = range(1, len(ph_df) + 1)
        extra.append((f"Tukey HSD Post-Hoc ({_ci_pct(conf_level)}% CI)", ph_df))

    narr = (
        f"A one-way ANOVA examined the effect of '{factor}' on '{dep_var}' "
        f"across {k} groups (N = {N}).  "
        f"The analysis revealed a {sig_label(p_val)} main effect "
        f"(F({df_between}, {df_within}) = {fv(F_stat,digits)}, p = {fmt_p(p_val)}).  "
        f"The effect size was {etasq_label(eta2)} (Eta-Sq = {fv(eta2,digits)})."
    )
    if post_hoc and k > 2:
        narr += "  Tukey HSD post-hoc comparisons are provided in the table above."

    return EasyStatResult(
        title="One-Way ANOVA",
        subtitle=f"Dependent: {dep_var}  |  Factor: {factor}  |  N = {N}",
        table=_kv_table(rows),
        narrative=narr,
        raw=model,
        extra_tables=extra,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Chi-square test of independence
# ═══════════════════════════════════════════════════════════════════════════════

def easy_chisq(
    data: pd.DataFrame,
    x: str,
    y: str,
    digits: int = 4,
) -> EasyStatResult:
    """Chi-square test of independence with Cramér's V effect size.

    Parameters
    ----------
    data   : pandas DataFrame
    x, y   : categorical column names
    digits : decimal places
    """
    _check_col(data, x)
    _check_col(data, y)

    ct      = pd.crosstab(data[x], data[y])
    chi2, p, dof, expected = stats.chi2_contingency(ct)
    n  = ct.values.sum()
    k  = min(ct.shape) - 1
    v  = math.sqrt(chi2 / (n * k)) if (n * k) > 0 else float("nan")

    # Expected-count check (< 5 warning)
    low_exp = int((expected < 5).sum())
    low_pct = low_exp / expected.size * 100

    rows = {
        "Variable 1":     x,
        "Variable 2":     y,
        "N":              str(n),
        "df":             str(dof),
        "Chi-sq (Chi-square)": fv(chi2, digits),
        "p-value":        fmt_p(p),
        "Significance":   sig_stars(p),
        "Cramér's V":     fv(v, digits),
        "Effect Size":    cramersv_label(v),
        "Cells (exp < 5)": f"{low_exp} ({fv(low_pct, 1)}%)",
    }

    warn_str = (
        f"  Note: {low_exp} cell(s) ({fv(low_pct,1)}%) have expected count < 5; "
        "interpret results with caution."
        if low_pct > 20 else ""
    )
    narr = (
        f"A chi-square test of independence examined the relationship between "
        f"'{x}' and '{y}' (N = {n}).  "
        f"The association was {sig_label(p)} "
        f"(Chi-sq({dof}) = {fv(chi2,digits)}, p = {fmt_p(p)}).  "
        f"The effect size was {cramersv_label(v)} (Cramér's V = {fv(v,digits)})."
        f"{warn_str}"
    )

    ct_display = ct.copy()
    ct_display.index.name   = f"{x} \\ {y}"
    ct_display.columns.name = None

    return EasyStatResult(
        title="Chi-Square Test of Independence",
        subtitle=f"Variables: {x} × {y}  |  N = {n}",
        table=_kv_table(rows),
        narrative=narr,
        raw=(chi2, p, dof, expected),
        extra_tables=[("Observed Frequency Table", ct_display)],
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Wilcoxon / Mann-Whitney
# ═══════════════════════════════════════════════════════════════════════════════

def easy_wilcox(
    data: pd.DataFrame,
    x: str | list[str],
    group: str | None = None,
    mu: float = 0.0,
    paired: bool = False,
    alternative: str = "two-sided",
    digits: int = 4,
) -> EasyStatResult:
    """Wilcoxon signed-rank (one-sample/paired) or Mann-Whitney U (two-sample).

    Parameters
    ----------
    data       : pandas DataFrame
    x          : column name, or [col1, col2] for paired
    group      : grouping column (2 levels) for two-sample test
    mu         : location parameter for one-sample test
    paired     : True → paired signed-rank test (x must be list of 2)
    alternative: 'two-sided' | 'less' | 'greater'
    digits     : decimal places
    """
    _check_alt(alternative)

    if paired:
        if not isinstance(x, (list, tuple)) or len(x) != 2:
            raise ValueError("Paired Wilcoxon: pass x as [col1, col2].")
        col1, col2 = str(x[0]), str(x[1])
        df_clean = data[[col1, col2]].dropna()
        g1, g2   = df_clean[col1].values, df_clean[col2].values
        n = len(g1)
        res = stats.wilcoxon(g1, g2, alternative=alternative)
        stat, p_val = float(res.statistic), float(res.pvalue)
        rows = {
            "Test":       "Wilcoxon Signed-Rank (Paired)",
            "Variable 1": col1,
            "Variable 2": col2,
            "n (pairs)":  str(n),
            f"Median ({col1})": fv(float(np.median(g1)), digits),
            f"Median ({col2})": fv(float(np.median(g2)), digits),
            "W Statistic": fv(stat, digits),
            "p-value":     fmt_p(p_val),
            "Significance": sig_stars(p_val),
        }
        narr = (
            f"A Wilcoxon signed-rank test compared '{col1}' (Mdn = {fv(float(np.median(g1)),digits)}) "
            f"and '{col2}' (Mdn = {fv(float(np.median(g2)),digits)}) across {n} pairs.  "
            f"The result was {sig_label(p_val)} (W = {fv(stat,digits)}, p = {fmt_p(p_val)})."
        )
        return EasyStatResult(
            title="Wilcoxon Signed-Rank Test (Paired)",
            subtitle=f"Variables: {col1} vs {col2}  |  n = {n} pairs",
            table=_kv_table(rows),
            narrative=narr,
            raw=res,
        )

    if group is not None:
        _check_col(data, group)
        lvls = sorted(data[group].dropna().unique(), key=str)
        if len(lvls) != 2:
            raise ValueError(f"'group' must have exactly 2 levels; found: {lvls}")
        g1_lbl, g2_lbl = lvls
        g1 = data.loc[data[group] == g1_lbl, x].dropna().values.astype(float)
        g2 = data.loc[data[group] == g2_lbl, x].dropna().values.astype(float)
        res = stats.mannwhitneyu(g1, g2, alternative=alternative)
        u_stat, p_val = float(res.statistic), float(res.pvalue)
        n1, n2 = len(g1), len(g2)
        # rank-biserial r
        r_rb = 1 - (2 * u_stat) / (n1 * n2)

        rows = {
            "Test":           "Mann-Whitney U",
            "Variable":       str(x),
            "Group 1":        str(g1_lbl),
            "Group 2":        str(g2_lbl),
            "n (Group 1)":    str(n1),
            "n (Group 2)":    str(n2),
            f"Median ({g1_lbl})": fv(float(np.median(g1)), digits),
            f"Median ({g2_lbl})": fv(float(np.median(g2)), digits),
            "U Statistic":    fv(u_stat, digits),
            "p-value":        fmt_p(p_val),
            "Significance":   sig_stars(p_val),
            "r (rank-biserial)": fv(r_rb, digits),
            "Effect Size":    r_label(r_rb),
        }
        narr = (
            f"A Mann-Whitney U test compared '{x}' between '{g1_lbl}' "
            f"(Mdn = {fv(float(np.median(g1)),digits)}, n = {n1}) "
            f"and '{g2_lbl}' (Mdn = {fv(float(np.median(g2)),digits)}, n = {n2}).  "
            f"The difference was {sig_label(p_val)} (U = {fv(u_stat,digits)}, p = {fmt_p(p_val)}).  "
            f"The effect size was {r_label(r_rb)} (r = {fv(r_rb,digits)})."
        )
        return EasyStatResult(
            title="Mann-Whitney U Test",
            subtitle=f"Variable: {x}  |  Groups: {g1_lbl} vs {g2_lbl}",
            table=_kv_table(rows),
            narrative=narr,
            raw=res,
        )

    # One-sample Wilcoxon
    _check_col(data, x)
    g1 = data[x].dropna().values.astype(float) - mu
    n  = len(g1)
    res = stats.wilcoxon(g1, alternative=alternative)
    stat, p_val = float(res.statistic), float(res.pvalue)
    mdn = float(np.median(data[x].dropna()))

    rows = {
        "Test":          "Wilcoxon Signed-Rank (One-Sample)",
        "Variable":      str(x),
        "n":             str(n),
        "Null Median (mu0)": fv(mu, digits),
        "Sample Median": fv(mdn, digits),
        "V Statistic":   fv(stat, digits),
        "p-value":       fmt_p(p_val),
        "Significance":  sig_stars(p_val),
    }
    narr = (
        f"A one-sample Wilcoxon signed-rank test examined whether the median of '{x}' "
        f"differed from {fv(mu,digits)}.  "
        f"The sample median was {fv(mdn,digits)} (n = {n}).  "
        f"The result was {sig_label(p_val)} (V = {fv(stat,digits)}, p = {fmt_p(p_val)})."
    )
    return EasyStatResult(
        title="One-Sample Wilcoxon Signed-Rank Test",
        subtitle=f"Variable: {x}  |  mu0 = {fv(mu,digits)}  |  N = {n}",
        table=_kv_table(rows),
        narrative=narr,
        raw=res,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Kruskal-Wallis
# ═══════════════════════════════════════════════════════════════════════════════

def easy_kruskal(
    data: pd.DataFrame,
    dep_var: str,
    factor: str,
    digits: int = 4,
) -> EasyStatResult:
    """Kruskal-Wallis test with pairwise Mann-Whitney (Bonferroni-corrected) follow-up.

    Parameters
    ----------
    data    : pandas DataFrame
    dep_var : numeric dependent variable
    factor  : categorical grouping column
    digits  : decimal places
    """
    _check_col(data, dep_var)
    _check_col(data, factor)

    clean  = data[[dep_var, factor]].dropna()
    groups = sorted(clean[factor].unique(), key=str)
    k      = len(groups)
    N      = len(clean)

    samples = [
        clean.loc[clean[factor] == g, dep_var].values.astype(float)
        for g in groups
    ]
    h_stat, p_val = stats.kruskal(*samples)

    # eta-squared (H-based)
    eta2 = (h_stat - k + 1) / (N - k) if N > k else float("nan")

    rows = {
        "Dependent Variable": dep_var,
        "Factor":             factor,
        "k (groups)":         str(k),
        "N (total)":          str(N),
        "H Statistic":        fv(h_stat, digits),
        "df":                 str(k - 1),
        "p-value":            fmt_p(p_val),
        "Significance":       sig_stars(p_val),
        "Eta-Sq (approx.)":       fv(eta2, digits),
        "Effect Size":        etasq_label(max(eta2, 0)),
    }

    # Pairwise Mann-Whitney with Bonferroni
    pairs = list(combinations(range(k), 2))
    n_comp = len(pairs)
    ph_rows = []
    for i, j in pairs:
        u_stat, p_raw = stats.mannwhitneyu(samples[i], samples[j], alternative="two-sided")
        p_adj = min(p_raw * n_comp, 1.0)
        ph_rows.append({
            "Group 1":  str(groups[i]),
            "Group 2":  str(groups[j]),
            "U":        fv(float(u_stat), digits),
            "p (raw)":  fmt_p(p_raw),
            "p (Bonferroni)": fmt_p(p_adj),
            "Sig":      sig_stars(p_adj),
        })
    ph_df = pd.DataFrame(ph_rows)
    ph_df.index = range(1, len(ph_df) + 1)

    # Group medians
    gm_rows = [
        {"Group": str(g), "n": len(s), "Median": fv(float(np.median(s)), digits),
         "IQR": fv(float(np.percentile(s,75) - np.percentile(s,25)), digits)}
        for g, s in zip(groups, samples)
    ]
    gm_df = pd.DataFrame(gm_rows).set_index("Group")

    narr = (
        f"A Kruskal-Wallis test examined differences in '{dep_var}' across "
        f"{k} groups (N = {N}).  "
        f"The test was {sig_label(p_val)} "
        f"(H({k-1}) = {fv(h_stat,digits)}, p = {fmt_p(p_val)}).  "
        f"The approximate effect size was {etasq_label(max(eta2,0))} (Eta-Sq ~ {fv(eta2,digits)}).  "
        "Pairwise Mann-Whitney comparisons (Bonferroni-corrected) are shown below."
    )

    return EasyStatResult(
        title="Kruskal-Wallis Test",
        subtitle=f"Dependent: {dep_var}  |  Factor: {factor}  |  N = {N}",
        table=_kv_table(rows),
        narrative=narr,
        raw=(h_stat, p_val),
        extra_tables=[
            ("Group Medians", gm_df),
            ("Pairwise Comparisons (Bonferroni-corrected)", ph_df),
        ],
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Internal helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _kv_table(d: dict) -> pd.DataFrame:
    """Build a two-column (Statistic / Value) DataFrame."""
    df = pd.DataFrame({"Statistic": list(d.keys()), "Value": list(d.values())})
    return df.set_index("Statistic")


def _check_col(data: pd.DataFrame, col: str):
    if col not in data.columns:
        raise ValueError(f"Column '{col}' not found in data.")


def _check_alt(alt: str):
    if alt not in ("two-sided", "less", "greater"):
        raise ValueError("alternative must be 'two-sided', 'less', or 'greater'.")


def _ci_pct(conf_level: float) -> int:
    return int(conf_level * 100)


def _z_pvalue(z: float, alternative: str) -> float:
    if alternative == "two-sided":
        return float(2 * (1 - stats.norm.cdf(abs(z))))
    if alternative == "less":
        return float(stats.norm.cdf(z))
    return float(1 - stats.norm.cdf(z))


# make r_label importable from this module for easy_wilcox
from ._formatting import r_label  # noqa: E402
