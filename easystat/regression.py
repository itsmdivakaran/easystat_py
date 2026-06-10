"""Regression models: easy_regression(), easy_logistic_regression()."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy import stats

from ._core import EasyStatResult
from ._formatting import fmt_p, fv, sig_stars, sig_label, r2_label


# ═══════════════════════════════════════════════════════════════════════════════
#  Linear regression
# ═══════════════════════════════════════════════════════════════════════════════

def easy_regression(
    data: pd.DataFrame,
    dep_var: str,
    predictors: list[str],
    conf_level: float = 0.95,
    digits: int = 4,
) -> EasyStatResult:
    """Multiple linear regression with ANOVA table, coefficients, and diagnostics.

    Parameters
    ----------
    data       : pandas DataFrame
    dep_var    : numeric dependent variable
    predictors : list of predictor column names
    conf_level : confidence level for coefficient CIs
    digits     : decimal places
    """
    import statsmodels.api as sm

    if dep_var not in data.columns:
        raise ValueError(f"Column '{dep_var}' not found.")
    missing = [p for p in predictors if p not in data.columns]
    if missing:
        raise ValueError(f"Predictor column(s) not found: {missing}")

    cols   = [dep_var] + list(predictors)
    clean  = data[cols].dropna()
    N      = len(clean)
    k      = len(predictors)

    y = clean[dep_var].values.astype(float)
    X = sm.add_constant(clean[predictors].values.astype(float))

    model = sm.OLS(y, X).fit()

    r2      = float(model.rsquared)
    r2_adj  = float(model.rsquared_adj)
    F_stat  = float(model.fvalue)
    F_p     = float(model.f_pvalue)
    aic     = float(model.aic)
    bic     = float(model.bic)
    rmse    = math.sqrt(float(model.mse_resid))

    alpha = 1 - conf_level
    ci    = model.conf_int(alpha=alpha)

    # ── Model summary table ──────────────────────────────────────────────────
    summary_rows = {
        "Dependent Variable":  dep_var,
        "Predictors":          ", ".join(predictors),
        "N":                   str(N),
        "k (predictors)":      str(k),
        "R²":                  fv(r2, digits),
        "Adjusted R²":         fv(r2_adj, digits),
        "R² Interpretation":   r2_label(r2),
        "F-statistic":         fv(F_stat, digits),
        "F p-value":           fmt_p(F_p),
        "F Significance":      sig_stars(F_p),
        "RMSE":                fv(rmse, digits),
        "AIC":                 fv(aic, digits),
        "BIC":                 fv(bic, digits),
    }

    # ── Coefficient table ────────────────────────────────────────────────────
    coef_names = ["(Intercept)"] + list(predictors)
    coef_rows  = []
    for i, name in enumerate(coef_names):
        b    = float(model.params[i])
        se   = float(model.bse[i])
        t    = float(model.tvalues[i])
        p    = float(model.pvalues[i])
        lo   = float(ci.iloc[i, 0])
        hi   = float(ci.iloc[i, 1])
        coef_rows.append({
            "Predictor": name,
            "B (coef)":  fv(b, digits),
            "SE":        fv(se, digits),
            "t":         fv(t, digits),
            "p-value":   fmt_p(p),
            "Sig":       sig_stars(p),
            f"{_ci_pct(conf_level)}% CI Lower": fv(lo, digits),
            f"{_ci_pct(conf_level)}% CI Upper": fv(hi, digits),
        })
    coef_df = pd.DataFrame(coef_rows).set_index("Predictor")

    # Standardised betas (exclude intercept)
    std_y = float(np.std(y, ddof=1))
    std_x = [float(np.std(clean[p].values, ddof=1)) for p in predictors]
    betas = [
        float(model.params[i + 1]) * std_x[i] / std_y if std_y > 0 else float("nan")
        for i in range(k)
    ]
    std_rows = [{"Predictor": p, "Beta (standardised)": fv(b, digits)}
                for p, b in zip(predictors, betas)]
    std_df = pd.DataFrame(std_rows).set_index("Predictor")

    # ── ANOVA table ──────────────────────────────────────────────────────────
    ss_model  = float(model.ess)
    ss_resid  = float(model.ssr)
    ss_total  = ss_model + ss_resid
    df_model  = k
    df_resid  = N - k - 1
    ms_model  = ss_model / df_model  if df_model  > 0 else float("nan")
    ms_resid  = ss_resid / df_resid  if df_resid  > 0 else float("nan")

    anova_rows = [
        {"Source": "Regression", "SS": fv(ss_model, digits), "df": str(df_model),
         "MS": fv(ms_model, digits), "F": fv(F_stat, digits), "p-value": fmt_p(F_p)},
        {"Source": "Residual",   "SS": fv(ss_resid, digits), "df": str(df_resid),
         "MS": fv(ms_resid, digits), "F": "",                "p-value": ""},
        {"Source": "Total",      "SS": fv(ss_total, digits), "df": str(df_model+df_resid),
         "MS": "",                   "F": "",                "p-value": ""},
    ]
    anova_df = pd.DataFrame(anova_rows).set_index("Source")

    # ── Narrative ────────────────────────────────────────────────────────────
    sig_preds = [
        coef_names[i+1]
        for i in range(k)
        if float(model.pvalues[i+1]) < 0.05
    ]
    narr = (
        f"A multiple linear regression was conducted to predict '{dep_var}' "
        f"from {k} predictor(s): {', '.join(predictors)} (N = {N}).  "
        f"The model was {sig_label(F_p)}, accounting for a {r2_label(r2)} proportion "
        f"of variance (R² = {fv(r2,digits)}, Adjusted R² = {fv(r2_adj,digits)}, "
        f"F({df_model}, {df_resid}) = {fv(F_stat,digits)}, p = {fmt_p(F_p)}).  "
    )
    if sig_preds:
        narr += (
            f"Statistically significant predictor(s): {', '.join(sig_preds)}.  "
        )
    else:
        narr += "No individual predictor reached statistical significance.  "
    narr += f"RMSE = {fv(rmse,digits)}, AIC = {fv(aic,digits)}, BIC = {fv(bic,digits)}."

    return EasyStatResult(
        title="Multiple Linear Regression",
        subtitle=f"Dependent: {dep_var}  |  Predictors: {', '.join(predictors)}  |  N = {N}",
        table=_kv_table(summary_rows),
        narrative=narr,
        raw=model,
        extra_tables=[
            ("Coefficients", coef_df),
            ("Standardised Coefficients (Beta)", std_df),
            ("ANOVA Table", anova_df),
        ],
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Logistic regression
# ═══════════════════════════════════════════════════════════════════════════════

def easy_logistic_regression(
    data: pd.DataFrame,
    dep_var: str,
    predictors: list[str],
    conf_level: float = 0.95,
    digits: int = 4,
) -> EasyStatResult:
    """Binary logistic regression with odds ratios and classification table.

    Parameters
    ----------
    data       : pandas DataFrame
    dep_var    : binary outcome column (0/1 or two-level categorical)
    predictors : list of predictor column names
    conf_level : confidence level for OR confidence intervals
    digits     : decimal places
    """
    import statsmodels.api as sm
    import warnings

    if dep_var not in data.columns:
        raise ValueError(f"Column '{dep_var}' not found.")
    missing = [p for p in predictors if p not in data.columns]
    if missing:
        raise ValueError(f"Predictor column(s) not found: {missing}")

    cols  = [dep_var] + list(predictors)
    clean = data[cols].dropna().copy()

    # Encode binary outcome
    y_raw = clean[dep_var]
    unique_vals = sorted(y_raw.unique())
    if len(unique_vals) != 2:
        raise ValueError(f"'{dep_var}' must be binary (exactly 2 unique values).")
    if set(unique_vals) != {0, 1}:
        clean["__y__"] = (y_raw == unique_vals[1]).astype(int)
        ref_label, pos_label = str(unique_vals[0]), str(unique_vals[1])
    else:
        clean["__y__"] = y_raw.astype(int)
        ref_label, pos_label = "0", "1"

    N  = len(clean)
    k  = len(predictors)
    y  = clean["__y__"].values
    X  = sm.add_constant(clean[predictors].values.astype(float))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.Logit(y, X).fit(disp=False)

    alpha = 1 - conf_level
    ci    = model.conf_int(alpha=alpha)
    or_ci = np.exp(ci)

    # ── Model summary ────────────────────────────────────────────────────────
    ll_null  = float(model.llnull)
    ll_model = float(model.llf)
    mcf_r2   = 1 - (ll_model / ll_null) if ll_null != 0 else float("nan")
    chi2_lr  = -2 * (ll_null - ll_model)
    df_lr    = k
    p_lr     = float(stats.chi2.sf(chi2_lr, df_lr))

    summary_rows = {
        "Dependent Variable":    dep_var,
        "Reference Class":       ref_label,
        "Positive Class":        pos_label,
        "Predictors":            ", ".join(predictors),
        "N":                     str(N),
        "k (predictors)":        str(k),
        "Log-Likelihood (null)": fv(ll_null, digits),
        "Log-Likelihood (model)": fv(ll_model, digits),
        "McFadden R²":           fv(mcf_r2, digits),
        "LR Chi-sq":                 fv(chi2_lr, digits),
        "LR df":                 str(df_lr),
        "LR p-value":            fmt_p(p_lr),
        "LR Significance":       sig_stars(p_lr),
        "AIC":                   fv(float(model.aic), digits),
        "BIC":                   fv(float(model.bic), digits),
    }

    # ── OR table ─────────────────────────────────────────────────────────────
    coef_names = ["(Intercept)"] + list(predictors)
    or_rows = []
    for i, name in enumerate(coef_names):
        b    = float(model.params[i])
        se   = float(model.bse[i])
        z    = float(model.tvalues[i])
        p    = float(model.pvalues[i])
        OR   = math.exp(b)
        lo   = float(or_ci.iloc[i, 0])
        hi   = float(or_ci.iloc[i, 1])
        or_rows.append({
            "Predictor":    name,
            "B (coef)":     fv(b, digits),
            "SE":           fv(se, digits),
            "z":            fv(z, digits),
            "p-value":      fmt_p(p),
            "Sig":          sig_stars(p),
            "OR (exp[B])":  fv(OR, digits),
            f"{_ci_pct(conf_level)}% CI Lower (OR)": fv(lo, digits),
            f"{_ci_pct(conf_level)}% CI Upper (OR)": fv(hi, digits),
        })
    or_df = pd.DataFrame(or_rows).set_index("Predictor")

    # ── Classification table ──────────────────────────────────────────────────
    y_pred_prob = model.predict(X)
    y_pred      = (y_pred_prob >= 0.5).astype(int)
    tp = int(np.sum((y == 1) & (y_pred == 1)))
    tn = int(np.sum((y == 0) & (y_pred == 0)))
    fp = int(np.sum((y == 0) & (y_pred == 1)))
    fn = int(np.sum((y == 1) & (y_pred == 0)))
    accuracy    = (tp + tn) / N
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    ppv         = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    npv         = tn / (tn + fn) if (tn + fn) > 0 else float("nan")

    cls_rows = {
        "True Positive (TP)":  str(tp),
        "True Negative (TN)":  str(tn),
        "False Positive (FP)": str(fp),
        "False Negative (FN)": str(fn),
        "Accuracy":            fv(accuracy, digits),
        "Sensitivity (Recall)": fv(sensitivity, digits),
        "Specificity":          fv(specificity, digits),
        "PPV (Precision)":      fv(ppv, digits),
        "NPV":                  fv(npv, digits),
    }
    cls_df = _kv_table(cls_rows)

    # ── Narrative ─────────────────────────────────────────────────────────────
    sig_preds = [
        coef_names[i+1]
        for i in range(k)
        if float(model.pvalues[i+1]) < 0.05
    ]
    narr = (
        f"Binary logistic regression was used to predict '{dep_var}' "
        f"(reference = '{ref_label}', outcome = '{pos_label}') "
        f"from {k} predictor(s): {', '.join(predictors)} (N = {N}).  "
        f"The overall model was {sig_label(p_lr)} "
        f"(LR Chi-sq({df_lr}) = {fv(chi2_lr,digits)}, p = {fmt_p(p_lr)}, "
        f"McFadden R² = {fv(mcf_r2,digits)}).  "
    )
    if sig_preds:
        narr += f"Significant predictor(s): {', '.join(sig_preds)}.  "
    else:
        narr += "No individual predictor reached statistical significance.  "
    narr += (
        f"The model correctly classified {fv(accuracy*100, 1)}% of cases "
        f"(sensitivity = {fv(sensitivity,digits)}, specificity = {fv(specificity,digits)})."
    )

    return EasyStatResult(
        title="Binary Logistic Regression",
        subtitle=f"Outcome: {dep_var} ({pos_label} vs {ref_label})  |  N = {N}",
        table=_kv_table(summary_rows),
        narrative=narr,
        raw=model,
        extra_tables=[
            ("Coefficients and Odds Ratios", or_df),
            ("Classification Table", cls_df),
        ],
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _kv_table(d: dict) -> pd.DataFrame:
    df = pd.DataFrame({"Statistic": list(d.keys()), "Value": list(d.values())})
    return df.set_index("Statistic")


def _ci_pct(conf_level: float) -> int:
    return int(conf_level * 100)
