"""
easystat — Automated Statistical Analysis & Narrative Reporting
===============================================================
A Python port of the EasyStat R package.

A single function call delivers:
  • the statistical result
  • a plain-language narrative interpretation
  • publication-ready tables
  • optional Word document export

p-values are reported in the 0–1 range, rounded to 4 decimal places.
Raw model objects retain original numeric precision.

Quick start
-----------
>>> import pandas as pd
>>> from easystat import easy_describe, easy_ttest, easy_anova
>>>
>>> df = pd.read_csv("data.csv")
>>> easy_describe(df)
>>> easy_ttest(df, x="score", group="treatment")
>>> easy_anova(df, dep_var="score", factor="group")
"""

from .descriptive import easy_describe, easy_group_summary
from .inferential import (
    easy_ttest,
    easy_ztest,
    easy_ftest,
    easy_anova,
    easy_chisq,
    easy_wilcox,
    easy_kruskal,
)
from .regression import easy_regression, easy_logistic_regression
from .correlation import easy_correlation
from .visualization import (
    theme_easystat,
    easy_histogram,
    easy_boxplot,
    easy_scatter,
    easy_barplot,
    easy_qqplot,
    easy_density,
    easy_correlation_heatmap,
    easy_regression_diagnostics,
    easy_odds_ratio_plot,
    easy_autoplot,
)
from .export import export_to_word
from ._core import EasyStatResult
from .datasets import (
    load_iris,
    load_mtcars,
    load_blood_pressure,
    load_titanic,
    load_students,
    load_airquality,
    load_clinical_trial,
    load_diabetes,
    load_dataset,
    list_datasets,
)

__version__ = "1.0.0"
__author__  = "Mahesh Divakaran"
__email__   = "imaheshdivakaran@gmail.com"

__all__ = [
    # Descriptive
    "easy_describe",
    "easy_group_summary",
    # Inferential
    "easy_ttest",
    "easy_ztest",
    "easy_ftest",
    "easy_anova",
    "easy_chisq",
    "easy_wilcox",
    "easy_kruskal",
    # Regression
    "easy_regression",
    "easy_logistic_regression",
    # Correlation
    "easy_correlation",
    # Visualization
    "theme_easystat",
    "easy_histogram",
    "easy_boxplot",
    "easy_scatter",
    "easy_barplot",
    "easy_qqplot",
    "easy_density",
    "easy_correlation_heatmap",
    "easy_regression_diagnostics",
    "easy_odds_ratio_plot",
    "easy_autoplot",
    # Export
    "export_to_word",
    # Core class
    "EasyStatResult",
    # Datasets
    "load_iris",
    "load_mtcars",
    "load_blood_pressure",
    "load_titanic",
    "load_students",
    "load_airquality",
    "load_clinical_trial",
    "load_diabetes",
    "load_dataset",
    "list_datasets",
]
