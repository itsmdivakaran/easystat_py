# easystat

**Automated Statistical Analysis & Narrative Reporting for Python**

[![PyPI version](https://img.shields.io/pypi/v/easystat.svg)](https://pypi.org/project/easystat/)
[![Python](https://img.shields.io/pypi/pyversions/easystat.svg)](https://pypi.org/project/easystat/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

> A Python port of the [EasyStat R package](https://easystat.hidata.co.in/).  
> One function call — statistical result + plain-language narrative + publication-ready tables.

---

## What is easystat?

`easystat` bridges the gap between raw statistical output and actionable insight.
Every function returns an **`EasyStatResult`** object that simultaneously delivers:

- The **statistical result** (test statistic, p-value, effect size, confidence intervals)
- A **plain-language narrative** interpretation ready to paste into a report
- A **publication-ready table** displayed in the terminal (Rich) or Jupyter notebook (HTML)
- Optional **Word document export** via `export_to_word()`

P-values are displayed in the 0-1 range, rounded to 4 decimal places.  
Values below 0.0001 are shown as `< 0.0001`.  
Raw model objects stored in `result.raw` retain full numeric precision.

---

## Installation

```bash
pip install easystat
```

**Dependencies** (installed automatically):

```
pandas  numpy  scipy  statsmodels  matplotlib  seaborn  rich  tabulate  python-docx
```

---

## Quick Start

```python
import pandas as pd
from easystat import load_iris, easy_describe, easy_ttest, easy_anova

df = load_iris()

# Descriptive statistics -- 21 statistics per variable
easy_describe(df, vars=["sepal_length", "petal_length"]).show()

# Independent t-test with Cohen's d
result = easy_ttest(df, x="sepal_length", group="species")
result.show()

# One-way ANOVA with Tukey post-hoc
easy_anova(df, dep_var="petal_length", factor="species").show()

# Export any result to Word
result.export_to_word("my_results.docx")
```

### Sample Output

```
---- Independent Samples t-Test (Welch's) ----
  Variable: sepal_length  |  Groups: setosa vs versicolor  |  N = 100

  Statistic            Value
  --------------------------------
  Group 1              setosa
  Group 2              versicolor
  n (Group 1)          50
  n (Group 2)          50
  Mean (setosa)        5.0060
  SD (setosa)          0.3525
  Mean (versicolor)    5.9360
  SD (versicolor)      0.5162
  Mean Difference      -0.9300
  95% CI Lower         -1.1060
  95% CI Upper         -0.7540
  t-statistic          -10.5210
  df (Welch)           86.54
  p-value              < 0.0001
  Significance         ***
  Cohen's d            -2.1009
  Effect Size          large

  An independent samples t-test (Welch's) compared 'sepal_length'
  between 'setosa' (M = 5.0060, SD = 0.3525, n = 50) and 'versicolor'
  (M = 5.9360, SD = 0.5162, n = 50). The mean difference was -0.9300
  (95% CI [-1.1060, -0.7540]). The difference was statistically
  significant (t(86.54) = -10.5210, p < 0.0001). The effect size was
  large (Cohen's d = -2.1009).
------------------------------------------------------
```

---

## Functions

### Descriptive Statistics

| Function | Description |
|---|---|
| `easy_describe(data, vars)` | 21-statistic summary including normality and outlier detection |
| `easy_group_summary(data, var, group)` | Stratified descriptives by grouping factor |

### Inferential Tests

| Function | Description |
|---|---|
| `easy_ttest(data, x, group, ...)` | Independent / paired / one-sample t-test with Cohen's d |
| `easy_ztest(data, x, group, ...)` | One / two-sample z-test with Cohen's d |
| `easy_ftest(data, x, group)` | Levene + Bartlett variance-equality tests |
| `easy_anova(data, dep_var, factor)` | One-way ANOVA, eta-squared, Tukey HSD post-hoc |
| `easy_chisq(data, x, y)` | Chi-square test of independence with Cramer's V |
| `easy_wilcox(data, x, group, ...)` | Mann-Whitney U / Wilcoxon signed-rank |
| `easy_kruskal(data, dep_var, factor)` | Kruskal-Wallis + Bonferroni pairwise follow-up |

### Regression

| Function | Description |
|---|---|
| `easy_regression(data, dep_var, predictors)` | OLS regression: R-squared, ANOVA table, standardised betas |
| `easy_logistic_regression(data, dep_var, predictors)` | Binary logistic: odds ratios, classification table |

### Correlation

| Function | Description |
|---|---|
| `easy_correlation(data, vars, method)` | Pearson / Spearman / Kendall with Fisher-z CIs |

### Visualisation

| Function | Description |
|---|---|
| `easy_histogram(data, var)` | Histogram with optional KDE overlay |
| `easy_boxplot(data, var, group)` | Box-and-whisker, grouped, with jitter |
| `easy_scatter(data, x, y)` | Scatter plot with optional OLS line |
| `easy_barplot(data, var, group)` | Group means with SE / SD / 95% CI error bars |
| `easy_qqplot(data, var)` | Normal Q-Q probability plot |
| `easy_density(data, vars)` | Kernel density plot, multi-variable |
| `easy_correlation_heatmap(data, vars)` | Annotated correlation matrix heatmap |
| `easy_regression_diagnostics(model)` | 4-panel residual diagnostics |
| `easy_odds_ratio_plot(model)` | Forest plot of logistic regression odds ratios |
| `easy_autoplot(data, x, y)` | Smart dispatch to the most appropriate plot |
| `theme_easystat()` | Apply consistent EasyStat theme to all plots |

### Export

| Function | Description |
|---|---|
| `export_to_word(result, filename)` | Write any result to a styled Word (.docx) file |

---

## Built-in Datasets

```python
from easystat import list_datasets, load_dataset

list_datasets()           # show all available datasets
df = load_dataset("iris") # load by name
```

| Name | Size | Best for |
|---|---|---|
| `load_iris()` | 150 x 5 | ANOVA, t-test, correlation, scatter |
| `load_mtcars()` | 32 x 12 | Linear regression, correlation heatmap |
| `load_blood_pressure()` | 80 x 6 | Paired t-test, Wilcoxon, variance tests |
| `load_titanic()` | 200 x 7 | Logistic regression, chi-square |
| `load_students()` | 300 x 9 | ANOVA, t-test, correlation |
| `load_airquality()` | 153 x 7 | Regression, histogram, Q-Q plot |
| `load_clinical_trial()` | 120 x 6 | ANOVA, Kruskal-Wallis, boxplot |
| `load_diabetes()` | 200 x 9 | Logistic regression, descriptives |

---

## Output Formats

### Terminal (Rich)

```python
result.show()
```

Beautifully formatted tables with colour-coded headers, significance stars,
and an italic narrative block -- all rendered via [Rich](https://rich.readthedocs.io/).

### Jupyter Notebook (HTML)

Results auto-display as styled HTML tables when returned in a Jupyter cell:

```python
result  # auto-renders HTML in Jupyter
```

### Word Document

```python
result.export_to_word("analysis.docx")
```

Exports with a blue heading, formatted table (matching EasyStat style),
and an italic narrative paragraph.

### Raw Model Object

```python
result.raw          # scipy / statsmodels model with full precision
result.table        # pandas DataFrame of the primary results table
result.narrative    # plain string of the interpretation
```

---

## Examples

### Linear Regression

```python
from easystat import load_mtcars, easy_regression

df = load_mtcars()
easy_regression(df, dep_var="mpg", predictors=["wt", "hp", "disp"]).show()
```

### Logistic Regression

```python
from easystat import load_diabetes, easy_logistic_regression

df = load_diabetes()
easy_logistic_regression(df, dep_var="outcome",
                         predictors=["glucose", "bmi", "age"]).show()
```

### Chi-square

```python
from easystat import load_titanic, easy_chisq

df = load_titanic()
easy_chisq(df, x="sex", y="survived").show()
```

### Correlation Heatmap

```python
from easystat import load_iris, easy_correlation_heatmap

df = load_iris()
easy_correlation_heatmap(df, vars=["sepal_length","sepal_width",
                                    "petal_length","petal_width"])
```

---

## Requirements

- Python >= 3.9
- pandas >= 1.5
- numpy >= 1.21
- scipy >= 1.9
- statsmodels >= 0.14
- matplotlib >= 3.5
- seaborn >= 0.12
- rich >= 13.0
- tabulate >= 0.9
- python-docx >= 0.8

---

## Author

**Mahesh Divakaran**  
Email: imaheshdivakaran@gmail.com  
GitHub: [github.com/itsmdivakaran/easystat_py](https://github.com/itsmdivakaran/easystat_py)  
R package: [easystat.hidata.co.in](https://easystat.hidata.co.in/)

---

## License

MIT License -- see [LICENSE](LICENSE) for details.
