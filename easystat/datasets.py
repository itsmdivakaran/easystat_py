"""Built-in sample datasets for easystat.

Each loader returns a pandas DataFrame ready for use with any easystat function.

Datasets
--------
load_iris()           – 150 obs, Fisher's classic flower measurements
load_mtcars()         – 32 obs, Motor Trend car road test data
load_blood_pressure() – 80 obs, paired pre/post BP study across two groups
load_titanic()        – 200 obs, Titanic passenger survival (simulated subset)
load_students()       – 300 obs, student exam performance data
load_airquality()     – 153 obs, New York air quality measurements
load_clinical_trial() – 120 obs, three-arm randomised clinical trial
load_diabetes()       – 200 obs, diabetes screening data

Convenience
-----------
list_datasets()           – print a summary of all available datasets
load_dataset(name)        – load any dataset by name string
"""
from __future__ import annotations

import io
import numpy as np
import pandas as pd


# ══════════════════════════════════════════════════════════════════════════════
#  1. Iris  (real data, public domain — Fisher 1936)
# ══════════════════════════════════════════════════════════════════════════════

def load_iris() -> pd.DataFrame:
    """Fisher's Iris dataset (150 observations, 5 variables).

    Variables
    ---------
    sepal_length : float — sepal length in cm
    sepal_width  : float — sepal width in cm
    petal_length : float — petal length in cm
    petal_width  : float — petal width in cm
    species      : str   — setosa | versicolor | virginica

    Suggested functions
    -------------------
    easy_describe, easy_group_summary, easy_ttest, easy_anova,
    easy_correlation, easy_scatter, easy_boxplot, easy_qqplot
    """
    _raw = (
        "5.1,3.5,1.4,0.2,setosa\n4.9,3.0,1.4,0.2,setosa\n4.7,3.2,1.3,0.2,setosa\n"
        "4.6,3.1,1.5,0.2,setosa\n5.0,3.6,1.4,0.2,setosa\n5.4,3.9,1.7,0.4,setosa\n"
        "4.6,3.4,1.4,0.3,setosa\n5.0,3.4,1.5,0.2,setosa\n4.4,2.9,1.4,0.2,setosa\n"
        "4.9,3.1,1.5,0.1,setosa\n5.4,3.7,1.5,0.2,setosa\n4.8,3.4,1.6,0.2,setosa\n"
        "4.8,3.0,1.4,0.1,setosa\n4.3,3.0,1.1,0.1,setosa\n5.8,4.0,1.2,0.2,setosa\n"
        "5.7,4.4,1.5,0.4,setosa\n5.4,3.9,1.3,0.4,setosa\n5.1,3.5,1.4,0.3,setosa\n"
        "5.7,3.8,1.7,0.3,setosa\n5.1,3.8,1.5,0.3,setosa\n5.4,3.4,1.7,0.2,setosa\n"
        "5.1,3.7,1.5,0.4,setosa\n4.6,3.6,1.0,0.2,setosa\n5.1,3.3,1.7,0.5,setosa\n"
        "4.8,3.4,1.9,0.2,setosa\n5.0,3.0,1.6,0.2,setosa\n5.0,3.4,1.6,0.4,setosa\n"
        "5.2,3.5,1.5,0.2,setosa\n5.2,3.4,1.4,0.2,setosa\n4.7,3.2,1.6,0.2,setosa\n"
        "4.8,3.1,1.6,0.2,setosa\n5.4,3.4,1.5,0.4,setosa\n5.2,4.1,1.5,0.1,setosa\n"
        "5.5,4.2,1.4,0.2,setosa\n4.9,3.1,1.5,0.2,setosa\n5.0,3.2,1.2,0.2,setosa\n"
        "5.5,3.5,1.3,0.2,setosa\n4.9,3.6,1.4,0.1,setosa\n4.4,3.0,1.3,0.2,setosa\n"
        "5.1,3.4,1.5,0.2,setosa\n5.0,3.5,1.3,0.3,setosa\n4.5,2.3,1.3,0.3,setosa\n"
        "4.4,3.2,1.3,0.2,setosa\n5.0,3.5,1.6,0.6,setosa\n5.1,3.8,1.9,0.4,setosa\n"
        "4.8,3.0,1.4,0.3,setosa\n5.1,3.8,1.6,0.2,setosa\n4.6,3.2,1.4,0.2,setosa\n"
        "5.3,3.7,1.5,0.2,setosa\n5.0,3.3,1.4,0.2,setosa\n"
        "7.0,3.2,4.7,1.4,versicolor\n6.4,3.2,4.5,1.5,versicolor\n"
        "6.9,3.1,4.9,1.5,versicolor\n5.5,2.3,4.0,1.3,versicolor\n"
        "6.5,2.8,4.6,1.5,versicolor\n5.7,2.8,4.5,1.3,versicolor\n"
        "6.3,3.3,4.7,1.6,versicolor\n4.9,2.4,3.3,1.0,versicolor\n"
        "6.6,2.9,4.6,1.3,versicolor\n5.2,2.7,3.9,1.4,versicolor\n"
        "5.0,2.0,3.5,1.0,versicolor\n5.9,3.0,4.2,1.5,versicolor\n"
        "6.0,2.2,4.0,1.0,versicolor\n6.1,2.9,4.7,1.4,versicolor\n"
        "5.6,2.9,3.6,1.3,versicolor\n6.7,3.1,4.4,1.4,versicolor\n"
        "5.6,3.0,4.5,1.5,versicolor\n5.8,2.7,4.1,1.0,versicolor\n"
        "6.2,2.2,4.5,1.5,versicolor\n5.6,2.5,3.9,1.1,versicolor\n"
        "5.9,3.2,4.8,1.8,versicolor\n6.1,2.8,4.0,1.3,versicolor\n"
        "6.3,2.5,4.9,1.5,versicolor\n6.1,2.8,4.7,1.2,versicolor\n"
        "6.4,2.9,4.3,1.3,versicolor\n6.6,3.0,4.4,1.4,versicolor\n"
        "6.8,2.8,4.8,1.4,versicolor\n6.7,3.0,5.0,1.7,versicolor\n"
        "6.0,2.9,4.5,1.5,versicolor\n5.7,2.6,3.5,1.0,versicolor\n"
        "5.5,2.4,3.8,1.1,versicolor\n5.5,2.4,3.7,1.0,versicolor\n"
        "5.8,2.7,3.9,1.2,versicolor\n6.0,2.7,5.1,1.6,versicolor\n"
        "5.4,3.0,4.5,1.5,versicolor\n6.0,3.4,4.5,1.6,versicolor\n"
        "6.7,3.1,4.7,1.5,versicolor\n6.3,2.3,4.4,1.3,versicolor\n"
        "5.6,3.0,4.1,1.3,versicolor\n5.5,2.5,4.0,1.3,versicolor\n"
        "5.5,2.6,4.4,1.2,versicolor\n6.1,3.0,4.6,1.4,versicolor\n"
        "5.8,2.6,4.0,1.2,versicolor\n5.0,2.3,3.3,1.0,versicolor\n"
        "5.6,2.7,4.2,1.3,versicolor\n5.7,3.0,4.2,1.2,versicolor\n"
        "5.7,2.9,4.2,1.3,versicolor\n6.2,2.9,4.3,1.3,versicolor\n"
        "5.1,2.5,3.0,1.1,versicolor\n5.7,2.8,4.1,1.3,versicolor\n"
        "6.3,3.3,6.0,2.5,virginica\n5.8,2.7,5.1,1.9,virginica\n"
        "7.1,3.0,5.9,2.1,virginica\n6.3,2.9,5.6,1.8,virginica\n"
        "6.5,3.0,5.8,2.2,virginica\n7.6,3.0,6.6,2.1,virginica\n"
        "4.9,2.5,4.5,1.7,virginica\n7.3,2.9,6.3,1.8,virginica\n"
        "6.7,2.5,5.8,1.8,virginica\n7.2,3.6,6.1,2.5,virginica\n"
        "6.5,3.2,5.1,2.0,virginica\n6.4,2.7,5.3,1.9,virginica\n"
        "6.8,3.0,5.5,2.1,virginica\n5.7,2.5,5.0,2.0,virginica\n"
        "5.8,2.8,5.1,2.4,virginica\n6.4,3.2,5.3,2.3,virginica\n"
        "6.5,3.0,5.5,1.8,virginica\n7.7,3.8,6.7,2.2,virginica\n"
        "7.7,2.6,6.9,2.3,virginica\n6.0,2.2,5.0,1.5,virginica\n"
        "6.9,3.2,5.7,2.3,virginica\n5.6,2.8,4.9,2.0,virginica\n"
        "7.7,2.8,6.7,2.0,virginica\n6.3,2.7,4.9,1.8,virginica\n"
        "6.7,3.3,5.7,2.1,virginica\n7.2,3.2,6.0,1.8,virginica\n"
        "6.2,2.8,4.8,1.8,virginica\n6.1,3.0,4.9,1.8,virginica\n"
        "6.4,2.8,5.6,2.1,virginica\n7.2,3.0,5.8,1.6,virginica\n"
        "7.4,2.8,6.1,1.9,virginica\n7.9,3.8,6.4,2.0,virginica\n"
        "6.4,2.8,5.6,2.2,virginica\n6.3,2.8,5.1,1.5,virginica\n"
        "6.1,2.6,5.6,1.4,virginica\n7.7,3.0,6.1,2.3,virginica\n"
        "6.3,3.4,5.6,2.4,virginica\n6.4,3.1,5.5,1.8,virginica\n"
        "6.0,3.0,4.8,1.8,virginica\n6.9,3.1,5.4,2.1,virginica\n"
        "6.7,3.1,5.6,2.4,virginica\n6.9,3.1,5.1,2.3,virginica\n"
        "5.8,2.7,5.1,1.9,virginica\n6.8,3.2,5.9,2.3,virginica\n"
        "6.7,3.3,5.7,2.5,virginica\n6.7,3.0,5.2,2.3,virginica\n"
        "6.3,2.5,5.0,1.9,virginica\n6.5,3.0,5.2,2.0,virginica\n"
        "6.2,3.4,5.4,2.3,virginica\n5.9,3.0,5.1,1.8,virginica\n"
    )
    df = pd.read_csv(
        io.StringIO(_raw),
        header=None,
        names=["sepal_length", "sepal_width", "petal_length", "petal_width", "species"],
    )
    return df.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
#  2. MTCars  (real data, public domain — Henderson & Velleman 1981)
# ══════════════════════════════════════════════════════════════════════════════

def load_mtcars() -> pd.DataFrame:
    """Motor Trend Car Road Tests dataset (32 observations, 12 variables).

    Variables
    ---------
    name  : str   — car model name
    mpg   : float — miles per gallon
    cyl   : int   — number of cylinders (4, 6, 8)
    disp  : float — displacement (cu. in.)
    hp    : int   — gross horsepower
    drat  : float — rear axle ratio
    wt    : float — weight (1000 lbs)
    qsec  : float — quarter-mile time (sec)
    vs    : int   — engine type (0=V-shaped, 1=straight)
    am    : int   — transmission (0=automatic, 1=manual)
    gear  : int   — number of forward gears
    carb  : int   — number of carburetors

    Suggested functions
    -------------------
    easy_regression, easy_correlation, easy_correlation_heatmap,
    easy_ttest (am), easy_anova (cyl), easy_scatter
    """
    _raw = (
        "Mazda RX4,21.0,6,160.0,110,3.90,2.620,16.46,0,1,4,4\n"
        "Mazda RX4 Wag,21.0,6,160.0,110,3.90,2.875,17.02,0,1,4,4\n"
        "Datsun 710,22.8,4,108.0,93,3.85,2.320,18.61,1,1,4,1\n"
        "Hornet 4 Drive,21.4,6,258.0,110,3.08,3.215,19.44,1,0,3,1\n"
        "Hornet Sportabout,18.7,8,360.0,175,3.15,3.440,17.02,0,0,3,2\n"
        "Valiant,18.1,6,225.0,105,2.76,3.460,20.22,1,0,3,1\n"
        "Duster 360,14.3,8,360.0,245,3.21,3.570,15.84,0,0,3,4\n"
        "Merc 240D,24.4,4,146.7,62,3.69,3.190,20.00,1,0,4,2\n"
        "Merc 230,22.8,4,140.8,95,3.92,3.150,22.90,1,0,4,2\n"
        "Merc 280,19.2,6,167.6,123,3.92,3.440,18.30,1,0,4,4\n"
        "Merc 280C,17.8,6,167.6,123,3.92,3.440,18.90,1,0,4,4\n"
        "Merc 450SE,16.4,8,275.8,180,3.07,4.070,17.40,0,0,3,3\n"
        "Merc 450SL,17.3,8,275.8,180,3.07,3.730,17.60,0,0,3,3\n"
        "Merc 450SLC,15.2,8,275.8,180,3.07,3.780,18.00,0,0,3,3\n"
        "Cadillac Fleetwood,10.4,8,472.0,205,2.93,5.250,17.98,0,0,3,4\n"
        "Lincoln Continental,10.4,8,460.0,215,3.00,5.424,17.82,0,0,3,4\n"
        "Chrysler Imperial,14.7,8,440.0,230,3.23,5.345,17.42,0,0,3,4\n"
        "Fiat 128,32.4,4,78.7,66,4.08,2.200,19.47,1,1,4,1\n"
        "Honda Civic,30.4,4,75.7,52,4.93,1.615,18.52,1,1,4,2\n"
        "Toyota Corolla,33.9,4,71.1,65,4.22,1.835,19.90,1,1,4,1\n"
        "Toyota Corona,21.5,4,120.1,97,3.70,2.465,20.01,1,0,3,1\n"
        "Dodge Challenger,15.5,8,318.0,150,2.76,3.520,16.87,0,0,3,2\n"
        "AMC Javelin,15.2,8,304.0,150,3.15,3.435,17.30,0,0,3,2\n"
        "Camaro Z28,13.3,8,350.0,245,3.73,3.840,15.41,0,0,3,4\n"
        "Pontiac Firebird,19.2,8,400.0,175,3.08,3.845,17.05,0,0,3,2\n"
        "Fiat X1-9,27.3,4,79.0,66,4.08,1.935,18.90,1,1,4,1\n"
        "Porsche 914-2,26.0,4,120.3,91,4.43,2.140,16.70,0,1,5,2\n"
        "Lotus Europa,30.4,4,95.1,113,3.77,1.513,16.90,1,1,5,2\n"
        "Ford Pantera L,15.8,8,351.0,264,4.22,3.170,14.50,0,1,5,4\n"
        "Ferrari Dino,19.7,6,145.0,175,3.62,2.770,15.50,0,1,5,6\n"
        "Maserati Bora,15.0,8,301.0,335,3.54,3.570,14.60,0,1,5,8\n"
        "Volvo 142E,21.4,4,121.0,109,4.11,2.780,18.60,1,1,4,2\n"
    )
    df = pd.read_csv(
        io.StringIO(_raw),
        header=None,
        names=["name", "mpg", "cyl", "disp", "hp", "drat",
               "wt", "qsec", "vs", "am", "gear", "carb"],
    )
    df["cyl"]  = df["cyl"].astype(str)
    df["gear"] = df["gear"].astype(str)
    df["am"]   = df["am"].map({0: "automatic", 1: "manual"})
    df["vs"]   = df["vs"].map({0: "V-shaped", 1: "straight"})
    return df.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
#  3. Blood Pressure  (simulated)
# ══════════════════════════════════════════════════════════════════════════════

def load_blood_pressure() -> pd.DataFrame:
    """Paired pre/post blood pressure study (80 observations, 6 variables).

    A simulated randomised trial: 40 patients on antihypertensive drug,
    40 on placebo.  Systolic BP measured at baseline and 12 weeks.

    Variables
    ---------
    patient_id : int   — unique patient identifier
    group      : str   — treatment | placebo
    age        : int   — age in years
    bp_before  : float — systolic BP (mmHg) at baseline
    bp_after   : float — systolic BP (mmHg) at 12 weeks
    bp_change  : float — bp_after - bp_before (negative = reduction)

    Suggested functions
    -------------------
    easy_ttest (paired, group), easy_wilcox, easy_ftest,
    easy_group_summary, easy_boxplot, easy_barplot
    """
    rng = np.random.default_rng(42)
    n   = 40

    ages_t = rng.integers(35, 72, n)
    ages_p = rng.integers(35, 72, n)
    bp_before_t = rng.normal(155, 12, n).round(1)
    bp_before_p = rng.normal(154, 11, n).round(1)
    # Treatment: mean reduction ~14 mmHg; placebo: ~3 mmHg
    bp_after_t  = (bp_before_t - rng.normal(14, 5, n)).round(1)
    bp_after_p  = (bp_before_p - rng.normal(3,  5, n)).round(1)

    treatment = pd.DataFrame({
        "patient_id": range(1,       n + 1),
        "group":      "treatment",
        "age":        ages_t,
        "bp_before":  bp_before_t,
        "bp_after":   bp_after_t,
    })
    placebo = pd.DataFrame({
        "patient_id": range(n + 1,   2 * n + 1),
        "group":      "placebo",
        "age":        ages_p,
        "bp_before":  bp_before_p,
        "bp_after":   bp_after_p,
    })
    df = pd.concat([treatment, placebo], ignore_index=True)
    df["bp_change"] = (df["bp_after"] - df["bp_before"]).round(1)
    return df.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
#  4. Titanic  (simulated, inspired by the public Titanic dataset)
# ══════════════════════════════════════════════════════════════════════════════

def load_titanic() -> pd.DataFrame:
    """Titanic passenger survival data — simulated subset (200 observations, 7 variables).

    Variables
    ---------
    survived  : int   — 0 = did not survive, 1 = survived
    pclass    : str   — ticket class: 1st | 2nd | 3rd
    sex       : str   — male | female
    age       : float — age in years
    fare      : float — passenger fare (GBP)
    embarked  : str   — port of embarkation: C | Q | S
    family_size : int — number of relatives aboard (sibsp + parch + 1)

    Suggested functions
    -------------------
    easy_logistic_regression, easy_chisq (survived x pclass/sex),
    easy_ttest (age/fare by survived), easy_describe, easy_barplot
    """
    rng  = np.random.default_rng(7)
    n    = 200
    sex  = rng.choice(["male", "female"], n, p=[0.65, 0.35])
    pcls = rng.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])

    # Survival depends on sex and class (mimics real pattern)
    surv_prob = np.where(
        sex == "female",
        np.where(pcls == 1, 0.97, np.where(pcls == 2, 0.92, 0.50)),
        np.where(pcls == 1, 0.37, np.where(pcls == 2, 0.16, 0.13)),
    )
    survived = rng.binomial(1, surv_prob)

    age_mean = np.where(pcls == 1, 38, np.where(pcls == 2, 30, 25))
    age = np.clip(rng.normal(age_mean, 13), 1, 80).round(1)

    fare_mean = np.where(pcls == 1, 84, np.where(pcls == 2, 20, 13))
    fare = np.clip(rng.exponential(fare_mean), 3, 512).round(2)

    embarked   = rng.choice(["S", "C", "Q"], n, p=[0.72, 0.19, 0.09])
    family_size = np.clip(rng.poisson(0.9, n), 1, 8)

    return pd.DataFrame({
        "survived":    survived,
        "pclass":      [f"{p}st" if p == 1 else f"{p}nd" if p == 2 else "3rd" for p in pcls],
        "sex":         sex,
        "age":         age,
        "fare":        fare,
        "embarked":    embarked,
        "family_size": family_size,
    })


# ══════════════════════════════════════════════════════════════════════════════
#  5. Students  (simulated, inspired by the Kaggle Student Performance dataset)
# ══════════════════════════════════════════════════════════════════════════════

def load_students() -> pd.DataFrame:
    """Student academic exam performance (300 observations, 9 variables).

    Variables
    ---------
    gender          : str — female | male
    ethnicity       : str — group_A | group_B | group_C | group_D | group_E
    parent_edu      : str — parental level of education (6 levels)
    lunch           : str — standard | free/reduced
    test_prep       : str — completed | none
    math_score      : int — math exam score (0-100)
    reading_score   : int — reading exam score (0-100)
    writing_score   : int — writing exam score (0-100)
    avg_score       : float — mean of three scores

    Suggested functions
    -------------------
    easy_ttest (scores by gender/test_prep), easy_anova (scores by ethnicity),
    easy_correlation (math vs reading), easy_chisq (gender x test_prep),
    easy_group_summary, easy_regression (avg_score)
    """
    rng  = np.random.default_rng(21)
    n    = 300

    gender = rng.choice(["female", "male"], n, p=[0.51, 0.49])
    ethnic = rng.choice(
        ["group_A", "group_B", "group_C", "group_D", "group_E"], n,
        p=[0.09, 0.19, 0.32, 0.26, 0.14]
    )
    parent_edu = rng.choice(
        ["some high school", "high school", "some college",
         "associate's degree", "bachelor's degree", "master's degree"],
        n, p=[0.09, 0.20, 0.23, 0.22, 0.18, 0.08]
    )
    lunch    = rng.choice(["standard", "free/reduced"], n, p=[0.64, 0.36])
    test_prep = rng.choice(["none", "completed"], n, p=[0.64, 0.36])

    # Base scores by lunch and test_prep
    base = (
        np.where(lunch == "standard", 5, 0)
        + np.where(test_prep == "completed", 8, 0)
    )
    math    = np.clip(rng.normal(66 + base, 14, n), 0, 100).round().astype(int)
    reading = np.clip(rng.normal(69 + base, 13, n), 0, 100).round().astype(int)
    writing = np.clip(rng.normal(68 + base + np.where(gender == "female", 4, -2), 13, n),
                      0, 100).round().astype(int)

    avg = ((math + reading + writing) / 3).round(1)

    return pd.DataFrame({
        "gender":       gender,
        "ethnicity":    ethnic,
        "parent_edu":   parent_edu,
        "lunch":        lunch,
        "test_prep":    test_prep,
        "math_score":   math,
        "reading_score": reading,
        "writing_score": writing,
        "avg_score":    avg,
    })


# ══════════════════════════════════════════════════════════════════════════════
#  6. Air Quality  (simulated, inspired by R's airquality)
# ══════════════════════════════════════════════════════════════════════════════

def load_airquality() -> pd.DataFrame:
    """New York air quality measurements, May-September 1973 (153 obs, 7 variables).

    Variables
    ---------
    ozone   : float — mean ozone (ppb), 1300h - 1500h, Roosevelt Island (missing ~24%)
    solar_r : float — solar radiation (Langley), 0800h - 1200h, Central Park (missing ~4%)
    wind    : float — average wind speed (mph), 0700h & 1000h, LaGuardia Airport
    temp    : float — maximum daily temperature (F), LaGuardia Airport
    month   : int   — month (5=May ... 9=September)
    day     : int   — day of month (1-31)
    season  : str   — early_summer | mid_summer | late_summer

    Suggested functions
    -------------------
    easy_correlation, easy_scatter, easy_regression (temp ~ ozone),
    easy_anova (ozone by month), easy_histogram, easy_qqplot, easy_density
    """
    rng = np.random.default_rng(1973)

    months = []
    days   = []
    month_days = {5: 31, 6: 30, 7: 31, 8: 31, 9: 30}
    for m, d in month_days.items():
        months.extend([m] * d)
        days.extend(range(1, d + 1))

    n    = 153
    temp = np.clip(rng.normal(
        np.array([75 if m in (5, 9) else 85 if m in (7, 8) else 79 for m in months]),
        7, n), 57, 97).round(1)
    wind = np.clip(rng.normal(9.9, 3.5, n), 1.7, 20.7).round(1)

    ozone_base = np.clip(
        rng.normal(
            np.array([30 + (t - 70) * 0.9 for t in temp]),
            20, n), 1, 168)
    # ~24% missing
    ozone_mask  = rng.random(n) < 0.24
    ozone       = np.where(ozone_mask, np.nan, ozone_base.round(1))

    solar_base  = np.clip(rng.normal(185, 90, n), 7, 334)
    solar_mask  = rng.random(n) < 0.04
    solar_r     = np.where(solar_mask, np.nan, solar_base.round(0))

    season = [
        "early_summer" if m in (5, 6) else "mid_summer" if m == 7 else "late_summer"
        for m in months
    ]

    return pd.DataFrame({
        "ozone":   ozone,
        "solar_r": solar_r,
        "wind":    wind,
        "temp":    temp,
        "month":   months,
        "day":     days,
        "season":  season,
    })


# ══════════════════════════════════════════════════════════════════════════════
#  7. Clinical Trial  (simulated)
# ══════════════════════════════════════════════════════════════════════════════

def load_clinical_trial() -> pd.DataFrame:
    """Three-arm randomised clinical trial (120 observations, 6 variables).

    Patients with moderate hypertension randomised to placebo, low-dose,
    or high-dose antihypertensive treatment.  Primary endpoint: reduction
    in systolic BP at 8 weeks.

    Variables
    ---------
    patient_id  : int   — unique identifier
    treatment   : str   — placebo | low_dose | high_dose
    age         : int   — age in years
    sex         : str   — male | female
    baseline_bp : float — systolic BP at baseline (mmHg)
    reduction   : float — BP reduction at 8 weeks (mmHg); higher = better

    Suggested functions
    -------------------
    easy_anova (reduction ~ treatment), easy_kruskal,
    easy_ftest (reduction ~ treatment), easy_ttest (pairwise manual),
    easy_group_summary, easy_boxplot, easy_barplot
    """
    rng = np.random.default_rng(99)
    n_arm = 40

    arms = {
        "placebo":   rng.normal(3,  5, n_arm),
        "low_dose":  rng.normal(10, 5, n_arm),
        "high_dose": rng.normal(17, 5, n_arm),
    }
    rows = []
    pid  = 1
    for arm, reductions in arms.items():
        ages     = rng.integers(40, 75, n_arm)
        sexes    = rng.choice(["male", "female"], n_arm, p=[0.55, 0.45])
        baselines = rng.normal(162, 10, n_arm).round(1)
        for i in range(n_arm):
            rows.append({
                "patient_id":  pid,
                "treatment":   arm,
                "age":         int(ages[i]),
                "sex":         sexes[i],
                "baseline_bp": float(baselines[i]),
                "reduction":   round(float(reductions[i]), 1),
            })
            pid += 1

    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
#  8. Diabetes  (simulated, inspired by the Pima Indians Diabetes dataset)
# ══════════════════════════════════════════════════════════════════════════════

def load_diabetes() -> pd.DataFrame:
    """Diabetes screening dataset (200 observations, 9 variables).

    Variables
    ---------
    pregnancies  : int   — number of pregnancies
    glucose      : float — plasma glucose concentration (mg/dL)
    blood_pressure : float — diastolic blood pressure (mmHg)
    skin_thickness : float — triceps skin fold thickness (mm)
    insulin      : float — 2-hour serum insulin (mu U/mL)
    bmi          : float — body mass index (kg/m^2)
    pedigree     : float — diabetes pedigree function
    age          : int   — age in years
    outcome      : int   — 0 = non-diabetic, 1 = diabetic

    Suggested functions
    -------------------
    easy_logistic_regression (outcome ~ glucose + bmi + age),
    easy_describe, easy_ttest (glucose/bmi by outcome),
    easy_correlation, easy_correlation_heatmap, easy_qqplot
    """
    rng = np.random.default_rng(314)
    n   = 200

    outcome = rng.binomial(1, 0.35, n)

    glucose = np.clip(
        rng.normal(np.where(outcome == 1, 143, 110), 30, n), 55, 199
    ).round(1)
    bmi = np.clip(
        rng.normal(np.where(outcome == 1, 35, 30), 7, n), 18, 67
    ).round(1)
    age = np.clip(
        rng.normal(np.where(outcome == 1, 37, 30), 11, n), 21, 80
    ).astype(int)
    preg = np.clip(rng.poisson(np.where(outcome == 1, 4, 2), n), 0, 17).astype(int)
    bp   = np.clip(rng.normal(72, 12, n), 24, 122).round(1)
    skin = np.clip(rng.normal(29, 11, n), 0, 99).round(1)
    ins  = np.clip(rng.exponential(np.where(outcome == 1, 150, 80), n), 0, 846).round(1)
    ped  = np.clip(rng.exponential(0.47, n), 0.08, 2.42).round(3)

    return pd.DataFrame({
        "pregnancies":     preg,
        "glucose":         glucose,
        "blood_pressure":  bp,
        "skin_thickness":  skin,
        "insulin":         ins,
        "bmi":             bmi,
        "pedigree":        ped,
        "age":             age,
        "outcome":         outcome,
    })


# ══════════════════════════════════════════════════════════════════════════════
#  Convenience helpers
# ══════════════════════════════════════════════════════════════════════════════

_REGISTRY: dict[str, tuple] = {
    "iris":           (load_iris,           "150 obs, 5 vars",  "Fisher's classic flower measurements"),
    "mtcars":         (load_mtcars,         "32 obs,  12 vars", "Motor Trend car road test data"),
    "blood_pressure": (load_blood_pressure, "80 obs,  6 vars",  "Paired pre/post antihypertensive trial"),
    "titanic":        (load_titanic,        "200 obs, 7 vars",  "Titanic passenger survival (simulated)"),
    "students":       (load_students,       "300 obs, 9 vars",  "Student exam performance"),
    "airquality":     (load_airquality,     "153 obs, 7 vars",  "New York air quality May-Sep 1973"),
    "clinical_trial": (load_clinical_trial, "120 obs, 6 vars",  "Three-arm randomised BP trial"),
    "diabetes":       (load_diabetes,       "200 obs, 9 vars",  "Diabetes screening data"),
}


def list_datasets() -> None:
    """Print a formatted summary of all available easystat datasets."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich import box
        c = Table(title="easystat Built-in Datasets", box=box.SIMPLE_HEAD,
                  show_header=True, header_style="bold cyan", title_style="bold")
        c.add_column("Name",        style="bold", no_wrap=True)
        c.add_column("Size",        justify="right")
        c.add_column("Description")
        for name, (_, size, desc) in _REGISTRY.items():
            c.add_row(name, size, desc)
        console = Console(legacy_windows=False)
        console.print()
        console.print(c)
        console.print(
            "  Usage: [cyan]from easystat.datasets import load_iris[/cyan]  "
            "or  [cyan]easystat.load_dataset('iris')[/cyan]"
        )
        console.print()
    except ImportError:
        print("\nAvailable datasets:")
        for name, (_, size, desc) in _REGISTRY.items():
            print(f"  {name:<18} {size:<16}  {desc}")
        print()


def load_dataset(name: str) -> pd.DataFrame:
    """Load any built-in dataset by name.

    Parameters
    ----------
    name : str — one of the keys shown in list_datasets()

    Examples
    --------
    >>> df = load_dataset("iris")
    >>> df = load_dataset("mtcars")
    """
    name = name.lower().replace("-", "_").replace(" ", "_")
    if name not in _REGISTRY:
        avail = ", ".join(f"'{k}'" for k in _REGISTRY)
        raise ValueError(f"Unknown dataset '{name}'. Available: {avail}")
    loader, *_ = _REGISTRY[name]
    return loader()
