# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Partial correlation analysis controlling for a specified variable
=================================================================

Purpose
-------
Calculate partial correlations between three pairs of variables
after removing the linear influence of a specified control variable.

Features
--------
1. Configurable input file and variable names.
2. Support for alternative control variables, e.g., ENSO(t)
   and ENSO(t-1).
3. Pairwise complete-case analysis.
4. Two-sided Student's t-test for partial correlation.
5. Export of statistical results and residual data.
6. Publication-quality scatter plots and regression lines.
7. Export of analysis settings for reproducibility.

Statistical method
------------------
The partial correlation is calculated as the Pearson correlation
between the residuals of two variables after separately regressing
each variable against the control variable.

For one control variable, the degrees of freedom are:

    df = n - 3

The p-value is calculated using a two-sided Student's t-test.

Note
----
The input time series must be aligned before analysis.
No additional temporal shifting, detrending, or interpolation
is performed in this script.

The conventional t-test does not account for temporal
autocorrelation.
"""

# ============================================================
# 1. Import packages
# ============================================================

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from sklearn.linear_model import LinearRegression


# ============================================================
# 2. User-defined settings
# ============================================================

# ------------------------------------------------------------
# 2.1 Input and output paths
# ------------------------------------------------------------

INPUT_FILE = Path("input_data.csv")

OUTPUT_DIR = Path("Partial_Correlation_Results")

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ------------------------------------------------------------
# 2.2 Control variable selection
# ------------------------------------------------------------

# Define available control variables.
#
# The dictionary key is the analysis label.
# The dictionary value is the corresponding CSV column name.

CONTROL_VARIABLES = {
    "ENSO_t": "N34",
    "ENSO_t_minus_1": "N34_t1"
}

# Select one control variable.
#
# Examples:
#   "ENSO_t"         : Control for ENSO(t)
#   "ENSO_t_minus_1" : Control for ENSO(t-1)

CONTROL_KEY = "ENSO_t"

if CONTROL_KEY not in CONTROL_VARIABLES:
    raise ValueError(
        f"Invalid CONTROL_KEY: {CONTROL_KEY}. "
        f"Available options: {list(CONTROL_VARIABLES.keys())}"
    )

CONTROL_COLUMN = CONTROL_VARIABLES[CONTROL_KEY]


# ------------------------------------------------------------
# 2.3 Define variable pairs
# ------------------------------------------------------------

# Each dictionary specifies one partial correlation analysis.
#
# x and y:
#     Column names in the input CSV file.
#
# xlabel and ylabel:
#     Axis labels in the figure.
#
# title:
#     Panel title.

RELATIONSHIPS = [

    {
        "x": "SWID",
        "y": "yft_inter",
        "xlabel": "Residuals of SWID",
        "ylabel": "Residuals of YFT CPUE",
        "title": "(a) SWID vs YFT CPUE"
    },

    {
        "x": "Dipole",
        "y": "yft_inter",
        "xlabel": "Residuals of DSADI",
        "ylabel": "Residuals of YFT CPUE",
        "title": "(b) DSADI vs YFT CPUE"
    },

    {
        "x": "Dipole",
        "y": "SWID",
        "xlabel": "Residuals of DSADI",
        "ylabel": "Residuals of SWID",
        "title": "(c) DSADI vs SWID"
    }

]


# ------------------------------------------------------------
# 2.4 Plot settings
# ------------------------------------------------------------

FIGURE_SIZE = (17, 5.5)

FONT_FAMILY = "Times New Roman"
FONT_SIZE = 12

DPI = 500

SCATTER_SIZE = 65
REGRESSION_LINE_WIDTH = 2

plt.rcParams.update({

    "font.family": FONT_FAMILY,
    "font.size": FONT_SIZE,
    "axes.linewidth": 1.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False

})


# ============================================================
# 3. Load and validate input data
# ============================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file does not exist: {INPUT_FILE.resolve()}"
    )

try:

    data = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig"
    )

except UnicodeDecodeError:

    data = pd.read_csv(
        INPUT_FILE,
        encoding="gbk"
    )

data.columns = (
    data.columns.astype(str)
    .str.strip()
)

# Collect all required columns
required_columns = {CONTROL_COLUMN}

for item in RELATIONSHIPS:

    required_columns.add(item["x"])
    required_columns.add(item["y"])

missing_columns = (
    required_columns - set(data.columns)
)

if missing_columns:

    raise ValueError(
        f"Missing columns in input file: "
        f"{sorted(missing_columns)}\n"
        f"Available columns: {data.columns.tolist()}"
    )

print("=" * 70)
print("PARTIAL CORRELATION ANALYSIS")
print("=" * 70)

print(f"Input file: {INPUT_FILE.resolve()}")
print(f"Total records: {len(data)}")
print(f"Control variable: {CONTROL_KEY}")
print(f"Control column: {CONTROL_COLUMN}")

print("=" * 70)


# ============================================================
# 4. Partial correlation function
# ============================================================

def calculate_partial_correlation(x, y, control):
    """
    Calculate partial correlation between x and y,
    controlling for one variable.

    Parameters
    ----------
    x : pandas.Series or array-like
        First variable.

    y : pandas.Series or array-like
        Second variable.

    control : pandas.Series or array-like
        Control variable.

    Returns
    -------
    dict
        Partial correlation coefficient, p-value,
        sample size, degrees of freedom, residuals,
        and t statistic.
    """

    # Combine variables and remove invalid observations
    temp = pd.DataFrame({

        "x": x,
        "y": y,
        "control": control

    })

    temp = temp.apply(
        pd.to_numeric,
        errors="coerce"
    )

    temp = (
        temp.replace(
            [np.inf, -np.inf],
            np.nan
        )
        .dropna()
    )

    x = temp["x"].to_numpy(dtype=float)
    y = temp["y"].to_numpy(dtype=float)

    control = temp["control"].to_numpy(
        dtype=float
    ).reshape(-1, 1)

    n = len(x)

    if n <= 3:

        raise ValueError(
            f"Insufficient observations: n = {n}. "
            "At least four complete observations are required."
        )

    if np.ptp(control) == 0:

        raise ValueError(
            "The control variable has no variability."
        )

    # Regress x and y separately against the control variable
    model_x = LinearRegression()
    model_y = LinearRegression()

    model_x.fit(control, x)
    model_y.fit(control, y)

    residual_x = (
        x - model_x.predict(control)
    )

    residual_y = (
        y - model_y.predict(control)
    )

    # Check residual variability
    if (
        np.std(residual_x) == 0
        or np.std(residual_y) == 0
    ):

        raise ValueError(
            "Residual variability is insufficient."
        )

    # Calculate partial correlation
    corr = np.corrcoef(
        residual_x,
        residual_y
    )[0, 1]

    if not np.isfinite(corr):

        raise ValueError(
            "Partial correlation is not finite."
        )

    corr = float(
        np.clip(corr, -1.0, 1.0)
    )

    # Two-sided Student's t-test
    df = n - 3

    if np.isclose(abs(corr), 1.0):

        t_stat = np.inf
        p_value = 0.0

    else:

        t_stat = (
            corr
            * np.sqrt(
                df / (1.0 - corr ** 2)
            )
        )

        p_value = (
            2.0
            * stats.t.sf(
                abs(t_stat),
                df=df
            )
        )

    return {

        "partial_r": corr,
        "p_value": float(p_value),
        "t_statistic": float(t_stat),
        "n": n,
        "df": df,
        "residual_x": residual_x,
        "residual_y": residual_y

    }


# ============================================================
# 5. Perform partial correlation analyses
# ============================================================

results = []
residual_records = []

for index, item in enumerate(
    RELATIONSHIPS,
    start=1
):

    result = calculate_partial_correlation(

        x=data[item["x"]],

        y=data[item["y"]],

        control=data[CONTROL_COLUMN]

    )

    # Store results
    results.append({

        "Relationship": item["title"],

        "Variable_X": item["x"],

        "Variable_Y": item["y"],

        "Control_variable": CONTROL_COLUMN,

        "Control_setting": CONTROL_KEY,

        "Partial_r": result["partial_r"],

        "P_value": result["p_value"],

        "T_statistic": result["t_statistic"],

        "N": result["n"],

        "Degrees_of_freedom": result["df"]

    })

    # Store residuals for plotting and reproducibility
    for i in range(result["n"]):

        residual_records.append({

            "Relationship": item["title"],

            "Residual_X": result["residual_x"][i],

            "Residual_Y": result["residual_y"][i]

        })

    # Store plotting information
    item["residual_x"] = result["residual_x"]
    item["residual_y"] = result["residual_y"]

    item["corr"] = result["partial_r"]
    item["p_value"] = result["p_value"]
    item["n"] = result["n"]

    # Print results
    print("\n" + "-" * 70)

    print(item["title"])

    print(
        f"Partial correlation: "
        f"r = {result['partial_r']:.4f}"
    )

    print(
        f"P-value: "
        f"{result['p_value']:.6e}"
    )

    print(
        f"Sample size: n = {result['n']}"
    )

    print(
        f"Degrees of freedom: "
        f"df = {result['df']}"
    )


# ============================================================
# 6. Export statistical results
# ============================================================

results_df = pd.DataFrame(results)

results_df.to_csv(

    OUTPUT_DIR / "partial_correlation_statistics.csv",

    index=False,

    encoding="utf-8-sig"

)

residual_df = pd.DataFrame(
    residual_records
)

residual_df.to_csv(

    OUTPUT_DIR / "partial_correlation_residuals.csv",

    index=False,

    encoding="utf-8-sig"

)


# ============================================================
# 7. Export analysis configuration
# ============================================================

configuration = {

    "input_file": str(INPUT_FILE),

    "control_key": CONTROL_KEY,

    "control_column": CONTROL_COLUMN,

    "control_description": CONTROL_KEY,

    "relationships": [

        {
            "x": item["x"],
            "y": item["y"],
            "title": item["title"]
        }

        for item in RELATIONSHIPS

    ],

    "statistical_method": (
        "Partial correlation based on residuals "
        "from separate linear regressions"
    ),

    "significance_test": (
        "Two-sided Student's t-test"
    ),

    "degrees_of_freedom": "n - 3",

    "missing_data": (
        "Pairwise complete-case analysis"
    ),

    "temporal_processing": (
        "No additional shifting or detrending"
    )

}

with open(

    OUTPUT_DIR / "analysis_settings.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        configuration,

        file,

        indent=4,

        ensure_ascii=False

    )


# ============================================================
# 8. Plot partial correlation relationships
# ============================================================

fig, axes = plt.subplots(

    1,
    len(RELATIONSHIPS),

    figsize=FIGURE_SIZE

)

for ax, item in zip(
    axes,
    RELATIONSHIPS
):

    x = item["residual_x"]
    y = item["residual_y"]

    corr = item["corr"]
    p_value = item["p_value"]
    n = item["n"]

    # Scatter plot and linear regression line
    sns.regplot(

        x=x,
        y=y,

        ax=ax,

        ci=None,

        scatter_kws={

            "s": SCATTER_SIZE,

            "color": "grey",

            "edgecolors": "black",

            "linewidths": 1,

            "alpha": 0.85

        },

        line_kws={

            "color": "black",

            "linewidth": REGRESSION_LINE_WIDTH

        }

    )

    # Axis labels
    ax.set_xlabel(

        item["xlabel"],

        fontsize=12

    )

    ax.set_ylabel(

        item["ylabel"],

        fontsize=12

    )

    # Panel title
    ax.set_title(

        item["title"],

        fontsize=13,

        loc="left",

        pad=12

    )

    # Statistical annotation
    annotation = (

        f"Partial r = {corr:.2f}\n"

        f"p = {p_value:.2e}\n"

        f"n = {n}"

    )

    ax.text(

        0.05,
        0.95,

        annotation,

        ha="left",

        va="top",

        transform=ax.transAxes,

        fontsize=11,

        bbox={

            "facecolor": "white",

            "alpha": 0.85,

            "edgecolor": "black",

            "linewidth": 0.6

        }

    )

    # Axis appearance
    ax.grid(

        True,

        linestyle="--",

        alpha=0.35

    )

    ax.tick_params(

        axis="both",

        labelsize=11,

        direction="out"

    )

    sns.despine(

        ax=ax,

        trim=True

    )


fig.tight_layout()


# ============================================================
# 9. Save publication-quality figures
# ============================================================

fig.savefig(

    OUTPUT_DIR / "partial_correlation.pdf",

    format="pdf",

    bbox_inches="tight"

)

fig.savefig(

    OUTPUT_DIR / "partial_correlation.png",

    dpi=DPI,

    format="png",

    bbox_inches="tight"

)

plt.show()


# ============================================================
# 10. Final summary
# ============================================================

print("\n" + "=" * 70)

print("ANALYSIS COMPLETED")

print("=" * 70)

print(f"Control variable: {CONTROL_KEY}")

print(f"Control column: {CONTROL_COLUMN}")

print(f"Output directory: {OUTPUT_DIR.resolve()}")

print("\nGenerated files:")

print("1. partial_correlation_statistics.csv")

print("2. partial_correlation_residuals.csv")

print("3. analysis_settings.json")

print("4. partial_correlation.pdf")

print("5. partial_correlation.png")

print("=" * 70)
    main()
