# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Lead–lag correlation analysis between two annual time series.

Input data:
    A CSV file containing annual observations of two time series.
    Required columns:
        - year: calendar year of each observation;
        - series_a: annual values of time series A;
        - series_b: annual values of time series B.

    Each row should correspond to one calendar year. Missing years are
    retained on the annual calendar through reindexing and are treated as
    missing observations in the analysis.

Analysis:
    Pearson lead–lag correlations are calculated over the specified lag range.
    The effective sample size is estimated using the truncated
    autocorrelation-product approximation applied to both time series.
    Lag-specific two-sided significance tests and 95% critical correlation
    thresholds are calculated using the effective degrees of freedom.

    Positive lag means that series A leads series B:
        A(t - lag) is paired with B(t).

    Negative lag means that series B leads series A.

Outputs:
    - CSV table containing the correlation and significance statistics
      for every tested lag;
    - PDF figure showing the lead–lag correlation curve and lag-specific
      95% significance thresholds.

Dependencies: numpy, pandas, matplotlib, scipy.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import t as student_t


# =============================================================================
# 1. USER SETTINGS
# =============================================================================

# Project directory (the directory containing this script).
PROJECT_DIR = Path(__file__).resolve().parent

# Input CSV containing the two annual time series.
DATA_DIR = PROJECT_DIR / "data"
INPUT_FILE = DATA_DIR / "annual_series.csv"
CSV_ENCODING = "utf-8"

# Column names in the input CSV.
YEAR_COLUMN = "year"
SERIES_A_COLUMN = "series_a"
SERIES_B_COLUMN = "series_b"

# Figure labels.
LABEL_A = "Series A"
LABEL_B = "Series B"

# Analysis period.
FIRST_YEAR = 1970
LAST_YEAR = 2021

# Lags to calculate and lag range displayed in the figure.
LAGS = np.arange(-10, 11)
PLOT_MIN_LAG = -4
PLOT_MAX_LAG = 4

# Effective sample size and significance settings.
MAX_ACF_LAG = 10
MIN_SAMPLE = 10
ALPHA = 0.05

# Output directory and filenames.
OUTPUT_DIR = PROJECT_DIR / "output"
RESULTS_CSV = OUTPUT_DIR / "lead_lag_correlation_results.csv"
FIGURE_PDF = OUTPUT_DIR / "lead_lag_correlation.pdf"

FIGSIZE = (7.2, 4.2)
FIG_DPI = 500


# =============================================================================
# 2. PEARSON CORRELATION
# =============================================================================

def correlation(x, y):
    """Calculate Pearson correlation for finite paired values."""

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    x = x[valid]
    y = y[valid]

    if len(x) < 3:
        return np.nan

    x = x - x.mean()
    y = y - y.mean()

    scale = np.linalg.norm(x) * np.linalg.norm(y)

    if scale == 0:
        return np.nan

    return float(np.clip(
        np.dot(x, y) / scale,
        -1.0,
        1.0
    ))


# =============================================================================
# 3. EFFECTIVE SAMPLE SIZE
# =============================================================================

def effective_sample_size(x, y):
    """
    Estimate effective sample size using the truncated
    autocorrelation-product approximation.

    Temporal autocorrelation in both series is considered.
    Missing calendar years retain their original positions.
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    n = int(valid.sum())

    if n < 3:
        return np.nan

    variance_factor = 1.0

    max_lag = min(MAX_ACF_LAG, len(x) - 3)

    for k in range(1, max_lag + 1):

        # Valid pairs separated by k calendar years.
        paired = valid[:-k] & valid[k:]

        n_pairs = int(paired.sum())

        if n_pairs < 3:
            continue

        acf_x = correlation(
            x[:-k][paired],
            x[k:][paired]
        )

        acf_y = correlation(
            y[:-k][paired],
            y[k:][paired]
        )

        if np.isfinite(acf_x) and np.isfinite(acf_y):

            variance_factor += (
                2.0 * (n_pairs / n) * acf_x * acf_y
            )

    # Effective sample size cannot exceed the observed sample size.
    neff = n / max(1.0, variance_factor)

    return min(neff, n)


# =============================================================================
# 4. TWO-SIDED SIGNIFICANCE TEST
# =============================================================================

def two_sided_p(r, neff):
    """Calculate a two-sided p value using effective degrees of freedom."""

    dof = neff - 2

    if dof <= 0 or not np.isfinite(r):
        return np.nan

    if abs(r) >= 1:
        return 0.0

    t_value = abs(r) * np.sqrt(
        dof / (1.0 - r**2)
    )

    p_value = 2.0 * student_t.sf(
        t_value,
        df=dof
    )

    return float(p_value)


# =============================================================================
# 5. LEAD–LAG ANALYSIS
# =============================================================================

def analyze_lag(series_a, series_b, lag):
    """
    Pair series_a(t - lag) with series_b(t).

    Positive lag:
        Series A leads series B.

    Negative lag:
        Series B leads series A.
    """

    x = series_a.shift(lag).to_numpy(dtype=float)
    y = series_b.to_numpy(dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    n = int(valid.sum())

    result = {
        "Lag": lag,
        "N": n,
        "r": np.nan,
        "Neff": np.nan,
        "DOF": np.nan,
        "p": np.nan
    }

    if n < MIN_SAMPLE:
        return result

    # Retain calendar positions for autocorrelation calculation.
    x_grid = np.where(valid, x, np.nan)
    y_grid = np.where(valid, y, np.nan)

    # Raw Pearson correlation.
    r = correlation(x[valid], y[valid])

    if not np.isfinite(r):
        return result

    # Effective sample size.
    neff = effective_sample_size(x_grid, y_grid)

    # Effective degrees of freedom.
    dof = neff - 2

    # Two-sided significance test.
    p_value = two_sided_p(r, neff)

    result.update({
        "r": r,
        "Neff": neff,
        "DOF": dof,
        "p": p_value
    })

    return result


# =============================================================================
# 6. LAG-SPECIFIC 95% SIGNIFICANCE THRESHOLDS
# =============================================================================

def calculate_critical_r(neff, alpha=0.05):
    """
    Calculate a separate two-sided critical correlation coefficient
    for each lag using its own effective degrees of freedom.
    """

    neff = np.asarray(neff, dtype=float)

    dof = neff - 2

    critical_r = np.full(
        len(neff),
        np.nan
    )

    valid = np.isfinite(dof) & (dof > 0)

    t_critical = student_t.ppf(
        1.0 - alpha / 2.0,
        df=dof[valid]
    )

    critical_r[valid] = (
        t_critical /
        np.sqrt(t_critical**2 + dof[valid])
    )

    return critical_r


# =============================================================================
# 7. PLOTTING
# =============================================================================

def plot_correlations(result):

    # Publication-oriented figure settings.
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42
    })

    fig, ax = plt.subplots(
        figsize=FIGSIZE,
        dpi=300
    )

    # Display the selected lag range.
    shown = result[
        result["Lag"].between(
            PLOT_MIN_LAG,
            PLOT_MAX_LAG
        )
    ].copy()

    # Correlation curve.
    ax.plot(
        shown["Lag"],
        shown["r"],
        color="black",
        lw=1.8,
        label="Pearson correlation",
        zorder=4
    )

    # Pointwise significant correlation estimates.
    significant = shown["p"] < ALPHA

    ax.scatter(
        shown.loc[significant, "Lag"],
        shown.loc[significant, "r"],
        s=28,
        color="black",
        zorder=6,
        label=f"Pointwise $p < {ALPHA:g}$"
    )

    # Lag-specific 95% critical thresholds.
    critical_r = calculate_critical_r(
        shown["Neff"].to_numpy(),
        ALPHA
    )

    ax.plot(
        shown["Lag"],
        critical_r,
        "--",
        color="gray",
        lw=0.95,
        zorder=2
    )

    ax.plot(
        shown["Lag"],
        -critical_r,
        "--",
        color="gray",
        lw=0.95,
        zorder=2
    )

    # Zero reference lines.
    ax.axhline(
        0,
        color="black",
        lw=0.8
    )

    ax.axvline(
        0,
        color="black",
        lw=0.7
    )

    # Mark the lag with the maximum absolute correlation.
    if shown["r"].notna().any():

        peak_index = shown["r"].abs().idxmax()

        peak_lag = shown.loc[
            peak_index, "Lag"
        ]

        ax.axvline(
            peak_lag,
            color="#BF1D2D",
            ls="--",
            lw=1.0,
            zorder=1
        )

    # Axis settings.
    ax.set_xlim(
        PLOT_MIN_LAG,
        PLOT_MAX_LAG
    )

    ax.set_xticks(
        np.arange(
            PLOT_MIN_LAG,
            PLOT_MAX_LAG + 1
        )
    )

    # Automatic y-axis limits while retaining the original range.
    all_values = np.concatenate([
        shown["r"].to_numpy(),
        critical_r,
        -critical_r
    ])

    all_values = all_values[np.isfinite(all_values)]

    if len(all_values) > 0:

        ymin = min(-0.5, all_values.min() - 0.05)
        ymax = max(0.6, all_values.max() + 0.05)

        ax.set_ylim(ymin, ymax)

    # Labels.
    ax.set_xlabel(
        f"Lag (years; positive when {LABEL_A} leads {LABEL_B})",
        fontsize=12
    )

    ax.set_ylabel(
        "Pearson correlation coefficient",
        fontsize=12
    )

    ax.set_title(
        f"{LABEL_A}–{LABEL_B} lead–lag correlation",
        loc="left",
        fontsize=12
    )

    # Legend entry for lag-specific significance thresholds.
    ax.plot(
        [],
        [],
        ls="--",
        color="gray",
        lw=0.95,
        label="Lag-specific 95% significance thresholds"
    )

    ax.legend(
        loc="best",
        frameon=False,
        fontsize=8.5,
        handlelength=2.6
    )

    # Remove top and right spines.
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    # Save the figure.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        FIGURE_PDF,
        dpi=FIG_DPI,
        bbox_inches="tight"
    )

    print(f"\nFigure saved to: {FIGURE_PDF}")

    plt.show()


# =============================================================================
# 8. MAIN
# =============================================================================

def main():

    # Read annual time-series data.
    data = pd.read_csv(
        INPUT_FILE,
        encoding=CSV_ENCODING
    )

    required = [
        YEAR_COLUMN,
        SERIES_A_COLUMN,
        SERIES_B_COLUMN
    ]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Input CSV is missing required columns: {missing}"
        )

    # Convert required columns to numeric values.
    data = data[required].copy()

    for column in required:
        data[column] = pd.to_numeric(
            data[column],
            errors="raise"
        )

    # Check for duplicate years before constructing the annual calendar.
    if data[YEAR_COLUMN].duplicated().any():
        duplicated_years = data.loc[
            data[YEAR_COLUMN].duplicated(keep=False),
            YEAR_COLUMN
        ].tolist()

        raise ValueError(
            f"Duplicate years found in the input data: {duplicated_years}"
        )

    # Reindex to the complete annual calendar so missing years retain
    # their correct temporal positions in the autocorrelation calculation.
    annual_years = pd.Index(
        range(FIRST_YEAR, LAST_YEAR + 1),
        name=YEAR_COLUMN
    )

    data = data.set_index(YEAR_COLUMN).reindex(annual_years)

    series_a = data[SERIES_A_COLUMN]
    series_b = data[SERIES_B_COLUMN]

    # Calculate lead–lag correlations across all requested lags.
    result = pd.DataFrame([
        analyze_lag(series_a, series_b, lag)
        for lag in LAGS
    ])

    # Save the complete numerical results for reproducibility.
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(
        RESULTS_CSV,
        index=False,
        float_format="%.8f"
    )

    # Print analysis settings and results.
    print("\nLEAD–LAG CORRELATION ANALYSIS")
    print(f"Series A: {LABEL_A}")
    print(f"Series B: {LABEL_B}")
    print(f"Analysis period: {FIRST_YEAR}–{LAST_YEAR}")
    print("Positive lag: Series A leads Series B")
    print("Negative lag: Series B leads Series A")
    print("Significance: two-sided, pointwise p < 0.05")
    print("Effective DOF: Neff - 2\n")

    print(result.round(4).to_string(index=False))

    print(f"\nResults table saved to: {RESULTS_CSV}")

    # Report the one-year lead relationship.
    print(f"\n{LABEL_A} leads {LABEL_B} by one year (lag = +1):")

    print(
        result.loc[
            result["Lag"] == 1
        ].round(4).to_string(index=False)
    )

    # Generate the lead–lag correlation figure.
    plot_correlations(result)


if __name__ == "__main__":
    main()
