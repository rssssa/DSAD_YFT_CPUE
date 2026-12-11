# -*- coding: utf-8 -*-
"""
Lead-lag correlations between a climate dipole index and fisheries CPUE,
with separate adjustments for alternative Niño 3.4 predictors.

Purpose
-------
This script evaluates the lead-lag relationship between DSADI and the
yellowfin tuna (YFT) CPUE index. At each lag, it calculates:
1. The unadjusted Pearson correlation between DSADI(t - lag) and CPUE(t).
2. The partial correlation after separately controlling for Niño 3.4(t-1).
3. The partial correlation after separately controlling for Niño 3.4(t-3).

The two ENSO adjustments are fitted separately. They are not included
simultaneously in a single multiple-regression model.

Input data
----------
A CSV file with one row per target year, ordered chronologically from
FIRST_YEAR to LAST_YEAR. The file must contain:
- DSADI_COLUMN: the DSADI series contemporaneous with the target-year row.
- CPUE_COLUMN: the target-year CPUE series.
- The columns specified in ENSO_COLUMNS. These columns must already contain
  the Niño 3.4 values aligned to the corresponding target year at the
  specified lead times.

The default column names are retained from the original analysis. If the
CSV structure or column names differ, update USER SETTINGS below.

Statistical procedure
---------------------
For each lag, DSADI is shifted along the annual index and paired with CPUE.
The same complete-case annual samples are used for the unadjusted and both
partial-correlation estimates. The effective sample size is estimated using
a truncated autocorrelation-product approximation on the annual grid.
Two-sided pointwise p values are calculated using a t approximation based
on the effective sample size. For partial correlations, the degrees of
freedom are additionally reduced by the number of control variables.

The dashed curves in the figure show the corresponding lag-dependent
two-sided p = ALPHA correlation thresholds. Filled markers identify
pointwise p < ALPHA. No field-significance test or multiple-testing
correction across lags is performed.

Outputs
-------
- A PDF figure and a high-resolution PNG figure.
- A CSV table containing the correlation coefficients, effective sample
  sizes, and pointwise p values for all tested lags.
- A JSON file recording the analysis settings and key methodological choices.

Important assumptions
---------------------
1. Each CSV row represents one consecutive target year; the row order is
   assumed to be chronological. This script does not infer years from dates.
2. Niño 3.4 columns are assumed to have been pre-aligned to the target year.
   For the default 1970–2021 target period, N34_1969 represents Niño 3.4(t-1)
   and N34_1967 represents Niño 3.4(t-3).
3. Missing values are handled by complete-case pairing. Because the validity
   mask includes both ENSO columns, the three correlation curves at a given
   lag use the same annual sample.
4. The effective-sample-size and p-value calculations are approximations.
   They should be described as such in the manuscript and interpreted as
   pointwise inference rather than field-wide significance.

Dependencies
------------
Python 3.9 or later; numpy, pandas, scipy, and matplotlib.

Run
---
Place the input CSV in the data directory next to this script, review the
USER SETTINGS, and run the script.
"""

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t


# =============================================================================
# USER SETTINGS
# =============================================================================

# Project directories.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "output" / "Figure"

# Input data file.
INPUT_FILE = DATA_DIR / "annual_indices.csv"

# Target period and input column names.
FIRST_YEAR = 1970
LAST_YEAR = 2021

DSADI_COLUMN = "Dipole_1970"
CPUE_COLUMN = "yft_inter"

# Niño 3.4 columns are already aligned to the target CPUE year.
# For target year t:
#   N34_1969 represents Niño 3.4(t-1) when t = 1970.
#   N34_1967 represents Niño 3.4(t-3) when t = 1970.
ENSO_LEADS = (1, 3)
ENSO_COLUMNS = {
    lead: f"N34_{FIRST_YEAR - lead}"
    for lead in ENSO_LEADS
}

# Lead-lag analysis settings.
LAGS = np.arange(-10, 11)
PLOT_MIN_LAG = 0
PLOT_MAX_LAG = 4
MAX_ACF_LAG = 10
MIN_SAMPLE = 10
ALPHA = 0.05

# Figure settings.
FIGURE_SIZE = (7.2, 4.2)
FIGURE_DPI = 500
SAVE_PDF = True
SAVE_PNG = True

# Input CSV encoding. Keep "gbk" if the original data file uses GBK encoding.
CSV_ENCODING = "gbk"

# =============================================================================
# END OF USER SETTINGS
# =============================================================================


def correlation(x, y):
    """Calculate the Pearson correlation for finite paired values."""
    x = x - x.mean()
    y = y - y.mean()
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    if scale == 0:
        return np.nan
    return float(np.clip(np.dot(x, y) / scale, -1.0, 1.0))


def effective_sample_size(x, y):
    """
    Estimate effective sample size using a truncated autocorrelation-product
    approximation on the annual grid.

    Calendar distances are retained when internal years are missing.
    """
    valid = np.isfinite(x) & np.isfinite(y)
    n = int(valid.sum())
    variance_factor = 1.0

    for k in range(1, min(MAX_ACF_LAG, len(x) - 3) + 1):
        # Retain the actual annual separation when internal years are missing.
        paired = valid[:-k] & valid[k:]
        n_pairs = int(paired.sum())
        if n_pairs < 3:
            continue

        acf_x = correlation(x[:-k][paired], x[k:][paired])
        acf_y = correlation(y[:-k][paired], y[k:][paired])
        if np.isfinite(acf_x) and np.isfinite(acf_y):
            variance_factor += 2.0 * (n_pairs / n) * acf_x * acf_y

    # Do not allow the estimated effective sample size to exceed n.
    return n / max(1.0, variance_factor)


def two_sided_p(r, neff, n_controls):
    """
    Calculate an approximate two-sided p value using the effective sample
    size and a t distribution.
    """
    dof = neff - n_controls - 2
    if dof <= 0 or not np.isfinite(r):
        return np.nan
    if abs(r) == 1:
        return 0.0
    statistic = abs(r) * np.sqrt(dof / (1.0 - r**2))
    return float(2.0 * student_t.sf(statistic, df=dof))


def analyze_lag(dsadi, cpue, enso, lag):
    """
    Pair DSADI(t-lag) with CPUE(t), and calculate unadjusted and separately
    ENSO-adjusted correlations.

    Each ENSO adjustment is fitted separately using one control variable
    and an intercept. The same complete annual pairs are used for all curves.
    """
    x = dsadi.shift(lag).to_numpy()
    y = cpue.to_numpy()

    # Use identical complete annual pairs for all three correlation estimates.
    enso_values = enso.to_numpy()
    valid = (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(enso_values).all(axis=1)
    )
    n = int(valid.sum())

    result = {
        "Lag": lag,
        "N": n,
        "Raw_r": np.nan,
        "Raw_Neff": np.nan,
        "Raw_p": np.nan,
    }

    for lead in ENSO_COLUMNS:
        for stat in ("r", "Neff", "p"):
            result[f"Partial_t{lead}_{stat}"] = np.nan

    if n < MIN_SAMPLE:
        return result

    x = np.where(valid, x, np.nan)
    y = np.where(valid, y, np.nan)

    raw_r = correlation(x[valid], y[valid])
    if not np.isfinite(raw_r):
        return result

    raw_neff = effective_sample_size(x, y)
    result.update(
        Raw_r=raw_r,
        Raw_Neff=raw_neff,
        Raw_p=two_sided_p(raw_r, raw_neff, n_controls=0),
    )

    values = np.column_stack((x[valid], y[valid]))
    centered_norm = np.linalg.norm(values - values.mean(axis=0), axis=0)

    for lead, column in ENSO_COLUMNS.items():
        # Fit a separate model with one control variable and an intercept.
        control = enso[column].to_numpy()[valid]
        control = control - control.mean()
        control_norm = np.linalg.norm(control)
        if control_norm == 0:
            continue

        design = np.column_stack((np.ones(n), control / control_norm))
        coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
        residuals = values - design @ coefficients

        # A series fully explained by the control has an undefined partial r.
        if np.any(
            np.linalg.norm(residuals, axis=0) <= 1e-12 * centered_norm
        ):
            continue

        partial_r = correlation(residuals[:, 0], residuals[:, 1])

        residual_grid = np.full((len(y), 2), np.nan)
        residual_grid[valid] = residuals
        partial_neff = effective_sample_size(
            residual_grid[:, 0], residual_grid[:, 1]
        )

        prefix = f"Partial_t{lead}"
        result[f"{prefix}_r"] = partial_r
        result[f"{prefix}_Neff"] = partial_neff
        result[f"{prefix}_p"] = two_sided_p(
            partial_r, partial_neff, n_controls=1
        )

    return result


def plot_correlations(result, output_dir):
    """Plot unadjusted and separately ENSO-adjusted lead-lag correlations."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, ax = plt.subplots(
        figsize=FIGURE_SIZE,
        dpi=FIGURE_DPI,
    )

    shown = result[
        result["Lag"].between(PLOT_MIN_LAG, PLOT_MAX_LAG)
    ]
    visible_values = []

    plot_specs = [
        ("Raw", "black", "Unadjusted", 4, 0),
        (
            "Partial_t1",
            "dimgrey",
            "Controlling for Niño 3.4 ($t-1$)",
            3,
            1,
        ),
        (
            "Partial_t3",
            "#6D65A3",
            "Controlling for Niño 3.4 ($t-3$)",
            3,
            1,
        ),
    ]

    for prefix, color, label, zorder, n_controls in plot_specs:
        r_column = f"{prefix}_r"
        visible_values.append(shown[r_column])

        ax.plot(
            shown["Lag"],
            shown[r_column],
            color=color,
            lw=1.8,
            label=label,
            zorder=zorder,
        )

        significant = shown[f"{prefix}_p"] < ALPHA
        ax.scatter(
            shown.loc[significant, "Lag"],
            shown.loc[significant, r_column],
            s=24,
            color=color,
            zorder=zorder + 2,
        )

        # Convert the two-sided t threshold to a lag-dependent
        # correlation threshold using the effective degrees of freedom.
        dof = shown[f"{prefix}_Neff"] - n_controls - 2
        dof = dof.where(dof > 0)
        t_critical = student_t.ppf(
            1.0 - ALPHA / 2.0,
            df=dof,
        )
        r_critical = t_critical / np.sqrt(t_critical**2 + dof)

        for threshold in (r_critical, -r_critical):
            ax.plot(
                shown["Lag"],
                threshold,
                ls="--",
                color=color,
                lw=0.95,
                alpha=0.55,
                zorder=2,
            )
            visible_values.append(threshold)

    ax.axhline(0, color="0.35", lw=0.8)
    ax.axvline(0, color="0.35", lw=0.7)

    # Mark the lag with the largest absolute unadjusted correlation
    # within the displayed lag range.
    if shown["Raw_r"].notna().any():
        peak_index = shown["Raw_r"].abs().idxmax()
        ax.axvline(
            shown.loc[peak_index, "Lag"],
            color="#BF1D2D",
            ls="--",
            lw=1.0,
            zorder=1,
        )

    ax.set_xlim(PLOT_MIN_LAG, PLOT_MAX_LAG)
    ax.set_xticks(
        np.arange(PLOT_MIN_LAG, PLOT_MAX_LAG + 1)
    )
    ax.set_ylim(-1, 1)

    shown_r = pd.concat(visible_values).dropna()
    if not shown_r.empty:
        ax.set_ylim(
            min(-0.5, shown_r.min() - 0.05),
            max(0.6, shown_r.max() + 0.05),
        )

    ax.set_xlabel("Lag (years; positive values indicate a DSADI lead)")
    ax.set_ylabel("Correlation coefficient")
    ax.set_title("DSADI and YFT CPUE", loc="left")

    ax.plot(
        [],
        [],
        ls="--",
        color="0.45",
        lw=0.95,
        label=f"Two-sided $p = {ALPHA:g}$ thresholds",
    )
    ax.plot(
        [],
        [],
        marker="o",
        ls="none",
        color="0.35",
        label=f"Pointwise $p < {ALPHA:g}$",
    )

    ax.legend(
        loc="best",
        frameon=False,
        fontsize=9,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    controls_label = "_".join(ENSO_COLUMNS.values())
    output_stem = f"DSAD_YFT_partial_{controls_label}"

    if SAVE_PDF:
        pdf_file = output_dir / f"{output_stem}.pdf"
        fig.savefig(
            pdf_file,
            dpi=FIGURE_DPI,
            bbox_inches="tight",
        )
        print(f"PDF figure saved to: {pdf_file}")

    if SAVE_PNG:
        png_file = output_dir / f"{output_stem}.png"
        fig.savefig(
            png_file,
            dpi=FIGURE_DPI,
            bbox_inches="tight",
        )
        print(f"PNG figure saved to: {png_file}")

    plt.show()
    plt.close(fig)


def save_analysis_metadata(output_dir):
    """Save the analysis settings and methodological notes as a JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "input_file": str(INPUT_FILE),
        "target_years": [FIRST_YEAR, LAST_YEAR],
        "dsadi_column": DSADI_COLUMN,
        "cpue_column": CPUE_COLUMN,
        "enso_columns": {
            f"Niño 3.4(t-{lead})": column
            for lead, column in ENSO_COLUMNS.items()
        },
        "tested_lags_years": LAGS.tolist(),
        "displayed_lags_years": [PLOT_MIN_LAG, PLOT_MAX_LAG],
        "maximum_acf_lag_years": MAX_ACF_LAG,
        "minimum_sample_size": MIN_SAMPLE,
        "pointwise_alpha": ALPHA,
        "missing_data": (
            "Complete-case pairing; the same valid annual pairs are used "
            "for the unadjusted and both separately adjusted correlations."
        ),
        "effective_sample_size": (
            "Truncated autocorrelation-product approximation on the annual grid."
        ),
        "partial_correlation": (
            "Separate residual-based partial correlations, each controlling "
            "for one Niño 3.4 predictor and an intercept."
        ),
        "significance": (
            "Approximate two-sided pointwise t tests based on effective "
            "sample size; no field-significance test or multiple-testing "
            "correction across lags."
        ),
    }

    metadata_file = output_dir / "analysis_metadata.json"
    with metadata_file.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    print(f"Analysis metadata saved to: {metadata_file}")


def main():
    """Read the input data, run the lead-lag analyses, and save outputs."""
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_FILE}\n"
            "Update INPUT_FILE in USER SETTINGS or place the CSV in the data directory."
        )

    data = pd.read_csv(
        INPUT_FILE,
        encoding=CSV_ENCODING,
    )

    years = pd.Index(
        range(FIRST_YEAR, LAST_YEAR + 1),
        name="CPUE_year",
    )

    required = [
        DSADI_COLUMN,
        CPUE_COLUMN,
        *ENSO_COLUMNS.values(),
    ]

    missing = [
        column for column in required
        if column not in data.columns
    ]
    if missing:
        raise ValueError(
            f"Required columns are missing from the input CSV: {missing}. "
            "Check the column names in USER SETTINGS."
        )

    if len(data) != len(years):
        raise ValueError(
            f"Expected {len(years)} annual rows for {FIRST_YEAR}–{LAST_YEAR}, "
            f"but found {len(data)} rows."
        )

    # The original data structure is retained: one row per year,
    # ordered chronologically, without an explicit year column.
    data = data[required].apply(
        pd.to_numeric,
        errors="raise",
    )
    data.index = years

    enso = data[list(ENSO_COLUMNS.values())]

    result = pd.DataFrame([
        analyze_lag(
            data[DSADI_COLUMN],
            data[CPUE_COLUMN],
            enso,
            lag,
        )
        for lag in LAGS
    ])

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    controls_label = "_".join(ENSO_COLUMNS.values())
    result_file = OUTPUT_DIR / f"DSAD_YFT_partial_{controls_label}.csv"
    result.to_csv(
        result_file,
        index=False,
        encoding="utf-8-sig",
        float_format="%.8f",
    )

    print(f"Target CPUE years: {FIRST_YEAR}–{LAST_YEAR}.")
    print("The two ENSO adjustments are fitted separately:")
    for lead, column in ENSO_COLUMNS.items():
        print(f"  Niño 3.4(t-{lead}): {column}")

    print("\nLead-lag correlation results:")
    print(result.round(4).to_string(index=False))

    print("\nResults for DSADI leading YFT CPUE by one year (lag = +1):")
    lag_one = result.loc[result["Lag"] == 1]
    if lag_one.empty:
        print("Lag +1 is not included in LAGS.")
    else:
        print(lag_one.round(4).to_string(index=False))

    print(f"\nResult table saved to: {result_file}")

    plot_correlations(
        result,
        OUTPUT_DIR,
    )
    save_analysis_metadata(OUTPUT_DIR)


if __name__ == "__main__":
    main()
