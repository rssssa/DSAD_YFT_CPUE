# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Pearson correlation matrix and annotated heatmap.

Purpose:
    Quantify pairwise linear associations among a configurable set of
    annual climate indices and/or fisheries-related time series, and
    visualize the resulting correlation matrix.

Input:
    A CSV file containing aligned annual time series.
    Each row must represent one corresponding annual observation.
    The CSV must contain the variables listed in VARIABLES and, optionally,
    a year column specified by YEAR_COLUMN.

Methods:
    Pairwise-complete Pearson correlations.
    Two-sided Pearson p values based on the standard Pearson correlation
    test, without adjustment for temporal autocorrelation.
    No additional detrending, standardization, or temporal shifting.
    No multiple-testing adjustment across variable pairs.

    Pairwise-complete analysis means that each variable pair is evaluated
    using all rows for which both members of that pair are finite. Thus,
    sample sizes may differ among variable pairs.

Outputs:
    Correlation coefficients, two-sided p values, and pairwise sample counts
    as separate CSV matrices.
    The numeric analysis input and variable-label mapping as CSV files.
    An annotated heatmap in configurable vector and raster formats.
    A JSON file recording the analysis settings and statistical assumptions.

Important interpretation:
    The p values are unadjusted and assume independent paired observations
    under the standard Pearson test. Annual climate series may exhibit
    temporal autocorrelation; this script does not correct for it.
    The analysis also does not correct for multiple comparisons.

Dependencies:
    Python 3.9 or later; numpy, pandas, scipy, matplotlib
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr


# =============================================================================
# 1. USER SETTINGS
# =============================================================================

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# Input: one CSV file containing the aligned annual time series to compare.
INPUT_FILE = DATA_DIR / "annual_indices.csv"
CSV_ENCODING = "utf-8"

# All generated files are written beneath this project-relative directory.
OUTPUT_DIR = PROJECT_DIR / "output" / "correlation_matrix"
OUTPUT_STEM = "Correlation_heatmap"

# Map each input CSV column name to its display label in the heatmap.
# Edit this dictionary to match the variables included in the input dataset.
VARIABLES = {
    "DSADI": "DSAD",
    "SASDI": "SASD",
    "SAMI": "SAM",
    "PSA1I": "PSA1",
    "PSA2I": "PSA2",
    "N34": "Niño3.4",
    "PDO": "PDO",
    "AMVI": "AMV",
    "YFT_CPUE": "YFT CPUE",
}

# Set to None if no year column is available.
# When supplied, years must be unique, ordered, and consecutive.
YEAR_COLUMN = "year"

# Optional inclusive analysis period.
# None retains the available start or end year.
START_YEAR = None
END_YEAR = None

# Minimum number of valid paired observations.
MIN_PAIRS = 3

# Two-sided significance thresholds.
ALPHA_SINGLE = 0.05
ALPHA_DOUBLE = 0.01

# Figure settings.
FONT_FAMILY = "Times New Roman"
CELL_SIZE = 0.72
FIG_DPI = 500
COLORMAP = "RdBu_r"
ANNOTATION_DECIMALS = 2
WHITE_TEXT_THRESHOLD = 0.55

OUTPUT_FORMATS = ("svg", "pdf", "png")
SHOW_FIGURE = True


# =============================================================================
# 2. READ AND VALIDATE INPUT
# =============================================================================

def read_data():
    if not INPUT_FILE.is_file():
        raise FileNotFoundError(
            f"Input CSV not found: {INPUT_FILE}"
        )

    columns = list(VARIABLES)

    if len(columns) < 2:
        raise ValueError(
            "Configure at least two variables."
        )

    if not 0 < ALPHA_DOUBLE < ALPHA_SINGLE < 1:
        raise ValueError(
            "Require 0 < ALPHA_DOUBLE < ALPHA_SINGLE < 1."
        )

    if MIN_PAIRS < 3:
        raise ValueError(
            "MIN_PAIRS must be at least 3."
        )

    if (
        START_YEAR is not None
        and END_YEAR is not None
        and START_YEAR > END_YEAR
    ):
        raise ValueError(
            "START_YEAR must not exceed END_YEAR."
        )

    table = pd.read_csv(
        INPUT_FILE,
        encoding=CSV_ENCODING,
    )

    missing = [
        column for column in columns
        if column not in table.columns
    ]
    if missing:
        raise KeyError(
            f"Missing columns: {missing}. "
            f"Available columns: {list(table.columns)}"
        )

    if YEAR_COLUMN is not None:
        if YEAR_COLUMN not in table.columns:
            raise KeyError(
                f"Year column {YEAR_COLUMN!r} not found. "
                "Set YEAR_COLUMN=None if unavailable."
            )

        years = pd.to_numeric(
            table[YEAR_COLUMN],
            errors="raise",
        ).to_numpy(dtype=float)

        if (
            not np.isfinite(years).all()
            or not np.equal(years, np.floor(years)).all()
        ):
            raise ValueError(
                "Years must be finite integers."
            )

        if (
            len(np.unique(years)) != len(years)
            or np.any(np.diff(years) <= 0)
        ):
            raise ValueError(
                "Years must be unique and ordered chronologically."
            )

        keep = np.ones(len(table), dtype=bool)

        if START_YEAR is not None:
            keep &= years >= START_YEAR

        if END_YEAR is not None:
            keep &= years <= END_YEAR

        table = table.loc[keep].copy()
        years = years[keep].astype(int)

        if len(years) == 0:
            raise ValueError(
                "No observations remain in the selected period."
            )

        if np.any(np.diff(years) != 1):
            raise ValueError(
                "Selected annual records must be consecutive. "
                "Represent missing observations as empty values "
                "rather than deleting their year rows."
            )

    elif START_YEAR is not None or END_YEAR is not None:
        raise ValueError(
            "Period selection requires YEAR_COLUMN."
        )

    data = table[columns].copy()

    for column in columns:
        original = data[column]
        numeric = pd.to_numeric(
            original,
            errors="coerce",
        )

        invalid = original.notna() & numeric.isna()

        if invalid.any():
            warnings.warn(
                f"{column}: {invalid.sum()} nonnumeric values "
                "were converted to missing values.",
                stacklevel=2,
            )

        data[column] = numeric

    # Infinite values are treated as missing observations.
    data = data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if len(data) < MIN_PAIRS:
        raise ValueError(
            "Insufficient rows for correlation analysis."
        )

    return table, data


# =============================================================================
# 3. PAIRWISE PEARSON CORRELATIONS
# =============================================================================

def correlation_matrices(data):
    columns = list(VARIABLES)
    n_variables = len(columns)

    correlations = np.full(
        (n_variables, n_variables),
        np.nan,
    )
    p_values = np.full_like(
        correlations,
        np.nan,
    )
    sample_counts = np.zeros(
        correlations.shape,
        dtype=int,
    )

    values = data.to_numpy(dtype=float)

    # Calculate only the upper triangle and mirror the results.
    for i in range(n_variables):
        for j in range(i, n_variables):
            x = values[:, i]
            y = values[:, j]

            valid = (
                np.isfinite(x)
                & np.isfinite(y)
            )
            n_valid = int(valid.sum())

            sample_counts[i, j] = n_valid
            sample_counts[j, i] = n_valid

            if n_valid < MIN_PAIRS:
                continue

            xx = x[valid]
            yy = y[valid]

            if np.std(xx) == 0 or np.std(yy) == 0:
                continue

            if i == j:
                r = 1.0
                p = np.nan
            else:
                # Default Pearson p values are two-sided.
                r, p = pearsonr(xx, yy)
                r = float(np.clip(r, -1.0, 1.0))
                p = float(p)

            correlations[i, j] = r
            correlations[j, i] = r
            p_values[i, j] = p
            p_values[j, i] = p

    return correlations, p_values, sample_counts


# =============================================================================
# 4. SAVE NUMERICAL RESULTS
# =============================================================================

def save_results(
    table,
    data,
    correlations,
    p_values,
    sample_counts,
):
    columns = list(VARIABLES)

    matrices = {
        "pearson_r": correlations,
        "p_two_sided": p_values,
        "pairwise_n": sample_counts,
    }

    for suffix, values in matrices.items():
        pd.DataFrame(
            values,
            index=columns,
            columns=columns,
        ).to_csv(
            OUTPUT_DIR / f"{OUTPUT_STEM}_{suffix}.csv",
            index_label="variable",
            encoding="utf-8",
        )

    pd.DataFrame({
        "variable": columns,
        "figure_label": list(VARIABLES.values()),
    }).to_csv(
        OUTPUT_DIR / f"{OUTPUT_STEM}_labels.csv",
        index=False,
        encoding="utf-8",
    )

    prepared = data.copy()

    if YEAR_COLUMN is not None:
        prepared.insert(
            0,
            YEAR_COLUMN,
            table[YEAR_COLUMN].to_numpy(),
        )

    prepared.to_csv(
        OUTPUT_DIR / f"{OUTPUT_STEM}_analysis_input.csv",
        index=False,
        encoding="utf-8",
    )


# =============================================================================
# 5. SAVE ANALYSIS METADATA
# =============================================================================

def save_metadata():
    """Save the input configuration and statistical assumptions as JSON."""
    metadata = {
        "input_file": INPUT_FILE.name,
        "analysis_period": {
            "start_year": START_YEAR,
            "end_year": END_YEAR,
            "year_column": YEAR_COLUMN,
        },
        "variables": [
            {
                "csv_column": column,
                "figure_label": label,
            }
            for column, label in VARIABLES.items()
        ],
        "correlation_method": "Pairwise-complete Pearson correlation",
        "p_value_method": (
            "Standard two-sided Pearson correlation test; "
            "no temporal-autocorrelation adjustment."
        ),
        "missing_data": (
            "Pairwise deletion: each variable pair uses rows where both "
            "variables have finite values."
        ),
        "temporal_preprocessing": (
            "No additional detrending, standardization, or temporal shifting."
        ),
        "multiple_testing_adjustment": "None",
        "minimum_pairwise_sample_size": MIN_PAIRS,
        "significance_thresholds": {
            "single_asterisk": ALPHA_SINGLE,
            "double_asterisk": ALPHA_DOUBLE,
        },
        "figure_formats": list(OUTPUT_FORMATS),
        "figure_dpi": FIG_DPI,
    }

    metadata_path = OUTPUT_DIR / f"{OUTPUT_STEM}_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)

    print("Saved:", metadata_path)


# =============================================================================
# 6. PLOT THE ANNOTATED HEATMAP
# =============================================================================

def plot_heatmap(correlations, p_values):
    labels = list(VARIABLES.values())
    n_variables = len(labels)

    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": 11,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    })

    fig, ax = plt.subplots(
        figsize=(
            max(5.0, n_variables * CELL_SIZE + 1.7),
            max(4.6, n_variables * CELL_SIZE + 1.0),
        ),
        dpi=FIG_DPI,
    )

    cmap = plt.get_cmap(COLORMAP).copy()
    cmap.set_bad("#eeeeee")

    im = ax.imshow(
        np.ma.masked_invalid(correlations),
        cmap=cmap,
        vmin=-1,
        vmax=1,
        interpolation="none",
    )

    ax.set_xticks(np.arange(n_variables))
    ax.set_yticks(np.arange(n_variables))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)

    plt.setp(
        ax.get_xticklabels(),
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )

    ax.set_xticks(
        np.arange(-0.5, n_variables, 1),
        minor=True,
    )
    ax.set_yticks(
        np.arange(-0.5, n_variables, 1),
        minor=True,
    )

    ax.grid(
        which="minor",
        color="white",
        linewidth=2,
    )
    ax.tick_params(
        which="minor",
        bottom=False,
        left=False,
    )

    for i in range(n_variables):
        for j in range(n_variables):
            r = correlations[i, j]
            p = p_values[i, j]

            if not np.isfinite(r):
                text = "NA"
                text_color = "#666666"

            else:
                stars = ""

                if i != j and np.isfinite(p):
                    if p < ALPHA_DOUBLE:
                        stars = "**"
                    elif p < ALPHA_SINGLE:
                        stars = "*"

                text = (
                    f"{r:.{ANNOTATION_DECIMALS}f}{stars}"
                )
                text_color = (
                    "white"
                    if abs(r) > WHITE_TEXT_THRESHOLD
                    else "black"
                )

            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=9.5,
                color=text_color,
            )

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )
    cbar.set_label(
        "Pearson correlation coefficient",
        fontsize=11,
    )
    cbar.ax.tick_params(labelsize=9)

    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    fig.tight_layout(rect=(0, 0.08, 1, 1))

    fig.text(
        0.12,
        0.025,
        (
            f"* P < {ALPHA_SINGLE:g}; "
            f"** P < {ALPHA_DOUBLE:g} "
            "(two-sided, unadjusted).\n"
            "No temporal-autocorrelation or multiple-testing adjustment.\n"
            "Pairwise-complete observations; "
            "NA indicates an undefined correlation."
        ),
        fontsize=9,
        ha="left",
        va="bottom",
    )

    for extension in OUTPUT_FORMATS:
        path = OUTPUT_DIR / (
            f"{OUTPUT_STEM}.{extension}"
        )

        fig.savefig(
            path,
            dpi=FIG_DPI,
            bbox_inches="tight",
        )
        print("Saved:", path)

    if SHOW_FIGURE:
        plt.show()

    plt.close(fig)


# =============================================================================
# 7. MAIN
# =============================================================================

def main():
    table, data = read_data()

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    correlations, p_values, sample_counts = (
        correlation_matrices(data)
    )

    labels = list(VARIABLES.values())

    for title, matrix, decimals in (
        ("Pearson correlation", correlations, 3),
        ("Two-sided p values", p_values, 4),
        ("Pairwise sample counts", sample_counts, 0),
    ):
        print(f"\n{title}\n")
        print(
            pd.DataFrame(
                matrix,
                index=labels,
                columns=labels,
            ).round(decimals)
        )

    save_results(
        table,
        data,
        correlations,
        p_values,
        sample_counts,
    )

    save_metadata()

    plot_heatmap(
        correlations,
        p_values,
    )

    print("\nAnalysis completed. Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
