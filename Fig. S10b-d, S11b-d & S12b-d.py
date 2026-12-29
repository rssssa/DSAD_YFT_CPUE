# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Integrated robustness analysis of pairwise relationships among DSAD, SWID,
and yellowfin tuna (YFT) CPUE.

Analyses:
1. Leave-one-decade-out (LODO) and split-period sensitivity analyses.
2. Leave-one-year-out (LOYO) sensitivity analysis.
3. Two-sided AR(1) red-noise Monte Carlo significance testing.

The three pairwise relationships are:
    DSADI(t-1) vs YFT_CPUE(t)
    DSADI(t)   vs SWIDI(t)
    SWIDI(t-1) vs YFT_CPUE(t)

The workflow retains the input index values without additional detrending,
standardization, or low-pass filtering. Temporal alignment is performed
explicitly using calendar-year offsets and lead times.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from scipy.stats import pearsonr, norm, t as student_t


# =============================================================================
# 1. USER SETTINGS
# =============================================================================

# Project-relative paths. Place the input file in the project data directory.
PROJECT_DIR = Path(__file__).resolve().parent
INPUT_FILE = PROJECT_DIR / "data" / "annual_climate_fishery_indices.csv"

OUTPUT_DIR = PROJECT_DIR / "results" / "robustness_analysis"
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"

# Input file settings.
CSV_ENCODING = "utf-8-sig"  # Change to "gbk" if required by the input CSV.
YEAR_COLUMN = "year"
DSAD_COLUMN = "DSADI"
SWID_COLUMN = "SWIDI"
YFT_COLUMN = "YFT_CPUE"

# Actual observation year = input year + the corresponding offset.
# These defaults retain the temporal convention of the supplied scripts.
# Verify the SWIDI offset against the construction and year labels of the
# SWIDI series. Set it to 0 if SWIDI is labelled by its own calendar year.
YEAR_OFFSETS = {
    "DSAD": -1,
    "SWID": -1,
    "YFT": 0,
}

# Lead time in years: x(t - lead_years) is paired with y(t).
PAIR_DEFINITIONS = [
    {
        "key": "DSAD_YFT",
        "x_name": "DSAD",
        "y_name": "YFT",
        "x_column": DSAD_COLUMN,
        "y_column": YFT_COLUMN,
        "lead_years": 1,
        "label": "DSADI(t-1) and YFT CPUE(t)",
        "short_label": "DSAD-YFT",
    },
    {
        "key": "DSAD_SWID",
        "x_name": "DSAD",
        "y_name": "SWID",
        "x_column": DSAD_COLUMN,
        "y_column": SWID_COLUMN,
        "lead_years": 0,
        "label": "DSADI(t) and SWIDI(t)",
        "short_label": "DSAD-SWID",
    },
    {
        "key": "SWID_YFT",
        "x_name": "SWID",
        "y_name": "YFT",
        "x_column": SWID_COLUMN,
        "y_column": YFT_COLUMN,
        "lead_years": 1,
        "label": "SWIDI(t-1) and YFT CPUE(t)",
        "short_label": "SWID-YFT",
    },
]

# Leave-one-decade-out settings.
DECADE_LENGTH = 10
MINIMUM_PAIR_COUNT = 10

# Fisher-z confidence interval used in the LODO/split-period summaries.
CONFIDENCE_LEVEL = 0.95

# AR(1) Monte Carlo settings.
N_SIMULATIONS = 10000
RANDOM_SEED = 20261012
MONTE_CARLO_ALPHA = 0.05

# Figure settings.
FIGURE_FORMATS = ("pdf", "png", "tif")
FIGURE_DPI = 600
FONT_FAMILY = "Times New Roman"
SHOW_FIGURES = False


# =============================================================================
# 2. INPUT VALIDATION AND DATA READING
# =============================================================================

def read_input_data(file_path):
    """Read and validate the annual index table."""
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {file_path}\n"
            "Update INPUT_FILE in the USER SETTINGS section."
        )

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        data = pd.read_csv(file_path, encoding=CSV_ENCODING)
    elif suffix in (".xlsx", ".xls"):
        data = pd.read_excel(file_path)
    else:
        raise ValueError("The input file must be CSV, XLSX, or XLS.")

    required_columns = [
        YEAR_COLUMN, DSAD_COLUMN, SWID_COLUMN, YFT_COLUMN
    ]
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]
    if missing_columns:
        raise KeyError(
            f"Missing required columns: {missing_columns}\n"
            f"Available columns: {data.columns.tolist()}"
        )

    data = data[required_columns].copy()
    for column in required_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=[YEAR_COLUMN])

    if data.empty:
        raise ValueError("The input table contains no valid annual records.")

    if not np.all(data[YEAR_COLUMN] % 1 == 0):
        raise ValueError("The year column must contain integer calendar years.")

    data[YEAR_COLUMN] = data[YEAR_COLUMN].astype(int)
    data = data.sort_values(YEAR_COLUMN).set_index(YEAR_COLUMN)

    if not data.index.is_unique:
        duplicate_years = data.index[data.index.duplicated()].unique().tolist()
        raise ValueError(f"Duplicate calendar years detected: {duplicate_years}")

    print("=" * 72)
    print("INPUT DATA SUMMARY")
    print("=" * 72)
    print(f"Input file: {file_path}")
    print(f"Number of annual rows: {len(data)}")
    print(f"Input year range: {data.index.min()}-{data.index.max()}")
    print("Missing values by column:")
    print(data.isna().sum().to_string())

    return data


# =============================================================================
# 3. CALENDAR-YEAR ALIGNMENT FOR THE THREE PAIRWISE RELATIONSHIPS
# =============================================================================

def align_pair(data, task):
    """
    Pair x(t - lead_years) with y(t) using actual calendar years.

    The index of the returned DataFrame is the actual year of y.
    Missing values are removed separately for each pair, so a missing value
    in the third, unrelated index does not reduce the sample size.
    """
    x_name = task["x_name"]
    y_name = task["y_name"]
    x_column = task["x_column"]
    y_column = task["y_column"]
    lead_years = task["lead_years"]

    if x_name not in YEAR_OFFSETS or y_name not in YEAR_OFFSETS:
        raise KeyError("A year offset is missing from YEAR_OFFSETS.")

    x_offset = YEAR_OFFSETS[x_name]
    y_offset = YEAR_OFFSETS[y_name]

    for name, value in (
        ("x year offset", x_offset),
        ("y year offset", y_offset),
        ("lead time", lead_years),
    ):
        if not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be an integer number of years.")

    x_data = pd.DataFrame({
        "target_year": data.index + x_offset + lead_years,
        "x_year": data.index + x_offset,
        "x": data[x_column].to_numpy(dtype=float),
    })

    y_data = pd.DataFrame({
        "target_year": data.index + y_offset,
        "y_year": data.index + y_offset,
        "y": data[y_column].to_numpy(dtype=float),
    })

    paired = x_data.merge(
        y_data,
        on="target_year",
        how="inner",
        validate="one_to_one",
    )

    paired = paired.replace([np.inf, -np.inf], np.nan)
    paired = paired.dropna(subset=["x", "y"])
    paired = paired.sort_values("target_year").reset_index(drop=True)

    if len(paired) < MINIMUM_PAIR_COUNT:
        raise ValueError(
            f"{task['label']}: only {len(paired)} valid annual pairs; "
            f"at least {MINIMUM_PAIR_COUNT} are required."
        )

    if len(paired) > 1 and not np.all(np.diff(paired["target_year"]) == 1):
        raise ValueError(
            f"{task['label']}: valid paired years are not consecutive. "
            "Check missing years and the YEAR_OFFSETS settings. "
            "The robustness analyses require consecutive annual pairs."
        )

    paired = paired.set_index("target_year")
    paired.index.name = "target_year"

    return paired


# =============================================================================
# 4. COMMON PEARSON CORRELATION AND FISHER-Z CONFIDENCE INTERVAL
# =============================================================================

def pearson_correlation(x, y):
    """Return Pearson r and the conventional two-sided Pearson p value."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if len(x) < 4:
        return np.nan, np.nan

    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan

    result = pearsonr(x, y)
    return float(result.statistic), float(result.pvalue)


def correlation_statistics(pair, analysis_label):
    """
    Calculate Pearson r, its conventional two-sided p value, and a
    two-sided Fisher-z confidence interval.
    """
    x = pair["x"].to_numpy(dtype=float)
    y = pair["y"].to_numpy(dtype=float)
    n = len(pair)

    r_value, p_value = pearson_correlation(x, y)

    ci_low = np.nan
    ci_high = np.nan

    if np.isfinite(r_value) and n > 3 and abs(r_value) < 1:
        z_value = np.arctanh(r_value)
        standard_error = 1.0 / np.sqrt(n - 3)
        z_critical = norm.ppf(1 - (1 - CONFIDENCE_LEVEL) / 2)
        ci_low = np.tanh(z_value - z_critical * standard_error)
        ci_high = np.tanh(z_value + z_critical * standard_error)

    return {
        "Analysis": analysis_label,
        "n": n,
        "r": r_value,
        "p_two_sided": p_value,
        "CI_low": ci_low,
        "CI_high": ci_high,
    }


def add_pair_year_metadata(result, pair, lead_years):
    """Add actual x- and y-series calendar-year ranges to a result row."""
    if len(pair):
        result["X_start_year"] = int(pair["x_year"].iloc[0])
        result["X_end_year"] = int(pair["x_year"].iloc[-1])
        result["Y_start_year"] = int(pair["y_year"].iloc[0])
        result["Y_end_year"] = int(pair["y_year"].iloc[-1])
    else:
        result["X_start_year"] = np.nan
        result["X_end_year"] = np.nan
        result["Y_start_year"] = np.nan
        result["Y_end_year"] = np.nan
    result["lead_years"] = int(lead_years)
    return result


# =============================================================================
# 5. LEAVE-ONE-DECADE-OUT AND SPLIT-PERIOD SENSITIVITY ANALYSES
# =============================================================================

def analyze_lodo(pair, task):
    """
    Calculate full-period, first-half, second-half, and leave-one-decade-out
    correlations. Decades are defined using the response-variable calendar
    years (the paired DataFrame index).
    """
    years = pair.index.to_numpy(dtype=int)

    split_definitions = [
        ("Full period", pair),
        ("First half", pair.iloc[:len(pair) // 2]),
        ("Second half", pair.iloc[len(pair) // 2:]),
    ]

    split_rows = []
    for label, subset in split_definitions:
        row = correlation_statistics(subset, label)
        row = add_pair_year_metadata(
            row, subset, task["lead_years"]
        )
        split_rows.append(row)

    decade_rows = []

    full_row = correlation_statistics(pair, "Full period")
    full_row = add_pair_year_metadata(
        full_row, pair, task["lead_years"]
    )
    full_row.update({
        "Excluded_Y_start": np.nan,
        "Excluded_Y_end": np.nan,
        "Excluded_X_start": np.nan,
        "Excluded_X_end": np.nan,
    })
    decade_rows.append(full_row)

    first_complete_decade = (
        (years[0] + DECADE_LENGTH - 1) // DECADE_LENGTH
    ) * DECADE_LENGTH

    # Only complete calendar decades within the paired record are removed.
    last_start = years[-1] - DECADE_LENGTH + 1
    for decade_start in range(
        first_complete_decade,
        last_start + 1,
        DECADE_LENGTH,
    ):
        decade_end = decade_start + DECADE_LENGTH - 1
        keep = (pair.index < decade_start) | (pair.index > decade_end)
        remaining = pair.loc[keep]

        row = correlation_statistics(
            remaining, f"Exclude {decade_start}s"
        )
        row["Excluded_Y_start"] = decade_start
        row["Excluded_Y_end"] = decade_end
        row["Excluded_X_start"] = decade_start - task["lead_years"]
        row["Excluded_X_end"] = decade_end - task["lead_years"]
        row = add_pair_year_metadata(
            row, remaining, task["lead_years"]
        )
        decade_rows.append(row)

    return pd.DataFrame(split_rows), pd.DataFrame(decade_rows)


def plot_lodo(split_df, decade_df, task, output_stem):
    """Plot split-period and leave-one-decade-out correlation coefficients."""
    plot_df = pd.concat(
        [split_df, decade_df.iloc[1:]],
        ignore_index=True,
    )

    labels = plot_df["Analysis"].tolist()
    values = plot_df["r"].to_numpy(dtype=float)
    positions = np.arange(len(plot_df))

    colors = ["#2F2D54"] + ["#9193B4"] * (len(plot_df) - 1)

    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=300)
    ax.barh(
        positions,
        values,
        height=0.54,
        color=colors,
        edgecolor="none",
        zorder=2,
    )
    ax.axvline(0, color="0.55", linewidth=0.8, zorder=1)

    for position, value in zip(positions, values):
        if np.isfinite(value):
            offset = 0.012 if value >= 0 else -0.012
            ax.text(
                value + offset,
                position,
                f"{value:.2f}",
                va="center",
                ha="left" if value >= 0 else "right",
                fontsize=8.5,
                color="0.15",
            )

    # The first three rows are full-period and split-period results.
    # The horizontal separator distinguishes the decade-exclusion results.
    if len(plot_df) > 3:
        ax.axhline(2.5, color="0.82", linewidth=0.7, zorder=1)

        decade_results = decade_df.iloc[1:]
        valid_decade_results = decade_results[
            decade_results["n"] >= 4
        ]

        if not valid_decade_results.empty:
            unique_n = valid_decade_results["n"].unique()
            if len(unique_n) == 1:
                n_remaining = int(unique_n[0])
                degrees_of_freedom = n_remaining - 2
                t_critical = student_t.ppf(0.975, degrees_of_freedom)
                r_critical = t_critical / np.sqrt(
                    t_critical**2 + degrees_of_freedom
                )

                ax.vlines(
                    [-r_critical, r_critical],
                    ymin=2.5,
                    ymax=len(plot_df) - 0.5,
                    color="#BF1D2D",
                    linewidth=1.1,
                    linestyle=(0, (3, 2)),
                    zorder=5,
                    label="Two-sided nominal p = 0.05",
                )
                ax.legend(
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.15),
                    frameon=False,
                    fontsize=8,
                )

    finite_values = values[np.isfinite(values)]
    if len(finite_values):
        lower = min(0.0, float(finite_values.min()))
        upper = max(0.0, float(finite_values.max()))
    else:
        lower, upper = -0.1, 0.1

    # Include both sides of the nominal two-sided threshold where available.
    if len(plot_df) > 3:
        valid_decade_results = decade_df.iloc[1:]
        valid_decade_results = valid_decade_results[
            valid_decade_results["n"] >= 4
        ]
        if not valid_decade_results.empty:
            n_values = valid_decade_results["n"].unique()
            if len(n_values) == 1:
                df = int(n_values[0]) - 2
                t_critical = student_t.ppf(0.975, df)
                r_critical = t_critical / np.sqrt(t_critical**2 + df)
                lower = min(lower, -r_critical)
                upper = max(upper, r_critical)

    padding = max(0.06, 0.08 * max(abs(lower), abs(upper), 0.1))
    ax.set_xlim(lower - padding, upper + padding)
    ax.set_yticks(positions, labels)
    ax.set_ylim(len(plot_df) - 0.5, -0.5)
    ax.set_xlabel("Pearson correlation coefficient (r)")
    ax.set_title(
        f"Robustness of the {task['label']} relationship",
        loc="left",
        fontweight="normal",
        pad=9,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", direction="out", length=3.5, width=0.8)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()

    save_figure_formats(fig, output_stem)
    return fig


# =============================================================================
# 6. LEAVE-ONE-YEAR-OUT SENSITIVITY ANALYSIS
# =============================================================================

def analyze_loyo(pair, task):
    """Remove one paired response year at a time and recalculate Pearson r."""
    r_full, p_full = pearson_correlation(pair["x"], pair["y"])

    if not np.isfinite(r_full):
        raise ValueError(
            f"{task['label']}: full-period correlation is undefined."
        )

    rows = []
    for target_year, row in pair.iterrows():
        remaining = pair.drop(index=target_year)
        r_value, p_value = pearson_correlation(
            remaining["x"], remaining["y"]
        )
        delta_r = r_value - r_full if np.isfinite(r_value) else np.nan

        rows.append({
            "Target_year_removed": int(target_year),
            "Climate_event_year_removed": int(row["x_year"]),
            "n_remaining": len(remaining),
            "r": r_value,
            "p_two_sided": p_value,
            "delta_r": delta_r,
            "abs_delta_r": abs(delta_r) if np.isfinite(delta_r) else np.nan,
            f"{task['x_name']}_value_removed": row["x"],
            f"{task['y_name']}_value_removed": row["y"],
        })

    all_results = pd.DataFrame(rows)
    all_results = all_results.sort_values(
        "abs_delta_r",
        ascending=False,
        kind="stable",
        na_position="last",
    ).reset_index(drop=True)

    top_results = all_results.head(10).copy()
    return all_results, top_results, r_full, p_full


def plot_loyo(all_results, r_full, task, output_stem):
    """Plot leave-one-year-out correlations in chronological order."""
    plot_df = all_results.sort_values(
        "Target_year_removed"
    ).reset_index(drop=True)

    years = plot_df["Target_year_removed"].to_numpy(dtype=int)
    correlations = plot_df["r"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=300)
    ax.scatter(
        years,
        correlations,
        color="black",
        s=25,
        edgecolors="none",
        zorder=3,
    )
    ax.axhline(
        r_full,
        color="0.15",
        linestyle="--",
        linewidth=1.2,
        label=f"Full sample: r = {r_full:.2f}",
    )
    ax.axhline(0, color="0.65", linestyle=":", linewidth=0.9)

    ax.set_xlabel(
        f"Year removed ({task['y_name']} response year)"
    )
    ax.set_ylabel("Pearson correlation coefficient (r)")
    ax.set_title(
        f"Leave-one-year-out sensitivity: {task['label']}",
        loc="left",
        fontweight="normal",
        pad=9,
    )

    if len(years):
        ax.set_xlim(years.min() - 1, years.max() + 1)

    finite_values = np.concatenate([
        correlations[np.isfinite(correlations)],
        np.array([r_full]),
    ])
    if len(finite_values):
        lower = min(0.0, float(finite_values.min()) - 0.08)
        upper = max(0.0, float(finite_values.max()) + 0.10)
        ax.set_ylim(lower, upper)

    ax.legend(frameon=False, loc="best")
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))
    ax.xaxis.set_minor_locator(MultipleLocator(2))
    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=3.5,
        width=0.8,
        pad=3,
    )
    ax.tick_params(
        axis="x",
        which="minor",
        direction="out",
        length=1.8,
        width=0.6,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    save_figure_formats(fig, output_stem)
    return fig


# =============================================================================
# 7. AR(1) RED-NOISE MONTE CARLO SIGNIFICANCE TEST
# =============================================================================

def estimate_ar1_phi(series):
    """
    Estimate the lag-1 autocorrelation coefficient from the standardized
    annual series, retaining the original scripts' clipping limits.
    """
    series = np.asarray(series, dtype=float)

    if len(series) < MINIMUM_PAIR_COUNT:
        raise ValueError("At least 10 annual observations are required for AR(1).")

    if np.ptp(series[:-1]) == 0 or np.ptp(series[1:]) == 0:
        raise ValueError("A constant adjacent-year series prevents AR(1) estimation.")

    standardized = (
        series - np.mean(series)
    ) / np.std(series, ddof=1)
    standardized = standardized - np.mean(standardized)

    phi = np.corrcoef(standardized[:-1], standardized[1:])[0, 1]
    return float(np.clip(phi, -0.95, 0.95))


def simulate_ar1(phi, n, rng):
    """Generate a stationary, unit-variance Gaussian AR(1) surrogate series."""
    simulated = np.zeros(n, dtype=float)
    simulated[0] = rng.normal()

    innovation_sd = np.sqrt(1 - phi**2)
    for index in range(1, n):
        simulated[index] = (
            phi * simulated[index - 1]
            + innovation_sd * rng.normal()
        )

    return simulated


def monte_carlo_ar1_test(pair, rng):
    """
    Two-sided AR(1) red-noise Monte Carlo test.

    Under the null hypothesis, the two surrogate series are independent.
    Each surrogate retains the estimated lag-1 autocorrelation of its
    corresponding observed series.
    """
    x = pair["x"].to_numpy(dtype=float)
    y = pair["y"].to_numpy(dtype=float)
    n = len(pair)

    phi_x = estimate_ar1_phi(x)
    phi_y = estimate_ar1_phi(y)

    r_observed, p_pearson = pearson_correlation(x, y)
    if not np.isfinite(r_observed):
        raise ValueError("Observed correlation is undefined for Monte Carlo testing.")

    simulated_correlations = np.empty(N_SIMULATIONS, dtype=float)

    for simulation_index in range(N_SIMULATIONS):
        x_simulated = simulate_ar1(phi_x, n, rng)
        y_simulated = simulate_ar1(phi_y, n, rng)
        simulated_correlations[simulation_index] = np.corrcoef(
            x_simulated, y_simulated
        )[0, 1]

    # Two-sided empirical probability with the plus-one correction.
    n_extreme = int(np.count_nonzero(
        np.abs(simulated_correlations) >= abs(r_observed)
    ))
    p_monte_carlo = (n_extreme + 1) / (N_SIMULATIONS + 1)
    monte_carlo_se = np.sqrt(
        p_monte_carlo * (1 - p_monte_carlo) / (N_SIMULATIONS + 1)
    )

    result = {
        "n": n,
        "r_observed": r_observed,
        "p_pearson_two_sided": p_pearson,
        "phi_x": phi_x,
        "phi_y": phi_y,
        "n_simulations": N_SIMULATIONS,
        "n_extreme_two_sided": n_extreme,
        "p_monte_carlo_two_sided": p_monte_carlo,
        "monte_carlo_se": monte_carlo_se,
        "random_seed": RANDOM_SEED,
    }

    return result, simulated_correlations


def plot_monte_carlo_null(
    simulated_correlations,
    r_observed,
    p_monte_carlo,
    task,
    output_stem,
):
    """Plot the AR(1) surrogate correlation distribution and observed r."""
    fig, ax = plt.subplots(figsize=(7.0, 4.5), dpi=300)

    ax.hist(
        simulated_correlations,
        bins=50,
        density=True,
        alpha=0.75,
        edgecolor="white",
        label="Independent AR(1) surrogate correlations",
    )
    ax.axvline(
        r_observed,
        color="dimgrey",
        linestyle="--",
        linewidth=1.5,
        label=f"Observed r = {r_observed:.3f}",
    )
    if not np.isclose(r_observed, 0.0):
        ax.axvline(
            -r_observed,
            color="dimgrey",
            linestyle="--",
            linewidth=1.5,
        )

    ax.set_xlabel("Pearson correlation coefficient (r)")
    ax.set_ylabel("Probability density")
    ax.set_title(
        f"{task['label']}\n"
        f"Two-sided AR(1) Monte Carlo test "
        f"(p = {p_monte_carlo:.4f})",
        fontsize=11,
    )
    ax.tick_params(axis="both", labelsize=9, direction="out")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()

    save_figure_formats(fig, output_stem)
    return fig


# =============================================================================
# 8. OUTPUT UTILITIES
# =============================================================================

def save_figure_formats(fig, output_stem):
    """Save a figure in all formats configured by FIGURE_FORMATS."""
    output_stem = Path(output_stem)
    output_stem.parent.mkdir(parents=True, exist_ok=True)

    for figure_format in FIGURE_FORMATS:
        output_path = output_stem.with_suffix(f".{figure_format}")
        dpi = FIGURE_DPI if figure_format.lower() in ("tif", "tiff") else 300
        fig.savefig(
            output_path,
            dpi=dpi,
            bbox_inches="tight",
        )
        print(f"Figure saved: {output_path}")


def save_table(dataframe, output_path):
    """Save a result table as UTF-8 CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )
    print(f"Table saved: {output_path}")


# =============================================================================
# 9. INTEGRATED ANALYSIS WORKFLOW
# =============================================================================

def main():
    """Run all three robustness analyses for all three pairwise relationships."""
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": FIGURE_DPI,
        "axes.unicode_minus": False,
    })

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    data = read_input_data(INPUT_FILE)

    print("\nACTUAL-YEAR SETTINGS")
    for index_name, offset in YEAR_OFFSETS.items():
        print(f"{index_name}: actual year = input year {offset:+d}")
    print(
        "\nCheck these offsets against the calendar-year labels of the "
        "original DSADI, SWIDI, and YFT CPUE series."
    )

    # Build and validate all three pairwise datasets before running analyses.
    paired_datasets = {}
    for task in PAIR_DEFINITIONS:
        pair = align_pair(data, task)
        paired_datasets[task["key"]] = pair

        print("\n" + "=" * 72)
        print(task["label"])
        print("=" * 72)
        print(f"Valid paired observations: {len(pair)}")
        print(
            f"{task['x_name']} actual years: "
            f"{pair['x_year'].iloc[0]}-{pair['x_year'].iloc[-1]}"
        )
        print(
            f"{task['y_name']} actual years: "
            f"{pair['y_year'].iloc[0]}-{pair['y_year'].iloc[-1]}"
        )

        pair_output = pair.reset_index()
        save_table(
            pair_output,
            TABLE_DIR / f"{task['key']}_paired_annual_data.csv",
        )

    # Use one seeded random-number generator, retaining the original task order.
    rng = np.random.default_rng(RANDOM_SEED)

    monte_carlo_summary_rows = []
    integrated_summary_rows = []

    for task in PAIR_DEFINITIONS:
        key = task["key"]
        pair = paired_datasets[key]
        lead_years = task["lead_years"]

        print("\n" + "#" * 72)
        print(f"ROBUSTNESS ANALYSES: {task['label']}")
        print("#" * 72)

        # ---------------------------------------------------------------------
        # A. Leave-one-decade-out and split-period analyses
        # ---------------------------------------------------------------------
        split_df, decade_df = analyze_lodo(pair, task)

        save_table(
            split_df,
            TABLE_DIR / f"{key}_split_period_results.csv",
        )
        save_table(
            decade_df,
            TABLE_DIR / f"{key}_leave_one_decade_out_results.csv",
        )

        lodo_fig = plot_lodo(
            split_df,
            decade_df,
            task,
            FIGURE_DIR / f"{key}_LODO_split_period",
        )

        # ---------------------------------------------------------------------
        # B. Leave-one-year-out analysis
        # ---------------------------------------------------------------------
        loyo_all, loyo_top10, r_full_loyo, p_full_loyo = analyze_loyo(
            pair, task
        )

        save_table(
            loyo_all,
            TABLE_DIR / f"{key}_leave_one_year_out_all_results.csv",
        )
        save_table(
            loyo_top10,
            TABLE_DIR / f"{key}_leave_one_year_out_top10_results.csv",
        )

        loyo_fig = plot_loyo(
            loyo_all,
            r_full_loyo,
            task,
            FIGURE_DIR / f"{key}_LOYO",
        )

        # ---------------------------------------------------------------------
        # C. AR(1) red-noise Monte Carlo significance test
        # ---------------------------------------------------------------------
        mc_result, simulated_correlations = monte_carlo_ar1_test(
            pair, rng
        )

        mc_result.update({
            "relationship": task["label"],
            "x_index": task["x_name"],
            "y_index": task["y_name"],
            "x_start_year": int(pair["x_year"].iloc[0]),
            "x_end_year": int(pair["x_year"].iloc[-1]),
            "y_start_year": int(pair["y_year"].iloc[0]),
            "y_end_year": int(pair["y_year"].iloc[-1]),
            "lead_years": lead_years,
        })
        monte_carlo_summary_rows.append(mc_result)

        save_table(
            pd.DataFrame({
                "simulation_id": np.arange(1, N_SIMULATIONS + 1),
                "null_correlation": simulated_correlations,
            }),
            TABLE_DIR / f"{key}_AR1_Monte_Carlo_null_correlations.csv",
        )

        mc_fig = plot_monte_carlo_null(
            simulated_correlations,
            mc_result["r_observed"],
            mc_result["p_monte_carlo_two_sided"],
            task,
            FIGURE_DIR / f"{key}_AR1_Monte_Carlo_null_distribution",
        )

        # ---------------------------------------------------------------------
        # D. Print pair-specific summary and collect integrated summary
        # ---------------------------------------------------------------------
        loyo_valid = loyo_all["r"].dropna()
        decade_valid = decade_df.iloc[1:]["r"].dropna()

        full_r = mc_result["r_observed"]
        full_p = mc_result["p_pearson_two_sided"]

        print("\nPAIRWISE SUMMARY")
        print(f"Full-period Pearson r: {full_r:.4f}")
        print(f"Conventional two-sided Pearson p: {full_p:.6f}")
        print(
            "AR(1) coefficients: "
            f"{task['x_name']} = {mc_result['phi_x']:.3f}; "
            f"{task['y_name']} = {mc_result['phi_y']:.3f}"
        )
        print(
            "Two-sided AR(1) Monte Carlo p: "
            f"{mc_result['p_monte_carlo_two_sided']:.6f} "
            f"({mc_result['n_extreme_two_sided']}/{N_SIMULATIONS} "
            "surrogates at least as extreme)"
        )

        integrated_summary_rows.append({
            "relationship": task["label"],
            "n_pairs": len(pair),
            "x_start_year": int(pair["x_year"].iloc[0]),
            "x_end_year": int(pair["x_year"].iloc[-1]),
            "y_start_year": int(pair["y_year"].iloc[0]),
            "y_end_year": int(pair["y_year"].iloc[-1]),
            "lead_years": lead_years,
            "full_period_r": full_r,
            "full_period_pearson_p_two_sided": full_p,
            "LOYO_r_min": (
                float(loyo_valid.min()) if not loyo_valid.empty else np.nan
            ),
            "LOYO_r_max": (
                float(loyo_valid.max()) if not loyo_valid.empty else np.nan
            ),
            "LOYO_max_abs_delta_r": (
                float(loyo_all["abs_delta_r"].max())
                if loyo_all["abs_delta_r"].notna().any()
                else np.nan
            ),
            "LODO_number_of_decades_removed": len(decade_df) - 1,
            "LODO_r_min": (
                float(decade_valid.min()) if not decade_valid.empty else np.nan
            ),
            "LODO_r_max": (
                float(decade_valid.max()) if not decade_valid.empty else np.nan
            ),
            "AR1_phi_x": mc_result["phi_x"],
            "AR1_phi_y": mc_result["phi_y"],
            "AR1_Monte_Carlo_p_two_sided": (
                mc_result["p_monte_carlo_two_sided"]
            ),
            "AR1_Monte_Carlo_SE": mc_result["monte_carlo_se"],
        })

        if not SHOW_FIGURES:
            plt.close(lodo_fig)
            plt.close(loyo_fig)
            plt.close(mc_fig)

    # Save combined summaries for all three pairwise relationships.
    mc_summary = pd.DataFrame(monte_carlo_summary_rows)
    save_table(
        mc_summary,
        TABLE_DIR / "AR1_Monte_Carlo_summary_all_relationships.csv",
    )

    integrated_summary = pd.DataFrame(integrated_summary_rows)
    save_table(
        integrated_summary,
        TABLE_DIR / "integrated_robustness_summary_all_relationships.csv",
    )

    print("\n" + "=" * 72)
    print("ANALYSIS COMPLETED")
    print("=" * 72)
    print(f"Tables: {TABLE_DIR}")
    print(f"Figures: {FIGURE_DIR}")
    print(
        "Pearson p values and Fisher-z confidence intervals are conventional "
        "and are not adjusted for temporal autocorrelation."
    )
    print(
        "The AR(1) Monte Carlo test uses independent Gaussian AR(1) "
        "surrogates and a two-sided empirical p value."
    )
    print(
        "No multiple-testing correction is applied across relationships, "
        "years, or decade-exclusion analyses."
    )

    if SHOW_FIGURES:
        plt.show()


if __name__ == "__main__":
    main()
