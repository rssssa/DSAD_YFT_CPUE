# -*- coding: utf-8 -*-
"""
CEE reproducibility code: 11-year moving-window correlations among DSAD,
SWID, and yellowfin tuna (YFT) CPUE.

The analysis evaluates three pre-specified annual relationships:
1. DSADI(t-1) versus YFT CPUE(t);
2. DSADI(t) versus SWIDI(t);
3. SWIDI(t-1) versus YFT CPUE(t).

Input annual index values are used as supplied. No detrending, filtering,
or standardization is applied by this script. Calendar-year alignment is
controlled explicitly through the offsets defined in the USER SETTINGS.

For each pair, the script calculates full-period and 11-year moving-window
Pearson correlations, conventional two-sided Pearson p values, and
approximate Fisher-z confidence intervals. The p values and confidence
intervals are not adjusted for temporal autocorrelation. Adjacent moving
windows overlap and therefore are not statistically independent.
"""

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy import stats


# =============================================================================
# 1. USER SETTINGS
# =============================================================================

# Project directory is the directory containing this script.
PROJECT_DIR = Path(__file__).resolve().parent

# Input file. Supported formats: CSV, XLSX, XLS.
DATA_FILE = PROJECT_DIR / "data" / "annual_climate_fishery_indices.csv"

# CSV encoding. Change to "gbk" if the input CSV uses GBK encoding.
CSV_ENCODING = "utf-8-sig"

# Column names in the input table.
YEAR_COLUMN = "year"
DSAD_COLUMN = "DSADI"
SWID_COLUMN = "SWIDI"
YFT_COLUMN = "YFT_CPUE"

# Actual observation year = the value in YEAR_COLUMN + the corresponding offset.
#
# These defaults retain the temporal alignment specified in the supplied
# original script:
#   DSADI actual year = year - 1
#   SWIDI actual year = year - 1
#   YFT CPUE actual year = year
#
# IMPORTANT: Verify SWIDI_YEAR_OFFSET against the construction of your
# SWIDI time series. Set it to 0 if each SWIDI value represents the year
# recorded in the YEAR_COLUMN. Do not shift an index a second time if it
# has already been temporally aligned in the input file.
DSAD_YEAR_OFFSET = -1
SWID_YEAR_OFFSET = -1
YFT_YEAR_OFFSET = 0

# Moving-window and confidence-interval settings.
WINDOW_LENGTH = 11
CONFIDENCE_LEVEL = 0.95
SIGNIFICANCE_LEVEL = 0.05

# Output settings.
OUTPUT_DIR = PROJECT_DIR / "results" / "rolling_correlations"
OUTPUT_FORMATS = ("pdf", "png", "tif")
FIGURE_DPI = 300
TIFF_DPI = 600
SHOW_FIGURES = False

# Figure style.
FIGURE_SIZE = (7.2, 4.2)
FONT_FAMILY = "Arial"


# =============================================================================
# 2. PAIR DEFINITIONS
# =============================================================================

# lead_years is the number of years by which x leads y.
# Pairing is performed using:
#     x_actual_year + lead_years = y_actual_year
#
# The plotted window centre is expressed in the actual year of the response
# variable (y). For the concurrent DSAD-SWID relationship, it is the SWID year.
PAIR_DEFINITIONS = [
    {
        "key": "DSAD_YFT",
        "x_column": DSAD_COLUMN,
        "y_column": YFT_COLUMN,
        "x_offset": DSAD_YEAR_OFFSET,
        "y_offset": YFT_YEAR_OFFSET,
        "lead_years": 1,
        "title": "DSADI(t-1) vs YFT CPUE(t)",
        "x_label": "DSADI",
        "y_label": "YFT CPUE",
        "file_stem": "DSADI_lag1_YFT_CPUE",
    },
    {
        "key": "DSAD_SWID",
        "x_column": DSAD_COLUMN,
        "y_column": SWID_COLUMN,
        "x_offset": DSAD_YEAR_OFFSET,
        "y_offset": SWID_YEAR_OFFSET,
        "lead_years": 0,
        "title": "DSADI(t) vs SWIDI(t)",
        "x_label": "DSADI",
        "y_label": "SWIDI",
        "file_stem": "DSADI_SWIDI_concurrent",
    },
    {
        "key": "SWID_YFT",
        "x_column": SWID_COLUMN,
        "y_column": YFT_COLUMN,
        "x_offset": SWID_YEAR_OFFSET,
        "y_offset": YFT_YEAR_OFFSET,
        "lead_years": 1,
        "title": "SWIDI(t-1) vs YFT CPUE(t)",
        "x_label": "SWIDI",
        "y_label": "YFT CPUE",
        "file_stem": "SWIDI_lag1_YFT_CPUE",
    },
]


# =============================================================================
# 3. INPUT VALIDATION AND DATA READING
# =============================================================================

def read_annual_indices(file_path: Path) -> pd.DataFrame:
    """Read annual indices and validate the year coordinate and columns."""
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Input data file not found: {file_path}\n"
            "Update DATA_FILE in the USER SETTINGS section."
        )

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        data = pd.read_csv(file_path, encoding=CSV_ENCODING)
    elif suffix in (".xlsx", ".xls"):
        data = pd.read_excel(file_path)
    else:
        raise ValueError("DATA_FILE must be a CSV, XLSX, or XLS file.")

    required_columns = [
        YEAR_COLUMN, DSAD_COLUMN, SWID_COLUMN, YFT_COLUMN
    ]
    missing_columns = [
        column for column in required_columns if column not in data.columns
    ]
    if missing_columns:
        raise KeyError(
            f"Missing required columns: {missing_columns}\n"
            f"Available columns: {list(data.columns)}"
        )

    data = data[required_columns].copy()

    for column in required_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.replace([np.inf, -np.inf], np.nan)

    if data.empty:
        raise ValueError("The input file contains no data rows.")

    if data[YEAR_COLUMN].isna().any():
        bad_rows = data.index[data[YEAR_COLUMN].isna()].tolist()
        raise ValueError(
            f"The year column contains missing or non-numeric values "
            f"at row indices: {bad_rows}"
        )

    if not np.all(data[YEAR_COLUMN] % 1 == 0):
        raise ValueError("The year column must contain integer years.")

    data[YEAR_COLUMN] = data[YEAR_COLUMN].astype(int)
    data = data.sort_values(YEAR_COLUMN).reset_index(drop=True)

    if data[YEAR_COLUMN].duplicated().any():
        duplicated_years = data.loc[
            data[YEAR_COLUMN].duplicated(keep=False), YEAR_COLUMN
        ].tolist()
        raise ValueError(f"Duplicate years detected: {duplicated_years}")

    if len(data) > 1:
        year_differences = np.diff(data[YEAR_COLUMN].to_numpy())
        if not np.all(year_differences == 1):
            raise ValueError(
                "The input year sequence is not continuous. "
                "Check for missing or duplicated annual records."
            )

    return data


# =============================================================================
# 4. TEMPORAL ALIGNMENT
# =============================================================================

def build_paired_series(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    x_offset: int,
    y_offset: int,
    lead_years: int,
) -> pd.DataFrame:
    """
    Match x and y by their actual calendar years.

    The x observation is paired with the y observation when:
        (input year for x + x_offset + lead_years)
        == (input year for y + y_offset)

    Missing pairs are removed. The remaining paired target years must be
    consecutive because each moving window is defined over consecutive years.
    """
    for name, value in (
        ("x_offset", x_offset),
        ("y_offset", y_offset),
        ("lead_years", lead_years),
    ):
        if not isinstance(value, (int, np.integer)):
            raise TypeError(f"{name} must be an integer.")

    x_data = pd.DataFrame({
        "target_year": data[YEAR_COLUMN] + x_offset + lead_years,
        "x_year": data[YEAR_COLUMN] + x_offset,
        "x": data[x_column],
    })

    y_data = pd.DataFrame({
        "target_year": data[YEAR_COLUMN] + y_offset,
        "y_year": data[YEAR_COLUMN] + y_offset,
        "y": data[y_column],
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

    if paired.empty:
        raise ValueError(
            f"No valid paired observations for {x_column} and {y_column}. "
            "Check the year offsets and input data."
        )

    if len(paired) > 1:
        target_year_differences = np.diff(
            paired["target_year"].to_numpy()
        )
        if not np.all(target_year_differences == 1):
            raise ValueError(
                f"Valid paired years for {x_column} and {y_column} "
                "are not consecutive. The script requires 11 consecutive "
                "annual pairs for each moving window. Check missing values "
                "or revise the input data."
            )

    return paired


# =============================================================================
# 5. PEARSON CORRELATION AND FISHER-Z CONFIDENCE INTERVALS
# =============================================================================

def calculate_pearson_correlation(
    x: np.ndarray,
    y: np.ndarray,
) -> Tuple[float, float]:
    """
    Calculate Pearson's r and its conventional two-sided p value.

    The p value is the standard Pearson test and is not adjusted for
    serial autocorrelation.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.size != y.size:
        raise ValueError("The paired series must have the same length.")

    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]

    if x.size < 3:
        return np.nan, np.nan

    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan

    result = stats.pearsonr(x, y, alternative="two-sided")
    return float(result.statistic), float(result.pvalue)


def fisher_z_confidence_interval(
    r_value: float,
    sample_size: int,
    confidence_level: float,
) -> Tuple[float, float]:
    """Calculate the approximate Fisher-z confidence interval for Pearson's r."""
    if (
        not np.isfinite(r_value)
        or abs(r_value) >= 1
        or sample_size <= 3
    ):
        return np.nan, np.nan

    z_critical = stats.norm.ppf(
        1.0 - (1.0 - confidence_level) / 2.0
    )
    z_value = np.arctanh(r_value)
    standard_error = 1.0 / np.sqrt(sample_size - 3)

    lower = np.tanh(z_value - z_critical * standard_error)
    upper = np.tanh(z_value + z_critical * standard_error)

    return float(lower), float(upper)


def calculate_rolling_correlations(
    paired: pd.DataFrame,
    window_length: int,
    confidence_level: float,
) -> Tuple[pd.DataFrame, float, float]:
    """
    Calculate full-period and moving-window Pearson correlations.

    Each window contains exactly window_length consecutive annual pairs.
    The p values are conventional two-sided Pearson p values. Confidence
    intervals are approximate Fisher-z intervals.
    """
    if not isinstance(window_length, (int, np.integer)):
        raise TypeError("WINDOW_LENGTH must be an integer.")

    if window_length < 4:
        raise ValueError(
            "WINDOW_LENGTH must be at least 4 for Fisher-z intervals."
        )

    if not 0 < confidence_level < 1:
        raise ValueError("CONFIDENCE_LEVEL must be between 0 and 1.")

    if len(paired) < window_length:
        raise ValueError(
            f"Only {len(paired)} paired observations are available; "
            f"at least {window_length} are required."
        )

    x_all = paired["x"].to_numpy(dtype=float)
    y_all = paired["y"].to_numpy(dtype=float)

    full_r, full_p = calculate_pearson_correlation(x_all, y_all)

    if not np.isfinite(full_r):
        raise ValueError(
            "The full-period correlation is undefined. "
            "Check whether either series is constant."
        )

    records = []

    for start_index in range(len(paired) - window_length + 1):
        segment = paired.iloc[
            start_index:start_index + window_length
        ]

        x_window = segment["x"].to_numpy(dtype=float)
        y_window = segment["y"].to_numpy(dtype=float)

        r_value, p_value = calculate_pearson_correlation(
            x_window, y_window
        )

        ci_lower, ci_upper = fisher_z_confidence_interval(
            r_value,
            window_length,
            confidence_level,
        )

        records.append({
            "window_start_target_year": int(
                segment["target_year"].iloc[0]
            ),
            "window_end_target_year": int(
                segment["target_year"].iloc[-1]
            ),
            "window_center_target_year": float(
                (
                    segment["target_year"].iloc[0]
                    + segment["target_year"].iloc[-1]
                ) / 2.0
            ),
            "window_start_x_year": int(segment["x_year"].iloc[0]),
            "window_end_x_year": int(segment["x_year"].iloc[-1]),
            "window_start_y_year": int(segment["y_year"].iloc[0]),
            "window_end_y_year": int(segment["y_year"].iloc[-1]),
            "n": int(window_length),
            "pearson_r": r_value,
            "two_sided_p": p_value,
            "ci_lower": ci_lower,
            "ci_upper": ci_upper,
            "significant_at_alpha": (
                bool(p_value < SIGNIFICANCE_LEVEL)
                if np.isfinite(p_value)
                else False
            ),
        })

    results = pd.DataFrame.from_records(records)

    return results, full_r, full_p


# =============================================================================
# 6. FIGURE GENERATION
# =============================================================================

def configure_matplotlib() -> None:
    """Set publication-oriented figure defaults."""
    plt.rcParams.update({
        "font.family": FONT_FAMILY,
        "font.size": 8,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })


def plot_rolling_correlations(
    results: pd.DataFrame,
    full_period_r: float,
    full_period_p: float,
    title: str,
    file_stem: str,
) -> None:
    """Plot the moving-window correlation series and two-sided threshold."""
    configure_matplotlib()

    center_year = results[
        "window_center_target_year"
    ].to_numpy(dtype=float)
    rolling_r = results["pearson_r"].to_numpy(dtype=float)

    valid = np.isfinite(rolling_r)
    if not valid.any():
        raise ValueError(
            f"No valid moving-window correlations are available for {title}."
        )

    degrees_of_freedom = WINDOW_LENGTH - 2
    t_critical = stats.t.ppf(
        1.0 - SIGNIFICANCE_LEVEL / 2.0,
        df=degrees_of_freedom,
    )
    r_critical = np.sqrt(
        t_critical**2 / (t_critical**2 + degrees_of_freedom)
    )

    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)

    ax.plot(
        center_year,
        rolling_r,
        color="#808080",
        linewidth=1.35,
        marker="o",
        markersize=3.0,
        markerfacecolor="#000000",
        markeredgecolor="#000000",
        markeredgewidth=0.6,
        zorder=3,
        label=f"{WINDOW_LENGTH}-year moving correlation",
    )

    ax.axhline(
        0,
        color="#777777",
        linestyle="--",
        linewidth=0.75,
        zorder=0,
    )

    ax.axhline(
        full_period_r,
        color="#555555",
        linestyle=(0, (3, 2)),
        linewidth=1.0,
        zorder=2,
        label=(
            f"Full-period correlation "
            f"(r = {full_period_r:.2f}, p = {full_period_p:.3g})"
        ),
    )

    # Show both positive and negative critical values for the two-sided test.
    ax.axhline(
        r_critical,
        color="#153B72",
        linestyle=":",
        linewidth=1.1,
        zorder=2,
        label=(
            f"Two-sided p = {SIGNIFICANCE_LEVEL:g} "
            f"(r = ±{r_critical:.3f})"
        ),
    )
    ax.axhline(
        -r_critical,
        color="#153B72",
        linestyle=":",
        linewidth=1.1,
        zorder=2,
    )

    ax.set_title(title, pad=8)
    ax.set_xlabel(
        "Centre year of the moving window (response-year scale)",
        labelpad=5,
    )
    ax.set_ylabel("Pearson correlation coefficient (r)", labelpad=5)

    ax.set_xlim(
        np.nanmin(center_year) - 0.8,
        np.nanmax(center_year) + 0.8,
    )

    # Use data-adaptive limits while retaining both two-sided critical values.
    r_values_for_limits = np.concatenate([
        rolling_r[valid],
        np.asarray([full_period_r, -r_critical, r_critical], dtype=float),
    ])
    r_min = float(np.nanmin(r_values_for_limits))
    r_max = float(np.nanmax(r_values_for_limits))
    y_padding = max(0.06, 0.08 * (r_max - r_min))
    ax.set_ylim(
        max(-1.05, r_min - y_padding),
        min(1.05, r_max + y_padding),
    )

    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.xaxis.set_minor_locator(MultipleLocator(1))

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=3.0,
        width=0.8,
        pad=3,
    )
    ax.tick_params(
        axis="x",
        which="minor",
        length=1.8,
        width=0.6,
    )

    ax.grid(
        axis="y",
        linestyle=":",
        linewidth=0.5,
        color="#B8B8B8",
        alpha=0.45,
    )
    ax.set_axisbelow(True)
    ax.legend(
        frameon=False,
        loc="best",
        handlelength=2.0,
        handletextpad=0.6,
    )

    fig.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for file_format in OUTPUT_FORMATS:
        output_path = OUTPUT_DIR / f"{file_stem}.{file_format}"
        dpi = TIFF_DPI if file_format.lower() in ("tif", "tiff") else FIGURE_DPI

        fig.savefig(
            output_path,
            dpi=dpi,
            bbox_inches="tight",
            format=file_format,
        )
        print(f"Figure saved: {output_path}")

    if SHOW_FIGURES:
        plt.show()

    plt.close(fig)


# =============================================================================
# 7. SUMMARY STATISTICS
# =============================================================================

def summarize_pair(
    pair_definition: dict,
    paired: pd.DataFrame,
    results: pd.DataFrame,
    full_r: float,
    full_p: float,
) -> dict:
    """Create a compact summary row for one pairwise relationship."""
    rolling_r = results["pearson_r"].dropna()

    if rolling_r.empty:
        r_min = r_max = r_mean = np.nan
        n_positive = n_negative = n_zero = 0
    else:
        r_min = float(rolling_r.min())
        r_max = float(rolling_r.max())
        r_mean = float(rolling_r.mean())
        n_positive = int((rolling_r > 0).sum())
        n_negative = int((rolling_r < 0).sum())
        n_zero = int((rolling_r == 0).sum())

    return {
        "relationship": pair_definition["key"],
        "predictor": pair_definition["x_column"],
        "response": pair_definition["y_column"],
        "predictor_lead_years": pair_definition["lead_years"],
        "predictor_year_offset": pair_definition["x_offset"],
        "response_year_offset": pair_definition["y_offset"],
        "paired_start_year": int(paired["target_year"].iloc[0]),
        "paired_end_year": int(paired["target_year"].iloc[-1]),
        "n_full_period": int(len(paired)),
        "full_period_r": full_r,
        "full_period_two_sided_p": full_p,
        "n_rolling_windows": int(len(results)),
        "n_valid_rolling_windows": int(rolling_r.size),
        "rolling_r_min": r_min,
        "rolling_r_max": r_max,
        "rolling_r_mean": r_mean,
        "n_positive_windows": n_positive,
        "n_negative_windows": n_negative,
        "n_zero_windows": n_zero,
        "window_length_years": WINDOW_LENGTH,
        "confidence_level": CONFIDENCE_LEVEL,
        "significance_level": SIGNIFICANCE_LEVEL,
    }


# =============================================================================
# 8. MAIN ANALYSIS
# =============================================================================

def main() -> None:
    """Run the three pre-specified pairwise moving-correlation analyses."""
    if not 0 < CONFIDENCE_LEVEL < 1:
        raise ValueError("CONFIDENCE_LEVEL must be between 0 and 1.")

    if not 0 < SIGNIFICANCE_LEVEL < 1:
        raise ValueError("SIGNIFICANCE_LEVEL must be between 0 and 1.")

    if WINDOW_LENGTH < 4:
        raise ValueError(
            "WINDOW_LENGTH must be at least 4 for Fisher-z confidence intervals."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = read_annual_indices(DATA_FILE)

    print("=" * 72)
    print("11-year moving-window correlations among DSAD, SWID, and YFT CPUE")
    print("=" * 72)
    print(f"Input file: {DATA_FILE}")
    print(
        f"Input year range: {data[YEAR_COLUMN].min()}–"
        f"{data[YEAR_COLUMN].max()}"
    )
    print("Missing values by variable:")
    print(data.isna().sum().to_string())
    print(
        "Actual-year offsets: "
        f"DSADI={DSAD_YEAR_OFFSET:+d}, "
        f"SWIDI={SWID_YEAR_OFFSET:+d}, "
        f"YFT_CPUE={YFT_YEAR_OFFSET:+d}"
    )
    print(
        "Statistical inference: conventional two-sided Pearson tests; "
        "no temporal-autocorrelation adjustment."
    )

    summary_rows = []

    for pair in PAIR_DEFINITIONS:
        print("\n" + "=" * 72)
        print(pair["title"])
        print("=" * 72)

        paired = build_paired_series(
            data=data,
            x_column=pair["x_column"],
            y_column=pair["y_column"],
            x_offset=pair["x_offset"],
            y_offset=pair["y_offset"],
            lead_years=pair["lead_years"],
        )

        print(
            f"{pair['x_column']} actual years: "
            f"{paired['x_year'].iloc[0]}–{paired['x_year'].iloc[-1]}"
        )
        print(
            f"{pair['y_column']} actual years: "
            f"{paired['y_year'].iloc[0]}–{paired['y_year'].iloc[-1]}"
        )
        print(f"Number of paired annual observations: {len(paired)}")

        results, full_r, full_p = calculate_rolling_correlations(
            paired=paired,
            window_length=WINDOW_LENGTH,
            confidence_level=CONFIDENCE_LEVEL,
        )

        print(
            f"Full-period Pearson correlation: r={full_r:.4f}; "
            f"two-sided p={full_p:.6g}"
        )
        print(
            f"Number of moving windows: {len(results)}; "
            f"windows with p < {SIGNIFICANCE_LEVEL:g}: "
            f"{int((results['two_sided_p'] < SIGNIFICANCE_LEVEL).sum())}"
        )

        output_stem = (
            f"{pair['file_stem']}_{WINDOW_LENGTH}yr_rolling_correlation"
        )

        # Save paired observations to document the exact temporal alignment.
        paired_output = OUTPUT_DIR / f"{output_stem}_paired_data.csv"
        paired.to_csv(
            paired_output,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"Paired data saved: {paired_output}")

        # Save all moving-window statistics.
        result_output = OUTPUT_DIR / f"{output_stem}_statistics.csv"
        results.to_csv(
            result_output,
            index=False,
            encoding="utf-8-sig",
        )
        print(f"Rolling statistics saved: {result_output}")

        plot_rolling_correlations(
            results=results,
            full_period_r=full_r,
            full_period_p=full_p,
            title=pair["title"],
            file_stem=output_stem,
        )

        summary_rows.append(
            summarize_pair(
                pair_definition=pair,
                paired=paired,
                results=results,
                full_r=full_r,
                full_p=full_p,
            )
        )

        valid_rolling_r = results["pearson_r"].dropna()
        if not valid_rolling_r.empty:
            print(
                f"Rolling-r range: {valid_rolling_r.min():.4f} "
                f"to {valid_rolling_r.max():.4f}"
            )
            print(
                f"Positive windows: {(valid_rolling_r > 0).sum()}; "
                f"negative windows: {(valid_rolling_r < 0).sum()}"
            )

    summary = pd.DataFrame(summary_rows)
    summary_path = OUTPUT_DIR / "pairwise_rolling_correlation_summary.csv"
    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 72)
    print("Analysis completed.")
    print(f"Summary table: {summary_path}")
    print(f"All outputs: {OUTPUT_DIR}")
    print(
        "Note: moving windows overlap. Their correlation estimates and "
        "window-specific p values are not independent."
    )
    print(
        "Note: Pearson p values and Fisher-z confidence intervals are "
        "not adjusted for temporal autocorrelation or multiple testing."
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
