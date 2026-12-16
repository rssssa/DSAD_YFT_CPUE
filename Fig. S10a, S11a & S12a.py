"""31-year moving-window correlation analysis
================================================

Configurable Pearson correlation analysis using a 31-year moving window.

Default relationships:
    1. DSADI(t-1) versus YFT CPUE(t)
    2. DSADI(t) versus SWIDI(t)
    3. SWIDI(t-1) versus YFT CPUE(t)

The supplied time series are used directly, without additional detrending,
standardization or low-pass filtering. P-values and Fisher z confidence
intervals are not adjusted for temporal autocorrelation. Overlapping
moving windows are not statistically independent.

Input: CSV or Excel file with one annual observation per row.
Dependencies: numpy, pandas, scipy, matplotlib, openpyxl (Excel input).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import MultipleLocator
from scipy import stats


# ============================================================
# 1. User settings
# ============================================================

INPUT_FILE = Path("input_data.csv")
OUTPUT_DIR = Path("moving_window_results")
CSV_OUTPUT_DIR = OUTPUT_DIR / "tables"
FIGURE_OUTPUT_DIR = OUTPUT_DIR / "figures"

# Map canonical variable names to column names in the input file.
COLUMN_MAP = {
    "year": "year",
    "DSADI": "DSADI",
    "SWIDI": "SWIDI",
    "YFT_CPUE": "YFT_CPUE",
}

WINDOWS = [31]
CONFIDENCE_LEVEL = 0.95

# Actual year = source year + the corresponding offset.
YEAR_OFFSETS = {
    "DSADI": -1,
    "SWIDI": -1,
    "YFT_CPUE": 0,
}

# lead_years=1 pairs x(t-1) with y(t); lead_years=0 pairs x(t) with y(t).
RELATIONSHIPS = [
    {
        "x_col": "DSADI",
        "y_col": "YFT_CPUE",
        "lead_years": 1,
        "title": "DSADI(t-1) vs YFT CPUE(t)",
        "target_name": "CPUE target",
        "stem": "DSAD_lag1_YFT_CPUE",
    },
    {
        "x_col": "DSADI",
        "y_col": "SWIDI",
        "lead_years": 0,
        "title": "DSADI(t) vs SWIDI(t)",
        "target_name": "SWIDI",
        "stem": "DSAD_SWID_contemporaneous",
    },
    {
        "x_col": "SWIDI",
        "y_col": "YFT_CPUE",
        "lead_years": 1,
        "title": "SWIDI(t-1) vs YFT CPUE(t)",
        "target_name": "CPUE target",
        "stem": "SWID_lag1_YFT_CPUE",
    },
]

OUTPUT_FORMATS = ("png", "pdf", "tif")
SHOW_FIGURES = True
FIGURE_DPI = 500
FONT_FAMILY = "Times New Roman"

LINE_COLOR = "#808080"
MARKER_COLOR = "#000000"
FULL_CORR_COLOR = "#555555"
SIGNIFICANCE_COLOR = "#153B72"


# ============================================================
# 2. Read and validate input data
# ============================================================

def read_index_data(path, column_map):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f'Input file not found:\n{path}'
        )

    if path.suffix.lower() in ('.xlsx', '.xls'):

        data = pd.read_excel(path)

    elif path.suffix.lower() == '.csv':

        try:
            data = pd.read_csv(
                path,
                encoding='utf-8-sig',
            )

        except UnicodeDecodeError:
            data = pd.read_csv(
                path,
                encoding='gb18030',
            )

    else:
        raise ValueError(
            'Input must be an Excel or CSV file.'
        )

    data.columns = data.columns.astype(str).str.strip()

    required_source_cols = list(column_map.values())
    missing_cols = [
        col for col in required_source_cols
        if col not in data.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing input columns: {missing_cols}\\n"
            f"Available columns: {data.columns.tolist()}"
        )

    reverse_map = {
        source: canonical
        for canonical, source in column_map.items()
    }
    data = data[required_source_cols].rename(columns=reverse_map).copy()
    required_cols = list(column_map.keys())

    for col in required_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if data.empty:
        raise ValueError('The input dataset is empty.')

    if data['year'].isna().any():
        raise ValueError(
            'The year column contains missing or invalid values.'
        )

    if not np.all(data['year'] % 1 == 0):
        raise ValueError(
            'The year column contains non-integer values.'
        )

    data['year'] = data['year'].astype(int)

    data = (
        data.sort_values('year')
        .reset_index(drop=True)
    )

    if data['year'].duplicated().any():

        duplicates = data.loc[
            data['year'].duplicated(keep=False),
            'year',
        ].tolist()

        raise ValueError(
            f'Duplicate years: {duplicates}'
        )

    if (
        len(data) > 1
        and not np.all(np.diff(data['year']) == 1)
    ):
        raise ValueError(
            'The original annual record is not consecutive.'
        )

    return data


# ============================================================
# 3. Align paired series by their actual years
# ============================================================

def build_pairs(
    data,
    x_col,
    y_col,
    x_offset,
    y_offset,
    lead_years,
):

    for name, value in (
        ('x_offset', x_offset),
        ('y_offset', y_offset),
        ('lead_years', lead_years),
    ):

        if not isinstance(value, (int, np.integer)):
            raise ValueError(
                f'{name} must be an integer.'
            )

    # Align x(t-lead_years) with y(t).
    x_data = pd.DataFrame({

        'target_year': (
            data['year'] + x_offset + lead_years
        ),

        'x_year': data['year'] + x_offset,

        'x': data[x_col],

    })

    y_data = pd.DataFrame({

        'target_year': data['year'] + y_offset,

        'y_year': data['year'] + y_offset,

        'y': data[y_col],

    })

    paired = x_data.merge(
        y_data,
        on='target_year',
        how='inner',
        validate='one_to_one',
    )

    paired = paired.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Handle missing values independently for each pair.
    paired = paired.dropna(
        subset=['x', 'y'],
    )

    paired = (
        paired.sort_values('target_year')
        .reset_index(drop=True)
    )

    if paired.empty:

        raise ValueError(
            f'No valid pairs for {x_col} and {y_col}.'
        )

    if (
        len(paired) > 1
        and not np.all(
            np.diff(paired['target_year']) == 1
        )
    ):

        raise ValueError(
            f'Valid paired years for {x_col} and '
            f'{y_col} are not consecutive.\n'
            'Please check internal missing values.'
        )

    return paired


# ============================================================
# 4. Pearson correlation and significance threshold
# ============================================================

def pearson_or_nan(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) < 3:
        return np.nan, np.nan

    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan

    # Two-sided Pearson correlation test.
    r, p = stats.pearsonr(x, y)

    return float(r), float(p)


def critical_correlation(window, confidence_level):

    df = window - 2

    t_critical = stats.t.ppf(
        (1 + confidence_level) / 2,
        df,
    )

    r_critical = (
        t_critical
        / np.sqrt(t_critical**2 + df)
    )

    return float(r_critical)


# ============================================================
# 5. Moving-window correlation analysis
# ============================================================

def rolling_correlations(
    paired,
    x_col,
    y_col,
    window,
    confidence_level,
):

    if (
        not isinstance(window, (int, np.integer))
        or window < 4
    ):
        raise ValueError(
            'Window length must be an integer >= 4.'
        )

    if not 0 < confidence_level < 1:
        raise ValueError(
            'Confidence level must be between 0 and 1.'
        )

    if len(paired) < window:
        raise ValueError(
            f'{x_col} and {y_col}: '
            f'N = {len(paired)}, '
            f'smaller than the {window}-year window.'
        )

    x = paired['x'].to_numpy(dtype=float)
    y = paired['y'].to_numpy(dtype=float)

    # Full-period correlation.
    r_full, p_full = pearson_or_nan(x, y)

    if not np.isfinite(r_full):
        raise ValueError(
            f'Invalid full-period correlation: '
            f'{x_col} and {y_col}.'
        )

    # Fisher z critical value.
    z_crit = stats.norm.ppf(
        1 - (1 - confidence_level) / 2
    )

    ci_tag = f'CI{confidence_level * 100:g}'

    alpha = 1 - confidence_level

    r_critical = critical_correlation(
        window,
        confidence_level,
    )

    results = []

    # Move the window forward by one year at each step.
    for i in range(len(paired) - window + 1):

        segment = paired.iloc[i:i + window]

        x_segment = x[i:i + window]
        y_segment = y[i:i + window]

        r, p = pearson_or_nan(
            x_segment,
            y_segment,
        )

        ci_low = np.nan
        ci_high = np.nan

        # Fisher z-transformed confidence intervals.
        if np.isfinite(r) and abs(r) < 1:

            z = np.arctanh(r)

            se = 1.0 / np.sqrt(window - 3)

            ci_low = np.tanh(
                z - z_crit * se
            )

            ci_high = np.tanh(
                z + z_crit * se
            )

        start_year = int(
            segment['target_year'].iloc[0]
        )

        end_year = int(
            segment['target_year'].iloc[-1]
        )

        results.append({

            'window_length': window,

            'start_year': start_year,

            'end_year': end_year,

            f'start_year_{x_col}': int(
                segment['x_year'].iloc[0]
            ),

            f'end_year_{x_col}': int(
                segment['x_year'].iloc[-1]
            ),

            f'start_year_{y_col}': int(
                segment['y_year'].iloc[0]
            ),

            f'end_year_{y_col}': int(
                segment['y_year'].iloc[-1]
            ),

            'center_year': (
                start_year + end_year
            ) / 2,

            'n': window,

            'r': r,

            'p': p,

            f'{ci_tag}_low': ci_low,

            f'{ci_tag}_high': ci_high,

            'r_critical': r_critical,

            'significant': (
                bool(p < alpha)
                if np.isfinite(p)
                else np.nan
            ),

        })

    return (
        pd.DataFrame(results),
        r_full,
        p_full,
    )


# ============================================================
# 6. Plot moving-window correlations
# ============================================================

def plot_correlations(
    result_df,
    r_full,
    title,
    target_name,
    stem,
    output_dir,
    window,
    confidence_level,
):

    plt.rcParams.update({

        'font.family': FONT_FAMILY,

        'font.size': 8,

        'axes.labelsize': 10,

        'axes.titlesize': 10,

        'xtick.labelsize': 9,

        'ytick.labelsize': 9,

        'legend.fontsize': 8,

        'axes.linewidth': 0.8,

        'xtick.major.width': 0.8,

        'ytick.major.width': 0.8,

        'xtick.direction': 'out',

        'ytick.direction': 'out',

        'pdf.fonttype': 42,

        'ps.fonttype': 42,

        'axes.unicode_minus': False,

    })

    xx = result_df['center_year'].to_numpy(
        dtype=float
    )

    rr = result_df['r'].to_numpy(
        dtype=float
    )

    valid = np.isfinite(rr)

    if not valid.any():

        raise ValueError(
            'All moving-window correlations are invalid.'
        )

    alpha = 1 - confidence_level

    r_critical = critical_correlation(
        window,
        confidence_level,
    )

    fig, ax = plt.subplots(
        figsize=(7.2, 4.2),
        dpi=300,
    )

    # Moving correlations: gray line and black markers.
    ax.plot(

        xx,
        rr,

        color=LINE_COLOR,

        linewidth=1.5,

        marker='o',

        markersize=3.2,

        markerfacecolor=MARKER_COLOR,

        markeredgecolor=MARKER_COLOR,

        markeredgewidth=0.8,

        zorder=3,

        label=f'{window}-year moving correlation',

    )

    # Zero-correlation reference line.
    ax.axhline(

        0,

        color='#777777',

        linestyle='--',

        linewidth=0.8,

        zorder=0,

    )

    # Full-period correlation.
    ax.axhline(

        r_full,

        color=FULL_CORR_COLOR,

        linestyle=(0, (3, 2)),

        linewidth=1.1,

        zorder=2,

        label=(
            f'Full-period correlation '
            f'(r = {r_full:.2f})'
        ),

    )

    # Positive significance threshold.
    ax.axhline(

        r_critical,

        color=SIGNIFICANCE_COLOR,

        linestyle='--',

        linewidth=1.2,

        zorder=2,

        label=(
            f'Two-sided p = {alpha:.3g} '
            f'(|r| = {r_critical:.3f})'
        ),

    )

    # Add the negative significance threshold
    # if negative correlations reach that level.
    if min(rr[valid].min(), r_full) <= -r_critical:

        ax.axhline(

            -r_critical,

            color=SIGNIFICANCE_COLOR,

            linestyle='--',

            linewidth=1.2,

            zorder=2,

        )

    ax.set_title(

        f'{title}\n'
        f'{window}-year moving window',

        pad=8,

    )

    ax.set_xlabel(

        f'Center year of moving window '
        f'({target_name} years)',

        labelpad=5,

    )

    ax.set_ylabel(

        'Pearson correlation coefficient (r)',

        labelpad=5,

    )

    ax.set_xlim(

        xx.min() - 0.8,

        xx.max() + 0.8,

    )

    ax.xaxis.set_major_locator(
        MultipleLocator(5)
    )

    ax.xaxis.set_minor_locator(
        MultipleLocator(1)
    )

    # Adaptive y-axis limits.
    r_min = min(
        float(rr[valid].min()),
        r_full,
    )

    r_max = max(
        float(rr[valid].max()),
        r_full,
        r_critical,
    )

    lower = (
        0
        if r_min >= 0
        else max(-1, r_min - 0.08)
    )

    upper = min(

        1,

        max(0, r_max)
        + max(abs(r_max) * 0.08, 0.03),

    )

    ax.set_ylim(lower, upper)

    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)

    ax.tick_params(

        axis='both',

        which='major',

        direction='out',

        length=3.5,

        width=0.8,

        pad=3,

    )

    ax.tick_params(

        axis='x',

        which='minor',

        length=1.8,

        width=0.6,

    )

    ax.grid(

        axis='y',

        linestyle=':',

        linewidth=0.5,

        color='#B8B8B8',

        alpha=0.45,

    )

    ax.set_axisbelow(True)

    ax.legend(

        frameon=False,

        loc='best',

        handlelength=2.0,

        handletextpad=0.6,

    )

    fig.tight_layout()

    # Save figures.
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for fmt in OUTPUT_FORMATS:

        out_path = (
            output_dir / f'{stem}.{fmt}'
        )

        fig.savefig(

            out_path,

            dpi=(
                600
                if fmt in ('tif', 'tiff')
                else FIGURE_DPI
            ),

            bbox_inches='tight',

            facecolor='white',

        )

        print(f'Figure saved: {out_path}')

    return fig


# ============================================================
# 7. Summarize moving-window results
# ============================================================

def summarize_results(
    result_df,
    relationship,
    window,
    r_full,
    p_full,
    n_total,
    confidence_level,
):

    valid_df = result_df.dropna(
        subset=['r', 'p']
    )

    valid_r = valid_df['r']

    n_windows = len(result_df)

    n_valid = len(valid_df)

    n_positive = int(
        (valid_r > 0).sum()
    )

    n_negative = int(
        (valid_r < 0).sum()
    )

    n_zero = int(
        (valid_r == 0).sum()
    )

    alpha = 1 - confidence_level

    # Significant positive correlations.
    n_sig_positive = int(

        (
            (valid_df['r'] > 0)
            & (valid_df['p'] < alpha)
        ).sum()

    )

    # Significant negative correlations.
    n_sig_negative = int(

        (
            (valid_df['r'] < 0)
            & (valid_df['p'] < alpha)
        ).sum()

    )

    n_significant = (
        n_sig_positive + n_sig_negative
    )

    def percentage(n):

        return (
            100 * n / n_valid
            if n_valid > 0
            else np.nan
        )

    return {

        'Relationship': relationship,

        'Window_length': window,

        'Full_period_N': n_total,

        'Full_period_r': r_full,

        'Full_period_p': p_full,

        'Total_windows': n_windows,

        'Valid_windows': n_valid,

        'Invalid_windows': n_windows - n_valid,

        'First_center_year': (
            result_df['center_year'].min()
        ),

        'Last_center_year': (
            result_df['center_year'].max()
        ),

        'Mean_r': valid_r.mean(),

        'Median_r': valid_r.median(),

        'Std_r': valid_r.std(ddof=1),

        'Min_r': valid_r.min(),

        'Max_r': valid_r.max(),

        'Positive_windows': n_positive,

        'Positive_percent': percentage(
            n_positive
        ),

        'Negative_windows': n_negative,

        'Negative_percent': percentage(
            n_negative
        ),

        'Zero_windows': n_zero,

        'Significant_windows': n_significant,

        'Significant_percent': percentage(
            n_significant
        ),

        'Significant_positive_windows': (
            n_sig_positive
        ),

        'Significant_positive_percent': (
            percentage(n_sig_positive)
        ),

        'Significant_negative_windows': (
            n_sig_negative
        ),

        'Significant_negative_percent': (
            percentage(n_sig_negative)
        ),

        'Critical_r': critical_correlation(
            window,
            confidence_level,
        ),

    }


# ============================================================
# 8. Build relationship definitions from user settings
# ============================================================

def build_tasks():
    tasks = []
    for relationship in RELATIONSHIPS:
        x_col = relationship["x_col"]
        y_col = relationship["y_col"]

        for col in (x_col, y_col):
            if col not in COLUMN_MAP or col not in YEAR_OFFSETS:
                raise ValueError(
                    f"{col!r} must be defined in COLUMN_MAP and YEAR_OFFSETS."
                )

        task = dict(relationship)
        task["x_offset"] = YEAR_OFFSETS[x_col]
        task["y_offset"] = YEAR_OFFSETS[y_col]
        tasks.append(task)

    return tasks


# ============================================================
# 9. Main analysis
# ============================================================

def main():

    CSV_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not WINDOWS or any(
        not isinstance(window, (int, np.integer)) or window < 4
        for window in WINDOWS
    ):
        raise ValueError("WINDOWS must contain integers >= 4.")

    if not 0 < CONFIDENCE_LEVEL < 1:
        raise ValueError("CONFIDENCE_LEVEL must be between 0 and 1.")

    required_canonical = {"year", "DSADI", "SWIDI", "YFT_CPUE"}
    if set(COLUMN_MAP) != required_canonical:
        raise ValueError(
            "COLUMN_MAP must define exactly these canonical keys: "
            f"{sorted(required_canonical)}"
        )

    if len(set(COLUMN_MAP.values())) != len(COLUMN_MAP):
        raise ValueError("COLUMN_MAP source column names must be unique.")

    data = read_index_data(INPUT_FILE, COLUMN_MAP)
    tasks = build_tasks()

    print('\n' + '=' * 80)

    print(
        'MOVING-WINDOW CORRELATION '
        'SENSITIVITY ANALYSIS'
    )

    print('=' * 80)

    print(
        f'Input year range: '
        f'{data["year"].min()}-'
        f'{data["year"].max()}'
    )

    print(f'Input sample size: {len(data)}')

    print(f'Window lengths: {WINDOWS}')

    print(
        f'Confidence level: '
        f'{CONFIDENCE_LEVEL * 100:.0f}%'
    )

    print('\nMissing values:')

    print(data.isna().sum())

    print('\nActual-year alignment:')

    for variable, offset in YEAR_OFFSETS.items():
        print(f'{variable} actual year = source year {offset:+d}')

    summary_records = []

    # Analyze each relationship independently.
    for task in tasks:

        print('\n' + '=' * 80)

        print(task['title'])

        print('=' * 80)

        # Construct paired series only once
        # for each relationship.
        paired = build_pairs(

            data=data,

            x_col=task['x_col'],

            y_col=task['y_col'],

            x_offset=task['x_offset'],

            y_offset=task['y_offset'],

            lead_years=task['lead_years'],

        )

        print(

            f"{task['x_col']} actual years: "

            f"{paired['x_year'].iloc[0]}-"

            f"{paired['x_year'].iloc[-1]}"

        )

        print(

            f"{task['y_col']} actual years: "

            f"{paired['y_year'].iloc[0]}-"

            f"{paired['y_year'].iloc[-1]}"

        )

        print(
            f'Valid paired observations: '
            f'{len(paired)}'
        )

        # Repeat the same analysis using
        # Analyze the configured moving-window length(s).
        for window in WINDOWS:

            print('\n' + '-' * 80)

            print(
                f'{window}-YEAR MOVING WINDOW'
            )

            print('-' * 80)

            if len(paired) < window:

                print(

                    f'Skipped: only {len(paired)} '

                    f'valid observations for '

                    f'the {window}-year window.'

                )

                continue

            result_df, r_full, p_full = (
                rolling_correlations(

                    paired=paired,

                    x_col=task['x_col'],

                    y_col=task['y_col'],

                    window=window,

                    confidence_level=CONFIDENCE_LEVEL,

                )
            )

            print(

                f'Full-period Pearson r = '

                f'{r_full:.4f}'

            )

            print(

                f'Full-period two-sided p = '

                f'{p_full:.6f}'

            )

            print(

                result_df.round(4).to_string(
                    index=False
                )

            )

            # Independent filenames for each window.
            stem = (

                f"{task['stem']}_"

                f"{window}yr_rolling_corr"

            )

            out_csv = (

                CSV_OUTPUT_DIR / f'{stem}.csv'

            )

            result_df.to_csv(

                out_csv,

                index=False,

                encoding='utf-8-sig',

            )

            print(f'CSV saved: {out_csv}')

            # Create and save figure.
            if result_df['r'].notna().any():

                fig = plot_correlations(

                    result_df=result_df,

                    r_full=r_full,

                    title=task['title'],

                    target_name=task['target_name'],

                    stem=stem,

                    output_dir=FIGURE_OUTPUT_DIR,

                    window=window,

                    confidence_level=CONFIDENCE_LEVEL,

                )

                if not SHOW_FIGURES:

                    plt.close(fig)

            else:

                print(
                    'Figure skipped: all windows are invalid.'
                )

            # Summarize sensitivity-analysis results.
            summary = summarize_results(

                result_df=result_df,

                relationship=task['title'],

                window=window,

                r_full=r_full,

                p_full=p_full,

                n_total=len(paired),

                confidence_level=CONFIDENCE_LEVEL,

            )

            summary_records.append(summary)

            print('\nWindow statistics:')

            print(

                f"Total windows: "

                f"{summary['Total_windows']}"

            )

            print(

                f"Valid windows: "

                f"{summary['Valid_windows']}"

            )

            print(

                f"Mean r: "

                f"{summary['Mean_r']:.4f}"

            )

            print(

                f"Correlation range: "

                f"{summary['Min_r']:.4f} to "

                f"{summary['Max_r']:.4f}"

            )

            print(

                f"Positive windows: "

                f"{summary['Positive_windows']}/"

                f"{summary['Valid_windows']} "

                f"({summary['Positive_percent']:.1f}%)"

            )

            print(

                f"Significant positive windows: "

                f"{summary['Significant_positive_windows']}/"

                f"{summary['Valid_windows']} "

                f"({summary['Significant_positive_percent']:.1f}%)"

            )

            print(

                f"Significant negative windows: "

                f"{summary['Significant_negative_windows']}/"

                f"{summary['Valid_windows']} "

                f"({summary['Significant_negative_percent']:.1f}%)"

            )

            print(

                f"Critical |r|: "

                f"{summary['Critical_r']:.4f}"

            )

    # ========================================================
    # 10. Export the sensitivity-analysis summary
    # ========================================================

    if not summary_records:

        raise ValueError(
            'No valid sensitivity-analysis results.'
        )

    summary_df = pd.DataFrame(
        summary_records
    )

    window_tag = "_".join(str(window) for window in WINDOWS)
    summary_file = (
        CSV_OUTPUT_DIR
        / f"moving_correlation_sensitivity_{window_tag}yr.csv"
    )

    summary_df.to_csv(

        summary_file,

        index=False,

        encoding='utf-8-sig',

        float_format='%.6f',

    )

    # Concise table for console display.
    display_columns = [

        'Relationship',

        'Window_length',

        'Valid_windows',

        'Full_period_r',

        'Mean_r',

        'Min_r',

        'Max_r',

        'Positive_windows',

        'Positive_percent',

        'Significant_positive_windows',

        'Significant_positive_percent',

        'Critical_r',

    ]

    print('\n' + '=' * 120)

    print(
        'SUMMARY OF WINDOW-LENGTH SENSITIVITY ANALYSIS'
    )

    print('=' * 120)

    with pd.option_context(

        'display.max_rows', None,

        'display.max_columns', None,

        'display.width', 240,

    ):

        print(

            summary_df[display_columns]
            .round(4)
            .to_string(index=False)

        )

    print('\n' + '=' * 80)

    print(
        f'Summary table saved:\n{summary_file}'
    )

    print(

        '\nStatistical note:\n'

        'Pearson p-values are based on conventional '

        'two-sided tests.\n'

        'Confidence intervals are based on the Fisher '

        'z transformation.\n'

        'Neither is adjusted for temporal '

        'autocorrelation.\n'

        'Overlapping moving windows are not '

        'statistically independent.'

    )

    print('\nAnalysis completed.')

    if SHOW_FIGURES:

        plt.show()

    return summary_df


# ============================================================
# 11. Run
# ============================================================

if __name__ == '__main__':

    SUMMARY = main()
    main()
