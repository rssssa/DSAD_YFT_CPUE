# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Annual time-series comparison and Pearson correlation analysis.

Input data:
    A CSV file containing annual observations for two time series.
    The file must include:
        - a year column;
        - a column for the first time series;
        - a column for the second time series.
    Each row should represent one year.

Output:
    A dual-axis time-series figure saved in PDF and PNG formats.

Dependencies: pathlib, numpy, pandas, matplotlib, scipy.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, AutoMinorLocator
from scipy.stats import pearsonr


# =============================================================================
# 1. USER SETTINGS
# =============================================================================

# Project directory (the directory containing this script).
PROJECT_DIR = Path(__file__).resolve().parent

# Input CSV containing annual observations for the two time series.
# Replace the generic filename if your input file has a different name.
DATA_DIR = PROJECT_DIR / "data"
CSV_FILE = DATA_DIR / "annual_series.csv"
CSV_ENCODING = "utf-8"

# Column names in the input CSV.
YEAR_COLUMN = "year"
SERIES_A_COLUMN = "series_a"
SERIES_B_COLUMN = "series_b"

LABEL_A = "Series A"
LABEL_B = "Series B"

COLOR_A = "black"
COLOR_B = "firebrick"

# Set to None for automatic y-axis limits.
YLIM_A = None
YLIM_B = None

MAJOR_YEAR_INTERVAL = 10
MINOR_YEAR_INTERVAL = 2

# Directory for generated figures.
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_STEM = "series_correlation"

FIGSIZE = (6, 4)
FIG_DPI = 300


# =============================================================================
# 2. READ DATA
# =============================================================================

data = pd.read_csv(CSV_FILE, encoding=CSV_ENCODING)

columns = [YEAR_COLUMN, SERIES_A_COLUMN, SERIES_B_COLUMN]
data = data[columns].apply(pd.to_numeric, errors="raise")
data = data.sort_values(YEAR_COLUMN)

years = data[YEAR_COLUMN].to_numpy(dtype=float)
series_a = data[SERIES_A_COLUMN].to_numpy(dtype=float)
series_b = data[SERIES_B_COLUMN].to_numpy(dtype=float)


# =============================================================================
# 3. PEARSON CORRELATION
# =============================================================================

valid = np.isfinite(series_a) & np.isfinite(series_b)
n = valid.sum()

if n >= 3:
    r, p = pearsonr(series_a[valid], series_b[valid])
    print(f"N = {n}, Pearson r = {r:.3f}, p = {p:.3e}")
else:
    print("Insufficient paired observations for Pearson correlation.")


# =============================================================================
# 4. FIGURE
# =============================================================================

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

fig, ax1 = plt.subplots(figsize=FIGSIZE, dpi=FIG_DPI)

# Series A: left y axis.
line_a, = ax1.plot(
    years, series_a,
    color=COLOR_A,
    linewidth=1.5,
    label=LABEL_A,
)

ax1.set_xlim(years.min(), years.max())
ax1.set_xlabel("Year", fontsize=12)
ax1.set_ylabel(LABEL_A, fontsize=12, color=COLOR_A)

ax1.xaxis.set_major_locator(MultipleLocator(MAJOR_YEAR_INTERVAL))
ax1.xaxis.set_minor_locator(MultipleLocator(MINOR_YEAR_INTERVAL))
ax1.yaxis.set_minor_locator(AutoMinorLocator(2))

ax1.tick_params(
    axis="x", which="major",
    direction="in", width=0.8, length=5,
    bottom=True, top=False, labeltop=False,
)
ax1.tick_params(
    axis="x", which="minor",
    direction="in", width=0.8, length=3,
    bottom=True, top=False,
)
ax1.tick_params(
    axis="y", which="major",
    direction="in", width=0.8, length=5,
    colors=COLOR_A,
)
ax1.tick_params(
    axis="y", which="minor",
    direction="in", width=0.8, length=3,
    colors=COLOR_A,
)

if YLIM_A is not None:
    ax1.set_ylim(*YLIM_A)

ax1.axhline(
    0,
    color="dimgrey",
    linestyle="--",
    linewidth=0.8,
    zorder=0,
)

# Series B: right y axis.
ax2 = ax1.twinx()

line_b, = ax2.plot(
    years, series_b,
    color=COLOR_B,
    linewidth=1.5,
    label=LABEL_B,
)

ax2.set_ylabel(LABEL_B, fontsize=12, color=COLOR_B)
ax2.spines["right"].set_color(COLOR_B)
ax2.yaxis.set_minor_locator(AutoMinorLocator(2))

ax2.tick_params(
    axis="y", which="major",
    direction="in", width=0.8, length=5,
    colors=COLOR_B,
)
ax2.tick_params(
    axis="y", which="minor",
    direction="in", width=0.8, length=3,
    colors=COLOR_B,
)
ax2.tick_params(
    axis="x", which="both",
    bottom=False, top=False,
    labelbottom=False, labeltop=False,
)

if YLIM_B is not None:
    ax2.set_ylim(*YLIM_B)

ax1.legend(
    handles=[line_a, line_b],
    loc="upper right",
    frameon=False,
    fontsize=10,
)

fig.tight_layout()


# =============================================================================
# 5. SAVE FIGURE
# =============================================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for suffix in (".pdf", ".png"):
    fig.savefig(
        OUTPUT_DIR / f"{OUTPUT_STEM}{suffix}",
        bbox_inches="tight",
        dpi=FIG_DPI,
    )

plt.show()
