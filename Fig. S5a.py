# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Longitude–lag regression of sea-level pressure (SLP) onto an annual
climate index.

Input data
----------
1. Monthly SLP data in NetCDF format.
   Required data variable:
       - msl (or the variable name specified by SLP_VARIABLE)
   Required coordinates/dimensions:
       - monthly time coordinate;
       - latitude and longitude coordinates.
   Accepted coordinate aliases include:
       - valid_time for time;
       - latitude for lat;
       - longitude for lon.
   The monthly record must cover the full preprocessing period specified
   below (January 1969–December 2021 under the default settings), with
   exactly one record per calendar month. The SLP values should be in Pa
   or hPa, as specified by SLP_DIVISOR.

2. Annual climate-index data in CSV format.
   Required columns:
       - year: calendar year used to label the index reference period;
       - SWIDI: annual climate-index value (or the column specified by
         INDEX_COLUMN).
   The index must contain the reference years specified by START_YEAR and
   END_YEAR. The supplied index values are used directly, without additional
   detrending, shifting, or standardization.

Temporal alignment
------------------
The DSAD reference window is January(Y)–December(Y), and the SWID reference
window is April(Y)–March(Y+1). For each SWIDI reference year, the SLP response
is calculated as a 12-month mean beginning at the SWID-window start and
shifted by the specified lag (0–9 months). At lag 9, the SLP response window
is January(Y+1)–December(Y+1).

Processing and analysis
-----------------------
Monthly SLP values are linearly detrended at each grid point over the
preprocessing period. The detrended monthly values are averaged over
12-month response windows, followed by an equal-weight latitude average
over the specified latitude band. The resulting longitude–lag SLP fields
are regressed onto the supplied annual SWIDI values at each longitude and
lag.

Grid-point regression uses ordinary least-squares linear regression.
The reported p values are based on the ordinary two-sided Student's t test
provided by scipy.stats.linregress. No temporal-autocorrelation adjustment
or multiple-testing correction is applied.

Outputs
-------
- NetCDF file containing the longitude–lag regression slope, correlation
  coefficient, and p-value fields.
- NetCDF file containing the processed SLP response windows.
- CSV file documenting the temporal alignment for each reference year and lag.
- Longitude–lag regression figure in PDF and PNG formats.

Dependencies
------------
Python 3.9 or later; numpy, pandas, xarray, matplotlib, scipy, and cartopy.
The input NetCDF file must have a time coordinate that can be interpreted
by pandas.DatetimeIndex.

Run instructions
----------------
Place the input NetCDF and CSV files in the project data directory, check
the USER SETTINGS section, and run this script from Python or Spyder.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator
from cartopy.mpl.ticker import LongitudeFormatter
from scipy.stats import linregress

# =============================================================================
# 1. USER SETTINGS
# =============================================================================

# Resolve all input and output paths relative to the directory containing
# this script, so the project can be moved without editing absolute paths.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# Input 1: monthly sea-level pressure (SLP) data in NetCDF format.
# The file should contain the monthly SLP field and time/latitude/longitude
# coordinates covering the full preprocessing period.
SLP_FILE = DATA_DIR / "monthly_field.nc"

# Input 2: annual climate-index data in CSV format.
# The CSV must contain the calendar-year column and the annual index column.
INDEX_FILE = DATA_DIR / "annual_index.csv"

# Output directory for regression fields, response windows, alignment
# metadata, and publication figures.
OUTPUT_DIR = PROJECT_DIR / "output" / "longitude_lag_regression"

# Input variable and column names.
SLP_VARIABLE = "msl"
YEAR_COLUMN = "year"
INDEX_COLUMN = "SWIDI"
CSV_ENCODING = "utf-8"

# Annual SWIDI reference years, labelled Y.
START_YEAR = 1969
END_YEAR = 2020

SWID_ANCHOR_MONTH = 4
LAGS = np.arange(0, 10)
WINDOW_MONTHS = 12

# Monthly SLP detrending period; this includes the final response months
# required by the longest lag.
PREPROCESS_START_YEAR = 1969
PREPROCESS_END_YEAR = 2021

LAT_RANGE = (-34.0, -24.0)
LON_RANGE = (40.0, 180.0)
GRID_STEP = 2.0

# Conversion factor: use 100 for SLP in Pa, or 1 if already in hPa.
SLP_DIVISOR = 100.0

# Select additional NetCDF dimensions explicitly when present; dimensions
# not listed here are squeezed if they are singleton dimensions.
EXTRA_SELECTION = {"expver": 1}

LEVELS = np.linspace(-0.29, 0.29, 59)
FIG_DPI = 300

COLORS = [
    "#1b0736", "#2b0e57", "#3c207e", "#4d39a3",
    "#5f6ac0", "#94b8d1", "#ffffff", "#ffe6b2",
    "#ffc36a", "#ff8b2e", "#ff4b10", "#d71f00",
    "#8b0a00",
]


# =============================================================================
# 2. FUNCTIONS
# =============================================================================

def detrend_1d(values):
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    result = np.full(values.shape, np.nan)

    if valid.sum() >= 3:
        time = np.arange(values.size, dtype=float)
        fit = np.polyfit(time[valid], values[valid], 1)
        result[valid] = values[valid] - np.polyval(fit, time[valid])

    return result


def regress_1d(index, field):
    valid = np.isfinite(index) & np.isfinite(field)

    if valid.sum() < 3:
        return np.nan, np.nan, np.nan

    x, y = index[valid], field[valid]

    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan, np.nan, np.nan

    fit = linregress(x, y)
    return fit.slope, fit.rvalue, fit.pvalue


# =============================================================================
# 3. READ MONTHLY SLP
# =============================================================================

years = np.arange(START_YEAR, END_YEAR + 1)

target_lat = np.arange(
    LAT_RANGE[0], LAT_RANGE[1] + 1e-8, GRID_STEP
)
target_lon = np.arange(
    LON_RANGE[0], LON_RANGE[1] + 1e-8, GRID_STEP
)

expected_months = pd.period_range(
    f"{PREPROCESS_START_YEAR}-01",
    f"{PREPROCESS_END_YEAR}-12",
    freq="M",
)

with xr.open_dataset(SLP_FILE) as ds:
    slp = ds[SLP_VARIABLE]

    aliases = {
        "valid_time": "time",
        "latitude": "lat",
        "longitude": "lon",
    }
    slp = slp.rename({
        old: new for old, new in aliases.items()
        if old in slp.dims and new not in slp.dims
    })

    for dim, value in EXTRA_SELECTION.items():
        if dim in slp.dims:
            slp = slp.sel({dim: value})

    for dim in tuple(slp.dims):
        if dim not in ("time", "lat", "lon"):
            slp = slp.squeeze(dim, drop=True)

    slp = slp.assign_coords(lon=slp.lon % 360)
    slp = slp.sortby("lon").sortby("lat").sortby("time")
    slp = slp.sel(
        time=slice(
            f"{PREPROCESS_START_YEAR}-01-01",
            f"{PREPROCESS_END_YEAR}-12-31",
        )
    )

    actual_months = pd.DatetimeIndex(slp.time.values).to_period("M")
    if not actual_months.equals(expected_months):
        raise ValueError("SLP must contain one record per required month.")

    # Interpolate using actual coordinates instead of resizing arrays.
    slp = slp.interp(
        lat=target_lat,
        lon=target_lon,
    ).load()

slp = slp.assign_coords(time=expected_months.to_timestamp())
slp = slp / SLP_DIVISOR

# Retain the original monthly linear-detrending approach.
slp = xr.apply_ufunc(
    detrend_1d,
    slp,
    input_core_dims=[["time"]],
    output_core_dims=[["time"]],
    vectorize=True,
    output_dtypes=[float],
).transpose("time", "lat", "lon")


# =============================================================================
# 4. CALCULATE RESPONSE WINDOWS
# =============================================================================

responses = []
alignment = []

for lag in LAGS:
    annual = []

    for year in years:
        swid_start = pd.Period(
            f"{year}-{SWID_ANCHOR_MONTH:02d}",
            freq="M",
        )
        response_start = swid_start + int(lag)

        months = pd.period_range(
            response_start,
            periods=WINDOW_MONTHS,
            freq="M",
        )
        window = slp.sel(time=months.to_timestamp())

        # Require all 12 monthly observations at each grid point.
        mean = window.mean("time", skipna=True).where(
            window.count("time") == WINDOW_MONTHS
        )

        # Equal-weight average across all selected latitudes.
        mean = mean.mean("lat", skipna=False)
        annual.append(mean.expand_dims(year=[year]))

        alignment.append({
            "SWIDI_year": year,
            "lag_months": lag,
            "SWID_window_start": str(swid_start),
            "SWID_window_end": str(swid_start + WINDOW_MONTHS - 1),
            "SLP_window_start": str(months[0]),
            "SLP_window_end": str(months[-1]),
        })

    responses.append(
        xr.concat(annual, dim="year").expand_dims(lag=[lag])
    )

response = xr.concat(responses, dim="lag")
response = response.transpose("year", "lag", "lon").rename("slp")

response.attrs.update({
    "units": "hPa",
    "preprocessing": (
        "Monthly linear detrend; complete 12-month mean; "
        "equal-weight latitude mean"
    ),
    "latitude_range": "34S–24S",
})
response["year"].attrs["long_name"] = "SWIDI reference year"
response["lag"].attrs.update({
    "units": "months",
    "long_name": "SLP window displacement relative to the SWID window",
})


# =============================================================================
# 5. REGRESSION ONTO SWIDI
# =============================================================================

table = pd.read_csv(INDEX_FILE, encoding=CSV_ENCODING)

index_values = pd.to_numeric(
    table.set_index(YEAR_COLUMN)[INDEX_COLUMN],
    errors="raise",
).reindex(years).to_numpy(dtype=float)

# Use the supplied SWIDI without additional detrending or standardization.
index = xr.DataArray(
    index_values,
    dims="year",
    coords={"year": years},
    name="SWIDI",
)

slope, correlation, p = xr.apply_ufunc(
    regress_1d,
    index,
    response,
    input_core_dims=[["year"], ["year"]],
    output_core_dims=[[], [], []],
    vectorize=True,
    output_dtypes=[float, float, float],
)

result = xr.Dataset({
    "slope": slope.transpose("lag", "lon"),
    "r": correlation.transpose("lag", "lon"),
    "p": p.transpose("lag", "lon"),
})

result["slope"].attrs["units"] = "hPa per input SWIDI unit"
result["lag"].attrs.update({
    "units": "months",
    "long_name": "SLP window displacement relative to the SWID window",
})
result["p"].attrs["method"] = (
    "Ordinary two-sided OLS t test; "
    "no autocorrelation or multiple-testing adjustment"
)


# =============================================================================
# 6. LONGITUDE–LAG FIGURE
# =============================================================================

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 11,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

cmap = LinearSegmentedColormap.from_list(
    "SLP_diverging", COLORS
)

fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=FIG_DPI)

filled = ax.contourf(
    result.lon,
    result.lag,
    result.slope,
    levels=LEVELS,
    cmap=cmap,
    extend="both",
)

ax.set_xlim(*LON_RANGE)
ax.set_ylim(LAGS.min(), LAGS.max())
ax.set_xticks(np.arange(40, 181, 20))
ax.set_yticks(LAGS)

ax.xaxis.set_major_formatter(LongitudeFormatter())
ax.xaxis.set_minor_locator(MultipleLocator(10))

ax.tick_params(
    axis="both", which="major",
    direction="in", length=5,
)
ax.tick_params(
    axis="x", which="minor",
    direction="in", length=3,
)

ax.set_xlabel("Longitude", fontsize=12)
ax.set_ylabel("Lag relative to SWID (months)", fontsize=12)

ax.set_title(
    "12-month mean SLP regression onto SWIDI (34°S–24°S)",
    loc="left",
    fontsize=11,
)

cb = fig.colorbar(
    filled,
    ax=ax,
    orientation="horizontal",
    pad=0.16,
    fraction=0.06,
    aspect=35,
)
cb.set_label("SLP regression (hPa per SWIDI unit)")

fig.tight_layout()


# =============================================================================
# 7. SAVE OUTPUTS
# =============================================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

result.to_netcdf(
    OUTPUT_DIR / "SWIDI_SLP_longitude_lag_regression.nc"
)
response.to_netcdf(
    OUTPUT_DIR / "SLP_response_windows.nc"
)
pd.DataFrame(alignment).to_csv(
    OUTPUT_DIR / "time_alignment.csv",
    index=False,
)

for suffix in (".pdf", ".png"):
    fig.savefig(
        OUTPUT_DIR / f"SWIDI_SLP_longitude_lag{suffix}",
        dpi=FIG_DPI,
        bbox_inches="tight",
    )

plt.show()
