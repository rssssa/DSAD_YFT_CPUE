# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""
SWIDI-leading ocean–atmosphere regression analysis.

Purpose
-------
Quantify the grid-point linear response of tropical Pacific SST, sea-level
pressure (SLP), 10-m winds, and the 20-degC isotherm depth (D20) to the
standardized SWIDI index at a configurable lead/response window.

Default temporal design
-----------------------
SWIDI reference year Y: April(Y)–March(Y+1) index convention.
Predictor: detrended and standardized annual SWIDI for 1969–2020.
Response: 12-month environmental mean beginning 9 months after April(Y),
          i.e. January(Y+1)–December(Y+1) under the default settings.

Preprocessing
-------------
1. Select the exact monthly coverage required by all response windows.
2. Remove the calendar-month climatology from each monthly grid-point series.
3. Average the monthly anomalies over the configured response window.
4. Linearly detrend each annual response-grid-point series.
5. Linearly detrend and standardize SWIDI (sample standard deviation).

Regression and inference
------------------------
OLS slope and Pearson r are calculated at each grid point. Pointwise
significance is evaluated using a two-sided Student's t approximation with
df = N_eff - 2. N_eff is estimated using the weighted sum of the full set of
lagged predictor–response autocorrelation products. P values are pointwise;
no multiple-testing correction is applied unless FDR is explicitly enabled.

D20
---
D20 is calculated from monthly EN4 temperature profiles using linear
interpolation between adjacent depth levels at the first downward crossing
of the configured isotherm. Depth units and temperature units are checked.

Reproducibility outputs
-----------------------
The script saves time alignment, annual response fields, regression fields,
a regression summary, analysis metadata, and PDF/PNG figures.

Important
---------
Check all input paths, variable names, units, EN4 depth metadata, and the
scientific definition of the SWIDI reference year before running. This script
preserves the stated analysis design; it does not by itself establish causal
mechanisms or guarantee journal acceptance.
"""
from pathlib import Path
import json
import platform
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import scipy
from scipy.stats import t as student_t
import matplotlib
import matplotlib.pyplot as plt
import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter

# =============================================================================
# 1. USER SETTINGS — EDIT THIS SECTION FOR YOUR DATA AND STUDY DESIGN
# =============================================================================

# Resolve paths relative to this script, not the current working directory.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# Predictor index.
INDEX_NAME = "SWIDI"
SWIDI_CSV = DATA_DIR / "indices" / "climate_indices.csv"
SWIDI_COLUMN = "SWIDI"
SWIDI_YEAR_COLUMN = "year"
CSV_ENCODING = "utf-8"

# ERA5 monthly mean sea-level pressure and 10-m winds.
ERA5_FILE = DATA_DIR / "era5" / "monthly_slp_wind10.nc"
ERA5_VARIABLES = {
    "slp": "msl",
    "u10": "u10",
    "v10": "v10",
}

# Monthly ERSST files.
SST_DIR = DATA_DIR / "sst"
SST_GLOB = "ersst.v5.*.nc"
SST_VARIABLE = "sst"

# Monthly EN4 temperature profiles used to derive D20.
EN4_DIR = DATA_DIR / "en4"
EN4_GLOB = "**/*.nc"
EN4_VARIABLE = "temperature"
PROCESS_D20 = True

# Set an override only when file metadata are absent or incorrect.
# Accepted temperature units: K / kelvin or degC / Celsius.
SST_UNITS_OVERRIDE = None
EN4_UNITS_OVERRIDE = None

# Analysis period and temporal alignment.
START_YEAR = 1969
END_YEAR = 2020
SWID_ANCHOR_MONTH = 4
LAG_MONTHS = 9
WINDOW_MONTHS = 12

# Analysis and plotting domain: (west, east, south, north), longitude in 0–360°E.
MAP_EXTENT = (140, 275, -20, 20)
DATA_EXTENT = (140, 275, -20, 20)

# D20 definition.
ISOTHERM_TEMPERATURE = 20.0  # degC
MAX_ISOTHERM_DEPTH = 315.0   # m

# Minimum data requirements and significance settings.
MIN_VALID_MONTHS = 12
MIN_VALID_YEARS = 12
ALPHA = 0.05
TEST_ALTERNATIVE = "two-sided"  # fixed explicitly; one-sided tests are not used

# Optional Benjamini–Hochberg FDR correction, applied separately to each field.
# Keep "none" to reproduce the original pointwise p < ALPHA analysis.
MULTIPLE_TEST_CORRECTION = "none"  # options: "none", "fdr_bh"

# Output controls.
SAVE_ANNUAL_FIELDS = True
SAVE_REGRESSION_FIELDS = True
MAKE_FIGURES = True
FIG_DPI = 500

# Regression display levels (slope per one standard deviation of SWIDI).
SST_LEVELS = np.linspace(-0.4, 0.4, 21)    # degC per SWIDI SD
SLP_LEVELS = np.linspace(-2.4, 2.4, 17)    # hPa per SWIDI SD
D20_LEVELS = np.linspace(-15.0, 15.0, 21)  # m per SWIDI SD

# Wind vector display.
WIND_SPACING_DEG = 5.0
QUIVER_SCALE = 7.0
QUIVER_KEY = 0.3  # m s-1 per SWIDI SD
ONLY_SIGNIFICANT_VECTORS = False

ANALYSIS_ID = f"{INDEX_NAME}_lag{LAG_MONTHS:02d}"
OUTPUT_DIR = PROJECT_DIR / "output" / ANALYSIS_ID

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

# =============================================================================
# 2. DERIVED TIME COORDINATES
# =============================================================================

YEARS = np.arange(START_YEAR, END_YEAR + 1)

RESPONSE_START = (
    pd.Period(f"{START_YEAR}-{SWID_ANCHOR_MONTH:02d}", freq="M")
    + LAG_MONTHS
)

RESPONSE_END = (
    pd.Period(f"{END_YEAR}-{SWID_ANCHOR_MONTH:02d}", freq="M")
    + LAG_MONTHS + WINDOW_MONTHS - 1
)

EXPECTED_MONTHS = pd.period_range(
    RESPONSE_START, RESPONSE_END, freq="M"
)



def validate_config():
    """Validate settings before reading potentially large climate datasets."""
    if START_YEAR > END_YEAR:
        raise ValueError("START_YEAR must not exceed END_YEAR")
    if not 1 <= SWID_ANCHOR_MONTH <= 12:
        raise ValueError("SWID_ANCHOR_MONTH must be in 1..12")
    if LAG_MONTHS < 0:
        raise ValueError("LAG_MONTHS must be nonnegative")
    if WINDOW_MONTHS < 1:
        raise ValueError("WINDOW_MONTHS must be positive")
    if not 1 <= MIN_VALID_MONTHS <= WINDOW_MONTHS:
        raise ValueError("MIN_VALID_MONTHS must be in 1..WINDOW_MONTHS")
    if not 3 <= MIN_VALID_YEARS <= len(YEARS):
        raise ValueError("MIN_VALID_YEARS must be between 3 and the record length")
    if not 0 < ALPHA < 1:
        raise ValueError("ALPHA must be between 0 and 1")
    if TEST_ALTERNATIVE != "two-sided":
        raise ValueError("This analysis is configured for two-sided tests only")
    if MULTIPLE_TEST_CORRECTION not in {"none", "fdr_bh"}:
        raise ValueError("MULTIPLE_TEST_CORRECTION must be 'none' or 'fdr_bh'")
    if not (0 <= DATA_EXTENT[0] < DATA_EXTENT[1] < 360):
        raise ValueError("DATA_EXTENT longitudes must satisfy 0 <= west < east < 360")
    if not (-90 <= DATA_EXTENT[2] < DATA_EXTENT[3] <= 90):
        raise ValueError("DATA_EXTENT latitude bounds must satisfy -90 <= south < north <= 90")
    if not (0 <= MAP_EXTENT[0] < MAP_EXTENT[1] <= 360):
        raise ValueError("MAP_EXTENT longitudes must satisfy 0 <= west < east <= 360")
    if not (-90 <= MAP_EXTENT[2] < MAP_EXTENT[3] <= 90):
        raise ValueError("MAP_EXTENT latitude bounds must satisfy -90 <= south < north <= 90")
    if not (WIND_SPACING_DEG > 0 and FIG_DPI > 0):
        raise ValueError("WIND_SPACING_DEG and FIG_DPI must be positive")


def two_sided_p_value(statistic, degrees_of_freedom):
    """Return two-sided Student's t p values: 2 * P(T >= |t|)."""
    statistic = np.asarray(statistic, dtype=float)
    degrees_of_freedom = np.asarray(degrees_of_freedom, dtype=float)
    statistic, degrees_of_freedom = np.broadcast_arrays(statistic, degrees_of_freedom)
    p_value = np.full(statistic.shape, np.nan, dtype=float)
    valid = (degrees_of_freedom > 0) & np.isfinite(degrees_of_freedom) & ~np.isnan(statistic)
    with np.errstate(invalid="ignore"):
        p_value[valid] = 2.0 * student_t.sf(np.abs(statistic[valid]), df=degrees_of_freedom[valid])
    return np.clip(p_value, 0.0, 1.0)


def benjamini_hochberg(p_values):
    """Benjamini–Hochberg adjusted q values, preserving the input shape."""
    p_values = np.asarray(p_values, dtype=float)
    q_values = np.full(p_values.shape, np.nan, dtype=float)
    valid = np.isfinite(p_values)
    p = p_values[valid]
    if p.size == 0:
        return q_values
    order = np.argsort(p)
    ranked = p[order]
    m = ranked.size
    adjusted = ranked * m / np.arange(1, m + 1, dtype=float)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    q_values[valid] = restored
    return q_values


def significance_values(regression):
    """Return the p or q field used for map stippling under current settings."""
    if MULTIPLE_TEST_CORRECTION == "fdr_bh" and "q_value" in regression:
        return regression["q_value"]
    return regression["p_two_sided"]


# =============================================================================
# 3. Coordinates, units and monthly coverage
# =============================================================================

def standardize_coordinates(da, keep_depth=False):
    aliases = {
        "time": ("time", "valid_time", "date"),
        "lat": ("lat", "latitude"),
        "lon": ("lon", "longitude"),
    }
    if keep_depth:
        aliases["depth"] = ("depth", "deptht", "lev", "level")

    rename = {}
    for target, names in aliases.items():
        name = next(
            (n for n in names if n in da.coords or n in da.dims),
            None
        )
        if name is None:
            raise ValueError(f"{da.name}: missing {target} coordinate")
        if name != target:
            rename[name] = target

    da = da.rename(rename)

    if "time" not in da.coords:
        raise ValueError(f"{da.name}: a decoded monthly time coordinate is required")
    if "time" not in da.dims:
        da = da.expand_dims("time")

    required = ["time"]
    if keep_depth:
        required.append("depth")
    required += ["lat", "lon"]

    for dim in tuple(da.dims):
        if dim not in required:
            if da.sizes[dim] != 1:
                raise ValueError(
                    f"{da.name}: select extra dimension {dim!r} explicitly"
                )
            da = da.isel({dim: 0}, drop=True)

    da = da.transpose(*required)
    da = da.assign_coords(lon=da.lon % 360)
    da = da.sortby("lon").sortby("lat")

    for coord in ("lat", "lon"):
        values = da[coord].values
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError(f"Invalid rectilinear {coord} coordinate")
        if np.unique(values).size != values.size:
            raise ValueError(f"Duplicate {coord} coordinates")

    west, east, south, north = DATA_EXTENT
    if not 0 <= west < east < 360:
        raise ValueError("DATA_EXTENT must not cross 0/360 degrees")

    da = da.sel(
        lon=slice(west, east),
        lat=slice(south, north)
    )
    if da.sizes["lat"] < 2 or da.sizes["lon"] < 2:
        raise ValueError(f"{da.name}: insufficient spatial coverage")

    return da


def month_periods(da):
    return pd.DatetimeIndex(da.time.values).to_period("M")


def select_required_months(da):
    periods = month_periods(da)

    if periods.has_duplicates:
        raise ValueError(f"{da.name}: duplicate monthly records")
    if not periods.is_monotonic_increasing:
        raise ValueError(f"{da.name}: unordered monthly records")

    keep = (periods >= RESPONSE_START) & (periods <= RESPONSE_END)
    da = da.isel(time=np.flatnonzero(keep))
    periods = month_periods(da)

    missing = EXPECTED_MONTHS.difference(periods)
    if len(missing):
        raise ValueError(
            f"{da.name}: missing months: "
            f"{', '.join(map(str, missing[:12]))}"
        )
    if not periods.equals(EXPECTED_MONTHS):
        raise ValueError(f"{da.name}: unexpected monthly time axis")

    return da.assign_coords(time=periods.to_timestamp())


def temperature_celsius(da, override=None):
    units = override if override is not None else da.attrs.get("units", "")
    units = str(units).lower().replace(" ", "").replace("_", "")
    attrs = dict(da.attrs)

    if units in {"k", "kelvin", "degreekelvin", "degreeskelvin"}:
        da = da - 273.15
    elif units not in {
        "c", "°c", "degc", "celsius",
        "degreec", "degreesc", "degreecelsius", "degreescelsius"
    }:
        raise ValueError(
            f"{da.name}: unrecognized temperature units {units!r}; "
            "set the units override"
        )

    da.attrs = {**attrs, "units": "degC"}
    return da


# =============================================================================
# 4. EN4 temperature -> monthly D20
# =============================================================================

def depth_in_metres(da):
    if "depth" not in da.dims:
        raise ValueError("EN4 temperature must have a depth dimension")

    units = str(da.depth.attrs.get("units", "")).lower().strip()

    if units in {"m", "meter", "meters", "metre", "metres"}:
        factor = 1.0
    elif units in {
        "cm", "centimeter", "centimeters", "centimetre", "centimetres"
    }:
        factor = 0.01
    else:
        raise ValueError(f"Unrecognized depth units {units!r}")

    depth = da.depth.values.astype(float) * factor
    positive = str(
        da.depth.attrs.get("positive", "down")
    ).lower().strip()

    if positive == "up":
        depth = -depth
    elif positive != "down":
        raise ValueError(f"Unrecognized depth positive attribute {positive!r}")

    da = da.assign_coords(depth=depth).sortby("depth")
    depth = da.depth.values

    if (
        len(depth) < 2
        or not np.isfinite(depth).all()
        or np.any(depth < 0)
        or np.any(np.diff(depth) <= 0)
    ):
        raise ValueError(
            "Depth must contain at least two distinct nonnegative levels"
        )

    da.depth.attrs.update(units="m", positive="down")
    return da


def isotherm_depth(
    temperature, depth, threshold=20.0, max_depth=315.0
):
    """Shallowest downward crossing, using adjacent valid depth levels."""
    values = np.asarray(temperature, dtype=float)
    depth = np.asarray(depth, dtype=float)

    if (
        values.ndim != 3
        or values.shape[0] != len(depth)
        or len(depth) < 2
    ):
        raise ValueError("Expected temperature(depth, lat, lon)")

    upper, lower = values[:-1], values[1:]
    crossing = (
        np.isfinite(upper)
        & np.isfinite(lower)
        & (upper > threshold)
        & (lower <= threshold)
    )

    has_crossing = crossing.any(axis=0)
    first = crossing.argmax(axis=0)
    idx = first[None, :, :]

    t0 = np.take_along_axis(upper, idx, axis=0)[0]
    t1 = np.take_along_axis(lower, idx, axis=0)[0]
    z0 = depth[:-1][first]
    z1 = depth[1:][first]

    with np.errstate(invalid="ignore", divide="ignore"):
        estimate = z0 + (threshold - t0) * (z1 - z0) / (t1 - t0)

    valid = (
        has_crossing
        & np.isfinite(values[0])
        & (values[0] > threshold)
    )
    result = np.where(valid, estimate, np.nan)

    exact_top = np.isfinite(values[0]) & (values[0] == threshold)
    result[exact_top] = depth[0]
    result[(result < 0) | (result > max_depth)] = np.nan

    return result.astype(np.float32)


def d20_field(month):
    month = depth_in_metres(month)
    depth = month.depth.values

    
    nlevels = min(
        len(depth),
        int(np.searchsorted(
            depth, MAX_ISOTHERM_DEPTH, side="right"
        )) + 1
    )
    if nlevels < 2:
        raise ValueError("Insufficient depth levels for D20")

    month = month.isel(depth=slice(0, nlevels))
    month = temperature_celsius(
        month, EN4_UNITS_OVERRIDE
    ).transpose("depth", "lat", "lon")

    result = isotherm_depth(
        month.values,
        month.depth.values,
        threshold=ISOTHERM_TEMPERATURE,
        max_depth=MAX_ISOTHERM_DEPTH,
    )

    return xr.DataArray(
        result,
        dims=("lat", "lon"),
        coords={"lat": month.lat, "lon": month.lon},
        name="d20",
        attrs={
            "units": "m",
            "long_name": "20 degC isotherm depth derived from EN4 temperature",
        },
    )


# =============================================================================
# 5. Read monthly fields
# =============================================================================

def read_era5(name):
    if name not in ERA5_VARIABLES:
        raise KeyError(f"Unknown ERA5 field {name!r}; choose from {tuple(ERA5_VARIABLES)}")
    variable = ERA5_VARIABLES[name]
    if not ERA5_FILE.is_file():
        raise FileNotFoundError(f"ERA5 input file not found: {ERA5_FILE}")

    with xr.open_dataset(ERA5_FILE) as ds:
        da = standardize_coordinates(ds[variable])
        da = select_required_months(da).load()

    units = str(da.attrs.get("units", "")).lower().replace(" ", "")

    if name == "slp":
        if units in {"pa", "pascal", "pascals"}:
            da = da / 100.0
        elif units not in {"hpa", "mbar", "millibar", "millibars"}:
            raise ValueError(f"Unrecognized SLP units {units!r}")
        da.attrs["units"] = "hPa"
    else:
        if units not in {"m/s", "ms-1", "ms**-1", "ms^-1", "m.s-1"}:
            raise ValueError(f"Unrecognized wind units {units!r}")
        da.attrs["units"] = "m s-1"

    return da.rename(name)


def read_monthly_files(directory, pattern, variable, kind):
    if not directory.is_dir():
        raise FileNotFoundError(f"Input directory not found: {directory}")
    files = sorted(directory.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files matching {directory / pattern}")

    arrays = []
    seen = set()

    for path in files:
        with xr.open_dataset(path) as ds:
            if variable not in ds:
                raise KeyError(f"{variable!r} not found in {path}")

            da = standardize_coordinates(
                ds[variable], keep_depth=(kind == "d20")
            )
            periods = month_periods(da)
            keep = np.flatnonzero(
                (periods >= RESPONSE_START) & (periods <= RESPONSE_END)
            )

            for i in keep:
                period = periods[i]
                if period in seen:
                    raise ValueError(
                        f"Duplicate {kind} month {period}: {path}"
                    )
                seen.add(period)

                month = da.isel(time=int(i), drop=True)

                if kind == "d20":
                    field = d20_field(month)
                else:
                    field = temperature_celsius(
                        month, SST_UNITS_OVERRIDE
                    )
                    # 沿用附件的 ERSST 海冰值掩膜处理。
                    field = field.where(
                        ~np.isclose(field, -1.8, atol=1e-6)
                    )

                arrays.append(
                    field.load().expand_dims(
                        time=[period.to_timestamp()]
                    )
                )

    if not arrays:
        raise ValueError(f"No {kind} data in requested period")

    
    out = xr.concat(
        arrays, dim="time", join="exact"
    ).sortby("time")
    return select_required_months(out).rename(kind)


# =============================================================================
# 6. Deseasonalize, average lagged windows, and detrend annual fields
# =============================================================================

def detrend_1d(y):
    y = np.asarray(y, dtype=float)
    result = np.full(y.shape, np.nan)
    good = np.isfinite(y)

    if good.sum() >= 3:
        
        x = np.arange(y.size, dtype=float)
        coef = np.polyfit(x[good], y[good], 1)
        result[good] = y[good] - np.polyval(coef, x[good])

    return result


def annual_anomaly_detrend(monthly, name):
    units = monthly.attrs["units"]

    climatology = monthly.groupby("time.month").mean(
        "time", skipna=True
    )
    anomalies = monthly.groupby("time.month") - climatology

    annual_fields = []
    starts, ends = [], []

    for year in YEARS:
        start = (
            pd.Period(f"{year}-{SWID_ANCHOR_MONTH:02d}", freq="M")
            + LAG_MONTHS
        )
        expected = pd.period_range(
            start, periods=WINDOW_MONTHS, freq="M"
        )
        window = anomalies.sel(
            time=expected.to_timestamp()
        )

        annual = window.mean("time", skipna=True).where(
            window.count("time") >= MIN_VALID_MONTHS
        )
        annual_fields.append(annual.expand_dims(year=[year]))
        starts.append(str(expected[0]))
        ends.append(str(expected[-1]))

    annual = xr.concat(annual_fields, dim="year")

    annual = xr.apply_ufunc(
        detrend_1d,
        annual,
        input_core_dims=[["year"]],
        output_core_dims=[["year"]],
        vectorize=True,
        output_dtypes=[float],
    ).transpose("year", "lat", "lon")

    # year 表示配对的 SWIDI 年份，实际环境场窗口另行记录。
    annual = annual.assign_coords(
        response_start=("year", starts),
        response_end=("year", ends),
    ).rename(name)

    annual.attrs.update({
        "units": units,
        "lag_months": LAG_MONTHS,
        "window_months": WINDOW_MONTHS,
        "year_definition": "SWIDI reference year",
        "preprocessing": (
            "calendar-month climatology removed over the selected response period; "
            "lagged window mean; linear trend removed from annual grid-point series"
        ),
        "climatology_period": f"{RESPONSE_START} to {RESPONSE_END}",
        "response_window_definition": (
            f"{WINDOW_MONTHS}-month mean beginning {LAG_MONTHS} months "
            f"after month {SWID_ANCHOR_MONTH} of the SWIDI reference year"
        ),
    })

    return annual


def read_swidi():
    if not SWIDI_CSV.is_file():
        raise FileNotFoundError(f"SWIDI index file not found: {SWIDI_CSV}")
    df = pd.read_csv(SWIDI_CSV, encoding=CSV_ENCODING)
    required_columns = {SWIDI_YEAR_COLUMN, SWIDI_COLUMN}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise KeyError(f"Missing SWIDI CSV columns: {sorted(missing_columns)}")

    numeric_years = pd.to_numeric(df[SWIDI_YEAR_COLUMN], errors="raise")
    if not np.all(np.isfinite(numeric_years)) or not np.allclose(numeric_years, np.round(numeric_years)):
        raise ValueError("SWIDI year values must be finite integers")
    df[SWIDI_YEAR_COLUMN] = numeric_years.astype(int)
    if df[SWIDI_YEAR_COLUMN].duplicated().any():
        raise ValueError("Duplicate SWIDI years")

    df = df.set_index(SWIDI_YEAR_COLUMN)
    missing = YEARS[~np.isin(YEARS, df.index)]
    if len(missing):
        raise ValueError(f"Missing SWIDI years: {missing}")

    values = pd.to_numeric(
        df.loc[YEARS, SWIDI_COLUMN], errors="raise"
    ).to_numpy(float)

    if np.isfinite(values).sum() < MIN_VALID_YEARS:
        raise ValueError("Insufficient valid SWIDI years")

    values = detrend_1d(values)
    sd = np.nanstd(values, ddof=1)
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("Invalid SWIDI standard deviation")

    return xr.DataArray(
        (values - np.nanmean(values)) / sd,
        dims="year",
        coords={"year": YEARS},
        name="SWIDI_standardized",
        attrs={
            "units": "1",
            "preprocessing": "linear detrend; standardize with sample standard deviation (ddof=1)",
        },
    )


# =============================================================================
# 7. Regression and effective sample size
# =============================================================================

def regression_neff(index, field):
    """Grid-point OLS regression with autocorrelation-adjusted inference.

    The slope is expressed per one standard deviation of the detrended SWIDI
    index. Pointwise p values are explicitly two-sided and use df = N_eff - 2.
    N_eff follows the weighted full-lag autocorrelation-product formulation
    retained from the original analysis.
    """
    if not np.array_equal(index.year.values, field.year.values):
        raise ValueError("Index and response-field years are misaligned")

    yy = field.values.astype(float)
    nt, nlat, nlon = yy.shape
    yy = yy.reshape(nt, -1)
    xx = np.broadcast_to(index.values[:, None], yy.shape)

    valid = np.isfinite(xx) & np.isfinite(yy)
    n = valid.sum(axis=0)

    def paired_correlation(a, b, mask):
        count = mask.sum(axis=0)
        denominator = np.maximum(count, 1)
        mean_a = np.where(mask, a, 0.0).sum(axis=0) / denominator
        mean_b = np.where(mask, b, 0.0).sum(axis=0) / denominator
        da = np.where(mask, a - mean_a, 0.0)
        db = np.where(mask, b - mean_b, 0.0)
        sum_aa = np.sum(da * da, axis=0)
        sum_bb = np.sum(db * db, axis=0)
        sum_ab = np.sum(da * db, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = sum_ab / np.sqrt(sum_aa * sum_bb)
        corr = np.where(count >= 3, corr, np.nan)
        return corr, sum_aa, sum_bb, sum_ab

    r, sxx, syy, sxy = paired_correlation(xx, yy, valid)
    r = np.clip(r, -1.0, 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        slope = sxy / sxx

    # Weighted full-lag autocorrelation-product estimate of effective N.
    weighted_sum = np.zeros(yy.shape[1], dtype=float)
    for lag in range(1, nt - 1):
        paired = valid[:-lag] & valid[lag:]
        rho_x = paired_correlation(xx[:-lag], xx[lag:], paired)[0]
        rho_y = paired_correlation(yy[:-lag], yy[lag:], paired)[0]
        weight = 1.0 - lag / np.maximum(n, 1)
        usable = np.isfinite(rho_x) & np.isfinite(rho_y) & (weight > 0)
        weighted_sum += np.where(usable, weight * rho_x * rho_y, 0.0)

    denominator = 1.0 + 2.0 * weighted_sum
    with np.errstate(invalid="ignore", divide="ignore"):
        neff = n / denominator
    neff = np.where(
        (denominator > 0) & np.isfinite(neff),
        np.minimum(neff, n),
        np.nan,
    )

    effective_df = neff - 2.0
    with np.errstate(invalid="ignore", divide="ignore"):
        statistic = r * np.sqrt(effective_df / (1.0 - r**2))

    valid_regression = (
        (n >= MIN_VALID_YEARS)
        & (sxx > 0)
        & (syy > 0)
        & np.isfinite(slope)
        & np.isfinite(r)
    )
    valid_test = (
        valid_regression
        & np.isfinite(neff)
        & (neff > 2.0)
        & np.isfinite(effective_df)
        & (effective_df > 0.0)
        & ~np.isnan(statistic)
    )

    p_two_sided = np.full(n.shape, np.nan, dtype=float)
    p_two_sided[valid_test] = two_sided_p_value(
        statistic[valid_test], effective_df[valid_test]
    )

    outputs = {
        "slope": np.where(valid_regression, slope, np.nan),
        "r": np.where(valid_regression, r, np.nan),
        "t_statistic": np.where(valid_test, statistic, np.nan),
        "p_two_sided": p_two_sided,
        "neff": np.where(valid_test, neff, np.nan),
        "effective_df": np.where(valid_test, effective_df, np.nan),
        "n_valid": n.astype(np.int16),
    }

    result = xr.Dataset(
        {
            name: (("lat", "lon"), values.reshape(nlat, nlon))
            for name, values in outputs.items()
        },
        coords={"lat": field.lat, "lon": field.lon},
    )

    result["slope"].attrs.update({
        "long_name": f"OLS slope of {field.name} against standardized {INDEX_NAME}",
        "units": f"{field.attrs['units']} per {INDEX_NAME} SD",
    })
    result["r"].attrs["long_name"] = "Pearson correlation coefficient"
    result["p_two_sided"].attrs.update({
        "long_name": "Two-sided pointwise p value",
        "description": "2 * Student-t survival function of abs(t statistic)",
    })
    result["neff"].attrs["long_name"] = "Autocorrelation-adjusted effective sample size"
    result["effective_df"].attrs["long_name"] = "Effective degrees of freedom (N_eff - 2)"
    result["n_valid"].attrs["long_name"] = "Number of valid annual pairs"

    if MULTIPLE_TEST_CORRECTION == "fdr_bh":
        q = benjamini_hochberg(result["p_two_sided"].values)
        result["q_value"] = (("lat", "lon"), q)
        result["q_value"].attrs.update({
            "long_name": "Benjamini-Hochberg FDR-adjusted q value",
            "description": "Adjusted separately across valid grid cells for this field",
        })

    result.attrs.update({
        "predictor": f"Detrended and standardized {INDEX_NAME}",
        "lag_months": int(LAG_MONTHS),
        "window_months": int(WINDOW_MONTHS),
        "test": "two-sided Student's t approximation",
        "test_statistic": "t = r * sqrt((N_eff - 2) / (1 - r^2))",
        "degrees_of_freedom": "N_eff - 2",
        "p_value_calculation": "p_two_sided = 2 * Student-t.sf(abs(t), df)",
        "effective_sample_size": (
            "N_eff = n / [1 + 2 * sum((1 - lag/n) * rho_x(lag) * rho_y(lag))]; "
            "full annual lags; n is the number of valid annual pairs"
        ),
        "alpha": float(ALPHA),
        "multiple_testing_correction": MULTIPLE_TEST_CORRECTION,
        "significance_field": "q_value" if MULTIPLE_TEST_CORRECTION == "fdr_bh" else "p_two_sided",
        "pointwise_p_values_adjusted": False,
    })
    return result


# =============================================================================
# 8. Plotting
# =============================================================================

def base_map(title):
    fig, ax = plt.subplots(
        figsize=(11.5, 4.4),
        dpi=FIG_DPI,
        subplot_kw={
            "projection": ccrs.PlateCarree(central_longitude=180)
        },
    )

    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax.add_feature(
        cfeature.LAND,
        facecolor="#e5e5e5",
        edgecolor="none",
        zorder=8,
    )
    ax.coastlines(linewidth=0.6, zorder=9)

    west, east, south, north = MAP_EXTENT
    xticks = np.arange(np.ceil(west / 60) * 60, east + 0.1, 60)
    yticks = np.arange(np.ceil(south / 30) * 30, north + 0.1, 30)

    ax.set_xticks(xticks, crs=ccrs.PlateCarree())
    ax.set_yticks(yticks, crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=10, direction="out")
    ax.set_title(title, loc="left", fontsize=12, pad=12)

    return fig, ax


def stipple(ax, regression):
    sig_field = significance_values(regression)
    if np.any(sig_field.values < ALPHA):
        mask = xr.where(sig_field < ALPHA, 1.0, np.nan)
        ax.contourf(
            mask.lon, mask.lat, mask,
            levels=[0.5, 1.5],
            colors="none",
            hatches=["..."],
            transform=ccrs.PlateCarree(),
            zorder=3,
        )


def save_figure(fig, stem):
    for suffix in (".pdf", ".png"):
        path = OUTPUT_DIR / f"{stem}{suffix}"
        fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
        print("Saved:", path)
    plt.close(fig)


def plot_sst_slp_wind(regs):
    fig, ax = base_map(
        f"(a) {INDEX_NAME}-leading-{LAG_MONTHS}-month regression: SST, SLP and 10-m wind"
    )

    sst, slp = regs["sst"], regs["slp"]
    u, v = regs["u10"], regs["v10"]

    if not u.lat.equals(v.lat) or not u.lon.equals(v.lon):
        raise ValueError("u10 and v10 grids differ")

    filled = ax.contourf(
        sst.lon, sst.lat, sst.slope,
        levels=SST_LEVELS,
        cmap="RdBu_r",
        extend="both",
        transform=ccrs.PlateCarree(),
        zorder=1,
    )
    stipple(ax, sst)

    
    for levels, style in (
        (SLP_LEVELS[SLP_LEVELS < -1e-8], "dashed"),
        (SLP_LEVELS[SLP_LEVELS > 1e-8], "solid"),
    ):
        if len(levels) and np.isfinite(slp.slope.values).any():
            contours = ax.contour(
                slp.lon, slp.lat, slp.slope,
                levels=levels,
                colors="#414141",
                linewidths=0.7,
                linestyles=style,
                transform=ccrs.PlateCarree(),
                zorder=4,
            )
            ax.clabel(contours, fmt="%.1f", fontsize=8, inline=True)

    uu = u.slope.values.copy()
    vv = v.slope.values.copy()

    if ONLY_SIGNIFICANT_VECTORS:
        good = (
            (significance_values(u).values < ALPHA)
            & (significance_values(v).values < ALPHA)
        )
        uu[~good] = np.nan
        vv[~good] = np.nan

    dx = float(np.median(np.diff(u.lon.values)))
    dy = float(np.median(np.diff(u.lat.values)))
    sx = max(1, int(round(WIND_SPACING_DEG / dx)))
    sy = max(1, int(round(WIND_SPACING_DEG / dy)))

    quiver = ax.quiver(
        u.lon.values[::sx],
        u.lat.values[::sy],
        uu[::sy, ::sx],
        vv[::sy, ::sx],
        color="black",
        width=0.002,
        scale=QUIVER_SCALE,
        transform=ccrs.PlateCarree(),
        zorder=6,
    )
    ax.quiverkey(
        quiver, 0.73, -0.22,
        QUIVER_KEY,
        f"{QUIVER_KEY:g} m s$^{{-1}}$ per {INDEX_NAME} SD",
        coordinates="axes",
        labelpos="E",
    )

    cb = fig.colorbar(
        filled, ax=ax,
        orientation="horizontal",
        fraction=0.055, pad=0.16, aspect=40,
    )
    cb.set_label(f"SST regression (°C per {INDEX_NAME} SD)")

    save_figure(fig, f"{ANALYSIS_ID}_SST_SLP_wind10")


def plot_d20(regression):
    fig, ax = base_map(
        f"(b) {INDEX_NAME}-leading-{LAG_MONTHS}-month regression: D20"
    )

    filled = ax.contourf(
        regression.lon, regression.lat, regression.slope,
        levels=D20_LEVELS,
        cmap="RdBu_r",
        extend="both",
        transform=ccrs.PlateCarree(),
        zorder=1,
    )
    stipple(ax, regression)

    cb = fig.colorbar(
        filled, ax=ax,
        orientation="horizontal",
        fraction=0.055, pad=0.16, aspect=40,
    )
    cb.set_label(f"D20 regression (m per {INDEX_NAME} SD)")

    save_figure(fig, f"{ANALYSIS_ID}_D20")


# =============================================================================
# 9. Reproducibility summaries and metadata
# =============================================================================

def regression_summary_row(name, regression):
    """Summarize valid and significant grid cells for one response field."""
    sig = significance_values(regression).values
    p = regression["p_two_sided"].values
    n_valid_grid = int(np.isfinite(p).sum())
    n_significant = int(np.sum(np.isfinite(sig) & (sig < ALPHA)))
    fraction = n_significant / n_valid_grid if n_valid_grid else np.nan
    neff = regression["neff"].values
    n_pair = regression["n_valid"].values
    return {
        "variable": name,
        "lag_months": LAG_MONTHS,
        "window_months": WINDOW_MONTHS,
        "valid_grid_cells": n_valid_grid,
        "significant_grid_cells": n_significant,
        "significant_fraction": fraction,
        "median_n_valid": float(np.nanmedian(n_pair)) if np.isfinite(n_pair).any() else np.nan,
        "median_neff": float(np.nanmedian(neff)) if np.isfinite(neff).any() else np.nan,
        "significance_field": "q_value" if MULTIPLE_TEST_CORRECTION == "fdr_bh" else "p_two_sided",
        "alpha": ALPHA,
        "multiple_testing_correction": MULTIPLE_TEST_CORRECTION,
    }


def write_analysis_metadata():
    """Write settings and software versions needed to reproduce this run."""
    metadata = {
        "analysis_id": ANALYSIS_ID,
        "index": {
            "name": INDEX_NAME,
            "file": str(SWIDI_CSV),
            "value_column": SWIDI_COLUMN,
            "year_column": SWIDI_YEAR_COLUMN,
            "reference_years": [int(START_YEAR), int(END_YEAR)],
            "preprocessing": "linear detrending followed by standardization (ddof=1)",
        },
        "temporal_design": {
            "anchor_month": int(SWID_ANCHOR_MONTH),
            "lag_months": int(LAG_MONTHS),
            "response_window_months": int(WINDOW_MONTHS),
            "response_start": str(RESPONSE_START),
            "response_end": str(RESPONSE_END),
            "response_year_label": "SWIDI reference year",
        },
        "spatial_domain": {
            "data_extent_0_360E": list(DATA_EXTENT),
            "map_extent_0_360E": list(MAP_EXTENT),
        },
        "d20": {
            "processed": bool(PROCESS_D20),
            "source_file_pattern": str(EN4_DIR / EN4_GLOB),
            "source_variable": EN4_VARIABLE,
            "temperature_threshold_degC": float(ISOTHERM_TEMPERATURE),
            "maximum_depth_m": float(MAX_ISOTHERM_DEPTH),
            "temperature_units_override": EN4_UNITS_OVERRIDE,
        },
        "statistics": {
            "regression": "grid-point ordinary least squares",
            "test": "two-sided Student's t approximation",
            "p_value": "2 * Student-t.sf(abs(t), df=N_eff-2)",
            "effective_sample_size": "weighted full-lag autocorrelation-product method",
            "alpha": float(ALPHA),
            "multiple_testing_correction": MULTIPLE_TEST_CORRECTION,
            "minimum_valid_years": int(MIN_VALID_YEARS),
            "minimum_valid_months_per_response_window": int(MIN_VALID_MONTHS),
        },
        "inputs": {
            "era5_file": str(ERA5_FILE),
            "sst_directory": str(SST_DIR),
            "sst_pattern": SST_GLOB,
            "en4_directory": str(EN4_DIR),
            "en4_pattern": EN4_GLOB,
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "xarray": xr.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "cartopy": cartopy.__version__,
        },
    }
    with (OUTPUT_DIR / "analysis_metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)


# =============================================================================
# 10. Main
# =============================================================================

def main():
    validate_config()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Analysis: {ANALYSIS_ID}")
    print(f"SWIDI reference years: {START_YEAR}–{END_YEAR}")
    print(
        f"Response window: {WINDOW_MONTHS} months beginning "
        f"{LAG_MONTHS} months after month {SWID_ANCHOR_MONTH} of each reference year"
    )
    print(f"Response data coverage: {RESPONSE_START} to {RESPONSE_END}")
    print(f"Significance test: {TEST_ALTERNATIVE}; alpha={ALPHA:g}")
    print(f"Multiple-testing correction: {MULTIPLE_TEST_CORRECTION}")

    index = read_swidi()
    index.to_netcdf(OUTPUT_DIR / f"{INDEX_NAME}_standardized.nc")

    alignment = []
    for year in YEARS:
        start = pd.Period(f"{year}-{SWID_ANCHOR_MONTH:02d}", freq="M") + LAG_MONTHS
        end = start + WINDOW_MONTHS - 1
        alignment.append({
            "index_name": INDEX_NAME,
            "index_reference_year": int(year),
            "response_start": str(start),
            "response_end": str(end),
            "lag_months": int(LAG_MONTHS),
            "window_months": int(WINDOW_MONTHS),
        })
    alignment_df = pd.DataFrame(alignment)
    alignment_df.to_csv(OUTPUT_DIR / "time_alignment.csv", index=False)
    print(alignment_df.to_string(index=False))

    variable_names = ["sst", "slp", "u10", "v10"]
    if PROCESS_D20:
        variable_names.append("d20")

    regressions = {}
    summary_rows = []

    for name in variable_names:
        print(f"\nProcessing {name} ...")
        if name == "sst":
            monthly = read_monthly_files(SST_DIR, SST_GLOB, SST_VARIABLE, "sst")
        elif name == "d20":
            monthly = read_monthly_files(EN4_DIR, EN4_GLOB, EN4_VARIABLE, "d20")
        else:
            monthly = read_era5(name)

        annual = annual_anomaly_detrend(monthly, name)
        del monthly
        print(f"{name}: dimensions={annual.dims}, shape={annual.shape}")

        if not np.isfinite(annual.values).any():
            raise ValueError(f"{name}: all annual response values are missing")

        if SAVE_ANNUAL_FIELDS:
            annual_path = OUTPUT_DIR / f"{name}_lag{LAG_MONTHS:02d}_annual_anomaly_detrended.nc"
            annual.to_netcdf(annual_path)
            print("Saved:", annual_path)

        regression = regression_neff(index, annual)
        if SAVE_REGRESSION_FIELDS:
            regression_path = OUTPUT_DIR / f"{INDEX_NAME}_{name}_lag{LAG_MONTHS:02d}_regression.nc"
            regression.to_netcdf(regression_path)
            print("Saved:", regression_path)

        regressions[name] = regression
        summary_rows.append(regression_summary_row(name, regression))
        del annual

    pd.DataFrame(summary_rows).to_csv(
        OUTPUT_DIR / "regression_summary.csv", index=False
    )
    write_analysis_metadata()

    if MAKE_FIGURES:
        plot_sst_slp_wind(regressions)
        if PROCESS_D20:
            plot_d20(regressions["d20"])

    print("\nFinished. Outputs saved in:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
