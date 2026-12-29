# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Reproducible lagged SST–YFT CPUE correlation and directional AR(1)
Monte Carlo field-significance analysis.

Purpose
-------
Evaluate grid-point correlations between annual SST at year t-1 and
annual YFT CPUE at year t. The field test evaluates whether the number
of grid cells showing a statistically significant correlation with
the prespecified expected sign is unusually extreme in either tail of
an AR(1)-based Monte Carlo null distribution, using an equal-tail
two-sided empirical p value.

Input data
----------
1. Monthly gridded ERSSTv5 NetCDF files covering the configured full
   period. Each file must contain one monthly SST field and time, lat,
   and lon coordinates. The expected filename pattern is configurable.
2. A CSV file containing annual YFT CPUE observations and their
   corresponding calendar years. The year and CPUE column names are
   configurable below.

Suggested project layout
------------------------
project_directory/
    SST_CPUE_directional_AR1_field_test_CEE.py
    data/
        sst_monthly/
            ersst.v5.YYYYMM.nc
        annual_cpue.csv
    output/

Analysis workflow
-----------------
1. Read and validate monthly SST files, calendar sequence, and grid.
2. Mask grid-cell years containing the configured sea-ice value.
3. Remove the calendar-month climatology and linearly detrend monthly
   SST anomalies at each grid cell before calculating annual means.
4. Align SST(t-1) with YFT CPUE(t) by calendar year.
5. Calculate grid-point Pearson correlations and two-sided p values
   using the effective-sample-size approximation specified below.
6. Within the predefined study boxes, count cells with pointwise
   p < LOCAL_ALPHA and the expected correlation sign.
7. Generate detrended Gaussian AR(1) surrogate CPUE series and repeat
   the same grid-cell marking procedure to obtain the Monte Carlo
   null distribution of the marked-cell counts. Calculate an equal-tail
   two-sided empirical field-level p value from both tails.
8. Save gridded statistics, Monte Carlo summaries, and figures.

Statistical interpretation
--------------------------
The grid-cell p values are pointwise two-sided tests. The Monte Carlo
field test evaluates the count of cells meeting both the pointwise
significance threshold and the prespecified sign criterion. The
field-level p value is calculated using an equal-tail two-sided
empirical Monte Carlo test based on both tails of the simulated count
distribution.
The AR(1) surrogate procedure, study-region definitions, and analysis
settings are retained from the supplied analysis.

Reproducibility
---------------
All input and output locations are defined relative to the directory
containing this script. The random seed is explicitly specified.

Dependencies
------------
Python 3.9 or later; numpy, pandas, scipy, xarray, matplotlib, cartopy.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t as t_dist

# =============================================================================
# 0. Analysis configuration
# =============================================================================
# Resolve paths relative to this script so the project can be moved
# between computers without editing machine-specific absolute paths.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# Input 1: monthly gridded SST NetCDF files (one file per calendar month).
SST_DATA_DIR = DATA_DIR / "sst_monthly"
SST_FILE_PATTERN = "ersst.v5.*.nc"
REFERENCE_SST_FILE = SST_DATA_DIR / "ersst.v5.196701.nc"

# Input 2: annual YFT CPUE time series with a calendar-year column.
YFT_CSV_FILE = DATA_DIR / "annual_cpue.csv"
CSV_ENCODING = "utf-8-sig"
YFT_YEAR_COLUMN = "year"
YFT_VALUE_COLUMN = "cpue"

# Output directories and file names.
OUTPUT_DIR = PROJECT_DIR / "output" / "SST_CPUE_directional_field_test"
OUT_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
OUTPUT_STEM = "SST_CPUE_directional_AR1_field_test"
OUTPUT_FIGURE = FIGURE_DIR / f"{OUTPUT_STEM}.pdf"
OUTPUT_NULL_FIGURE = FIGURE_DIR / f"{OUTPUT_STEM}_null_distribution.pdf"

# Temporal coverage and SST–CPUE alignment.
FULL_START_YEAR, FULL_END_YEAR = 1967, 2021
START_YEAR, END_YEAR = 1969, 2020
YFT_LAG_YEARS = 1
EXPECTED_NLAT, EXPECTED_NLON = 89, 180
ICE_VALUE = -1.8
MIN_PAIRS = 5
AUTOCORR_MAX_LAG = None

# Geographic analysis domain and predefined study boxes.
LEFT_LON, RIGHT_LON = 250, 345
LOWER_LAT, UPPER_LAT = -70, -10
# Each entry is (region name, (west_E, east_E, south, north), expected sign).
DSAD_POLES = (
    ("drake_passage", (262, 321, -65, -46), +1),
    ("southwestern_atlantic", (310, 340, -36, -24), -1),
)

# Statistical and Monte Carlo settings.
LOCAL_ALPHA = 0.05
FIELD_ALPHA = 0.05
N_SIMULATIONS = 10000
RANDOM_SEED = 20261026
SIMULATION_BATCH_SIZE = 250
PROGRESS_EVERY = 2000

# Figure display and export settings.
SAVE_FIGURE = True
SHOW_FIGURE = True
DPI = 300
# =============================================================================
# 1. Geographic masks and analysis-domain utilities
# =============================================================================
def region_mask(lon, lat, left, right, lower, upper):
    """Return a latitude-longitude mask; longitude bounds are in degrees east."""
    lon360 = np.mod(np.asarray(lon, dtype=float), 360.0)
    lat = np.asarray(lat, dtype=float)
    if lower >= upper:
        raise ValueError("LOWER_LAT must be smaller than UPPER_LAT.")
    if abs(right - left) >= 360:
        lon_ok = np.ones(lon360.size, dtype=bool)
    else:
        lo, hi = left % 360, right % 360
        if lo <= hi:
            lon_ok = (lon360 >= lo) & (lon360 <= hi)
        else:
            lon_ok = (lon360 >= lo) | (lon360 <= hi)
    lat_ok = (lat >= lower) & (lat <= upper)
    return lat_ok[:, None] & lon_ok[None, :]


# =============================================================================
# 2. Read monthly SST and validate the calendar and coordinates
# =============================================================================
def read_monthly_sst():
    import xarray as xr

    if not REFERENCE_SST_FILE.exists():
        raise FileNotFoundError(
            f"Reference SST file not found: {REFERENCE_SST_FILE}"
        )
    if not SST_DATA_DIR.is_dir():
        raise FileNotFoundError(f"SST directory not found: {SST_DATA_DIR}")
    if not (FULL_START_YEAR <= START_YEAR <= END_YEAR <= FULL_END_YEAR):
        raise ValueError("The selected SST period must lie within the full period.")

    with xr.open_dataset(REFERENCE_SST_FILE) as reference_ds:
        lon = reference_ds["lon"].values.astype(float)
        lat = reference_ds["lat"].values.astype(float)

    if (len(lat), len(lon)) != (EXPECTED_NLAT, EXPECTED_NLON):
        raise ValueError(
            f"Coordinate shape is {(len(lat), len(lon))}, expected "
            f"{(EXPECTED_NLAT, EXPECTED_NLON)}."
        )

    filelist = sorted(SST_DATA_DIR.glob(SST_FILE_PATTERN))
    n_full_years = FULL_END_YEAR - FULL_START_YEAR + 1
    expected_n_files = n_full_years * 12
    if len(filelist) != expected_n_files:
        raise ValueError(
            f"Expected {expected_n_files} monthly files for "
            f"{FULL_START_YEAR}-{FULL_END_YEAR}, found {len(filelist)}."
        )

    arrays = []
    for index, file in enumerate(filelist):
        with xr.open_dataset(file) as ds:
            expected_year = FULL_START_YEAR + index // 12
            expected_month = index % 12 + 1
            if "time" not in ds.coords or ds["time"].size != 1:
                raise ValueError(f"{file.name}: expected one monthly time coordinate.")
            actual_year = int(np.asarray(ds["time"].dt.year).ravel()[0])
            actual_month = int(np.asarray(ds["time"].dt.month).ravel()[0])
            if (actual_year, actual_month) != (expected_year, expected_month):
                raise ValueError(
                    f"{file.name}: time is {actual_year}-{actual_month:02d}, "
                    f"expected {expected_year}-{expected_month:02d}. "
                    "Check file ordering, missing months, and duplicate months."
                )
            if (
                not np.array_equal(ds["lat"].values, lat)
                or not np.array_equal(ds["lon"].values, lon)
            ):
                raise ValueError(f"{file.name}: coordinates differ from the reference.")
            field = ds["sst"].squeeze(drop=True)
            if set(field.dims) != {"lat", "lon"}:
                raise ValueError(
                    f"{file.name}: unexpected SST dimensions {field.dims}."
                )
            array = field.transpose("lat", "lon").values
            if array.shape != (EXPECTED_NLAT, EXPECTED_NLON):
                raise ValueError(f"{file.name}: unexpected SST shape {array.shape}.")
            arrays.append(array.copy())

    monthly_full = np.stack(arrays, axis=0)
    first = (START_YEAR - FULL_START_YEAR) * 12
    last = (END_YEAR - FULL_START_YEAR + 1) * 12
    n_years = END_YEAR - START_YEAR + 1
    monthly = monthly_full[first:last].reshape(
        n_years, 12, len(lat), len(lon)
    ).astype(float)
    print(f"Monthly SST files: {len(filelist)}")
    print(f"Selected SST array: {monthly.shape}")
    return lon, lat, monthly


# =============================================================================
# 3. SST preprocessing: ice mask, monthly anomalies, monthly trend, annual mean
# =============================================================================
def preprocess_sst(monthly):
    """Remove the linear trend from monthly SST anomalies before averaging."""
    monthly = np.asarray(monthly, dtype=float).copy()
    years = np.arange(START_YEAR, END_YEAR + 1)
    if monthly.ndim != 4 or monthly.shape[:2] != (years.size, 12):
        raise ValueError("Expected SST with dimensions (year, 12 months, lat, lon).")

    # If any month reaches the sea-ice value, exclude that entire cell-year.
    ice_any_month = np.isclose(monthly, ICE_VALUE).any(axis=1)
    monthly[np.broadcast_to(ice_any_month[:, None, :, :], monthly.shape)] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        climatology = np.nanmean(monthly, axis=0)
    monthly -= climatology[None, :, :, :]

    # Keep calendar positions when months or whole years are missing.
    month_index = np.arange(years.size * 12, dtype=float)
    nlat, nlon = monthly.shape[2:]
    monthly_series = monthly.reshape(month_index.size, nlat, nlon)
    for i in range(nlat):
        for j in range(nlon):
            series = monthly_series[:, i, j]
            valid = np.isfinite(series)
            valid_years = valid.reshape(years.size, 12).any(axis=1)
            if valid_years.sum() < 3:
                series[:] = np.nan
                continue
            coefficients = np.polyfit(month_index[valid], series[valid], deg=1)
            series[valid] -= np.polyval(coefficients, month_index[valid])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(monthly, axis=1)


# =============================================================================
# 4. Read CPUE and align by target year, rather than by CSV row position
# =============================================================================
def read_yft_cpue():
    """Read annual CPUE values and align them using the calendar-year column."""
    data = pd.read_csv(YFT_CSV_FILE, encoding=CSV_ENCODING)
    required = [YFT_YEAR_COLUMN, YFT_VALUE_COLUMN]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(
            f"CPUE CSV is missing columns {missing}. "
            "Set YFT_YEAR_COLUMN/YFT_VALUE_COLUMN to the actual column names."
        )
    numeric_years = pd.to_numeric(data[YFT_YEAR_COLUMN], errors="coerce")
    if numeric_years.isna().any() or (numeric_years % 1 != 0).any():
        raise ValueError("CPUE year column contains missing or non-integer years.")
    data = data.copy()
    data[YFT_YEAR_COLUMN] = numeric_years.astype(int)
    if data[YFT_YEAR_COLUMN].duplicated().any():
        raise ValueError("CPUE CSV contains duplicate years.")
    data[YFT_VALUE_COLUMN] = pd.to_numeric(
        data[YFT_VALUE_COLUMN], errors="coerce"
    )

    target_years = (
        np.arange(START_YEAR, END_YEAR + 1) + YFT_LAG_YEARS
    )
    indexed = data.set_index(YFT_YEAR_COLUMN)
    missing_years = target_years[~np.isin(target_years, indexed.index)]
    if len(missing_years):
        raise ValueError(f"CPUE CSV is missing target years: {missing_years.tolist()}")
    values = indexed.reindex(target_years)[YFT_VALUE_COLUMN].to_numpy(float)
    print(
        f"Pairing: SST {START_YEAR}-{END_YEAR} with "
        f"YFT CPUE {target_years[0]}-{target_years[-1]}."
    )
    return target_years, values


# =============================================================================
# 5. Autocorrelation and effective sample size
# =============================================================================
def autocorrelation(x, max_lag=None):
    """Estimate lagged correlations without compressing missing calendar years."""
    x = np.asarray(x, dtype=float)
    n_time = len(x)
    if max_lag is None:
        max_lag = n_time - 2
    max_lag = min(int(max_lag), n_time - 2)
    if max_lag < 1:
        return np.array([1.0])

    acf = np.full(max_lag + 1, np.nan)
    acf[0] = 1.0
    for lag in range(1, max_lag + 1):
        a, b = x[:-lag], x[lag:]
        valid = np.isfinite(a) & np.isfinite(b)
        a, b = a[valid], b[valid]
        if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
            continue
        acf[lag] = np.corrcoef(a, b)[0, 1]
    return acf


def effective_sample_size(x, y, max_lag=None):
    r"""Retain the supplied approximation:
    Neff = N / {1 + 2 sum_k [(1-k/N) ACF_x(k) ACF_y(k)]}.
    Missing years retain their calendar positions in both series.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y):
        raise ValueError("SST and CPUE time lengths differ.")
    paired = np.isfinite(x) & np.isfinite(y)
    n_pair = int(paired.sum())
    if n_pair < MIN_PAIRS:
        return np.nan, np.nan, np.nan
    if np.std(x[paired]) == 0 or np.std(y[paired]) == 0:
        return np.nan, np.nan, np.nan

    # Use the same observed years for the local r and both ACF estimates.
    x = np.where(paired, x, np.nan)
    y = np.where(paired, y, np.nan)
    last_lag = min(n_pair - 1, len(x) - 2)
    if max_lag is not None:
        if int(max_lag) < 1:
            raise ValueError("AUTOCORR_MAX_LAG must be None or at least 1.")
        last_lag = min(last_lag, int(max_lag))

    acf_x = autocorrelation(x, last_lag)
    acf_y = autocorrelation(y, last_lag)
    lags = np.arange(1, last_lag + 1, dtype=float)
    products = acf_x[1:] * acf_y[1:]
    usable = np.isfinite(products)
    weighted_sum = np.sum((1.0 - lags[usable] / n_pair) * products[usable])
    denominator = 1.0 + 2.0 * weighted_sum
    if not np.isfinite(denominator) or denominator <= 0:
        return np.nan, np.nan, np.nan
    neff = min(n_pair / denominator, float(n_pair))
    return neff, acf_x[1], acf_y[1]


# =============================================================================
# 6. Local correlations and two-sided probabilities
# =============================================================================
def local_correlation_maps(sst_lagged, yft_cpue, domain):
    ntime, nlat, nlon = sst_lagged.shape
    if len(yft_cpue) != ntime or domain.shape != (nlat, nlon):
        raise ValueError("Inconsistent time or spatial dimensions.")
    names = [
        "correlation", "p_two_sided",
        "neff", "dof", "n_pair", "sst_acf_lag1", "yft_acf_lag1",
    ]
    maps = {name: np.full((nlat, nlon), np.nan) for name in names}

    for i, j in np.argwhere(domain):
        x = sst_lagged[:, i, j]
        y = np.asarray(yft_cpue, dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        n_pair = int(valid.sum())
        maps["n_pair"][i, j] = n_pair
        if n_pair < MIN_PAIRS:
            continue
        if np.std(x[valid]) == 0 or np.std(y[valid]) == 0:
            continue

        r = float(np.clip(pearsonr(x[valid], y[valid]).statistic, -1, 1))
        maps["correlation"][i, j] = r
        neff, rho_x, rho_y = effective_sample_size(
            x, y, max_lag=AUTOCORR_MAX_LAG
        )
        dof = neff - 2.0
        if not np.isfinite(dof) or dof <= 0:
            continue
        t_stat = (
            np.copysign(np.inf, r) if abs(r) >= 1.0
            else r * np.sqrt(dof / (1.0 - r**2))
        )
        maps["neff"][i, j] = neff
        maps["dof"][i, j] = dof
        maps["sst_acf_lag1"][i, j] = rho_x
        maps["yft_acf_lag1"][i, j] = rho_y
        maps["p_two_sided"][i, j] = 2.0 * t_dist.sf(abs(t_stat), df=dof)
    return maps



# =============================================================================
# 7. Precompute SST quantities and keep each cell's calendar mask fixed
# =============================================================================
def pole_region_codes(lon, lat):
    """Code each of the fixed boxes once for the map and the field test."""
    codes = np.zeros((len(lat), len(lon)), dtype=np.int8)
    for number, (name, bounds, _) in enumerate(DSAD_POLES, start=1):
        mask = region_mask(lon, lat, *bounds)
        if not mask.any():
            raise ValueError(f"No grid points in the configured {name} box.")
        if np.any(codes[mask]):
            raise ValueError("The DSAD boxes overlap.")
        codes[mask] = number
    return codes


def paired_correlations(left, right):
    """Correlate aligned rows along their last axis, leaving constants missing."""
    a = left - left.mean(axis=-1, keepdims=True)
    b = right - right.mean(axis=-1, keepdims=True)
    denominator = np.sqrt(np.sum(a**2, axis=-1) * np.sum(b**2, axis=-1))
    numerator = np.sum(a * b, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip(numerator / denominator, -1.0, 1.0)


def prepare_field_components(sst, y, pole_codes):
    """Group cells that share SST availability to reuse surrogate ACFs."""
    ntime, nlat, nlon = sst.shape
    if y.shape != (ntime,) or pole_codes.shape != (nlat, nlon):
        raise ValueError("Inconsistent time or spatial dimensions.")
    if not np.isfinite(y).all() or np.std(y) == 0:
        raise ValueError("The AR(1) field test requires complete, nonconstant CPUE.")

    flat_cells = np.flatnonzero(pole_codes.ravel())
    x = sst.reshape(ntime, -1)[:, flat_cells]
    masks = np.isfinite(x)
    n_pair = masks.sum(axis=0)
    means = np.where(masks, x, 0.0).sum(axis=0) / np.maximum(n_pair, 1)
    centered = np.where(masks, x - means, 0.0)
    ss_x = np.sum(centered**2, axis=0)
    eligible = (n_pair >= MIN_PAIRS) & np.isfinite(ss_x) & (ss_x > 0)
    cells = flat_cells[eligible]
    codes = pole_codes.ravel()[cells]
    for number, (name, _, _) in enumerate(DSAD_POLES, start=1):
        if not np.any(codes == number):
            raise ValueError(f"No usable SST cells in the {name} box.")

    x = x[:, eligible]
    masks = masks[:, eligible]
    counts = n_pair[eligible]
    x_unit = centered[:, eligible] / np.sqrt(ss_x[eligible])
    unique_masks, membership = np.unique(masks.T, axis=0, return_inverse=True)
    groups = []
    for group_id, mask in enumerate(unique_masks):
        columns = np.flatnonzero(membership.ravel() == group_id)
        n = int(mask.sum())
        last_lag = min(n - 1, ntime - 2)
        if AUTOCORR_MAX_LAG is not None:
            last_lag = min(last_lag, int(AUTOCORR_MAX_LAG))
        group_sst = x[:, columns].T
        lag_pairs, weighted_sst_acf = [], []
        for lag in range(1, last_lag + 1):
            first = np.flatnonzero(mask[:-lag] & mask[lag:])
            if first.size < 3:
                continue
            second = first + lag
            rho_sst = paired_correlations(group_sst[:, first], group_sst[:, second])
            lag_pairs.append((first, second))
            weighted_sst_acf.append((1.0 - lag / n) * np.nan_to_num(rho_sst, nan=0.0))
        groups.append((columns, n, lag_pairs, np.asarray(weighted_sst_acf)))

    return {
        "cells": cells,
        "codes": codes,
        "signs": np.array([pole[2] for pole in DSAD_POLES])[codes - 1],
        "masks": masks.astype(float),
        "counts": counts,
        "x_unit": x_unit,
        "groups": groups,
    }


def mark_significant_pole_cells(y_rows, components):
    """Mark cells with significant two-sided p values and the expected sign."""
    y_rows = np.atleast_2d(np.asarray(y_rows, dtype=float))
    y_rows = y_rows - y_rows.mean(axis=1, keepdims=True)
    masks = components["masks"]
    counts = components["counts"]
    sum_y = y_rows @ masks
    ss_y = (y_rows**2) @ masks - sum_y**2 / counts
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(
            ss_y > 0,
            np.clip((y_rows @ components["x_unit"]) / np.sqrt(ss_y), -1.0, 1.0),
            np.nan,
        )

    dof = np.empty_like(r)
    for columns, n, lag_pairs, weighted_sst_acf in components["groups"]:
        if lag_pairs:
            y_acf = np.column_stack([
                paired_correlations(y_rows[:, first], y_rows[:, second])
                for first, second in lag_pairs
            ])
            weighted_sum = np.nan_to_num(y_acf, nan=0.0) @ weighted_sst_acf
        else:
            weighted_sum = 0.0
        denominator = 1.0 + 2.0 * weighted_sum
        with np.errstate(divide="ignore", invalid="ignore"):
            neff = np.where(denominator > 0, np.minimum(n / denominator, n), np.nan)
        dof[:, columns] = neff - 2.0

    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = np.abs(r) * np.sqrt(dof / (1.0 - r**2))
    p_two_sided = 2.0 * t_dist.sf(t_stat, df=dof)
    return (r * components["signs"] > 0) & (p_two_sided < LOCAL_ALPHA)


def count_marked_cells(marks, codes):
    pole_counts = [
        marks[:, codes == number].sum(axis=1)
        for number in range(1, len(DSAD_POLES) + 1)
    ]
    return np.column_stack([marks.sum(axis=1), *pole_counts])


# =============================================================================
# 8. AR(1) target surrogates and Monte Carlo field p-values
# =============================================================================
def simulate_ar1(rng, n_rows, n_time, phi):
    """Stationary unit-variance Gaussian AR(1), then the original detrending."""
    if not np.isfinite(phi) or not (-1 < phi < 1):
        raise ValueError("The fitted AR(1) coefficient must lie in (-1, 1).")
    if n_time < 3:
        raise ValueError("At least three times are required.")
    samples = rng.standard_normal((n_rows, n_time))
    innovation_scale = np.sqrt(1.0 - phi**2)
    # samples[:, 0] is already a stationary N(0, 1) initial condition.
    for t in range(1, n_time):
        samples[:, t] = (
            phi * samples[:, t - 1] + innovation_scale * samples[:, t]
        )
    # Match the anomaly/detrending operation used for the observed CPUE.
    time = np.arange(n_time, dtype=float)
    time -= time.mean()
    samples -= samples.mean(axis=1, keepdims=True)
    slopes = (samples @ time) / np.sum(time**2)
    samples -= slopes[:, None] * time[None, :]
    return samples


def monte_carlo_field_test(
    sst, y, pole_codes, n_simulations=N_SIMULATIONS,
    seed=RANDOM_SEED, batch_size=SIMULATION_BATCH_SIZE, progress=True,
):
    """Compare observed counts with both tails of the simulated count distribution."""
    if int(n_simulations) != n_simulations or n_simulations < 100:
        raise ValueError("Use at least 100 Monte Carlo simulations.")
    if int(batch_size) != batch_size or batch_size < 1:
        raise ValueError("The simulation batch size must be a positive integer.")
    if not (0 < LOCAL_ALPHA < 1 and 0 < FIELD_ALPHA < 1):
        raise ValueError("Invalid local or field significance level.")
    if AUTOCORR_MAX_LAG is not None and int(AUTOCORR_MAX_LAG) < 1:
        raise ValueError("AUTOCORR_MAX_LAG must be None or at least 1.")

    n_simulations, batch_size = int(n_simulations), int(batch_size)
    components = prepare_field_components(sst, y, pole_codes)
    phi = float(pearsonr(y[:-1], y[1:]).statistic)
    if not np.isfinite(phi) or not (-1 < phi < 1):
        raise ValueError("Cannot fit a stationary AR(1) target null model.")

    observed_marks = mark_significant_pole_cells(y, components)
    observed_counts = count_marked_cells(observed_marks, components["codes"])[0]
    rng = np.random.default_rng(seed)
    null_counts = np.empty((n_simulations, len(observed_counts)), dtype=int)
    next_report = PROGRESS_EVERY
    for first in range(0, n_simulations, batch_size):
        last = min(first + batch_size, n_simulations)
        surrogates = simulate_ar1(rng, last - first, len(y), phi)
        # In a replicate, the identical CPUE series is paired with both SST boxes.
        marks = mark_significant_pole_cells(surrogates, components)
        null_counts[first:last] = count_marked_cells(marks, components["codes"])
        if progress and (last >= next_report or last == n_simulations):
            print(f"Field Monte Carlo progress: {last}/{n_simulations}")
            while next_report <= last:
                next_report += PROGRESS_EVERY

    names = ["combined", *(pole[0] for pole in DSAD_POLES)]

    # Equal-tail two-sided empirical Monte Carlo test.
    # Both tail counts include ties at the observed statistic.
    lower_exceedances = np.count_nonzero(
        null_counts <= observed_counts[None, :], axis=0
    )
    upper_exceedances = np.count_nonzero(
        null_counts >= observed_counts[None, :], axis=0
    )
    p_lower = (lower_exceedances + 1.0) / (n_simulations + 1.0)
    p_upper = (upper_exceedances + 1.0) / (n_simulations + 1.0)
    p_field_two_sided = np.minimum(
        1.0, 2.0 * np.minimum(p_lower, p_upper)
    )

    # Central (1 - alpha) null interval for the two-sided field test.
    sorted_null = np.sort(null_counts, axis=0)
    lower_rank = max(
        0, int(np.ceil((FIELD_ALPHA / 2.0) * n_simulations)) - 1
    )
    upper_rank = min(
        n_simulations - 1,
        int(np.ceil((1.0 - FIELD_ALPHA / 2.0) * n_simulations)) - 1
    )
    lower_critical_counts = sorted_null[lower_rank]
    upper_critical_counts = sorted_null[upper_rank]

    usable_cells = count_marked_cells(
        np.ones_like(observed_marks), components["codes"]
    )[0]
    summary = pd.DataFrame({
        "scope": names,
        "observed_count": observed_counts,
        "usable_sst_cells": usable_cells,
        "null_mean_count": null_counts.mean(axis=0),
        "null_lower_critical_count": lower_critical_counts,
        "null_upper_critical_count": upper_critical_counts,
        "null_lower_quantile_level": FIELD_ALPHA / 2.0,
        "null_upper_quantile_level": 1.0 - FIELD_ALPHA / 2.0,
        "MC_lower_tail_exceedances_with_ties": lower_exceedances,
        "MC_upper_tail_exceedances_with_ties": upper_exceedances,
        "p_lower_tail": p_lower,
        "p_upper_tail": p_upper,
        "p_field_two_sided": p_field_two_sided,
        "field_alpha": FIELD_ALPHA,
        "field_significant": p_field_two_sided <= FIELD_ALPHA,
        "local_two_sided_alpha": LOCAL_ALPHA,
        "AR1_phi_CPUE": phi,
        "MC_simulations": n_simulations,
        "MC_random_seed": seed,
        "SST_period": f"{START_YEAR}-{END_YEAR}",
        "YFT_period": f"{START_YEAR + YFT_LAG_YEARS}-{END_YEAR + YFT_LAG_YEARS}",
    })
    for key, values in {
        "expected_sign": ["positive and negative", *(
            "positive" if sign > 0 else "negative" for _, _, sign in DSAD_POLES
        )],
        "west_lon_E": [np.nan, *(bounds[0] for _, bounds, _ in DSAD_POLES)],
        "east_lon_E": [np.nan, *(bounds[1] for _, bounds, _ in DSAD_POLES)],
        "south_lat": [np.nan, *(bounds[2] for _, bounds, _ in DSAD_POLES)],
        "north_lat": [np.nan, *(bounds[3] for _, bounds, _ in DSAD_POLES)],
    }.items():
        summary[key] = values

    field_mask = np.zeros(pole_codes.shape, dtype=bool)
    observed_map = np.zeros_like(field_mask)
    field_mask.ravel()[components["cells"]] = True
    observed_map.ravel()[components["cells"]] = observed_marks[0]
    return {
        "summary": summary,
        "null_counts": pd.DataFrame(null_counts, columns=names),
        "field_mask": field_mask,
        "observed_marks": observed_map,
    }


# =============================================================================
# 9. Save local maps and the DSAD field results
# =============================================================================
def save_results(lon, lat, domain, pole_codes, maps, field_result):
    import xarray as xr

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_STEM
    summary = field_result["summary"]
    summary.to_csv(OUT_DIR / f"{stem}_summary.csv", index=False, encoding="utf-8-sig")
    null_counts = field_result["null_counts"].rename(columns=lambda name: f"{name}_count")
    null_counts.insert(0, "replicate", np.arange(1, len(null_counts) + 1))
    null_counts.to_csv(
        OUT_DIR / f"{stem}_null_counts.csv", index=False, encoding="utf-8-sig"
    )

    field_mask = field_result["field_mask"]
    local_marked = field_result["observed_marks"]
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    expected_sign = np.array([0, *(pole[2] for pole in DSAD_POLES)])[pole_codes]
    pd.DataFrame({
        "lon": lon_grid[field_mask],
        "lat": lat_grid[field_mask],
        "pole_code": pole_codes[field_mask],
        "expected_sign": expected_sign[field_mask],
        **{key: value[field_mask] for key, value in maps.items()},
        "counted_in_observed_field": local_marked[field_mask],
    }).to_csv(OUT_DIR / f"{stem}_grid_results.csv", index=False, encoding="utf-8-sig")

    variables = {key: (("lat", "lon"), value) for key, value in maps.items()}
    variables.update({
        "in_map_domain": (("lat", "lon"), domain.astype("int8")),
        "pole_code": (("lat", "lon"), pole_codes),
        "expected_sign": (("lat", "lon"), expected_sign.astype("int8")),
        "in_field_test": (("lat", "lon"), field_mask.astype("int8")),
        "counted_in_observed_field": (("lat", "lon"), local_marked.astype("int8")),
    })
    dataset = xr.Dataset(variables, coords={"lat": lat, "lon": lon})
    dataset.attrs.update({
        "title": "SST(t-1)-CPUE(t): directional DSAD pole-count field test",
        "SST_preprocessing": (
            "Sea-ice masking by cell-year, monthly climatology removal, "
            "grid-cell linear detrending on the monthly time axis, "
            "then averaging valid months within each year"
        ),
        "SST_period": f"{START_YEAR}-{END_YEAR}",
        "YFT_period": f"{START_YEAR + YFT_LAG_YEARS}-{END_YEAR + YFT_LAG_YEARS}",
        "pole_code_definition": "0: outside; " + "; ".join(
            f"{number}: {name}" for number, (name, _, _) in enumerate(DSAD_POLES, 1)
        ),
        "field_statistic": "Count of cells with significant two-sided local p values and the prespecified expected sign",
        "field_null": "One detrended Gaussian AR(1) CPUE surrogate per full replicate",
        "local_test": "Two-sided effective-N t test",
        "field_test": ("Equal-tail two-sided empirical Monte Carlo test: "
                        "min(1, 2 * min(p_lower, p_upper)); both tails "
                        "include ties and use the plus-one correction."),
        "field_alpha": FIELD_ALPHA,
        "local_alpha": LOCAL_ALPHA,
        **{
            f"field_p_two_sided_{row.scope}": float(row.p_field_two_sided)
            for row in summary.itertuples(index=False)
        },
    })
    dataset.to_netcdf(OUT_DIR / f"{stem}_maps.nc")

    print("\nDSAD POLE-COUNT MONTE CARLO FIELD TEST")
    print(summary[[
        "scope", "observed_count", "usable_sst_cells",
        "null_lower_critical_count", "null_upper_critical_count",
        "MC_lower_tail_exceedances_with_ties",
        "MC_upper_tail_exceedances_with_ties", "p_field_two_sided",
    ]].to_string(index=False))
    print(f"Tables and NetCDF saved to: {OUT_DIR}")


# =============================================================================
# 10. Correlation map and field-null distribution
# =============================================================================
def plot_results(lon, lat, correlation, field_result):
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import cartopy.mpl.ticker as cticker
    from cartopy.util import add_cyclic_point

    summary = field_result["summary"].iloc[0]
    p_field = summary["p_field_two_sided"]
    plt.rcParams.update({
        "font.size": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
    })
    r_cyclic, lon_cyclic = add_cyclic_point(correlation, coord=lon, axis=-1)
    lon_grid, lat_grid = np.meshgrid(lon_cyclic, lat)
    fig = plt.figure(figsize=(7.2, 4.8), dpi=DPI)
    ax = fig.add_subplot(
        1, 1, 1, projection=ccrs.PlateCarree(central_longitude=200)
    )
    ax.set_extent(
        [LEFT_LON, RIGHT_LON, LOWER_LAT, UPPER_LAT],
        crs=ccrs.PlateCarree()
    )
    missing_south = np.where(
        (lat_grid <= -60) & ~np.isfinite(r_cyclic), 1.0, np.nan
    )
    if np.isfinite(missing_south).any():
        ax.contourf(
            lon_grid, lat_grid, missing_south,
            levels=[0.5, 1.5], colors=["silver"],
            transform=ccrs.PlateCarree(), zorder=1
        )
    filled = ax.contourf(
        lon_grid, lat_grid, r_cyclic,
        levels=np.arange(-0.5, 0.6, 0.1), extend="both",
        cmap=plt.cm.RdBu_r, transform=ccrs.PlateCarree(), zorder=2
    )
    ax.add_feature(
        cfeature.LAND, edgecolor="black", facecolor="dimgray", zorder=4
    )
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7, zorder=5)
    lon_base, lat_base = np.meshgrid(lon, lat)
    dots = field_result["observed_marks"]
    if dots.any():
        ax.scatter(
            lon_base[dots], lat_base[dots],
            color="black", marker=".", s=10, linewidths=0,
            transform=ccrs.PlateCarree(), zorder=7
        )
    ax.set_xticks(
        np.arange(LEFT_LON, RIGHT_LON, 30), crs=ccrs.PlateCarree()
    )
    ax.set_yticks(
        np.arange(LOWER_LAT, UPPER_LAT + 1, 20), crs=ccrs.PlateCarree()
    )
    ax.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    ax.yaxis.set_major_formatter(cticker.LatitudeFormatter())
    for _, (west, east, south, north), _ in DSAD_POLES:
        ax.add_patch(patches.Rectangle(
            (west, south), east - west, north - south,
            linewidth=1.5, edgecolor="black", facecolor="none",
            transform=ccrs.PlateCarree(), zorder=6
        ))
    ax.set_title(
        f"SST(t-1) vs YFT CPUE(t); two-sided DSAD field p = {p_field:.4f}",
        loc="left", fontsize=11, pad=10
    )
    status = "significant" if summary["field_significant"] else "not significant"
    ax.text(
        0.02, 0.02,
        f"Significant pole cells with expected sign: {int(dots.sum())}\n"
        f"Two-sided field test at alpha={FIELD_ALPHA:g}: {status}",
        transform=ax.transAxes, fontsize=8, zorder=9,
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2)
    )
    fig.colorbar(filled, ax=ax, orientation="vertical", shrink=0.85, label="r")
    fig.text(
        0.12, 0.025,
        f"Dots: two-sided p < {LOCAL_ALPHA:g} and expected sign within each box.\n"
        "Field p is an equal-tail two-sided Monte Carlo probability based on both tails of the AR(1) null distribution.",
        fontsize=8
    )
    if SAVE_FIGURE:
        OUTPUT_FIGURE.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUTPUT_FIGURE, dpi=DPI, bbox_inches="tight")

    null_fig, null_ax = plt.subplots(figsize=(6.0, 4.0), dpi=DPI)
    null_ax.hist(
        field_result["null_counts"]["combined"], bins=40, density=True,
        color="0.75", edgecolor="white", linewidth=0.4
    )
    null_ax.axvline(
        summary["observed_count"], color="#B24A3A", linewidth=1.8,
        label=f"Observed count = {int(summary['observed_count'])}"
    )
    null_ax.axvline(
        summary["null_lower_critical_count"], color="0.35", linestyle=":",
        linewidth=1.2,
        label=f"Null {100*(FIELD_ALPHA/2):g}th percentile"
    )
    null_ax.axvline(
        summary["null_upper_critical_count"], color="0.2", linestyle="--",
        linewidth=1.2,
        label=f"Null {100*(1-FIELD_ALPHA/2):g}th percentile"
    )
    null_ax.set_xlabel("Significant pole cells with expected sign")
    null_ax.set_ylabel("Probability density")
    null_ax.set_title(
        f"AR(1) DSAD pole-count test: two-sided p = {p_field:.4f}", loc="left"
    )
    null_ax.legend(frameon=False, fontsize=9)
    null_ax.spines["top"].set_visible(False)
    null_ax.spines["right"].set_visible(False)
    null_fig.tight_layout()
    if SAVE_FIGURE:
        OUTPUT_NULL_FIGURE.parent.mkdir(parents=True, exist_ok=True)
        null_fig.savefig(OUTPUT_NULL_FIGURE, dpi=DPI, bbox_inches="tight")
        print(f"Correlation figure: {OUTPUT_FIGURE}")
        print(f"Field-null figure: {OUTPUT_NULL_FIGURE}")
    if SHOW_FIGURE:
        plt.show()
    else:
        plt.close(fig)
        plt.close(null_fig)


# =============================================================================
# 11. Run
# =============================================================================
def main():
    lon, lat, monthly = read_monthly_sst()
    sst_lagged = preprocess_sst(monthly)
    _, yft_cpue = read_yft_cpue()
    domain = region_mask(lon, lat, LEFT_LON, RIGHT_LON, LOWER_LAT, UPPER_LAT)
    pole_codes = pole_region_codes(lon, lat)

    field_result = monte_carlo_field_test(sst_lagged, yft_cpue, pole_codes)
    maps = local_correlation_maps(sst_lagged, yft_cpue, domain | (pole_codes > 0))
    save_results(lon, lat, domain, pole_codes, maps, field_result)
    plot_results(lon, lat, np.where(domain, maps["correlation"], np.nan), field_result)


if __name__ == "__main__":
    main()
