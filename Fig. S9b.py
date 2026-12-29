# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Grid-point partial correlation between a climate index and sea-surface
temperature (SST), controlling for a second climate index.

Purpose
-------
This script evaluates the spatial relationship between a predictor climate
index (A; e.g., DSADI) and annual SST anomalies at each grid point, while
statistically controlling for a control climate index (C; e.g., SIOD).

At each SST grid point, the script:
1. Regresses the predictor index and SST series separately onto the control
   index using ordinary least squares (OLS).
2. Calculates the Pearson correlation between the two sets of residuals.
3. Estimates the effective sample size from the residual autocorrelations.
4. Calculates an approximate directional one-sided t-test p value, with
   the tail selected according to the sign of the observed partial
   correlation.

The script retains the original analysis definitions and statistical
calculations. It does not calculate the partial correlation between two
climate-index time series and does not generate an index-residual scatter plot.

Input data
----------
1. An annual-index CSV file with one row per reference year and at least:
   - YEAR_COLUMN: the reference year.
   - PREDICTOR_COLUMN: the predictor climate index (A).
   - CONTROL_COLUMN: the control climate index (C).

   The two index series must already be aligned to the reference-year
   convention used in this analysis. No additional shifting, detrending,
   or standardization is applied to these indices in this script.

2. Monthly SST NetCDF data in SST_DIR. The files must contain the SST
   variable specified by SST_VARIABLE and monthly time coordinates.
   The files may contain one month per file or multiple monthly records.
   The combined files must provide one record for every month from
   PREPROCESS_START_YEAR-01 through PREPROCESS_END_YEAR-12.

SST preprocessing
-----------------
1. Convert SST to degrees Celsius when the input is in Kelvin.
2. Remove the monthly climatology separately at each grid point using the
   complete preprocessing period.
3. Remove the linear trend separately from each grid-point monthly anomaly
   time series.
4. Calculate complete 12-month response-window means. The default window
   for reference year Y is April(Y)–March(Y+1). A grid-point annual mean is
   retained only when all 12 monthly values are available.

Statistical method
------------------
For each grid point, A and SST are separately regressed onto C, including
an intercept. The partial correlation is the Pearson correlation between
the two residual series.

The effective sample size is estimated from the residual autocorrelation
product approximation:

    1 / Neff = [1 + 2 * sum((1 - j/N) * rho_A(j) * rho_SST(j))] / N

The approximate degrees of freedom are:

    df = Neff - k - 2

where k is the number of independent control variables (one in this
analysis). The p value is directional: the upper tail is used for a
positive observed correlation and the lower tail for a negative observed
correlation. Consequently, applying the same ALPHA threshold to both
positive and negative correlations corresponds to a two-sided significance
level of 2 * ALPHA. This is pointwise inference; no spatial multiple-testing
correction or field-significance test is applied.

Outputs
-------
- SST_partial_correlation.nc:
  Partial-correlation coefficient, p value, effective sample size, and
  valid-pair count at each SST grid point.
- SST_annual_anomaly_detrended.nc:
  Annual, detrended SST anomaly fields for the response windows.
- time_alignment.csv:
  Start and end month of each annual SST response window.
- analysis_metadata.json:
  Input settings and key methodological choices.
- SST_partial_correlation.pdf and SST_partial_correlation.png:
  Map of the grid-point partial-correlation coefficients. Hatching marks
  grid points with pointwise p < ALPHA.

Dependencies
------------
Python 3.9 or later; numpy, pandas, xarray, matplotlib, scipy, and cartopy.

Run
---
Place the annual-index CSV and monthly SST NetCDF files in the project
data directory, review USER SETTINGS, and run this script.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from matplotlib.patches import Rectangle
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from scipy.stats import t as student_t


# =============================================================================
# USER SETTINGS
# =============================================================================

# Project-relative input and output directories.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# Annual climate-index data.
INDEX_FILE = DATA_DIR / "indices" / "annual_climate_indices.csv"
CSV_ENCODING = "utf-8"
YEAR_COLUMN = "year"

# Predictor index (A) and control index (C).
# The original scientific roles are retained; change column names if needed.
PREDICTOR_COLUMN = "DSADI"
CONTROL_COLUMN = "SIOD"

PREDICTOR_LABEL = "DSADI"
CONTROL_LABEL = "SIOD"

# Monthly SST NetCDF data.
SST_DIR = DATA_DIR / "sst"
SST_GLOB = "*.nc"
SST_VARIABLE = "sst"

# Set to "K" for Kelvin or "degC" for degrees Celsius.
SST_UNITS = "degC"

# Output directory.
OUTPUT_DIR = PROJECT_DIR / "output" / "SST_partial_correlation"

# Reference years for the annual climate-index series.
START_YEAR = 1969
END_YEAR = 2020

# Period used for monthly climatology and linear-trend estimation.
PREPROCESS_START_YEAR = 1967
PREPROCESS_END_YEAR = 2021

# SST response window for reference year Y:
# January(Y) + 3 months = April(Y) through March(Y+1).
SST_START_OFFSET = 3
WINDOW_MONTHS = 12

# Map domain: west, east, south, north (longitude in 0–360 degrees).
MAP_EXTENT = (20.0, 85.0, -60.0, -10.0)

# Optional reference boxes: west, east, south, north.
# Retain or edit these boxes according to the study domain.
REGION_BOXES = [
    (30.0, 60.0, -55.0, -40.0),
    (46.0, 81.0, -30.0, -16.0),
]

# Statistical and figure settings.
MIN_PAIRS = 10
ALPHA = 0.01
FIGURE_DPI = 500
SAVE_PDF = True
SAVE_PNG = True

# =============================================================================
# END OF USER SETTINGS
# =============================================================================


# =============================================================================
# 1. AUTOCORRELATION AND EFFECTIVE SAMPLE SIZE
# =============================================================================

def autocorrelation(values, max_lag=None):
    """Estimate autocorrelation while retaining missing-year positions."""
    values = np.asarray(values, dtype=float)
    n_time = len(values)

    if max_lag is None:
        max_lag = n_time - 2
    max_lag = min(max_lag, n_time - 2)

    if max_lag < 1:
        return np.array([1.0])

    acf = np.full(max_lag + 1, np.nan)
    acf[0] = 1.0

    for lag in range(1, max_lag + 1):
        values_0_all = values[:-lag]
        values_1_all = values[lag:]
        valid = np.isfinite(values_0_all) & np.isfinite(values_1_all)

        values_0 = values_0_all[valid]
        values_1 = values_1_all[valid]

        if (
            len(values_0) < 3
            or np.std(values_0) == 0
            or np.std(values_1) == 0
        ):
            continue

        acf[lag] = np.corrcoef(values_0, values_1)[0, 1]

    return acf


def effective_sample_size(x, y):
    """
    Estimate effective sample size from the autocorrelation product
    approximation, preserving the original annual-grid calculation.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if len(x) != len(y):
        return np.nan, np.nan, np.nan

    paired = np.isfinite(x) & np.isfinite(y)
    n_pair = int(paired.sum())

    if n_pair < 5:
        return np.nan, np.nan, np.nan
    if np.std(x[paired]) == 0 or np.std(y[paired]) == 0:
        return np.nan, np.nan, np.nan

    max_lag = min(n_pair - 1, len(x) - 2)
    acf_x = autocorrelation(x, max_lag)
    acf_y = autocorrelation(y, max_lag)

    weighted_sum = 0.0

    for lag in range(1, max_lag + 1):
        rho_x = acf_x[lag]
        rho_y = acf_y[lag]

        if np.isfinite(rho_x) and np.isfinite(rho_y):
            weighted_sum += (
                (1.0 - lag / n_pair) * rho_x * rho_y
            )

    inverse_neff = (1.0 + 2.0 * weighted_sum) / n_pair

    if not np.isfinite(inverse_neff) or inverse_neff <= 0:
        return np.nan, np.nan, np.nan

    neff = min(1.0 / inverse_neff, float(n_pair))
    rho_x_lag1 = acf_x[1] if len(acf_x) > 1 else np.nan
    rho_y_lag1 = acf_y[1] if len(acf_y) > 1 else np.nan

    return neff, rho_x_lag1, rho_y_lag1


# =============================================================================
# 2. PARTIAL CORRELATION STATISTICS
# =============================================================================

def calculate_residuals(predictor, response, control):
    """
    Remove the linear influence of the control series from the predictor
    and response using OLS, while retaining missing-year positions.
    """
    predictor = np.asarray(predictor, dtype=float)
    response = np.asarray(response, dtype=float)
    control = np.asarray(control, dtype=float)

    valid = (
        np.isfinite(predictor)
        & np.isfinite(response)
        & np.isfinite(control)
    )
    n = int(valid.sum())

    predictor_residual = np.full(predictor.shape, np.nan)
    response_residual = np.full(response.shape, np.nan)

    if n < MIN_PAIRS:
        return predictor_residual, response_residual, n, 0

    # Standardize the control series for numerical stability.
    # This does not change the OLS residuals.
    z = control[valid] - control[valid].mean()
    standard_deviation = z.std()

    if standard_deviation > 0:
        z = z / standard_deviation

    design = np.column_stack([np.ones(n), z])
    n_controls = np.linalg.matrix_rank(design) - 1

    for values, residual_output in (
        (predictor, predictor_residual),
        (response, response_residual),
    ):
        coefficients = np.linalg.lstsq(
            design,
            values[valid],
            rcond=None,
        )[0]
        residual_output[valid] = values[valid] - design @ coefficients

        # The correlation is undefined if the control explains all variation.
        tolerance = 1e-12 * max(1.0, np.std(values[valid]))
        if np.std(residual_output[valid]) <= tolerance:
            residual_output[:] = np.nan

    return predictor_residual, response_residual, n, n_controls


def partial_correlation_statistics(predictor, response, control):
    """
    Calculate the grid-point partial correlation, effective sample size,
    valid-pair count, and approximate directional one-sided p value.

    The upper or lower tail is selected according to the sign of the
    observed partial correlation, matching the original analysis.
    """
    residual_predictor, residual_response, n, n_controls = (
        calculate_residuals(predictor, response, control)
    )

    valid = (
        np.isfinite(residual_predictor)
        & np.isfinite(residual_response)
    )

    if valid.sum() < MIN_PAIRS:
        return np.nan, np.nan, np.nan, float(n)

    r = float(np.clip(
        np.corrcoef(
            residual_predictor[valid],
            residual_response[valid],
        )[0, 1],
        -1.0,
        1.0,
    ))

    neff, _, _ = effective_sample_size(
        residual_predictor,
        residual_response,
    )

    degrees_of_freedom = neff - n_controls - 2
    p_value = np.nan

    if np.isfinite(degrees_of_freedom) and degrees_of_freedom > 0:
        if abs(r) >= 1.0:
            statistic = np.inf if r > 0 else -np.inf
        else:
            statistic = r * np.sqrt(
                degrees_of_freedom / (1.0 - r**2)
            )

        # Directional one-sided test: select the tail from the observed sign.
        if r >= 0:
            p_value = student_t.sf(
                statistic,
                df=degrees_of_freedom,
            )
        else:
            p_value = student_t.cdf(
                statistic,
                df=degrees_of_freedom,
            )

    return r, float(p_value), neff, float(n)


# =============================================================================
# 3. SST INPUT AND PREPROCESSING
# =============================================================================

def detrend_1d(values):
    """Remove a linear trend from one monthly grid-point time series."""
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    result = np.full(values.shape, np.nan)

    if valid.sum() >= 3:
        time = np.arange(values.size, dtype=float)
        fit = np.polyfit(time[valid], values[valid], 1)
        result[valid] = values[valid] - np.polyval(fit, time[valid])

    return result


def read_and_preprocess_sst():
    """
    Read monthly SST files, standardize coordinates, remove the monthly
    climatology, and detrend each grid-point monthly anomaly series.
    """
    west, east, south, north = MAP_EXTENT
    sst_arrays = []

    input_files = sorted(SST_DIR.glob(SST_GLOB))
    if not input_files:
        raise FileNotFoundError(
            f"No NetCDF files matching {SST_GLOB!r} were found in {SST_DIR}."
        )

    for file_path in input_files:
        with xr.open_dataset(file_path) as dataset:
            if SST_VARIABLE not in dataset:
                raise KeyError(
                    f"Variable {SST_VARIABLE!r} was not found in {file_path}."
                )

            sst = dataset[SST_VARIABLE]

            coordinate_aliases = {
                "latitude": "lat",
                "longitude": "lon",
                "valid_time": "time",
            }
            rename_map = {
                old: new
                for old, new in coordinate_aliases.items()
                if old in sst.dims and new not in sst.dims
            }
            if rename_map:
                sst = sst.rename(rename_map)

            if "time" not in sst.dims:
                sst = sst.expand_dims("time")

            for dimension in tuple(sst.dims):
                if dimension not in ("time", "lat", "lon"):
                    sst = sst.squeeze(dimension, drop=True)

            required_dimensions = {"time", "lat", "lon"}
            if not required_dimensions.issubset(set(sst.dims)):
                raise ValueError(
                    f"SST data must contain time, lat, and lon dimensions; "
                    f"received {sst.dims} in {file_path}."
                )

            sst = sst.sel(time=slice(
                f"{PREPROCESS_START_YEAR}-01-01",
                f"{PREPROCESS_END_YEAR}-12-31",
            ))

            if sst.sizes["time"] == 0:
                continue

            sst = sst.assign_coords(lon=sst.lon % 360)
            sst = sst.sortby("lon").sortby("lat")
            sst = sst.sel(
                lon=slice(west, east),
                lat=slice(south, north),
            )

            sst_arrays.append(
                sst.transpose("time", "lat", "lon").load()
            )

    if not sst_arrays:
        raise FileNotFoundError(
            "No SST records were found within the requested preprocessing period."
        )

    sst = xr.concat(
        sst_arrays,
        dim="time",
        join="exact",
    ).sortby("time")

    actual_months = pd.DatetimeIndex(sst.time.values).to_period("M")
    expected_months = pd.period_range(
        f"{PREPROCESS_START_YEAR}-01",
        f"{PREPROCESS_END_YEAR}-12",
        freq="M",
    )

    if not actual_months.equals(expected_months):
        raise ValueError(
            "The combined SST data must contain exactly one record for "
            "every required month, with no missing or duplicate months."
        )

    sst = sst.assign_coords(
        time=expected_months.to_timestamp()
    )

    if SST_UNITS == "K":
        sst = sst - 273.15
    elif SST_UNITS != "degC":
        raise ValueError("SST_UNITS must be either 'K' or 'degC'.")

    # Remove the monthly climatology separately at each grid point.
    monthly_anomalies = (
        sst.groupby("time.month")
        - sst.groupby("time.month").mean("time", skipna=True)
    )

    # Remove the linear trend separately at each grid point.
    detrended_anomalies = xr.apply_ufunc(
        detrend_1d,
        monthly_anomalies,
        input_core_dims=[["time"]],
        output_core_dims=[["time"]],
        vectorize=True,
        output_dtypes=[float],
    ).transpose("time", "lat", "lon")

    detrended_anomalies.name = "sst_monthly_anomaly_detrended"
    detrended_anomalies.attrs.update({
        "units": "degC",
        "preprocessing": (
            "Monthly climatology removed, followed by grid-point linear "
            "detrending over the specified preprocessing period."
        ),
    })

    return detrended_anomalies


def calculate_annual_sst_windows(monthly_sst, reference_years):
    """
    Calculate complete 12-month SST means for each reference year.

    With SST_START_OFFSET=3, the default window is April(Y)–March(Y+1).
    """
    annual_fields = []
    time_alignment = []

    for year in reference_years:
        start_month = (
            pd.Period(f"{year}-01", freq="M")
            + SST_START_OFFSET
        )
        months = pd.period_range(
            start_month,
            periods=WINDOW_MONTHS,
            freq="M",
        )

        window = monthly_sst.sel(
            time=months.to_timestamp()
        )

        annual_mean = window.mean(
            "time",
            skipna=True,
        ).where(
            window.count("time") == WINDOW_MONTHS
        )

        annual_fields.append(
            annual_mean.expand_dims(year=[year])
        )

        time_alignment.append({
            "reference_year": year,
            "SST_window_start": str(months[0]),
            "SST_window_end": str(months[-1]),
        })

    annual_sst = xr.concat(
        annual_fields,
        dim="year",
    )
    annual_sst = annual_sst.transpose(
        "year", "lat", "lon"
    ).rename("sst")

    annual_sst.attrs.update({
        "units": "degC",
        "preprocessing": (
            "Monthly climatology removed; monthly linear trend removed; "
            "complete 12-month response-window mean."
        ),
        "year_definition": "Climate-index reference year",
        "response_window": (
            f"{SST_START_OFFSET + 1}-month offset from January(Y), "
            f"{WINDOW_MONTHS}-month window"
        ),
    })

    return annual_sst, pd.DataFrame(time_alignment)


# =============================================================================
# 4. READ AND VALIDATE ANNUAL CLIMATE INDICES
# =============================================================================

def read_annual_indices():
    """Read and validate the predictor and control climate-index series."""
    if not INDEX_FILE.exists():
        raise FileNotFoundError(
            f"Annual-index CSV not found: {INDEX_FILE}"
        )

    table = pd.read_csv(
        INDEX_FILE,
        encoding=CSV_ENCODING,
    )

    required_columns = [
        YEAR_COLUMN,
        PREDICTOR_COLUMN,
        CONTROL_COLUMN,
    ]
    missing_columns = [
        column for column in required_columns
        if column not in table.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Required columns are missing from the annual-index CSV: "
            f"{missing_columns}."
        )

    table = table[required_columns].copy()
    table[YEAR_COLUMN] = pd.to_numeric(
        table[YEAR_COLUMN],
        errors="raise",
    )

    if table[YEAR_COLUMN].isna().any():
        raise ValueError("The annual-index year column contains missing values.")

    if not np.allclose(
        table[YEAR_COLUMN].to_numpy(dtype=float),
        np.round(table[YEAR_COLUMN].to_numpy(dtype=float)),
    ):
        raise ValueError("The annual-index year column must contain integer years.")

    table[YEAR_COLUMN] = table[YEAR_COLUMN].astype(int)

    if table[YEAR_COLUMN].duplicated().any():
        raise ValueError("Duplicate years were found in the annual-index CSV.")

    table = table.set_index(YEAR_COLUMN).sort_index()
    table = table.apply(pd.to_numeric, errors="raise")

    reference_years = np.arange(
        START_YEAR,
        END_YEAR + 1,
    )
    table = table.reindex(reference_years)

    predictor = table[PREDICTOR_COLUMN].to_numpy(dtype=float)
    control = table[CONTROL_COLUMN].to_numpy(dtype=float)

    if not np.isfinite(predictor).all():
        raise ValueError(
            "The predictor index must contain finite values for every "
            "configured reference year."
        )
    if not np.isfinite(control).all():
        raise ValueError(
            "The control index must contain finite values for every "
            "configured reference year."
        )

    return reference_years, predictor, control


# =============================================================================
# 5. GRID-POINT PARTIAL-CORRELATION ANALYSIS
# =============================================================================

def calculate_spatial_partial_correlation(
    predictor,
    annual_sst,
    control,
):
    """Apply the partial-correlation calculation independently at each grid point."""
    predictor_array = xr.DataArray(
        predictor,
        dims="year",
        coords={"year": annual_sst.year},
        name=PREDICTOR_COLUMN,
    )

    control_array = xr.DataArray(
        control,
        dims="year",
        coords={"year": annual_sst.year},
        name=CONTROL_COLUMN,
    )

    r_map, p_map, neff_map, n_map = xr.apply_ufunc(
        partial_correlation_statistics,
        predictor_array,
        annual_sst,
        control_array,
        input_core_dims=[
            ["year"],
            ["year"],
            ["year"],
        ],
        output_core_dims=[
            [],
            [],
            [],
            [],
        ],
        vectorize=True,
        output_dtypes=[
            float,
            float,
            float,
            float,
        ],
        join="exact",
    )

    spatial = xr.Dataset({
        "partial_r": r_map,
        "p": p_map,
        "neff": neff_map,
        "n": n_map,
    }).transpose("lat", "lon")

    spatial.attrs.update({
        "predictor": PREDICTOR_COLUMN,
        "response": "SST",
        "control": CONTROL_COLUMN,
        "statistical_method": (
            "Grid-point partial Pearson correlation based on OLS residuals."
        ),
        "effective_sample_size": (
            "Residual autocorrelation-product approximation."
        ),
        "p_value_method": (
            "Approximate directional one-sided t test; the tail is selected "
            "according to the sign of the observed partial correlation."
        ),
        "degrees_of_freedom": "Neff - k - 2",
        "pointwise_alpha": ALPHA,
        "multiple_testing": "Not adjusted",
        "field_significance": "Not assessed",
    })

    return spatial


# =============================================================================
# 6. SAVE RESULTS AND ANALYSIS METADATA
# =============================================================================

def save_analysis_outputs(
    spatial,
    annual_sst,
    time_alignment,
):
    """Save gridded statistics, annual SST fields, alignment, and metadata."""
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    spatial.to_netcdf(
        OUTPUT_DIR / "SST_partial_correlation.nc"
    )

    annual_sst.to_netcdf(
        OUTPUT_DIR / "SST_annual_anomaly_detrended.nc"
    )

    time_alignment.to_csv(
        OUTPUT_DIR / "time_alignment.csv",
        index=False,
    )

    metadata = {
        "predictor_index": PREDICTOR_COLUMN,
        "control_index": CONTROL_COLUMN,
        "reference_years": [START_YEAR, END_YEAR],
        "sst_preprocessing_period": [
            PREPROCESS_START_YEAR,
            PREPROCESS_END_YEAR,
        ],
        "sst_variable": SST_VARIABLE,
        "sst_units": "degC",
        "sst_response_window": (
            "April of reference year through March of the following year"
            if SST_START_OFFSET == 3 and WINDOW_MONTHS == 12
            else {
                "start_offset_months": SST_START_OFFSET,
                "window_length_months": WINDOW_MONTHS,
            }
        ),
        "map_extent_0_360": MAP_EXTENT,
        "minimum_valid_pairs": MIN_PAIRS,
        "alpha": ALPHA,
        "effective_sample_size": (
            "Autocorrelation-product approximation calculated from "
            "the residual predictor and residual SST series."
        ),
        "p_value_method": (
            "Directional one-sided t test, with the tail selected according "
            "to the observed partial-correlation sign."
        ),
        "interpretation_of_alpha": (
            "Applying alpha separately to positive and negative correlations "
            "corresponds to a two-sided significance level of 2*alpha."
        ),
        "multiple_testing_correction": "None",
        "field_significance_test": "Not performed",
        "input_index_file": str(INDEX_FILE),
        "input_sst_directory": str(SST_DIR),
        "sst_file_pattern": SST_GLOB,
    }

    metadata_path = OUTPUT_DIR / "analysis_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print(f"Gridded statistics saved to: {OUTPUT_DIR / 'SST_partial_correlation.nc'}")
    print(f"Annual SST fields saved to: {OUTPUT_DIR / 'SST_annual_anomaly_detrended.nc'}")
    print(f"Time-alignment table saved to: {OUTPUT_DIR / 'time_alignment.csv'}")
    print(f"Analysis metadata saved to: {metadata_path}")


# =============================================================================
# 7. PLOT THE GRID-POINT PARTIAL-CORRELATION MAP
# =============================================================================

def plot_partial_correlation_map(spatial):
    """Plot the grid-point partial-correlation field and pointwise significance."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })

    figure = plt.figure(
        figsize=(7.0, 5.0),
        dpi=FIGURE_DPI,
    )
    axis = figure.add_subplot(
        1,
        1,
        1,
        projection=ccrs.PlateCarree(),
    )

    axis.set_extent(
        MAP_EXTENT,
        crs=ccrs.PlateCarree(),
    )

    filled = axis.contourf(
        spatial.lon,
        spatial.lat,
        spatial.partial_r,
        levels=np.linspace(-1.0, 1.0, 21),
        cmap="RdBu_r",
        extend="neither",
        transform=ccrs.PlateCarree(),
    )

    # Hatching indicates pointwise significance only.
    significant = xr.where(
        spatial.p < ALPHA,
        1.0,
        np.nan,
    )

    if np.isfinite(significant.values).any():
        axis.contourf(
            spatial.lon,
            spatial.lat,
            significant,
            levels=[0.5, 1.5],
            colors="none",
            hatches=[".."],
            transform=ccrs.PlateCarree(),
        )

    axis.add_feature(
        cfeature.LAND,
        facecolor="#d9d9d9",
        edgecolor="none",
        zorder=3,
    )
    axis.coastlines(
        linewidth=0.6,
        zorder=4,
    )

    west, east, south, north = MAP_EXTENT

    axis.set_xticks(
        np.arange(
            np.ceil(west / 20) * 20,
            east + 0.1,
            20,
        ),
        crs=ccrs.PlateCarree(),
    )
    axis.set_yticks(
        np.arange(
            np.ceil(south / 20) * 20,
            north + 0.1,
            20,
        ),
        crs=ccrs.PlateCarree(),
    )

    axis.xaxis.set_major_formatter(
        LongitudeFormatter()
    )
    axis.yaxis.set_major_formatter(
        LatitudeFormatter()
    )

    # Add the predefined reference boxes.
    for box_west, box_east, box_south, box_north in REGION_BOXES:
        axis.add_patch(
            Rectangle(
                (box_west, box_south),
                box_east - box_west,
                box_north - box_south,
                facecolor="none",
                edgecolor="black",
                linewidth=1.0,
                transform=ccrs.PlateCarree(),
                zorder=5,
            )
        )

    axis.set_title(
        f"{PREDICTOR_LABEL}–SST partial correlation, "
        f"controlling for {CONTROL_LABEL}",
        loc="left",
        fontsize=10,
    )

    colorbar = figure.colorbar(
        filled,
        ax=axis,
        orientation="vertical",
        shrink=0.85,
        pad=0.04,
    )
    colorbar.set_label("Partial correlation coefficient")

    figure.tight_layout()

    if SAVE_PDF:
        pdf_path = OUTPUT_DIR / "SST_partial_correlation.pdf"
        figure.savefig(
            pdf_path,
            dpi=FIGURE_DPI,
            bbox_inches="tight",
        )
        print(f"PDF figure saved to: {pdf_path}")

    if SAVE_PNG:
        png_path = OUTPUT_DIR / "SST_partial_correlation.png"
        figure.savefig(
            png_path,
            dpi=FIGURE_DPI,
            bbox_inches="tight",
        )
        print(f"PNG figure saved to: {png_path}")

    plt.show()
    plt.close(figure)


# =============================================================================
# 8. MAIN WORKFLOW
# =============================================================================

def main():
    """Run the SST grid-point partial-correlation analysis."""
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    reference_years, predictor, control = read_annual_indices()

    print(
        f"Reference years: {START_YEAR}–{END_YEAR}; "
        f"number of annual samples: {len(reference_years)}."
    )
    print(
        f"Predictor: {PREDICTOR_COLUMN}; "
        f"control: {CONTROL_COLUMN}."
    )

    monthly_sst = read_and_preprocess_sst()

    annual_sst, time_alignment = calculate_annual_sst_windows(
        monthly_sst,
        reference_years,
    )

    spatial = calculate_spatial_partial_correlation(
        predictor,
        annual_sst,
        control,
    )

    save_analysis_outputs(
        spatial,
        annual_sst,
        time_alignment,
    )

    plot_partial_correlation_map(spatial)

    n_significant = int(
        np.isfinite(spatial.p.where(spatial.p < ALPHA)).sum().item()
    )
    n_valid = int(
        np.isfinite(spatial.partial_r).sum().item()
    )

    print("\nSST grid-point partial-correlation analysis completed.")
    print(f"Valid grid points: {n_valid}")
    print(
        f"Grid points with pointwise p < {ALPHA:g}: "
        f"{n_significant}"
    )
    print(f"Outputs saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
