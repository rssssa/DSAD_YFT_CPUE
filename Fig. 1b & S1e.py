# -*- coding: utf-8 -*-
"""
@author: zgj
"""
# =============================================================================
# SST–YFT CPUE lagged correlation analysis (1969–2021)
#
# SST predictor: annual SST anomalies during 1969–2020 (t−1).
# YFT response: annual CPUE during 1970–2021 (t).
#
# SST preprocessing:
# Sea-ice masking -> monthly climatology removal ->
# grid-point linear detrending of the monthly anomaly series ->
# annual mean anomalies.
#
# Grid-point Pearson correlations between SST(t−1) and YFT CPUE(t).
# Statistical significance is assessed using a two-sided t test
# with autocorrelation-adjusted effective degrees of freedom.
#
# Outputs:
# SST–YFT correlation maps for original and interpolated CPUE.
# Hatching: two-sided p < 0.05.
# Contours: two-sided p = 0.10 (solid for positive r, dashed for negative r).
# =============================================================================
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.mpl.ticker as cticker
from cartopy.util import add_cyclic_point
from matplotlib.colors import ListedColormap
from scipy.stats import pearsonr, t as t_dist
# =============================================================================
# 0. USER SETTINGS
# =============================================================================
# --- Project and input data paths --------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# Reference monthly SST NetCDF file used to read the longitude and latitude
# coordinates. Set this to one of the monthly SST files in SST_DATA_DIR.
REFERENCE_SST_FILE = DATA_DIR / "sst" / "your_reference_sst_file.nc"

# Directory containing all monthly SST NetCDF files for the analysis period.
# Files should be named so that alphabetical sorting follows chronological order.
SST_DATA_DIR = DATA_DIR / "sst"

# CSV file containing the annual YFT CPUE indices (original and interpolated).
YFT_CSV_FILE = DATA_DIR / "your_yft_cpue_data.csv"

CSV_ENCODING = "gbk"                         # Use "utf-8" if required by the input CSV.
YFT_ORIGINAL_COLUMN = "yft_raw"             # Column containing the original YFT CPUE index.
YFT_INTERPOLATED_COLUMN = "yft_inter"       # Column containing the interpolated YFT CPUE index.
YFT_YEAR_COLUMN = "year"                    # Year column in the CSV (optional).

# --- Output ------------------------------------------------------------------
OUTPUT_DIR = PROJECT_DIR / "output"
OUTPUT_FIGURE_ORIGINAL = OUTPUT_DIR / "SST_YFT_correlation_original.pdf"
OUTPUT_FIGURE_INTERPOLATED = OUTPUT_DIR / "SST_YFT_correlation_interpolated.pdf"
SAVE_FIGURE = True
FIGURE_DPI = 300
FIGURE_FORMAT = "pdf"                       # "pdf" or "png"

# --- Time range --------------------------------------------------------------
# The full SST record spans FULL_START_YEAR to FULL_END_YEAR.
# We retain START_YEAR to END_YEAR (t-1), paired with YFT for t.
FULL_START_YEAR, FULL_END_YEAR = 1967, 2021
START_YEAR, END_YEAR = 1969, 2020

# --- SST grid and masking ----------------------------------------------------
EXPECTED_NLAT, EXPECTED_NLON = 89, 180
ICE_VALUE = -1.8

# --- Plot domain (longitude in 0-360 convention) -----------------------------
LEFT_LON, RIGHT_LON = 250, 345
LOWER_LAT, UPPER_LAT = -70, -10

# --- Significance thresholds -------------------------------------------------
HATCH_ALPHA = 0.05
CONTOUR_ALPHA = 0.10

# --- Analysis region boxes ---------------------------------------------------
ANALYSIS_BOXES = [
    (262, -65, 59, 19),
    (310, -36, 30, 12),
]


# =============================================================================
# 1. Derived constants and input checks
# =============================================================================
N_FULL_YEARS = FULL_END_YEAR - FULL_START_YEAR + 1
N_YEARS = END_YEAR - START_YEAR + 1
N_MONTHS = N_YEARS * 12
SST_YEARS = np.arange(START_YEAR, END_YEAR + 1)
YFT_YEARS = np.arange(START_YEAR + 1, END_YEAR + 2)

# Minimum number of valid months required for the per-cell monthly detrending
# (36 months = 3 years, equivalent to the previous ">= 3 valid years" rule).
MIN_VALID_MONTHS = 36

if not REFERENCE_SST_FILE.exists():
    raise FileNotFoundError(
        f"Reference SST file not found: {REFERENCE_SST_FILE}. "
        "Update REFERENCE_SST_FILE in the USER SETTINGS section."
    )
if not SST_DATA_DIR.exists():
    raise FileNotFoundError(
        f"SST directory not found: {SST_DATA_DIR}. "
        "Update SST_DATA_DIR in the USER SETTINGS section."
    )
if not YFT_CSV_FILE.exists():
    raise FileNotFoundError(
        f"YFT CSV not found: {YFT_CSV_FILE}. "
        "Update YFT_CSV_FILE in the USER SETTINGS section."
    )


# =============================================================================
# 2. Read coordinates and identify monthly SST files
# =============================================================================
with xr.open_dataset(REFERENCE_SST_FILE) as reference_ds:
    lon = reference_ds["lon"].values
    lat = reference_ds["lat"].values

filelist = sorted(SST_DATA_DIR.glob("*.nc"))
expected_n_files = N_FULL_YEARS * 12
if len(filelist) != expected_n_files:
    raise ValueError(
        f"Expected {expected_n_files} monthly files for "
        f"{FULL_START_YEAR}-{FULL_END_YEAR}, but found {len(filelist)}. "
        "Check the directory and file list."
    )
print(f"Monthly NetCDF files found: {len(filelist)}")


# =============================================================================
# 3. Read monthly SST and select the t-1 window
# =============================================================================
def fast_list2arr(data, offset=None, dtype=None):
    """Stack a list of 2-D arrays into a 3-D array."""
    num = len(data)
    out_data = np.empty(
        (num,) + data[0].shape,
        dtype=dtype if dtype else data[0].dtype,
    )
    for i in range(num):
        out_data[i] = data[i] if offset is None else data[i] - offset
    return out_data


t2m_all = []
for file in filelist:
    with xr.open_dataset(file) as f:
        t2m = f["sst"].data.reshape(EXPECTED_NLAT, EXPECTED_NLON)
        if t2m.shape != (EXPECTED_NLAT, EXPECTED_NLON):
            raise ValueError(
                f"Unexpected SST shape in {file.name}: {t2m.shape}; "
                f"expected ({EXPECTED_NLAT}, {EXPECTED_NLON})."
            )
        t2m_all.append(t2m)

sst_monthly = fast_list2arr(t2m_all, offset=None, dtype=None)
print("Full monthly SST array shape:", sst_monthly.shape)

# Select the START_YEAR to END_YEAR window.
start_month = (START_YEAR - FULL_START_YEAR) * 12
end_month = start_month + N_YEARS * 12
sst_monthly = sst_monthly[start_month:end_month, :, :]
print("Selected monthly SST array shape:", sst_monthly.shape)

sst_monthly = sst_monthly.reshape(
    N_YEARS, 12, EXPECTED_NLAT, EXPECTED_NLON
).astype(float)


# =============================================================================
# 4. Mask sea ice and remove the seasonal cycle (monthly anomalies)
# =============================================================================
ice_mask = np.isclose(sst_monthly, ICE_VALUE)
sst_monthly[ice_mask] = np.nan

# If any month in a given year and grid cell is sea ice, mask all 12 months.
ice_any_month = ice_mask.any(axis=1)
sst_monthly[np.broadcast_to(ice_any_month[:, None, :, :], sst_monthly.shape)] = np.nan

with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=RuntimeWarning)
    monthly_climatology = np.nanmean(sst_monthly, axis=0)

# Removing the monthly climatology first is required so that the subsequent
# linear fit is not dominated by the seasonal cycle.
sst_monthly_anomaly = sst_monthly - monthly_climatology[None, :, :, :]


# =============================================================================
# 5. Detrend the monthly anomaly series at each grid cell, then average to annual
# =============================================================================
# Time axis: consecutive months from START_YEAR-01 to END_YEAR-12 (624 months).
MONTH_INDEX = np.arange(N_MONTHS, dtype=float)

monthly_flat = sst_monthly_anomaly.reshape(
    N_MONTHS, EXPECTED_NLAT, EXPECTED_NLON
)
monthly_detrended = np.full(monthly_flat.shape, np.nan, dtype=float)

for i in range(EXPECTED_NLAT):
    for j in range(EXPECTED_NLON):
        series = monthly_flat[:, i, j]
        valid = np.isfinite(series)
        if valid.sum() < MIN_VALID_MONTHS:
            continue
        coefficients = np.polyfit(MONTH_INDEX[valid], series[valid], deg=1)
        fitted_trend = np.polyval(coefficients, MONTH_INDEX[valid])
        monthly_detrended[valid, i, j] = series[valid] - fitted_trend

# Annual mean anomalies are formed AFTER the monthly detrending.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=RuntimeWarning)
    sst_detrended = np.nanmean(
        monthly_detrended.reshape(N_YEARS, 12, EXPECTED_NLAT, EXPECTED_NLON),
        axis=1,
    )

sst_lagged = sst_detrended


# =============================================================================
# 6. Read both YFT CPUE time series (1970-2021)
# =============================================================================
yft_data = pd.read_csv(YFT_CSV_FILE, encoding=CSV_ENCODING)

required = [YFT_ORIGINAL_COLUMN, YFT_INTERPOLATED_COLUMN]
missing = [name for name in required if name not in yft_data.columns]
if missing:
    raise KeyError(
        f"Missing YFT CPUE columns: {missing}. "
        f"Available CSV columns: {list(yft_data.columns)}. "
        "Update YFT_ORIGINAL_COLUMN and YFT_INTERPOLATED_COLUMN."
    )

if len(yft_data) != len(sst_lagged):
    raise ValueError(
        f"SST sample size ({len(sst_lagged)}) does not match "
        f"YFT sample size ({len(yft_data)})."
    )
if YFT_YEAR_COLUMN in yft_data.columns and not np.array_equal(
    pd.to_numeric(yft_data[YFT_YEAR_COLUMN], errors="coerce").to_numpy(),
    YFT_YEARS,
):
    raise ValueError(
        f"The '{YFT_YEAR_COLUMN}' column must be ordered "
        f"{YFT_YEARS[0]}-{YFT_YEARS[-1]}."
    )

yft_series = {
    "original": pd.to_numeric(yft_data[YFT_ORIGINAL_COLUMN], errors="coerce").to_numpy(dtype=float),
    "interpolated": pd.to_numeric(yft_data[YFT_INTERPOLATED_COLUMN], errors="coerce").to_numpy(dtype=float),
}
print(f"SST years (predictor): {SST_YEARS[0]}-{SST_YEARS[-1]}")
print(f"YFT years (response):  {YFT_YEARS[0]}-{YFT_YEARS[-1]}")
print("Lagged SST array shape:", sst_lagged.shape)
for name, values in yft_series.items():
    print(f"{name}: {np.isfinite(values).sum()} valid YFT observations")


# =============================================================================
# 7. Autocorrelation and effective sample size
# =============================================================================
def autocorrelation(x, max_lag=None):
    """Estimate lagged autocorrelation without compressing missing years."""
    x = np.asarray(x, dtype=float)
    n_time = len(x)

    if max_lag is None:
        max_lag = n_time - 2
    max_lag = min(max_lag, n_time - 2)

    if max_lag < 1:
        return np.array([1.0])

    acf = np.full(max_lag + 1, np.nan)
    acf[0] = 1.0

    for lag in range(1, max_lag + 1):
        x0_all = x[:-lag]
        x1_all = x[lag:]
        valid_pair = np.isfinite(x0_all) & np.isfinite(x1_all)
        x0 = x0_all[valid_pair]
        x1 = x1_all[valid_pair]

        if len(x0) < 3 or np.std(x0) == 0 or np.std(x1) == 0:
            continue

        acf[lag] = np.corrcoef(x0, x1)[0, 1]

    return acf


def effective_sample_size(x, y):
    r"""Effective sample size with autocorrelation adjustment.

    1 / N_eff ~= 1 / N + (2 / N) * sum_j[(1 - j/N) * rho_xx(j) * rho_yy(j)]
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
    acf_x = autocorrelation(x, max_lag=max_lag)
    acf_y = autocorrelation(y, max_lag=max_lag)

    weighted_sum = 0.0
    for lag in range(1, max_lag + 1):
        rho_xx = acf_x[lag]
        rho_yy = acf_y[lag]
        if not np.isfinite(rho_xx) or not np.isfinite(rho_yy):
            continue
        weight = 1.0 - lag / n_pair
        weighted_sum += weight * rho_xx * rho_yy

    inverse_neff = 1.0 / n_pair + (2.0 / n_pair) * weighted_sum
    if not np.isfinite(inverse_neff) or inverse_neff <= 0:
        return np.nan, np.nan, np.nan

    neff = min(1.0 / inverse_neff, float(n_pair))
    rho_x_lag1 = acf_x[1] if len(acf_x) > 1 else np.nan
    rho_y_lag1 = acf_y[1] if len(acf_y) > 1 else np.nan
    return neff, rho_x_lag1, rho_y_lag1


# =============================================================================
# 8. Grid-point correlations and effective-dof-adjusted p values
# =============================================================================
def compute_correlation_map(yft_cpue, label):
    correlation = np.full((EXPECTED_NLAT, EXPECTED_NLON), np.nan)
    p_value_map = np.full((EXPECTED_NLAT, EXPECTED_NLON), np.nan)
    dof_map = np.full((EXPECTED_NLAT, EXPECTED_NLON), np.nan)

    for i in range(EXPECTED_NLAT):
        for j in range(EXPECTED_NLON):
            x = sst_lagged[:, i, j]
            y = yft_cpue
            valid = np.isfinite(x) & np.isfinite(y)
            x_valid, y_valid = x[valid], y[valid]

            if len(x_valid) < 5:
                continue
            if np.std(x_valid) == 0 or np.std(y_valid) == 0:
                continue

            r_value = pearsonr(x_valid, y_valid).statistic
            neff, _, _ = effective_sample_size(x, y)
            if not np.isfinite(neff):
                continue

            dof = neff - 2.0
            if not np.isfinite(dof) or dof <= 0:
                continue

            r_value = np.clip(r_value, -1.0, 1.0)

            if abs(r_value) >= 1.0:
                t_stat = np.inf if r_value > 0 else -np.inf
            else:
                t_stat = r_value * np.sqrt(dof / (1.0 - r_value**2))

            p_value = 2.0 * t_dist.sf(abs(t_stat), df=dof)

            correlation[i, j] = r_value
            p_value_map[i, j] = p_value
            dof_map[i, j] = dof

    valid_grid = np.isfinite(correlation) & np.isfinite(p_value_map)
    n_valid = int(valid_grid.sum())
    n_sig = int(np.sum(valid_grid & (p_value_map < HATCH_ALPHA)))
    print(f"Valid grid cells: {n_valid}")
    print(f"Grid cells with two-sided p < {HATCH_ALPHA}: {n_sig}")
    if n_valid:
        print(f"Percentage: {100 * n_sig / n_valid:.2f}%")


    return correlation, p_value_map, dof_map


# =============================================================================
# 9. Plot the correlation map (original map styling retained)
# =============================================================================
def plot_correlation_map(correlation, p_value_map, dof_map, output_path, label):
    r_cyclic, lon_cyclic = add_cyclic_point(correlation, coord=lon, axis=-1)
    p_cyclic, _ = add_cyclic_point(p_value_map, coord=lon, axis=-1)
    dof_cyclic, _ = add_cyclic_point(dof_map, coord=lon, axis=-1)
    lon_grid, lat_grid = np.meshgrid(lon_cyclic, lat)

    fig = plt.figure(figsize=(18, 8), dpi=FIGURE_DPI)
    proj = ccrs.PlateCarree(central_longitude=200)
    ax1 = fig.add_subplot(2, 2, 1, projection=proj)
    ax1.set_extent([LEFT_LON, RIGHT_LON, LOWER_LAT, UPPER_LAT], crs=ccrs.PlateCarree())

    ax1.add_feature(cfeature.COASTLINE, zorder=1)
    ax1.add_feature(cfeature.LAND, edgecolor="black", facecolor="dimgray", zorder=3)

    ax1.set_xticks(np.arange(LEFT_LON, RIGHT_LON, 30), crs=ccrs.PlateCarree())
    ax1.set_yticks(np.arange(-70, UPPER_LAT + 10, 20), crs=ccrs.PlateCarree())
    ax1.xaxis.set_major_formatter(cticker.LongitudeFormatter())
    ax1.yaxis.set_major_formatter(cticker.LatitudeFormatter())

    # --- Filled correlation map ---
    filled = ax1.contourf(
        lon_grid, lat_grid, r_cyclic,
        levels=np.arange(-0.5, 0.6, 0.1),
        extend="both",
        transform=ccrs.PlateCarree(),
        cmap=plt.cm.RdBu_r,
        zorder=2,
    )

    # --- Hatching for two-sided p < HATCH_ALPHA ---
    ax1.contourf(
        lon_grid, lat_grid, p_cyclic,
        levels=[0, HATCH_ALPHA, 1],
        zorder=2,
        hatches=["//", None],
        colors="none",
        transform=ccrs.PlateCarree(),
    )

    # --- Gray shading for missing cells south of 60S ---
    south60_mask = np.where((lat_grid <= -60) & np.isnan(r_cyclic), 1, 0)
    ax1.contourf(
        lon_grid, lat_grid, south60_mask,
        levels=[0.01, 1.5],
        cmap=ListedColormap(["none", "silver"]),
        transform=ccrs.PlateCarree(),
        zorder=1,
    )

    # --- Critical correlation contours for a two-sided test ---
    valid = np.isfinite(r_cyclic) & np.isfinite(dof_cyclic) & (dof_cyclic > 0)
    t_crit = t_dist.ppf(
        1.0 - CONTOUR_ALPHA / 2.0,
        df=np.where(valid, dof_cyclic, np.nan),
    )
    r_crit = np.sqrt(t_crit**2 / (t_crit**2 + dof_cyclic))
    r_plot = np.where(valid, r_cyclic, np.nan)
    rc_plot = np.where(valid, r_crit, np.nan)

    ax1.contour(lon_grid, lat_grid, r_plot - rc_plot, levels=[0],
                colors="black", linewidths=1.2, linestyles="-",
                transform=ccrs.PlateCarree(), zorder=5)
    ax1.contour(lon_grid, lat_grid, r_plot + rc_plot, levels=[0],
                colors="black", linewidths=1.2, linestyles="--",
                transform=ccrs.PlateCarree(), zorder=5)

    # --- Analysis region boxes ---
    for x0, y0, w, h in ANALYSIS_BOXES:
        ax1.add_patch(patches.Rectangle(
            (x0, y0), w, h, linewidth=1.5, linestyle="-",
            zorder=4, edgecolor="black", facecolor="none",
            transform=ccrs.PlateCarree(),
        ))

    # --- Colorbar ---
    colorbar = fig.colorbar(filled, ax=[ax1], orientation="vertical", shrink=0.9)
    colorbar.set_label("Pearson correlation coefficient (r)", fontsize=10)

    if SAVE_FIGURE:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=FIGURE_DPI, format=FIGURE_FORMAT)
        print(f"Saved {label}: {output_path}")
    plt.show()
    plt.close(fig)

# =============================================================================
# 10. Generate separate maps for original and interpolated YFT CPUE
# =============================================================================
for label, yft_cpue in yft_series.items():
    print(f"\n--- SST versus {label} YFT CPUE ---")
    correlation, p_value_map, dof_map = compute_correlation_map(yft_cpue, label)
    output_path = (
        OUTPUT_FIGURE_ORIGINAL if label == "original"
        else OUTPUT_FIGURE_INTERPOLATED
    )
    plot_correlation_map(correlation, p_value_map, dof_map, output_path, label)
