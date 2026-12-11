# -*- coding: utf-8 -*-
"""
@author: zgj
"""
# =============================================================================
# Regional sea surface temperature EOF analysis (1969–2020)
#
# Input:
# Monthly ERSSTv5 sea surface temperature (SST) data (1967–2021).
# EOF analysis is performed over a user-defined geographic region A
# using annual SST anomalies for 1969–2020.
#
# SST preprocessing:
# Sea-ice masking (-1.8°C) ->
# monthly climatology removal ->
# annual mean SST anomalies ->
# grid-point linear detrending ->
# extraction of user-defined region A.
#
# If sea ice occurs in any month, the corresponding grid cell is
# excluded for that entire year. Only grid cells with complete
# annual SST records are retained for EOF analysis.
#
# EOF analysis:
# Area-weighted empirical orthogonal function (EOF) decomposition
# using sqrt(cos(latitude)) weighting.
# EOF spatial patterns are expressed as correlations between
# SST anomalies and the corresponding principal components.
# Principal components are standardized (pcscaling=1).
#
# Explained variance fractions, eigenvalues, and North-test
# sampling errors are calculated to assess EOF mode separation.
# EOF and PC signs may be reversed together without changing
# the physical interpretation.
#
# Outputs:
# Regional EOF spatial correlation pattern (PDF and PNG).
# Annual principal component time series (CSV).
# EOF explained variance, eigenvalues, and North-test errors (CSV).
# EOF correlation patterns and valid-grid-cell mask (NetCDF).
#
# The geographic boundaries of region A, EOF mode selection,
# and area-weighting option are configurable in USER SETTINGS.
# =============================================================================
from pathlib import Path
import warnings
import re
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from eofs.standard import Eof
# =============================================================================
# 0. USER SETTINGS — edit this section for your data and region A
# =============================================================================
# Project directory (the directory containing this script)
PROJECT_DIR = Path(__file__).resolve().parent

# Input data directory containing monthly SST NetCDF files.
DATA_DIR = PROJECT_DIR / "data"
SST_DATA_DIR = DATA_DIR / "sst"

# Reference monthly SST NetCDF file used to read the spatial coordinates.
# Use a valid monthly SST file that follows the filename convention below.
REFERENCE_SST_FILE = SST_DATA_DIR / "ersst.v5.196701.nc"

# Directory for generated EOF figures, tables, and NetCDF outputs.
OUTPUT_DIR = PROJECT_DIR / "output"

SST_VARIABLE = "sst"
FULL_START_YEAR = 1967
FULL_END_YEAR = 2021

# EOF analysis period (annual EOF samples: one sample per year)
START_YEAR = 1969
END_YEAR = 2020

# USER-DEFINED REGION A (ARBITRARY): these boundaries are EXAMPLES ONLY.
# Set any geographic region appropriate for the experiment.
# Longitude is expressed in degrees east on a 0--360 scale.
# For a region crossing 0 degrees, set A_LON_MIN > A_LON_MAX.
# Changing these four parameters does not change SST preprocessing or EOF methods.
A_LON_MIN = 110.0
A_LON_MAX = 290.0
A_LAT_MIN = -60.0
A_LAT_MAX = 20.0

EXPECTED_NLAT = 89
EXPECTED_NLON = 180
ICE_VALUE = -1.8

N_MODES = 4
PLOT_MODE = 1                 # 1=EOF1, 2=EOF2, ...
PLOT_SIGN = 1                 # EOF signs are arbitrary; flip exported EOF and PC together
USE_AREA_WEIGHTING = True     # standard area weighting: sqrt(cos(latitude))
DPI = 500

# Plot correlation patterns from eofsAsCorrelation; these levels are suitable
# for correlation maps. Change if desired.
CORR_LEVELS = np.arange(-0.8, 0.81, 0.1)

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 10,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Derived constants and input checks
# =============================================================================
N_FULL_YEARS = FULL_END_YEAR - FULL_START_YEAR + 1
N_YEARS = END_YEAR - START_YEAR + 1
SST_YEARS = np.arange(START_YEAR, END_YEAR + 1)

if START_YEAR < FULL_START_YEAR or END_YEAR > FULL_END_YEAR:
    raise ValueError("START_YEAR/END_YEAR must fall within FULL_START_YEAR/FULL_END_YEAR.")
if START_YEAR > END_YEAR:
    raise ValueError("START_YEAR must be <= END_YEAR.")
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


# =============================================================================
# 2. Read coordinates and identify monthly SST files
# =============================================================================
with xr.open_dataset(REFERENCE_SST_FILE) as reference_ds:
    lon = np.asarray(reference_ds["lon"].values).squeeze()
    lat = np.asarray(reference_ds["lat"].values).squeeze()
    reference_lon = lon.copy()

if lon.size != EXPECTED_NLON or lat.size != EXPECTED_NLAT:
    raise ValueError(
        f"Coordinate lengths are lon={lon.size}, lat={lat.size}; expected "
        f"{EXPECTED_NLON} and {EXPECTED_NLAT}. Update EXPECTED_NLAT/NLON."
    )

# Normalize longitudes to 0--360 and sort the longitude coordinate and data
# consistently after reading.
lon = np.mod(lon, 360.0)
lon_order = np.argsort(lon)
lon = lon[lon_order]

# Select ERSST monthly files by their YYYYMM suffix; reject duplicates and gaps.
pattern = re.compile(r"^ersst\.v5\.(\d{6})\.nc$")
file_by_month = {}
for candidate in SST_DATA_DIR.glob("*.nc"):
    match = pattern.fullmatch(candidate.name)
    if match is None:
        continue
    month_key = match.group(1)
    if month_key in file_by_month:
        raise ValueError(f"Duplicate SST month: {month_key}")
    file_by_month[month_key] = candidate
expected_months = pd.period_range(
    f"{FULL_START_YEAR}-01", f"{FULL_END_YEAR}-12", freq="M"
)
expected_keys = [period.strftime("%Y%m") for period in expected_months]
missing_months = sorted(set(expected_keys) - set(file_by_month))
extra_months = sorted(set(file_by_month) - set(expected_keys))
if missing_months or extra_months:
    raise ValueError(
        f"Missing SST months: {missing_months[:12]}; "
        f"unexpected months: {extra_months[:12]}"
    )
filelist = [file_by_month[key] for key in expected_keys]
expected_n_files = N_FULL_YEARS * 12
if len(filelist) != expected_n_files:
    raise ValueError(
        f"Expected {expected_n_files} monthly files for "
        f"{FULL_START_YEAR}-{FULL_END_YEAR}, but found {len(filelist)}. "
        "Check the directory and file list."
    )
print(f"Monthly NetCDF files found: {len(filelist)}")


# =============================================================================
# 3. Read monthly SST and select the analysis period
# =============================================================================
def fast_list2arr(data, offset=None, dtype=None):
    """Stack a list of 2-D arrays into a 3-D array."""
    out = np.empty(
        (len(data),) + data[0].shape,
        dtype=dtype if dtype is not None else data[0].dtype,
    )
    for i, item in enumerate(data):
        out[i] = item if offset is None else item - offset
    return out


sst_monthly_list = []
for file in filelist:
    with xr.open_dataset(file) as ds:
        if SST_VARIABLE not in ds:
            raise KeyError(f"{SST_VARIABLE!r} not found in {file.name}")
        da = ds[SST_VARIABLE].squeeze(drop=True)
        if set(da.dims) != {"lat", "lon"}:
            raise ValueError(f"Unexpected SST dimensions in {file.name}: {da.dims}")
        da = da.transpose("lat", "lon")
        field = np.asarray(da.values, dtype=float)
        if field.shape != (EXPECTED_NLAT, EXPECTED_NLON):
            raise ValueError(f"Unexpected SST shape in {file.name}: {field.shape}")
        if not np.allclose(np.asarray(ds['lat'].values), lat):
            raise ValueError(f"Latitude coordinates differ in {file.name}")
        if not np.allclose(np.mod(np.asarray(ds['lon'].values), 360),
                           np.mod(np.asarray(reference_lon), 360)):
            raise ValueError(f"Longitude coordinates differ in {file.name}")
    # Apply the same longitude normalization/order to the data as to lon.
    field = field[:, lon_order]
    sst_monthly_list.append(field)

sst_monthly_all = fast_list2arr(sst_monthly_list, dtype=float)
print("Full monthly SST array shape:", sst_monthly_all.shape)

start_month = (START_YEAR - FULL_START_YEAR) * 12
end_month = start_month + N_YEARS * 12
sst_monthly = sst_monthly_all[start_month:end_month, :, :]

if sst_monthly.shape[0] != N_YEARS * 12:
    raise ValueError(
        f"Selected {sst_monthly.shape[0]} months; expected {N_YEARS * 12}."
    )

sst_monthly = sst_monthly.reshape(
    N_YEARS, 12, EXPECTED_NLAT, EXPECTED_NLON
).astype(float)

# Some NetCDF files encode missing values through a fill value; normalize them.
sst_monthly[~np.isfinite(sst_monthly)] = np.nan
print("Selected monthly SST array shape:", sst_monthly.shape)
print(f"Analysis period: {START_YEAR}-{END_YEAR}")


# =============================================================================
# 4. Sea-ice masking -> monthly seasonal-cycle removal -> annual SST anomalies
# =============================================================================
ice_mask = np.isclose(sst_monthly, ICE_VALUE, atol=1e-6)
sst_monthly[ice_mask] = np.nan

# If any month in a given year and grid cell is sea ice, mask all 12 months.
ice_any_month = ice_mask.any(axis=1)  # (year, lat, lon)
sst_monthly[
    np.broadcast_to(ice_any_month[:, None, :, :], sst_monthly.shape)
] = np.nan

with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=RuntimeWarning)
    # Monthly climatology: month x latitude x longitude.
    monthly_climatology = np.nanmean(sst_monthly, axis=0)

sst_monthly_anomaly = sst_monthly - monthly_climatology[None, :, :, :]

with warnings.catch_warnings():
    warnings.simplefilter("ignore", category=RuntimeWarning)
    # Annual mean of monthly anomalies: year x latitude x longitude.
    sst_annual_anomaly = np.nanmean(sst_monthly_anomaly, axis=1)

print("Annual SST anomaly array shape:", sst_annual_anomaly.shape)


# =============================================================================
# 5. Detrend annual SST anomalies at each grid cell (after deseasonalization)
# =============================================================================
sst_detrended = np.full_like(sst_annual_anomaly, np.nan, dtype=float)

for i in range(EXPECTED_NLAT):
    for j in range(EXPECTED_NLON):
        series = sst_annual_anomaly[:, i, j]
        valid = np.isfinite(series)
        if valid.sum() < 3:
            continue
        coefficients = np.polyfit(SST_YEARS[valid], series[valid], deg=1)
        fitted_trend = np.polyval(coefficients, SST_YEARS[valid])
        sst_detrended[valid, i, j] = series[valid] - fitted_trend

print("Detrended annual SST array shape:", sst_detrended.shape)


# =============================================================================
# 6. Extract user-defined region A
# =============================================================================
# Latitude may be stored ascending or descending; boolean masks handle either.
lat_mask = (lat >= A_LAT_MIN) & (lat <= A_LAT_MAX)

# Normal region: A_LON_MIN <= A_LON_MAX. If min > max, region crosses 0°.
if A_LON_MIN <= A_LON_MAX:
    lon_mask = (lon >= A_LON_MIN) & (lon <= A_LON_MAX)
else:
    lon_mask = (lon >= A_LON_MIN) | (lon <= A_LON_MAX)

lat_idx = np.where(lat_mask)[0]
lon_idx = np.where(lon_mask)[0]
if lat_idx.size < 2 or lon_idx.size < 2:
    raise ValueError(
        "Region A contains fewer than two latitude or longitude grid points. "
        "Check A_LON_MIN/MAX and A_LAT_MIN/MAX."
    )

# Sort selected longitudes into ascending order for plotting.
lon_region = lon[lon_idx]
lon_sort = np.argsort(lon_region)
lon_idx = lon_idx[lon_sort]
lon_region = lon_region[lon_sort]
lat_region = lat[lat_idx]

sst_region = sst_detrended[:, lat_idx, :][:, :, lon_idx]
print("Region A SST array shape (year, lat, lon):", sst_region.shape)
print(
    f"Region A: lon={A_LON_MIN} to {A_LON_MAX}°E; "
    f"lat={A_LAT_MIN} to {A_LAT_MAX}°"
)

# EOF needs a consistent spatial mask over all years. Do not replace missing
# ocean/land values with zero; retain only grid cells valid for every year.
complete_mask = np.isfinite(sst_region).all(axis=0)
n_valid_cells = int(complete_mask.sum())
if n_valid_cells < 10:
    raise ValueError(
        f"Only {n_valid_cells} complete grid cells remain in Region A. "
        "Check the region and missing-value/sea-ice mask."
    )

sst_for_eof = sst_region[:, complete_mask]
if not np.isfinite(sst_for_eof).all():
    raise ValueError("Missing values remain in the EOF input after masking.")


# =============================================================================
# 7. EOF analysis (annual SST anomalies)
# =============================================================================
weights = None
if USE_AREA_WEIGHTING:
    # Standard latitude weighting: sqrt(cos(latitude)).
    lat_weights = np.sqrt(np.clip(np.cos(np.deg2rad(lat_region)), 0.0, None))
    weight_2d = np.broadcast_to(
        lat_weights[:, None], (lat_region.size, lon_region.size)
    )
    weights = weight_2d[complete_mask]

if PLOT_SIGN not in (-1, 1):
    raise ValueError("PLOT_SIGN must be +1 or -1")
n_modes = min(N_MODES, N_YEARS - 1, n_valid_cells)
solver = Eof(sst_for_eof, weights=weights, center=True)

eof_corr_valid = solver.eofsAsCorrelation(neofs=n_modes)
pcs = solver.pcs(npcs=n_modes, pcscaling=1)
variance_fraction = solver.varianceFraction(neigs=n_modes)
eigenvalues = solver.eigenvalues(neigs=n_modes)
north = solver.northTest(neigs=n_modes)

# Apply one consistent sign convention to the selected mode in every output.
if not 1 <= PLOT_MODE <= n_modes:
    raise ValueError(f"PLOT_MODE must be between 1 and {n_modes}.")
eof_corr_valid[PLOT_MODE - 1] *= PLOT_SIGN
pcs[:, PLOT_MODE - 1] *= PLOT_SIGN

# Restore the EOF correlation patterns to the regional 2-D grid.
eof_corr = np.full((n_modes, lat_region.size, lon_region.size), np.nan)
for mode in range(n_modes):
    eof_corr[mode][complete_mask] = eof_corr_valid[mode]

print("\\nEOF explained variance:")
for mode, value in enumerate(variance_fraction, start=1):
    print(f"EOF{mode}: {value * 100:.2f}%")
print("Eigenvalues:", eigenvalues)
print("North-test errors:", north)
for k in range(n_modes - 1):
    separated = (eigenvalues[k] - north[k]) > (eigenvalues[k + 1] + north[k + 1])
    print(f"EOF{k+1}/EOF{k+2} non-overlapping North error bars: {separated}")

# Save PCs and summary statistics.
pc_df = pd.DataFrame(
    pcs,
    index=SST_YEARS,
    columns=[f"PC{mode}" for mode in range(1, n_modes + 1)],
)
pc_df.index.name = "Year"
pc_df.to_csv(OUTPUT_DIR / "RegionA_EOF_PCs.csv")

pd.DataFrame({
    "mode": np.arange(1, n_modes + 1),
    "variance_fraction": variance_fraction,
    "variance_percent": variance_fraction * 100,
    "eigenvalue": eigenvalues,
    "north_test_error": north,
}).to_csv(OUTPUT_DIR / "RegionA_EOF_statistics.csv", index=False)

# Save the common valid-cell mask used by the EOF solver.
# This excludes cells with at least one missing annual SST value.
# Save EOF correlation maps and coordinates as NetCDF.
eof_ds = xr.Dataset(
    {
        "EOF_correlation": (
            ("mode", "lat", "lon"), eof_corr
        ),
        "complete_record_mask": (("lat", "lon"), complete_mask.astype("int8")),
    },
    coords={
        "mode": np.arange(1, n_modes + 1),
        "lat": lat_region,
        "lon": lon_region,
    },
    attrs={
        "description": "Regional annual SST EOF correlation patterns",
        "analysis_period": f"{START_YEAR}-{END_YEAR}",
        "region_A": (
            f"lon {A_LON_MIN} to {A_LON_MAX} degrees east; "
            f"lat {A_LAT_MIN} to {A_LAT_MAX} degrees"
        ),
        "area_weighting": str(USE_AREA_WEIGHTING),
        "ice_mask": "-1.8 C; any sea-ice month masks the entire grid-cell year",
        "eof_sign": f"EOF{PLOT_MODE} and PC{PLOT_MODE} multiplied by {PLOT_SIGN}",
        "missing_data": "Only grid cells valid in all analysis years retained",
    },
)
eof_ds.to_netcdf(OUTPUT_DIR / "RegionA_EOF_patterns.nc")


# =============================================================================
# 8. Plot one EOF mode
# =============================================================================
mode_idx = PLOT_MODE - 1
plot_field = eof_corr[mode_idx]
variance_pct = variance_fraction[mode_idx] * 100

# Sort latitude for plotting in descending order; reorder field to match.
lat_plot_order = np.argsort(lat_region)[::-1]
lat_plot = lat_region[lat_plot_order]
field_plot = plot_field[lat_plot_order, :]

fig = plt.figure(figsize=(9.0, 5.3), dpi=DPI)
central_lon = 180 if (A_LON_MIN > A_LON_MAX or A_LON_MAX - A_LON_MIN > 180) else (
    (A_LON_MIN + A_LON_MAX) / 2.0
)
ax = fig.add_subplot(
    1, 1, 1, projection=ccrs.PlateCarree(central_longitude=central_lon)
)
ax.set_extent(
    [A_LON_MIN, A_LON_MAX if A_LON_MIN <= A_LON_MAX else A_LON_MAX + 360,
     A_LAT_MIN, A_LAT_MAX],
    crs=ccrs.PlateCarree()
)
ax.add_feature(cfeature.LAND, facecolor="lightgray", edgecolor="black",
               linewidth=0.35, zorder=3)
ax.add_feature(cfeature.COASTLINE, linewidth=0.55, zorder=4)

lon2d, lat2d = np.meshgrid(lon_region, lat_plot)
cf = ax.contourf(
    lon2d, lat2d, field_plot,
    levels=CORR_LEVELS,
    cmap=plt.cm.RdBu_r,
    extend="both",
    transform=ccrs.PlateCarree(),
    zorder=1,
)
ax.set_xticks(
    np.linspace(A_LON_MIN, A_LON_MAX, 5) if A_LON_MIN <= A_LON_MAX
    else np.linspace(A_LON_MIN, A_LON_MAX + 360, 5) % 360,
    crs=ccrs.PlateCarree(),
)
ax.set_yticks(np.linspace(A_LAT_MIN, A_LAT_MAX, 5), crs=ccrs.PlateCarree())
ax.xaxis.set_major_formatter(LongitudeFormatter())
ax.yaxis.set_major_formatter(LatitudeFormatter())
ax.tick_params(labelsize=9)
ax.set_title(
    f"Region A SST EOF{PLOT_MODE} ({variance_pct:.2f}% variance)",
    fontsize=11, pad=8
)
cb = fig.colorbar(
    cf, ax=ax, orientation="horizontal", pad=0.11, fraction=0.06, aspect=32
)
cb.set_label("Correlation with the corresponding principal component", fontsize=9)
cb.ax.tick_params(labelsize=8)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / f"RegionA_EOF{PLOT_MODE}.pdf",
            dpi=DPI, bbox_inches="tight")
fig.savefig(OUTPUT_DIR / f"RegionA_EOF{PLOT_MODE}.png",
            dpi=DPI, bbox_inches="tight")
plt.close(fig)

print(f"All outputs saved to: {OUTPUT_DIR}")
