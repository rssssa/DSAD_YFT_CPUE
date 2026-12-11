# -*- coding: utf-8 -*-
"""
@author: zgj
"""
# =============================================================================
# Interpolated YFT CPUE and fishing-ground longitudinal centroid (1970–2021)
#
# Input: monthly interpolated YFT CPUE over the tropical Pacific
# (140°E–85°W, 20°S–20°N; 5° × 5° grid).
#
# Monthly CPUE -> annual mean CPUE ->
# latitude-averaged longitudinal CPUE profiles.
#
# The annual fishing-ground longitudinal centroid is calculated
# as the CPUE-weighted mean longitude of each annual profile.
#
# Annual CPUE climatology, anomalies, and grid-point linear
# detrending are also calculated for reproducibility.
# The centroid itself is calculated from annual mean CPUE,
# rather than detrended CPUE anomalies.
#
# Outputs:
# Longitude–year CPUE distribution with annual centroid (PDF),
# annual centroid coordinates (CSV), longitudinal CPUE profiles
# (CSV), and detrended annual CPUE anomalies (NPY).
# =============================================================================

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy import stats

# =============================================================================
# 0. User settings
# =============================================================================
# Project directory (the directory containing this script)
PROJECT_DIR = Path(__file__).resolve().parent

# Input NetCDF file containing monthly interpolated YFT CPUE data.
# Replace the generic filename with the name of the corresponding input file.
INPUT_NETCDF = PROJECT_DIR / "input_data.nc"

# Directory for generated output files
OUTPUT_DIR = PROJECT_DIR / "output"

SAVE_FIGURE = True
FIGURE_DPI = 300
START_YEAR, END_YEAR = 1970, 2021
YEARS = np.arange(START_YEAR, END_YEAR + 1)
TARGET_LON = np.arange(140, 280, 5)  # 140E-275E
TARGET_LAT = np.arange(-20, 25, 5)   # 20S-20N
CUSTOM_COLORS = [
    "#F7F7F7", "#D1E5F0", "#92C5DE",
    "#4393C3", "#2166AC", "#053061",
]
CUSTOM_CMAP = ListedColormap(CUSTOM_COLORS)
CPUE_LEVELS = np.arange(1, 8, 1)  # original discrete boundaries

# =============================================================================
# 1. Read interpolated monthly CPUE
# =============================================================================
def read_cpue_fields(path):
    if not path.exists():
        raise FileNotFoundError(f"Input NetCDF not found: {path}")
    with xr.open_dataset(path) as ds:
        variable = "CPUE_interpolated"
        if variable not in ds:
            raise KeyError(f"Missing variable '{variable}' in {path}")
        da = ds[variable].transpose("year", "month", "lat", "lon")
        if not np.array_equal(da.year.values, YEARS):
            raise ValueError("Unexpected years for CPUE_interpolated")
        if not np.allclose(da.lat.values, TARGET_LAT):
            raise ValueError("Unexpected latitudes for CPUE_interpolated")
        if not np.allclose(da.lon.values, TARGET_LON):
            raise ValueError("Unexpected longitudes for CPUE_interpolated")
        values = da.values.astype(float)
        expected = (len(YEARS), 12, len(TARGET_LAT), len(TARGET_LON))
        if values.shape != expected:
            raise ValueError(f"Input shape {values.shape}, expected {expected}")
    return values

# =============================================================================
# 2. Annual CPUE, climatology, anomalies and detrended anomalies
# =============================================================================
def process_cpue(monthly_cpue):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        annual = np.nanmean(monthly_cpue, axis=1)
        climatology = np.nanmean(annual, axis=0)
    anomaly = annual - climatology[None, :, :]

    flat = anomaly.reshape(len(YEARS), -1)
    detrended = np.full_like(flat, np.nan, dtype=float)
    time = np.arange(len(YEARS))
    for i in range(flat.shape[1]):
        series = flat[:, i]
        valid = np.isfinite(series)
        if valid.sum() >= 2:
            slope, intercept, *_ = stats.linregress(time[valid], series[valid])
            detrended[valid, i] = series[valid] - (slope * time[valid] + intercept)
    detrended = detrended.reshape(annual.shape)
    return annual, climatology, anomaly, detrended

# =============================================================================
# 3. Longitude profile and centroid (unchanged definition)
# =============================================================================
def calculate_centroid(annual_cpue):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lon_profile = np.nanmean(annual_cpue, axis=1)  # year x longitude

    centroid_360 = np.full(len(YEARS), np.nan, dtype=float)
    for i in range(len(YEARS)):
        weights = lon_profile[i, :]
        total = np.nansum(weights)
        if np.isfinite(total) and total != 0:
            centroid_360[i] = np.nansum(TARGET_LON * weights) / total

    centroid_deg = np.where(centroid_360 > 180, centroid_360 - 360, centroid_360)
    return lon_profile, centroid_360, centroid_deg

# =============================================================================
# 4. Plot the longitude-year CPUE field and centroid line
# =============================================================================
def plot_centroid(lon_profile, centroid_360, output_path):
    lon = TARGET_LON.astype(float)
    years = YEARS.astype(float)
    lon_edges = np.concatenate((
        [lon[0] - 2.5], (lon[:-1] + lon[1:]) / 2.0, [lon[-1] + 2.5]
    ))
    year_edges = np.concatenate((
        [years[0] - 0.5], (years[:-1] + years[1:]) / 2.0,
        [years[-1] + 0.5]
    ))
    norm = BoundaryNorm(CPUE_LEVELS, ncolors=CUSTOM_CMAP.N)

    fig, ax = plt.subplots(figsize=(8, 14), dpi=FIGURE_DPI)
    mesh = ax.pcolormesh(
        lon_edges, year_edges, lon_profile,
        cmap=CUSTOM_CMAP, norm=norm, shading="flat"
    )
    ax.plot(centroid_360, YEARS, color="black", linewidth=2,
            label="Fishing Ground Center")

    ax.set_yticks(np.arange(START_YEAR, END_YEAR, 10))
    ax.set_ylim(START_YEAR, END_YEAR)
    ax.tick_params(axis="x", which="major", direction="in", width=1, length=5)
    ax.tick_params(axis="y", which="major", direction="in", width=1, length=5)
    ax.minorticks_on()
    xticks = np.arange(140, 361, 30)
    labels = [f"{int(x)}°E" if x <= 180 else f"{int(x - 360)}°W" for x in xticks]
    ax.set_xticks(xticks)
    ax.set_xticklabels(labels)
    ax.set_xlim(lon_edges[0], lon_edges[-1])
    ax.invert_yaxis()

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("bottom", size="5%", pad=0.5)
    fig.colorbar(mesh, cax=cax, orientation="horizontal")
    plt.tight_layout()

    if SAVE_FIGURE:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, bbox_inches="tight", dpi=FIGURE_DPI)
        print(f"Figure saved: {output_path}")
    plt.close(fig)

# =============================================================================
# 5. Run interpolated field only
# =============================================================================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    monthly_cpue = read_cpue_fields(INPUT_NETCDF)
    annual, climatology, anomaly, detrended = process_cpue(monthly_cpue)
    lon_profile, centroid_360, centroid_deg = calculate_centroid(annual)

    plot_centroid(
        lon_profile, centroid_360,
        OUTPUT_DIR / "YFT_CPUE_fishing_ground_centroid_interpolated.pdf"
    )

    results = pd.DataFrame({
        "Year": YEARS,
        "GY": centroid_deg,
        "GY_360": centroid_360,
    })
    results.to_csv(
        OUTPUT_DIR / "YFT_CPUE_fishing_ground_centroid_interpolated_1970_2021.csv",
        index=False,
    )
    pd.DataFrame(lon_profile, index=YEARS, columns=TARGET_LON).rename_axis(
        index="Year", columns="Longitude_E"
    ).to_csv(OUTPUT_DIR / "YFT_CPUE_longitude_profile_interpolated.csv")
    np.save(OUTPUT_DIR / "YFT_CPUE_annual_detrended_interpolated.npy", detrended)

    print(results.to_string(index=False))
    print("Interpolated centroid outputs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
