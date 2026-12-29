# -*- coding: utf-8 -*-
"""
@author: zgj
"""
# =============================================================================
# YFT CPUE fishing-ground longitudinal centroid (1970–2021)
#
# Input: the NetCDF written by the CPUE preprocessing script (the same run
# that produces Fig. 1a and Fig. S1c), containing
#   CPUE_original     (52, 12, 9, 28)  -- un-interpolated monthly field
#   CPUE_interpolated (52, 12, 9, 28)  -- gap-filled monthly field
# over the tropical Pacific (140°E–85°W, 20°S–20°N; 5° × 5° grid).
#
# For each field the chain is:
#   monthly CPUE -> annual mean CPUE ->
#   latitude-averaged longitudinal CPUE profile ->
#   CPUE-weighted mean longitude (annual fishing-ground centroid).
#
# Outputs (per field):
#   Longitude–year CPUE distribution with annual centroid (PDF),
#   annual centroid coordinates (CSV), longitudinal CPUE profiles (CSV).
# =============================================================================
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from mpl_toolkits.axes_grid1 import make_axes_locatable

# =============================================================================
# 0. User settings
# =============================================================================
# Project directory (the directory containing this script)
PROJECT_DIR = Path(__file__).resolve().parent

# Input NetCDF written by the preprocessing script (Fig1a / FigS1c step).
INPUT_NETCDF = (
    PROJECT_DIR / "outputs" / "YFT_CPUE_original_interpolated_1970_2021.nc"
)

# Directory for generated output files
OUTPUT_DIR = PROJECT_DIR / "outputs"

# Fields to process: (file tag, NetCDF variable name, figure title)
FIELDS = [
    ("original", "CPUE_original", "Original CPUE"),
    ("interpolated", "CPUE_interpolated", "Interpolated CPUE"),
]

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
# 1. Read the original and interpolated monthly CPUE fields
# =============================================================================
def read_cpue_fields(path):
    """Read CPUE_original and CPUE_interpolated from the preprocessing NetCDF."""
    if not path.exists():
        raise FileNotFoundError(f"Input NetCDF not found: {path}")
    fields = {}
    expected = (len(YEARS), 12, len(TARGET_LAT), len(TARGET_LON))
    with xr.open_dataset(path) as ds:
        for tag, variable, _ in FIELDS:
            if variable not in ds:
                raise KeyError(
                    f"Missing variable '{variable}' in {path}. "
                    f"Available variables: {list(ds.data_vars)}"
                )
            da = ds[variable].transpose("year", "month", "lat", "lon")
            if not np.array_equal(da.year.values, YEARS):
                raise ValueError(f"Unexpected years for {variable}")
            if not np.allclose(da.lat.values, TARGET_LAT):
                raise ValueError(f"Unexpected latitudes for {variable}")
            if not np.allclose(da.lon.values, TARGET_LON):
                raise ValueError(f"Unexpected longitudes for {variable}")
            values = da.values.astype(float)
            if values.shape != expected:
                raise ValueError(
                    f"Input shape {values.shape} for {variable}, "
                    f"expected {expected}"
                )
            fields[tag] = values
    return fields

# =============================================================================
# 2. Annual mean CPUE
# =============================================================================
def annual_mean(monthly_cpue):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(monthly_cpue, axis=1)  # year x lat x lon

# =============================================================================
# 3. Longitude profile and centroid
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
def plot_centroid(lon_profile, centroid_360, output_path, title=None):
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

    if title:
        ax.set_title(title, fontsize=12)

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
# 5. Run both fields
# =============================================================================
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fields = read_cpue_fields(INPUT_NETCDF)

    for tag, variable, title in FIELDS:
        print(f"\n--- {variable} ({tag}) ---")
        monthly_cpue = fields[tag]
        annual = annual_mean(monthly_cpue)
        lon_profile, centroid_360, centroid_deg = calculate_centroid(annual)

        plot_centroid(
            lon_profile, centroid_360,
            OUTPUT_DIR / f"YFT_CPUE_fishing_ground_centroid_{tag}.pdf",
            title=title,
        )

        results = pd.DataFrame({
            "Year": YEARS,
            "GY": centroid_deg,
            "GY_360": centroid_360,
        })
        results.to_csv(
            OUTPUT_DIR
            / f"YFT_CPUE_fishing_ground_centroid_{tag}_{START_YEAR}_{END_YEAR}.csv",
            index=False,
        )
        pd.DataFrame(lon_profile, index=YEARS, columns=TARGET_LON).rename_axis(
            index="Year", columns="Longitude_E"
        ).to_csv(OUTPUT_DIR / f"YFT_CPUE_longitude_profile_{tag}.csv")

        print(results.to_string(index=False))

    print("Centroid outputs saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
    main()
