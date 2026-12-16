# -*- coding: utf-8 -*-
"""
Regression patterns of geopotential height and Rossby wave rays
associated with the Dipole index.

Analysis period: 1970-2021
Spatial resolution: 2° × 2°
Pressure levels: 200 and 500 hPa

The script:
1. Reads monthly ERA5 geopotential data.
2. Interpolates the data onto a regular 2° × 2° grid.
3. Removes the linear trend at each grid point.
4. Calculates annual-mean geopotential height anomalies.
5. Computes grid-point linear regressions against the Dipole index.
6. Plots regression coefficients, significance, and Rossby wave rays.

Author: [Author]
"""

#%% 1. Import packages

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.path as mpath

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.mpl.ticker as cticker

from scipy import signal
from scipy.stats import linregress
from netCDF4 import Dataset


#%% 2. Configuration

# Input files
DATA_DIR = Path("./data")

CPUE_FILE = DATA_DIR / "year_yft.csv"
ERA5_FILE = DATA_DIR / "hgt.nc"
WAVE_FILE = DATA_DIR / "out_windJJA.nc"

# Output directory
OUTPUT_DIR = Path("./figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "Dipole_geopotential_wave_rays.pdf"

# Analysis period
START_YEAR = 1970
END_YEAR = 2021

# Spatial resolution
GRID_RESOLUTION = 2.0

# Pressure levels
PRESSURE_LEVELS = [200, 500]

# Geopotential conversion
GRAVITY = 9.80665

# Map extent
MAP_EXTENT = [-80, 70, -65, -25]

# Wave ray selection
WAVE_LOC_RANGE = range(10, 76)
WAVE_NUMBER_RANGE = range(4, 7)
WAVE_BRANCH_RANGE = range(0, 3)

# Wave ray plotting range
RAY_LON_MIN = MAP_EXTENT[0]
RAY_LON_MAX = MAP_EXTENT[1]
RAY_LAT_MIN = MAP_EXTENT[2]
RAY_LAT_MAX = -30

# Plot settings
FIGURE_SIZE = (8, 8)
FIGURE_DPI = 500

FILL_LEVELS = np.arange(-3.0, 3.5, 0.5)

SIGNIFICANCE_LEVEL = 0.05

RAY_COLOR = "darkslateblue"
RAY_ALPHA = 0.4
RAY_LINEWIDTH = 0.6

SOURCE_COLOR = "green"
SOURCE_SIZE = 3

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 9,
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})


#%% 3. Read the Dipole index

def load_dipole_index(file_path):
    """
    Read the annual Dipole index and return a year-indexed Series.
    """

    df = pd.read_csv(file_path, encoding="gbk")

    if "Dipole" not in df.columns:
        raise ValueError("The input CSV must contain a 'Dipole' column.")

    if "Year" in df.columns:
        years = df["Year"].astype(int).values
    elif "year" in df.columns:
        years = df["year"].astype(int).values
    else:
        years = np.arange(START_YEAR, START_YEAR + len(df))

    index = pd.Series(
        df["Dipole"].values,
        index=years,
        name="Dipole"
    )

    index = index.loc[START_YEAR:END_YEAR]

    if index.index.duplicated().any():
        raise ValueError("Duplicate years detected in the Dipole index.")

    return index


#%% 4. Read and process ERA5 geopotential data

def get_pressure_dimension(ds):
    """
    Identify the pressure-level coordinate name.
    """

    candidates = [
        "level",
        "pressure_level",
        "isobaricInhPa"
    ]

    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name

    raise ValueError("Pressure-level dimension was not found.")


def calculate_annual_height(file_path, pressure_level):
    """
    Process monthly ERA5 geopotential data.

    Steps:
    1. Select the specified pressure level and analysis period.
    2. Interpolate onto a regular 2° × 2° grid.
    3. Remove the linear trend at each grid point.
    4. Calculate annual-mean geopotential height.

    Returns
    -------
    xarray.DataArray
        Annual-mean detrended geopotential height (m).
    """

    ds = xr.open_dataset(file_path)

    if "z" not in ds.data_vars:
        ds.close()
        raise ValueError("ERA5 file must contain the 'z' variable.")

    pressure_dim = get_pressure_dimension(ds)

    # Select pressure level and analysis period
    da = ds["z"].sel(
        {
            pressure_dim: pressure_level,
            "time": slice(
                f"{START_YEAR}-01-01",
                f"{END_YEAR}-12-31"
            )
        }
    )

    # Standardize longitude to 0-360°
    da = da.assign_coords(
        longitude=da.longitude % 360
    )

    # Sort coordinates before interpolation
    da = da.sortby("latitude").sortby("longitude")

    # Target grid
    target_lat = np.arange(
        90,
        -90 - GRID_RESOLUTION / 2,
        -GRID_RESOLUTION
    )

    target_lon = np.arange(
        0,
        360,
        GRID_RESOLUTION
    )

    # Interpolate onto the target grid
    da = da.interp(
        latitude=target_lat,
        longitude=target_lon,
        method="linear"
    )

    # Convert geopotential to geopotential height (m)
    da = da / GRAVITY

    # Load data into memory
    da = da.load()
    ds.close()

    # Check the time dimension
    expected_months = (
        END_YEAR - START_YEAR + 1
    ) * 12

    if da.sizes["time"] != expected_months:
        raise ValueError(
            f"Expected {expected_months} monthly records, "
            f"but found {da.sizes['time']}."
        )

    # Remove the linear trend at each grid point
    values = da.values

    detrended_values = signal.detrend(
        values,
        axis=0,
        type="linear"
    )

    da_detrended = xr.DataArray(
        detrended_values,
        coords=da.coords,
        dims=da.dims,
        name="geopotential_height"
    )

    # Calculate annual means
    annual_height = da_detrended.groupby(
        "time.year"
    ).mean(
        dim="time",
        skipna=True
    )

    annual_height = annual_height.rename(
        {"year": "year"}
    )

    return annual_height


#%% 5. Grid-point linear regression

def calculate_regression(field, index):
    """
    Calculate grid-point linear regression.

    Regression model:
        H(t) = intercept + slope * Dipole(t)

    Returns
    -------
    slope : xarray.DataArray
        Regression coefficient.
    correlation : xarray.DataArray
        Pearson correlation coefficient.
    p_value : xarray.DataArray
        Two-sided significance probability.
    """

    years = field["year"].values

    index_aligned = index.reindex(years)

    x = index_aligned.values

    def regression_1d(y, x):
        valid = np.isfinite(y) & np.isfinite(x)

        if valid.sum() < 3:
            return np.nan, np.nan, np.nan

        if np.nanstd(x[valid]) == 0:
            return np.nan, np.nan, np.nan

        result = linregress(
            x[valid],
            y[valid]
        )

        return (
            result.slope,
            result.rvalue,
            result.pvalue
        )

    slope, correlation, p_value = xr.apply_ufunc(
        regression_1d,
        field,
        xr.DataArray(
            x,
            coords={"year": years},
            dims=["year"]
        ),
        input_core_dims=[
            ["year"],
            ["year"]
        ],
        output_core_dims=[
            [],
            [],
            []
        ],
        vectorize=True,
        output_dtypes=[
            float,
            float,
            float
        ]
    )

    return slope, correlation, p_value


#%% 6. Calculate regression patterns at different levels

def calculate_pressure_level_regressions(
    file_path,
    pressure_levels,
    dipole_index
):
    """
    Calculate regression patterns for multiple pressure levels.
    """

    results = {}

    for level in pressure_levels:

        print(
            f"Processing {level} hPa geopotential height..."
        )

        annual_height = calculate_annual_height(
            file_path,
            level
        )

        slope, correlation, p_value = calculate_regression(
            annual_height,
            dipole_index
        )

        results[level] = {
            "height": annual_height,
            "slope": slope,
            "correlation": correlation,
            "p_value": p_value
        }

    return results


#%% 7. Read and process Rossby wave rays

def normalize_longitude(lon):
    """
    Convert longitude into the range [-180°, 180°).
    """

    return (lon + 180) % 360 - 180


def load_wave_rays(file_path):
    """
    Read Rossby wave ray trajectories and source locations.
    """

    with Dataset(file_path, "r") as nc:

        rlon = np.array(
            nc.variables["rlon"][:].squeeze()
        )

        rlat = np.array(
            nc.variables["rlat"][:].squeeze()
        )

        source_lon = np.array(
            nc.variables["loclon"][:].squeeze()
        )

        source_lat = np.array(
            nc.variables["loclat"][:].squeeze()
        )

        wave_number = np.array(
            nc.variables["zwn"][:].squeeze()
        )

    if rlon.ndim != 4 or rlat.ndim != 4:
        raise ValueError(
            "Expected ray coordinates with four dimensions: "
            "(step, branch, source, wave_number)."
        )

    if rlon.shape != rlat.shape:
        raise ValueError(
            "Longitude and latitude ray arrays have different shapes."
        )

    # Normalize longitudes
    rlon = normalize_longitude(rlon)
    source_lon = normalize_longitude(source_lon)

    return {
        "rlon": rlon,
        "rlat": rlat,
        "source_lon": source_lon,
        "source_lat": source_lat,
        "wave_number": wave_number
    }


#%% 8. Plotting function

def plot_regression_and_wave_rays(
    regression_results,
    wave_data,
    output_file
):
    """
    Plot the 500-hPa regression pattern, 200-hPa contours,
    and Rossby wave ray trajectories.
    """

    # Extract regression fields
    slope_200 = regression_results[200]["slope"]
    slope_500 = regression_results[500]["slope"]
    p_500 = regression_results[500]["p_value"]

    lat = slope_500["latitude"].values
    lon = slope_500["longitude"].values

    # Convert fields to NumPy arrays
    field_200 = slope_200.values
    field_500 = slope_500.values
    p_field = p_500.values

    # Add cyclic points for global longitude continuity
    field_200_cyclic = np.concatenate(
        [field_200, field_200[:, :1]],
        axis=1
    )

    field_500_cyclic = np.concatenate(
        [field_500, field_500[:, :1]],
        axis=1
    )

    p_cyclic = np.concatenate(
        [p_field, p_field[:, :1]],
        axis=1
    )

    lon_cyclic = np.append(lon, 360.0)

    # Map projection
    leftlon, rightlon, lowerlat, upperlat = MAP_EXTENT

    projection = ccrs.NearsidePerspective(
        central_longitude=(leftlon + rightlon) / 2,
        central_latitude=(lowerlat + upperlat) / 2
    )

    fig = plt.figure(
        figsize=FIGURE_SIZE,
        dpi=FIGURE_DPI
    )

    ax = fig.add_axes(
        [0.12, 0.16, 0.72, 0.72],
        projection=projection
    )

    # Set map boundary
    boundary_path = mpath.Path([
        [leftlon, lowerlat],
        [rightlon, lowerlat],
        [rightlon, upperlat],
        [leftlon, upperlat],
        [leftlon, lowerlat]
    ]).interpolated(30)

    proj_to_data = (
        ccrs.PlateCarree()._as_mpl_transform(ax)
        - ax.transData
    )

    boundary_projected = proj_to_data.transform_path(
        boundary_path
    )

    ax.set_boundary(boundary_projected)

    ax.set_xlim(
        boundary_projected.vertices[:, 0].min(),
        boundary_projected.vertices[:, 0].max()
    )

    ax.set_ylim(
        boundary_projected.vertices[:, 1].min(),
        boundary_projected.vertices[:, 1].max()
    )

    # Coastlines
    ax.add_feature(
        cfeature.COASTLINE.with_scale("110m"),
        linewidth=0.5,
        zorder=5
    )

    # Gridlines
    gl = ax.gridlines(
        draw_labels=True,
        x_inline=False,
        y_inline=False,
        linestyle="dashed",
        linewidth=0.4,
        color="gray",
        alpha=0.6
    )

    gl.top_labels = False
    gl.right_labels = False
    gl.rotate_labels = False

    gl.xlocator = cticker.LongitudeLocator(20)
    gl.ylocator = cticker.LatitudeLocator(10)

    gl.xformatter = cticker.LongitudeFormatter(
        zero_direction_label=True
    )

    gl.yformatter = cticker.LatitudeFormatter()

    gl.xlabel_style = {"size": 7.5}
    gl.ylabel_style = {"size": 7.5}

    # 500-hPa regression coefficients
    contourf = ax.contourf(
        lon_cyclic,
        lat,
        field_500_cyclic,
        levels=FILL_LEVELS,
        extend="both",
        cmap=plt.cm.RdBu_r,
        transform=ccrs.PlateCarree(),
        zorder=1
    )

    # Statistical significance at the 5% level
    ax.contourf(
        lon_cyclic,
        lat,
        p_cyclic,
        levels=[0, SIGNIFICANCE_LEVEL, 1],
        hatches=["..", None],
        colors="none",
        transform=ccrs.PlateCarree(),
        zorder=2
    )

    # 200-hPa regression coefficient contours
    contour = ax.contour(
        lon_cyclic,
        lat,
        field_200_cyclic,
        levels=5,
        colors="black",
        linewidths=0.5,
        transform=ccrs.PlateCarree(),
        zorder=4
    )

    ax.clabel(
        contour,
        inline=True,
        fontsize=6,
        fmt="%.1f",
        colors="black",
        use_clabeltext=True
    )

    # Rossby wave ray trajectories
    rlon = wave_data["rlon"]
    rlat = wave_data["rlat"]

    n_branch = rlon.shape[1]
    n_source = rlon.shape[2]
    n_wavenumber = rlon.shape[3]

    for loc in WAVE_LOC_RANGE:

        if loc >= n_source:
            continue

        for wn in WAVE_NUMBER_RANGE:

            if wn >= n_wavenumber:
                continue

            for branch in WAVE_BRANCH_RANGE:

                if branch >= n_branch:
                    continue

                x = rlon[:, branch, loc, wn].copy()
                y = rlat[:, branch, loc, wn].copy()

                # Retain trajectories within the plotting domain
                valid = (
                    np.isfinite(x)
                    & np.isfinite(y)
                    & (x >= RAY_LON_MIN)
                    & (x <= RAY_LON_MAX)
                    & (y >= RAY_LAT_MIN)
                    & (y <= RAY_LAT_MAX)
                )

                x[~valid] = np.nan
                y[~valid] = np.nan

                # Avoid connecting discontinuous ray segments
                jumps = np.where(
                    np.abs(np.diff(rlon[:, branch, loc, wn])) > 180
                )[0] + 1

                x[jumps] = np.nan
                y[jumps] = np.nan

                if np.isfinite(x).sum() > 1:

                    ax.plot(
                        x,
                        y,
                        linewidth=RAY_LINEWIDTH,
                        color=RAY_COLOR,
                        alpha=RAY_ALPHA,
                        transform=ccrs.PlateCarree(),
                        zorder=6
                    )

    # Rossby wave source locations
    source_lon = wave_data["source_lon"]
    source_lat = wave_data["source_lat"]

    source_valid = (
        np.isfinite(source_lon)
        & np.isfinite(source_lat)
        & (source_lon >= RAY_LON_MIN)
        & (source_lon <= RAY_LON_MAX)
        & (source_lat >= RAY_LAT_MIN)
        & (source_lat <= RAY_LAT_MAX)
    )

    ax.scatter(
        source_lon[source_valid],
        source_lat[source_valid],
        color=SOURCE_COLOR,
        s=SOURCE_SIZE,
        transform=ccrs.PlateCarree(),
        zorder=10
    )

    # Colorbar
    cbar = fig.colorbar(
        contourf,
        ax=ax,
        orientation="vertical",
        shrink=0.45,
        pad=0.06
    )

    cbar.ax.tick_params(labelsize=7)

    cbar.set_label(
        "Regression coefficient (m per unit Dipole index)",
        fontsize=8
    )

    # Save figure
    fig.savefig(
        output_file,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Figure saved to: {output_file}")


#%% 9. Main workflow

def main():

    # Read Dipole index
    dipole_index = load_dipole_index(
        CPUE_FILE
    )

    # Calculate regression patterns
    regression_results = calculate_pressure_level_regressions(
        ERA5_FILE,
        PRESSURE_LEVELS,
        dipole_index
    )

    # Read Rossby wave rays
    wave_data = load_wave_rays(
        WAVE_FILE
    )

    # Generate the figure
    plot_regression_and_wave_rays(
        regression_results,
        wave_data,
        OUTPUT_FILE
    )


if __name__ == "__main__":
    main()
