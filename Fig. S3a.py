# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Grid-point regression of geopotential height onto a climate index
and construction of the South Atlantic–Indian Ocean teleconnection index
(SAITI).

Input data
----------
1. Monthly geopotential or geopotential-height data in NetCDF format, on a
   rectilinear latitude–longitude grid. The input must contain the required
   pressure levels (200 and 500 hPa), monthly time coordinates, and the
   spatial coordinates required for the regression maps and SAITI centres.
2. An annual CSV file containing the climate-index values paired with the
   corresponding climate-field years. Required columns are the calendar year
   and the supplied index (DSADI by default). Each index value is paired with
   the geopotential-height field from the SAME year. The index is not shifted,
   detrended, or standardized again.

Preprocessing and analysis
--------------------------
Monthly geopotential-height values are linearly detrended at each grid point
over START_YEAR–END_YEAR and then averaged into complete 12-month annual
means. No seasonal climatology is removed, and annual means are not detrended
again. Regression fields are interpolated to the coordinate-defined map grid.
The three SAITI centres are extracted from the nearest native grid cells,
without spatial interpolation, and combined at 200 hPa as
[Z(38°E, 52°S) + Z(310°E, 56°S)] / 2 - Z(330°E, 38°S).

At each map grid point, the annual climate index is regressed against the
same-year annual geopotential-height field. Grid-point significance is assessed using a two-sided Student's t test.
Two options are available: the ordinary test with df = N - 2, matching
scipy.stats.linregress, or an effective-sample-size-adjusted two-sided
test with df = Neff - 2. No Monte Carlo or multiple-testing correction
is applied.

No annual SAITI–climate-index correlation analysis or corresponding
time-series figure is performed. The SAITI index is constructed and exported
as a derived annual index.

Outputs
-------
- Grid-point regression fields in NetCDF format for the specified pressure
  levels.
- The annual SAITI index and the annual geopotential heights at its three
  defining centres.
- A CSV file documenting the target and sampled coordinates of the SAITI
  centres.
- A regression map in PDF and PNG formats.
- A JSON file recording the analysis settings and software versions.

Dependencies: Python >= 3.10; numpy, pandas, xarray, scipy, matplotlib,
netCDF4; cartopy for map plotting. cftime is required for non-standard CF
calendars. Edit USER SETTINGS before running the script.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import linregress, t as student_t


# =============================================================================
# 1. USER SETTINGS
# =============================================================================

# Project-relative paths; place the required input files in the data directory.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# Input 1: monthly geopotential/geopotential-height NetCDF dataset.
HEIGHT_FILE = DATA_DIR / "monthly_geopotential.nc"

# Input 2: annual climate-index CSV, with one row per year.
# Required columns are specified by YEAR_COLUMN and INDEX_COLUMN below.
INDEX_FILE = DATA_DIR / "annual_climate_index.csv"

# All generated results are written to this project-relative directory.
OUTPUT_DIR = PROJECT_DIR / "output" / "geopotential_regression"

HEIGHT_VARIABLE = "z"       # NetCDF variable containing geopotential/geopotential height.
YEAR_COLUMN = "year"       # Actual climate-field year, not a response-variable year.
INDEX_COLUMN = "DSADI"     # Name of the supplied annual climate-index column.
CSV_ENCODING = "utf-8"     # Change only if the input CSV uses another encoding.

# The reference slice [2:54] of 1967--2021 is 1969--2020, inclusive.
START_YEAR, END_YEAR = 1969, 2020

# Select coordinates by their LABELS, rather than by dimension positions.
# Remove this selection when expver is absent; it is then ignored anyway.
# If the source uses several expver streams, prepare one consistent stream.
EXTRA_SELECTION = {"expver": 1}

SHADE_LEVEL = 500
CONTOUR_LEVEL = 200
WAVE_LEVEL = 200
GEOPOTENTIAL_DIVISOR = 9.80665  # Set to 1.0 for height already in metres.

MAP_GRID_STEP = 2.0
MAP_LAT_RANGE = (-70.0, -5.0)
MAP_LON_RANGE = (-80.0, 70.0)  # West to east: 80 W -> 0 -> 70 E.
SHADE_LEVELS = np.arange(-3.0, 3.01, 0.5)
CONTOUR_LEVELS = np.array([-12.0, -8.0, -4.0, 4.0, 8.0, 12.0])

ALPHA = 0.05
SIGNIFICANCE_METHOD = "ordinary_two_sided"
# Supported options (both are two-sided tests):
# "ordinary_two_sided": standard linregress p value; df = N - 2.
# "effective_two_sided": effective-sample-size-adjusted p value;
# df = Neff - 2, with p = 2 * upper-tail probability of |t|.

# Longitude in degrees east, latitude in degrees north, SAITI weight.
# SAITI = 0.5*Z(38 E, 52 S) + 0.5*Z(310 E, 56 S) - Z(330 E, 38 S).
# Only the first TWO centres are averaged; the third has weight -1.
WAVE_POINTS = [
    (38.0, -52.0, 0.5),
    (310.0, -56.0, 0.5),
    (330.0, -38.0, -1.0),
]

FIG_DPI = 300
PLOT_FIGURES = True
SHOW_FIGURES = True


# =============================================================================
# 2. INPUT VALIDATION AND PREPROCESSING
# =============================================================================

def validate_settings():
    if END_YEAR - START_YEAR + 1 < 5:
        raise ValueError("At least five consecutive study years are required.")
    if SIGNIFICANCE_METHOD not in {
        "ordinary_two_sided", "effective_two_sided"
    }:
        raise ValueError("Unsupported SIGNIFICANCE_METHOD.")
    if not 0.0 < ALPHA < 0.5:
        raise ValueError("ALPHA must lie between 0 and 0.5.")
    if not np.isfinite(GEOPOTENTIAL_DIVISOR) or GEOPOTENTIAL_DIVISOR <= 0:
        raise ValueError("GEOPOTENTIAL_DIVISOR must be positive.")
    if not np.isfinite(MAP_GRID_STEP) or MAP_GRID_STEP <= 0:
        raise ValueError("MAP_GRID_STEP must be positive.")
    if not np.isclose(360.0 / MAP_GRID_STEP, round(360.0 / MAP_GRID_STEP)):
        raise ValueError("MAP_GRID_STEP must divide 360 exactly.")
    west, east = MAP_LON_RANGE
    if not 0.0 < east - west <= 360.0:
        raise ValueError("MAP_LON_RANGE must increase west to east over <= 360 degrees.")
    south, north = MAP_LAT_RANGE
    if not -90.0 <= south < north <= 90.0:
        raise ValueError("Invalid MAP_LAT_RANGE.")
    if len(WAVE_POINTS) != 3 or [p[2] for p in WAVE_POINTS] != [0.5, 0.5, -1.0]:
        raise ValueError("SAITI requires three centres with weights 0.5, 0.5, -1.")
    for path in (HEIGHT_FILE, INDEX_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}. Edit USER SETTINGS.")


def detrend_1d(values):
    """Remove a linear monthly trend; retain missing-value positions."""
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    result = np.full(values.shape, np.nan)
    if valid.sum() >= 3:
        time = np.arange(values.size, dtype=float)
        coefficients = np.polyfit(time[valid], values[valid], 1)
        result[valid] = values[valid] - np.polyval(coefficients, time[valid])
    return result


def annual_detrended_height(monthly):
    """Match the reference order: monthly detrend -> complete-year mean."""
    detrended = xr.apply_ufunc(
        detrend_1d, monthly,
        input_core_dims=[["time"]], output_core_dims=[["time"]],
        vectorize=True, output_dtypes=[float],
    )
    annual = detrended.groupby("time.year").mean("time", skipna=True)
    annual = annual.where(detrended.groupby("time.year").count("time") == 12)
    other_dims = [dim for dim in annual.dims if dim != "year"]
    annual = annual.transpose("year", *other_dims)
    annual.attrs = {
        "units": "m",
        "preprocessing": "Linear monthly detrending followed by complete 12-month means",
    }
    return annual


def prepare_height(source):
    """Normalize dimension names, pressure units, calendar, and longitudes."""
    if HEIGHT_VARIABLE not in source:
        raise KeyError(f"NetCDF variable not found: {HEIGHT_VARIABLE}")
    height = source[HEIGHT_VARIABLE]
    aliases = {
        "valid_time": "time", "latitude": "lat", "longitude": "lon",
        "pressure_level": "level", "plev": "level",
    }
    height = height.rename({
        old: new for old, new in aliases.items()
        if old in height.dims and new not in height.dims
    })
    for dim, value in EXTRA_SELECTION.items():
        if dim in height.dims:
            height = height.sel({dim: value}, drop=True)
    for dim in tuple(height.dims):
        if dim not in ("time", "level", "lat", "lon"):
            if height.sizes[dim] != 1:
                raise ValueError(f"Select a label for extra dimension {dim!r} in EXTRA_SELECTION.")
            height = height.squeeze(dim, drop=True)
    if set(height.dims) != {"time", "level", "lat", "lon"}:
        raise ValueError("Height must have time, level, lat, and lon dimensions.")
    for coord in ("level", "lat", "lon"):
        values = np.asarray(height[coord].values, dtype=float)
        if height[coord].dims != (coord,) or not np.isfinite(values).all():
            raise ValueError(f"{coord} must be a finite one-dimensional coordinate.")

    units = str(height.level.attrs.get("units", "")).strip().lower()
    if units in {"pa", "pascal", "pascals"}:
        height = height.assign_coords(level=height.level / 100.0)
    elif units not in {"hpa", "mb", "mbar", "millibar", "millibars"}:
        if units:
            raise ValueError(f"Unsupported pressure unit: {units!r}; convert it to hPa.")
        if float(height.level.max()) > 2000.0:
            height = height.assign_coords(level=height.level / 100.0)
    height.level.attrs["units"] = "hPa"

    height = height.assign_coords(lon=height.lon % 360.0)
    height = height.sortby("lon").sortby("lat").sortby("time")
    # Treat 0 and 360 degrees as the same meridian. Never count it twice.
    _, first = np.unique(height.lon.values, return_index=True)
    height = height.isel(lon=np.sort(first))
    for coord in ("lat", "level"):
        if np.unique(height[coord].values).size != height.sizes[coord]:
            raise ValueError(f"Duplicate {coord} coordinates are not supported.")

    # Use calendar components instead of pandas date conversion or Dec 31.
    # This also works for 360_day and noleap CF calendars.
    try:
        year = height.time.dt.year
        height = height.where((year >= START_YEAR) & (year <= END_YEAR), drop=True)
        actual = height.time.dt.year.values * 100 + height.time.dt.month.values
    except (AttributeError, TypeError) as error:
        raise ValueError("A CF-decoded monthly time coordinate is required.") from error
    expected = np.array([
        year * 100 + month
        for year in range(START_YEAR, END_YEAR + 1)
        for month in range(1, 13)
    ])
    if not np.array_equal(actual, expected):
        raise ValueError("Input must contain exactly one record per required calendar month.")
    needed = {SHADE_LEVEL, CONTOUR_LEVEL, WAVE_LEVEL}
    if not needed.issubset(set(height.level.values.tolist())):
        raise ValueError(f"Required pressure levels are missing (hPa): {sorted(needed)}")
    return height.transpose("time", "level", "lat", "lon")


def read_index(years):
    table = pd.read_csv(INDEX_FILE, encoding=CSV_ENCODING)
    missing = {YEAR_COLUMN, INDEX_COLUMN} - set(table.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    csv_years = pd.to_numeric(table[YEAR_COLUMN], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(csv_years).all() or not np.equal(csv_years, np.floor(csv_years)).all():
        raise ValueError("CSV years must be finite integers.")
    csv_years = csv_years.astype(int)
    if np.unique(csv_years).size != csv_years.size:
        raise ValueError("CSV contains duplicate years.")
    values = pd.to_numeric(table[INDEX_COLUMN], errors="raise").to_numpy(dtype=float)
    selected = pd.Series(values, index=csv_years).reindex(years).to_numpy(dtype=float)
    if not np.isfinite(selected).all() or np.std(selected) == 0:
        raise ValueError("Provide a finite, nonconstant DSAD index for every study year.")
    return xr.DataArray(selected, dims="year", coords={"year": years}, name="DSADI")


def interpolate_map(monthly, map_lats, map_lons):
    """Coordinate-based linear interpolation, with periodic longitude edges."""
    native_lons = monthly.lon.values
    if native_lons.size < 3 or monthly.sizes["lat"] < 2:
        raise ValueError("Map interpolation requires at least 3 longitudes and 2 latitudes.")
    spacing = float(np.median(np.diff(native_lons)))
    gaps = np.diff(np.r_[native_lons, native_lons[0] + 360.0])
    if np.max(gaps) > 1.5 * spacing + 1e-8:
        raise ValueError("A regularly spaced global longitude grid is required for these maps.")
    if map_lats.min() < monthly.lat.min() or map_lats.max() > monthly.lat.max():
        raise ValueError("Requested map latitudes extend beyond the source grid.")
    left = monthly.isel(lon=[-1]).assign_coords(lon=[native_lons[-1] - 360.0])
    right = monthly.isel(lon=[0]).assign_coords(lon=[native_lons[0] + 360.0])
    extended = xr.concat([left, monthly, right], dim="lon")
    return extended.interp(lat=map_lats, lon=map_lons)


# =============================================================================
# 3. REGRESSION AND OPTIONAL EFFECTIVE SAMPLE SIZE
# =============================================================================

def autocorrelation(values, max_lag):
    values = np.asarray(values, dtype=float)
    acf = np.full(max_lag + 1, np.nan)
    acf[0] = 1.0
    for lag in range(1, max_lag + 1):
        a, b = values[:-lag], values[lag:]
        valid = np.isfinite(a) & np.isfinite(b)
        if valid.sum() >= 3 and np.std(a[valid]) > 0 and np.std(b[valid]) > 0:
            acf[lag] = np.corrcoef(a[valid], b[valid])[0, 1]
    return acf


def effective_sample_size(index, field):
    """Estimate effective sample size using a weighted full-lag autocorrelation-product approximation."""
    index, field = np.asarray(index, dtype=float), np.asarray(field, dtype=float)
    paired = np.isfinite(index) & np.isfinite(field)
    n = int(paired.sum())
    if n < 5:
        return np.nan
    # Keep missing years at their original positions in lag calculations.
    x, y = np.where(paired, index, np.nan), np.where(paired, field, np.nan)
    if np.std(x[paired]) == 0 or np.std(y[paired]) == 0:
        return np.nan
    max_lag = min(n - 1, len(index) - 2)
    ax, ay = autocorrelation(x, max_lag), autocorrelation(y, max_lag)
    lags = np.arange(1, max_lag + 1)
    products = (1.0 - lags / n) * ax[1:] * ay[1:]
    inverse_neff = (1.0 + 2.0 * np.nansum(products)) / n
    if not np.isfinite(inverse_neff) or inverse_neff <= 0:
        return np.nan
    return min(1.0 / inverse_neff, float(n))


def regress_1d(index, field):
    """Return slope, r, selected two-sided p, ordinary two-sided p, N, and Neff."""
    index, field = np.asarray(index, dtype=float), np.asarray(field, dtype=float)
    valid = np.isfinite(index) & np.isfinite(field)
    n = int(valid.sum())
    invalid = (np.nan, np.nan, np.nan, np.nan, float(n), np.nan)
    if n < 5 or np.std(index[valid]) == 0 or np.std(field[valid]) == 0:
        return invalid
    fit = linregress(index[valid], field[valid])
    slope, r, p_iid = float(fit.slope), float(fit.rvalue), float(fit.pvalue)
    if SIGNIFICANCE_METHOD == "ordinary_two_sided":
        return slope, r, p_iid, p_iid, float(n), float(n)
    neff = effective_sample_size(index, field)
    p = np.nan
    if np.isfinite(neff) and neff > 2.0:
        dof = neff - 2.0
        r = float(np.clip(r, -1.0, 1.0))
        statistic = np.inf if abs(r) >= 1.0 else abs(r) * np.sqrt(dof / (1.0 - r**2))
        # Two-sided test: account for both tails of the t distribution.
        p = float(2.0 * student_t.sf(statistic, df=dof))
        p = min(p, 1.0)
    return slope, r, p, p_iid, float(n), neff


def regression(index, annual):
    if not np.array_equal(index.year.values, annual.year.values):
        raise ValueError("Index and height years are misaligned.")
    results = xr.apply_ufunc(
        regress_1d, index, annual,
        input_core_dims=[["year"], ["year"]],
        output_core_dims=[[]] * 6,
        vectorize=True, output_dtypes=[float] * 6,
    )
    names = ("slope", "r", "p", "p_ordinary_two_sided", "n", "neff")
    result = xr.Dataset({
        name: value.transpose("lat", "lon")
        for name, value in zip(names, results)
    })
    result["dof"] = result.neff - 2.0
    result["slope"].attrs["units"] = "m per input DSAD index unit"
    result["p"].attrs.update({
        "method": SIGNIFICANCE_METHOD,
        "multiple_testing_adjustment": "none",
        "interpretation": (
            "Two-sided p value with df=N-2"
            if SIGNIFICANCE_METHOD == "ordinary_two_sided"
            else "Two-sided p value with df=Neff-2; p=2*upper-tail probability of |t|"
        ),
    })
    result["p_ordinary_two_sided"].attrs["method"] = "scipy.stats.linregress, df=N-2"
    result["n"].attrs["long_name"] = "Number of finite annual index-field pairs"
    result["neff"].attrs["long_name"] = "Effective sample size; equals N under ordinary IID test"
    result["dof"].attrs["long_name"] = "Degrees of freedom used by the selected test"
    return result


# =============================================================================
# 4. FIGURES
# =============================================================================

def save_figure(fig, filename):
    import matplotlib.pyplot as plt
    for suffix in (".pdf", ".png"):
        fig.savefig(OUTPUT_DIR / f"{filename}{suffix}", dpi=FIG_DPI, bbox_inches="tight")
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


def plot_regression_map(regs, point_table):
    """Plot the grid-point geopotential-height regression fields."""
    import matplotlib.pyplot as plt

    try:
        import cartopy.crs as ccrs
        from cartopy.util import add_cyclic_point
        from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
    except ImportError as error:
        raise ImportError(
            "Install cartopy for map plotting, or set PLOT_FIGURES=False."
        ) from error

    plt.rcParams.update({
        "font.family": "Times New Roman", "font.size": 11,
        "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })

    west, east = MAP_LON_RANGE
    centre = (west + east) / 2.0

    fig, ax = plt.subplots(
        figsize=(8.0, 4.0), dpi=FIG_DPI,
        subplot_kw={"projection": ccrs.PlateCarree(central_longitude=centre)},
    )

    # Direct projected limits preserve the requested west-to-east order.
    ax.set_xlim(west - centre, east - centre)
    ax.set_ylim(*MAP_LAT_RANGE)
    ax.coastlines(linewidth=0.8, zorder=3)

    ticks = np.arange(west, east + 1e-8, 30.0)
    ax.set_xticks(ticks, crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(-60.0, 0.0, 20.0), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())

    shade = regs[SHADE_LEVEL]
    contour = regs[CONTOUR_LEVEL]

    shade_values, cyclic_lon = add_cyclic_point(
        shade.slope.values, coord=shade.lon.values
    )
    contour_values, _ = add_cyclic_point(
        contour.slope.values, coord=contour.lon.values
    )
    significant, _ = add_cyclic_point(
        np.where(shade.p.values < ALPHA, 1.0, np.nan),
        coord=shade.lon.values,
    )

    filled = ax.contourf(
        cyclic_lon, shade.lat, shade_values,
        levels=SHADE_LEVELS, cmap="RdBu_r", extend="both",
        transform=ccrs.PlateCarree(), zorder=0,
    )

    if np.isfinite(significant).any():
        ax.contourf(
            cyclic_lon, shade.lat, significant,
            levels=[0.5, 1.5], colors="none", hatches=[".."],
            transform=ccrs.PlateCarree(), zorder=1,
        )

    if np.isfinite(contour_values).any():
        lines = ax.contour(
            cyclic_lon, contour.lat, contour_values,
            levels=CONTOUR_LEVELS, colors="black", linewidths=0.7,
            transform=ccrs.PlateCarree(), zorder=2,
        )
        ax.clabel(lines, fmt="%g", fontsize=8)

    ax.scatter(
        point_table.target_lon, point_table.target_lat,
        marker="+", s=65, linewidths=1.5, color="#E5B700",
        transform=ccrs.PlateCarree(), zorder=5,
    )

    ax.set_title(
        f"DSAD regression: {SHADE_LEVEL} hPa shading, "
        f"{CONTOUR_LEVEL} hPa contours",
        loc="left", fontsize=10,
    )

    colorbar = fig.colorbar(
        filled, ax=ax, orientation="horizontal",
        pad=0.16, fraction=0.06, aspect=40,
    )
    colorbar.set_label("Geopotential height (m per DSAD index unit)")

    fig.tight_layout()
    save_figure(fig, "DSAD_height_regression")


# =============================================================================
# 5. ANALYSIS AND OUTPUT
# =============================================================================

def main():
    validate_settings()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    years = np.arange(START_YEAR, END_YEAR + 1)
    dsad = read_index(years)
    map_lons = np.arange(0.0, 360.0, MAP_GRID_STEP)
    map_lats = np.arange(MAP_LAT_RANGE[0], MAP_LAT_RANGE[1] + 1e-8, MAP_GRID_STEP)
    point_lons = xr.DataArray([point[0] for point in WAVE_POINTS], dims="point")
    point_lats = xr.DataArray([point[1] for point in WAVE_POINTS], dims="point")
    weights = xr.DataArray([point[2] for point in WAVE_POINTS], dims="point")
    annual_maps = {}
    with xr.open_dataset(HEIGHT_FILE) as source:
        height = prepare_height(source)
        for level in sorted({SHADE_LEVEL, CONTOUR_LEVEL}):
            monthly = interpolate_map(height.sel(level=level), map_lats, map_lons).load()
            annual_maps[level] = annual_detrended_height(monthly / GEOPOTENTIAL_DIVISOR)
        if point_lats.min() < height.lat.min() or point_lats.max() > height.lat.max():
            raise ValueError("SAITI centres extend beyond the source latitude range.")
        point_monthly = (
            height.sel(level=WAVE_LEVEL)
            .sel(lon=point_lons, lat=point_lats, method="nearest")
            .load() / GEOPOTENTIAL_DIVISOR
        )
    point_annual = annual_detrended_height(point_monthly)
    # Keep every term in one expression: average the two southern centres,
    # then subtract the northern centre. Do not divide the full sum by two.
    saiti = (point_annual * weights).sum("point", skipna=False).rename("SAITI")
    saiti.attrs = {
        "units": "m", "long_name": "South Atlantic-Indian Ocean teleconnection index",
        "pressure_level_hPa": WAVE_LEVEL,
        "definition": "[Z(38E,52S) + Z(310E,56S)] / 2 - Z(330E,38S)",
        "preprocessing": "Monthly linear detrending, then complete-year means at three native grid cells",
    }
    if int(np.isfinite(saiti.values).sum()) < 5:
        raise ValueError("Fewer than five complete SAITI years are available.")
    point_table = pd.DataFrame({
        "point": np.arange(1, len(WAVE_POINTS) + 1),
        "target_lon": point_lons.values, "target_lat": point_lats.values,
        "sampled_lon": point_monthly.lon.values, "sampled_lat": point_monthly.lat.values,
        "weight": weights.values,
    })
    saiti.to_netcdf(OUTPUT_DIR / "SAITI.nc")
    point_annual.rename("height").to_netcdf(OUTPUT_DIR / "SAITI_centre_annual_heights.nc")
    point_table.to_csv(OUTPUT_DIR / "SAITI_centres.csv", index=False)
    # Export the derived SAITI index independently; no paired-series
    # correlation statistics are calculated in this workflow.
    pd.DataFrame({
        "year": years,
        "SAITI": saiti.values,
    }).to_csv(
        OUTPUT_DIR / "SAITI_annual_index.csv", index=False,
    )
    regs = {}
    for level, annual in annual_maps.items():
        result = regression(dsad, annual)
        result.attrs.update({
            "start_year": START_YEAR, "end_year": END_YEAR,
            "pressure_level_hPa": level, "significance_method": SIGNIFICANCE_METHOD,
            "alpha": ALPHA, "pairing": "DSADI(year) vs height(year); no additional shift",
            "preprocessing": "Monthly linear detrending followed by complete 12-month means",
        })
        result.to_netcdf(OUTPUT_DIR / f"DSAD_Z{level}_regression.nc")
        regs[level] = result
        tested = int(np.isfinite(result.p.values).sum())
        passed = int((result.p.values < ALPHA).sum())
        print(f"{level} hPa: {passed}/{tested} tested map cells have p < {ALPHA:g} (local tests).")
    settings = {
        "height_file": str(HEIGHT_FILE), "index_file": str(INDEX_FILE),
        "height_variable": HEIGHT_VARIABLE, "year_column": YEAR_COLUMN,
        "index_column": INDEX_COLUMN, "csv_encoding": CSV_ENCODING,
        "start_year": START_YEAR, "end_year": END_YEAR,
        "extra_selection": EXTRA_SELECTION, "geopotential_divisor": GEOPOTENTIAL_DIVISOR,
        "shade_level_hPa": SHADE_LEVEL, "contour_level_hPa": CONTOUR_LEVEL,
        "wave_level_hPa": WAVE_LEVEL, "wave_points": WAVE_POINTS,
        "map_grid_step": MAP_GRID_STEP, "map_lat_range": MAP_LAT_RANGE,
        "map_lon_range": MAP_LON_RANGE, "shade_levels": SHADE_LEVELS.tolist(),
        "contour_levels": CONTOUR_LEVELS.tolist(),
        "alpha": ALPHA, "significance_method": SIGNIFICANCE_METHOD,
        "preprocessing": "Monthly linear detrending -> complete 12-month means",
        "index_preprocessing": "Supplied values used directly; no additional shift",
        "software_versions": {
            "numpy": np.__version__, "pandas": pd.__version__, "xarray": xr.__version__,
        },
    }
    (OUTPUT_DIR / "analysis_settings.json").write_text(
        json.dumps(settings, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(
        f"SAITI index constructed: "
        f"{int(np.isfinite(saiti.values).sum())} annual values."
    )
    if PLOT_FIGURES:
        plot_regression_map(regs, point_table)

    print(f"Outputs written to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
