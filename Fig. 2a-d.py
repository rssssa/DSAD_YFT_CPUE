# -*- coding: utf-8 -*-
"""
@author: zgj
"""
# -*- coding: utf-8 -*-
"""
Configurable index–climate correlation analysis for reproducible figure generation.

Scope
-----
Annual index CSV; monthly ERSST-like SST files; monthly ERA5 u/v,
precipitation, and sea-level pressure on rectilinear global grids.
"""

from pathlib import Path
import importlib.metadata
import json
import platform
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl import ticker
from cartopy.util import add_cyclic_point
from scipy.stats import t as t_dist
import metpy.calc as mpcalc
from metpy.units import units


#%% ==========================================================================
# 1. USER SETTINGS
# =============================================================================

# Project directory (the directory containing this script)
PROJECT_DIR = Path(__file__).resolve().parent

# Root directory for all input datasets
DATA_DIR = PROJECT_DIR / "data"

# Annual climate-index CSV file (including the index and year columns)
INDEX_CSV = DATA_DIR / "index" / "annual_index.csv"

# Directory containing monthly sea surface temperature (SST) NetCDF files
SST_DATA_DIR = DATA_DIR / "sst"

# ERA5 monthly wind components (u and v) at the selected pressure level
WIND_FILE = DATA_DIR / "era5" / "wind_data.nc"

# ERA5 monthly precipitation data
PRECIP_FILE = DATA_DIR / "era5" / "precipitation_data.nc"

# ERA5 monthly sea-level pressure data
SLP_FILE = DATA_DIR / "era5" / "sea_level_pressure_data.nc"

# Directory for generated figures, statistics, and metadata
OUTPUT_DIR = PROJECT_DIR / "output"

START_YEAR, END_YEAR = 1969, 2020
INDEX_COLUMN = "DSADI"
INDEX_LABEL = "DSAD"
CSV_ENCODING = "utf-8"
INDEX_YEAR_COLUMN = "year"

# The supplied study uses CSV labels 1970–2021 for index years 1969–2020.
# Set to 0 when CSV labels already represent the actual index years.
INDEX_YEAR_LABEL_OFFSET = 1

# Set INDEX_YEAR_COLUMN=None only when rows are already in analysis-year order.
# In that case, the row count must exactly match the selected analysis period.

# Filename pattern for the monthly SST NetCDF files in SST_DATA_DIR.
# Rename this pattern if the input files use a different naming convention.
SST_FILENAME_TEMPLATE = "sst_{year}{month:02d}.nc"
SST_VARIABLE = "sst"
WIND_U_VARIABLE = "u"
WIND_V_VARIABLE = "v"
PRECIP_VARIABLE = "tp"
SLP_VARIABLE = "msl"
WIND_PRESSURE_HPA = 200.0

# Explicit assumption used only when a wind file has no pressure coordinate.
# Set to None to require pressure metadata; otherwise it must equal the target.
WIND_LEVEL_IF_ABSENT_HPA = 200.0

# Select additional ERA5 dimensions when present. expver is merged separately.
EXTRA_SELECTION = {"number": 1, "ensemble": 1, "member": 1}
PREFERRED_EXPVER = 1

# Use file metadata unless an override is explicitly provided.
SST_UNITS_OVERRIDE = None
WIND_UNITS_OVERRIDE = None
PRECIP_UNITS_OVERRIDE = None
SLP_UNITS_OVERRIDE = None

ERA5_GRID_STEP = 2.0
ERA5_COORD_TOLERANCE = 1e-6
ICE_VALUE = -1.8  # Set to None to disable sentinel masking.
MASK_ICE_ENTIRE_YEAR = True

# The original analysis averages all available months. Set to 12 to require
# a complete annual record at every individual grid cell.
MIN_VALID_MONTHS = 1
MIN_VALID_YEARS = 5
STIPPLE_ALPHA = 0.05
CONTOUR_ALPHA = 0.10
STATISTICS_BLOCK_SIZE = 4096
EARTH_RADIUS = 6.371e6

SAVE_FIGURE = True
SHOW_FIGURE = True
SAVE_STATISTICS = True
SAVE_ANNUAL_FIELDS = False
FIGURE_FORMATS = ("pdf",)
OUTPUT_STEMS = {
    "sst": "Fig2a_index_SST_correlation",
    "gradient": "Fig2b_index_meridional_SST_gradient",
    "precip_slp": "Fig2c_index_precipitation_SLP",
    "stretching": "Fig2d_index_RWS_stretching_term",
}

# Plot settings use the layout in the attached script.
FIGSIZE = (9.0, 5.5)
SUBPLOT_LAYOUT = (1, 1, 1)
FIG_DPI = 300
FONT_FAMILY = "Times New Roman"
MAP_EXTENT = (250.0, 345.0, -70.0, -10.0)
CENTRAL_LONGITUDE = 200.0
XTICK_STEP = 30.0
YTICK_STEP = 20.0
REGION_BOX = (300.0, -55.0, 30.0, 20.0)  # lon, lat, width, height; or None.
SST_LEVELS = np.arange(-0.6, 0.7, 0.1)
GRADIENT_LEVELS = np.arange(-0.6, 0.7, 0.1)
STRETCHING_LEVELS = np.arange(-0.5, 0.6, 0.1)
PRECIP_LEVELS = np.arange(-0.35, 0.4, 0.05)
SLP_LEVELS = np.arange(-0.5, 0.6, 0.1)
FIELD_CMAP = "RdBu_r"
PRECIP_CMAP = "BrBG"

# "neff" reproduces the attached grid-point critical-correlation contours.
# "fixed" uses reference correlation contours only; "none" omits these lines.
REFERENCE_CONTOUR_MODE = "neff"
FIXED_REFERENCE_LEVELS = (-0.231, 0.231)
SHADE_SOUTHERN_MISSING = False
MISSING_SHADE_LATITUDE = -60.0


# =============================================================================
# 2. SETTINGS AND INPUT VALIDATION
# =============================================================================

def validate_settings():
    if START_YEAR > END_YEAR or END_YEAR - START_YEAR + 1 < MIN_VALID_YEARS:
        raise ValueError("The analysis period is invalid or too short.")
    if not 1 <= MIN_VALID_MONTHS <= 12:
        raise ValueError("MIN_VALID_MONTHS must be between 1 and 12.")
    if MIN_VALID_YEARS < 5:
        raise ValueError("MIN_VALID_YEARS must be at least 5.")
    if not (0 < STIPPLE_ALPHA < 1 and 0 < CONTOUR_ALPHA < 1):
        raise ValueError("STIPPLE_ALPHA and CONTOUR_ALPHA must be between 0 and 1.")
    if STATISTICS_BLOCK_SIZE < 1 or ERA5_GRID_STEP <= 0:
        raise ValueError("Block size and sampling step must be positive.")
    if REFERENCE_CONTOUR_MODE not in ("neff", "fixed", "none"):
        raise ValueError("Unknown REFERENCE_CONTOUR_MODE.")
    if not isinstance(INDEX_YEAR_LABEL_OFFSET, (int, np.integer)):
        raise ValueError("INDEX_YEAR_LABEL_OFFSET must be an integer.")
    west, east, south, north = MAP_EXTENT
    if not (0 <= west < east <= 360 and -90 <= south < north <= 90):
        raise ValueError("MAP_EXTENT must be ordered and must not cross 0/360.")
    for path in (INDEX_CSV, WIND_FILE, PRECIP_FILE, SLP_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Input file not found: {path}")
    if not SST_DATA_DIR.is_dir():
        raise FileNotFoundError(f"SST directory not found: {SST_DATA_DIR}")


def read_index():
    table = pd.read_csv(INDEX_CSV, encoding=CSV_ENCODING)
    if INDEX_COLUMN not in table:
        raise KeyError(f"Index column {INDEX_COLUMN!r} not found in {INDEX_CSV}.")
    years = np.arange(START_YEAR, END_YEAR + 1)
    values = pd.to_numeric(table[INDEX_COLUMN], errors="raise").to_numpy(float)
    if np.isinf(values).any():
        raise ValueError("The index contains infinite values.")

    if INDEX_YEAR_COLUMN is None:
        if len(values) != len(years):
            raise ValueError("Without a year column, CSV rows must match analysis years exactly.")
        aligned = values
        csv_labels = np.full(len(years), np.nan)
    else:
        if INDEX_YEAR_COLUMN not in table:
            raise KeyError(f"Year column {INDEX_YEAR_COLUMN!r} not found.")
        labels = pd.to_numeric(table[INDEX_YEAR_COLUMN], errors="raise").to_numpy(float)
        if not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all():
            raise ValueError("CSV year labels must be finite integers.")
        actual_years = labels.astype(int) - INDEX_YEAR_LABEL_OFFSET
        if len(np.unique(actual_years)) != len(actual_years):
            raise ValueError("Duplicate effective index years found.")
        aligned_series = pd.Series(values, index=actual_years).reindex(years)
        missing_years = years[~np.isin(years, actual_years)]
        if len(missing_years):
            warnings.warn(f"Missing index years retained as NaN: {missing_years.tolist()}")
        aligned = aligned_series.to_numpy(float)
        csv_labels = years + INDEX_YEAR_LABEL_OFFSET

    if np.isfinite(aligned).sum() < MIN_VALID_YEARS:
        raise ValueError("Too few finite annual index values.")
    if np.nanstd(aligned) == 0:
        raise ValueError("The index has zero variance.")
    pd.DataFrame({
        "analysis_year": years,
        "expected_csv_year_label": csv_labels,
        INDEX_COLUMN: aligned,
    }).to_csv(OUTPUT_DIR / "index_year_alignment.csv", index=False)
    return aligned, years


# =============================================================================
# 3. MONTHLY PREPROCESSING
# =============================================================================
def preprocess_monthly(data, years, ice_value=None):
    """Mask sea ice (optional), remove the seasonal cycle, compute annual
    anomalies, and remove the linear trend at each grid cell."""
    data = np.asarray(data, dtype=float).copy()
    if data.ndim != 4 or data.shape[1] != 12:
        raise ValueError("Expected monthly data with dimensions (year, 12, lat, lon).")
    n_years, _, nlat, nlon = data.shape
    years = np.asarray(years)
    if len(years) != n_years:
        raise ValueError(f"Year vector length ({len(years)}) does not match data ({n_years}).")

    if ice_value is not None:
        ice_mask = np.isclose(data, ice_value)
        data[ice_mask] = np.nan
        if MASK_ICE_ENTIRE_YEAR:
            ice_any_month = ice_mask.any(axis=1)
            data[np.broadcast_to(
                ice_any_month[:, None, :, :], data.shape
            )] = np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        monthly_climatology = np.nanmean(data, axis=0)

    monthly_anomaly = data - monthly_climatology[None, :, :, :]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        annual_anomaly = np.nanmean(monthly_anomaly, axis=1)
        annual_anomaly[np.isfinite(monthly_anomaly).sum(axis=1) < MIN_VALID_MONTHS] = np.nan

    detrended = np.full_like(annual_anomaly, np.nan, dtype=float)

    for i in range(nlat):
        for j in range(nlon):
            series = annual_anomaly[:, i, j]
            valid = np.isfinite(series)

            if valid.sum() < 3:
                continue

            coefficients = np.polyfit(years[valid], series[valid], deg=1)
            fitted_trend = np.polyval(coefficients, years[valid])
            detrended[valid, i, j] = series[valid] - fitted_trend

    return detrended


def _find_coord_name(ds, candidates):
    """Return the first coordinate/dimension name matching candidates."""
    for name in candidates:
        if name in ds.coords or name in ds.dims:
            return name
    lower_lookup = {name.lower(): name for name in list(ds.coords) + list(ds.dims)}
    for name in candidates:
        if name.lower() in lower_lookup:
            return lower_lookup[name.lower()]
    raise KeyError(f"Could not find any of these coordinates/dimensions: {candidates}")


def _sample_era5_grid(da, lat_name, lon_name):
    """Select exact native ERA5 sampling locations before loading any data."""
    step = float(ERA5_GRID_STEP)
    if step <= 0:
        raise ValueError("ERA5_GRID_STEP must be positive.")
    if not (np.isclose(180 / step, round(180 / step))
            and np.isclose(360 / step, round(360 / step))):
        raise ValueError("ERA5_GRID_STEP must divide both 180 and 360.")

    native_lat = np.asarray(da[lat_name].values, dtype=float)
    native_lon = np.asarray(da[lon_name].values, dtype=float)
    if native_lat.ndim != 1 or native_lon.ndim != 1:
        raise ValueError("ERA5 coordinates must be one-dimensional.")
    if (not np.isfinite(native_lat).all()
            or not np.isfinite(native_lon).all()):
        raise ValueError("ERA5 coordinates must be finite.")

    target_lat = np.linspace(90.0, -90.0, round(180 / step) + 1)
    target_lon = np.arange(round(360 / step), dtype=float) * step
    lon360 = np.mod(native_lon, 360.0)

    # Validate coordinate matches explicitly; no nearest-point substitution.
    def exact_positions(native, target, name):
        order = np.argsort(native)
        sorted_values = native[order]
        right = np.searchsorted(sorted_values, target)
        left = np.clip(right - 1, 0, len(sorted_values) - 1)
        right = np.clip(right, 0, len(sorted_values) - 1)
        take = np.where(
            np.abs(sorted_values[left] - target)
            <= np.abs(sorted_values[right] - target),
            left, right,
        )
        mismatch = np.abs(sorted_values[take] - target)
        if np.any(mismatch > ERA5_COORD_TOLERANCE):
            missing = target[mismatch > ERA5_COORD_TOLERANCE]
            raise ValueError(
                f"ERA5 {name} does not contain exact target locations "
                f"{missing[:8]}. No interpolation is performed."
            )
        return order[take]

    lat_positions = exact_positions(native_lat, target_lat, "latitude")
    lon_positions = exact_positions(lon360, target_lon, "longitude")

    # isel operates on the lazy field: sample before .values or .load().
    sampled = da.isel({
        lat_name: lat_positions,
        lon_name: lon_positions,
    })
    sampled = sampled.assign_coords({
        lat_name: native_lat[lat_positions],
        lon_name: lon360[lon_positions],
    })
    print(
        f"ERA5 {da.name}: native grid "
        f"{len(native_lat)} x {len(native_lon)} -> "
        f"sampled grid {len(target_lat)} x {len(target_lon)} "
        f"({step:g}-degree spacing; exact point selection)"
    )
    return sampled


def _select_monthly_field(ds, var, start_year, end_year, pressure_hpa=None):
    """Select time, pressure, and exact ERA5 sampling points before loading arrays."""
    if var not in ds:
        raise KeyError(
            f"Variable '{var}' not found. "
            f"Available variables: {list(ds.data_vars)}"
        )
    da = ds[var]
    time_dim = _find_coord_name(da, ["valid_time", "time"])
    lat_name = _find_coord_name(da, ["latitude", "lat"])
    lon_name = _find_coord_name(da, ["longitude", "lon"])
    da = da.sel({
        time_dim: slice(f"{start_year}-01-01", f"{end_year}-12-31")
    })

    # Apply spatial sampling before expver merging and array loading.
    da = _sample_era5_grid(da, lat_name, lon_name)

    if pressure_hpa is not None:
        da = select_pressure(da, pressure_hpa)

    for dim in list(da.dims):
        if dim in (time_dim, lat_name, lon_name, "expver"):
            continue
        if da.sizes[dim] == 1:
            da = da.isel({dim: 0}, drop=True)
        elif dim in EXTRA_SELECTION:
            da = da.sel({dim: EXTRA_SELECTION[dim]}, drop=True)
        else:
            raise ValueError(
                f"Unexpected dimension {dim!r}; configure EXTRA_SELECTION explicitly."
            )

    # Validate the full monthly sequence before loading the sampled data.
    actual = pd.DatetimeIndex(da[time_dim].values).to_period("M")
    expected = pd.period_range(
        f"{start_year}-01", f"{end_year}-12", freq="M"
    )
    if not actual.equals(expected):
        raise ValueError(
            f"Variable '{var}' does not contain the expected "
            "consecutive monthly timestamps."
        )

    # Each version is loaded only on the sampled grid, avoiding full-grid
    # array materialization by combine_first or an implicit broadcast.
    if "expver" in da.dims:
        versions = list(np.asarray(da["expver"].values))
        preferred = next(
            (value for value in versions
             if str(value).strip() in (str(PREFERRED_EXPVER), f"{PREFERRED_EXPVER}.0")),
            versions[0],
        )
        data = np.array(
            da.sel(expver=preferred, drop=True)
            .transpose(time_dim, lat_name, lon_name).values,
            dtype=float, copy=True,
        )
        for version in versions:
            if version == preferred or np.isfinite(data).all():
                continue
            other = np.asarray(
                da.sel(expver=version, drop=True)
                .transpose(time_dim, lat_name, lon_name).values,
                dtype=float,
            )
            fill = ~np.isfinite(data) & np.isfinite(other)
            data[fill] = other[fill]
    else:
        data = np.asarray(
            da.transpose(time_dim, lat_name, lon_name).values,
            dtype=float,
        )

    lon = np.asarray(da[lon_name].values, dtype=float)
    lat = np.asarray(da[lat_name].values, dtype=float)
    return data, lon, lat

# =============================================================================
# 4. READ SST AND SAMPLED ERA5 FIELDS
# =============================================================================

def select_pressure(da, pressure_hpa):
    names = ("pressure_level", "level", "plev", "isobaricInhPa", "isobaricInPa")
    name = next((key for key in names if key in da.coords), None)
    if name is None:
        if (WIND_LEVEL_IF_ABSENT_HPA is None
                or not np.isclose(WIND_LEVEL_IF_ABSENT_HPA, pressure_hpa)):
            raise ValueError("Missing wind pressure coordinate; configure the explicit single-level assumption.")
        return da

    coord = da[name]
    values = np.asarray(coord.values, dtype=float)
    pressure_units = str(coord.attrs.get("units", "")).lower().strip()
    in_pa = pressure_units in ("pa", "pascal", "pascals") or name == "isobaricInPa"
    if not pressure_units and np.nanmax(values) > 2000:
        in_pa = True
    target = pressure_hpa * (100 if in_pa else 1)
    matches = np.flatnonzero(np.isclose(np.atleast_1d(values), target))
    if len(matches) != 1:
        raise ValueError(f"No unique {pressure_hpa:g}-hPa pressure level found in {name!r}.")
    if name in da.dims:
        return da.isel({name: int(matches[0])}, drop=True)
    return da


def convert_values(data, source_units, kind, override=None):
    """Convert units without changing the temporal accumulation convention."""
    declared = source_units if override is None else override
    normalized = str(declared).lower().replace(" ", "").replace("_", "")
    if kind == "sst":
        if normalized in ("k", "kelvin", "degreekelvin", "degreeskelvin"):
            return data - 273.15, "degC"
        if normalized in ("c", "°c", "degc", "celsius", "degreec", "degreesc", "degreecelsius", "degreescelsius"):
            return data, "degC"
    elif kind == "wind":
        if normalized in ("m/s", "ms-1", "ms**-1", "ms^-1", "m.s-1"):
            return data, "m s-1"
    elif kind == "slp":
        if normalized in ("pa", "pascal", "pascals"):
            return data / 100.0, "hPa"
        if normalized in ("hpa", "mbar", "millibar", "millibars"):
            return data, "hPa"
    elif kind == "precip":
        if normalized in ("m", "metre", "metres", "meter", "meters"):
            return data * 1000.0, "mm"
        if normalized in ("mm", "millimetre", "millimeter", "kgm-2", "kgm**-2"):
            return data, "mm"
    raise ValueError(
        f"Unrecognized {kind} units {declared!r}. Check input metadata and the corresponding units override."
    )


def read_era5_var(path, var, years, kind, pressure_hpa=None, units_override=None):
    with xr.open_dataset(path, engine="netcdf4") as ds:
        if var not in ds:
            raise KeyError(f"Variable {var!r} not found in {path}.")
        source_units = ds[var].attrs.get("units", "")
        data, lon, lat = _select_monthly_field(
            ds, var, int(years[0]), int(years[-1]), pressure_hpa=pressure_hpa
        )
    data, output_units = convert_values(data, source_units, kind, units_override)
    data = data.reshape(len(years), 12, len(lat), len(lon))
    print(f"ERA5 {var}: monthly shape = {data.shape}")
    return data, lon, lat, output_units


def read_sst(years):
    arrays = []
    reference_lon = reference_lat = None
    for year in years:
        print(f"Reading SST: {year}")
        for month in range(1, 13):
            path = SST_DATA_DIR / SST_FILENAME_TEMPLATE.format(year=int(year), month=month)
            if not path.is_file():
                raise FileNotFoundError(f"Missing SST file: {path}")
            with xr.open_dataset(path, engine="netcdf4") as ds:
                if SST_VARIABLE not in ds:
                    raise KeyError(f"Variable {SST_VARIABLE!r} not found in {path}.")
                da = ds[SST_VARIABLE]
                time_name = _find_coord_name(da, ["time", "valid_time"])
                lat_name = _find_coord_name(da, ["lat", "latitude"])
                lon_name = _find_coord_name(da, ["lon", "longitude"])
                actual = pd.DatetimeIndex(np.atleast_1d(da[time_name].values)).to_period("M")
                expected = pd.Period(f"{int(year)}-{month:02d}", freq="M")
                if len(actual) != 1 or actual[0] != expected:
                    raise ValueError(f"SST timestamp does not match the requested month: {path}")
                for dim in list(da.dims):
                    if dim not in (lat_name, lon_name):
                        if da.sizes[dim] != 1:
                            raise ValueError(f"Unexpected SST dimension {dim!r} in {path}.")
                        da = da.isel({dim: 0}, drop=True)
                lon = np.mod(np.asarray(da[lon_name].values, dtype=float), 360.)
                lat = np.asarray(da[lat_name].values, dtype=float)
                if lon.ndim != 1 or lat.ndim != 1:
                    raise ValueError("SST must have one-dimensional latitude and longitude coordinates.")
                order = np.argsort(lon)
                lon = lon[order]
                if (not np.isfinite(lon).all() or not np.isfinite(lat).all()
                        or np.any(np.diff(lon) <= 0)
                        or not (np.all(np.diff(lat) > 0) or np.all(np.diff(lat) < 0))):
                    raise ValueError(f"Invalid or duplicate SST coordinates in {path}.")
                data = np.asarray(da.transpose(lat_name, lon_name).isel({lon_name: order}).values, dtype=float)
                data, _ = convert_values(data, da.attrs.get("units", ""), "sst", SST_UNITS_OVERRIDE)
                if reference_lon is None:
                    reference_lon, reference_lat = lon.copy(), lat.copy()
                elif (lon.shape != reference_lon.shape or lat.shape != reference_lat.shape
                      or not np.allclose(lon, reference_lon) or not np.allclose(lat, reference_lat)):
                    raise ValueError(f"SST grid changed between monthly files: {path}")
                arrays.append(data)
    monthly = np.stack(arrays).reshape(len(years), 12, len(reference_lat), len(reference_lon))
    return monthly, reference_lon, reference_lat


# =============================================================================
# 5. AUTOCORRELATION-ADJUSTED POINTWISE SIGNIFICANCE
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


def significance_with_neff(
    field, index, alpha=STIPPLE_ALPHA, block_size=STATISTICS_BLOCK_SIZE,
    *, contour_alpha=CONTOUR_ALPHA,
):
    """Return correlations and two-sided tests using df = Neff - 2.

    Alpha controls stippling. Contour_alpha defines the critical correlation.
    """
    field = np.asarray(field)
    index = np.asarray(index, dtype=float)
    if field.ndim != 3:
        raise ValueError("field must have dimensions (year, lat, lon).")
    nt, nlat, nlon = field.shape
    if index.ndim != 1 or len(index) != nt:
        raise ValueError("Index length must match the field time dimension.")
    if not (0 < alpha < 1 and 0 < contour_alpha < 1) or block_size < 1:
        raise ValueError("Both alpha levels must be between 0 and 1, and block_size >= 1.")
    shape = (nlat, nlon)
    if nt < MIN_VALID_YEARS:
        empty = np.full(shape, np.nan)
        return (empty.copy(), np.zeros(shape, dtype=bool),
                empty.copy(), empty.copy(), empty.copy())

    flat = field.reshape(nt, -1)
    ngrid = flat.shape[1]
    r_out = np.full(ngrid, np.nan)
    neff_out = np.full(ngrid, np.nan)
    rcrit_out = np.full(ngrid, np.nan)
    p_out = np.full(ngrid, np.nan)
    index_acf = autocorrelation(index, max_lag=nt - 2)

    def column_correlation(a, b):
        valid = np.isfinite(a) & np.isfinite(b)
        count = valid.sum(axis=0)
        denominator = np.maximum(count, 1)
        ma = np.where(valid, a, 0.0).sum(axis=0) / denominator
        mb = np.where(valid, b, 0.0).sum(axis=0) / denominator
        da = np.where(valid, a - ma, 0.0)
        db = np.where(valid, b - mb, 0.0)
        aa = np.sum(da * da, axis=0)
        bb = np.sum(db * db, axis=0)
        ab = np.sum(da * db, axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = ab / np.sqrt(aa * bb)
        usable = (count >= 3) & (aa > 0) & (bb > 0)
        return np.where(usable, np.clip(rr, -1.0, 1.0), np.nan), count

    for start in range(0, ngrid, block_size):
        stop = min(start + block_size, ngrid)
        x = np.asarray(flat[:, start:stop], dtype=float)
        r, n_pair = column_correlation(x, index[:, None])
        valid_r = (n_pair >= MIN_VALID_YEARS) & np.isfinite(r)
        r = np.where(valid_r, r, np.nan)
        if not valid_r.any():
            continue
        max_lag = np.minimum(n_pair - 1, nt - 2)
        weighted_sum = np.zeros(stop - start, dtype=float)

        for lag in range(1, nt - 1):
            rho_y = index_acf[lag]
            if not np.isfinite(rho_y):
                continue
            active = valid_r & (lag <= max_lag)
            if not active.any():
                continue
            rho_x, _ = column_correlation(x[:-lag], x[lag:])
            usable = active & np.isfinite(rho_x)
            weight = 1.0 - lag / np.maximum(n_pair, 1)
            weighted_sum[usable] += weight[usable] * rho_x[usable] * rho_y

        with np.errstate(divide="ignore", invalid="ignore"):
            inverse_neff = (1.0 + 2.0 * weighted_sum) / n_pair
            neff = np.minimum(1.0 / inverse_neff, n_pair.astype(float))
        valid_test = (valid_r & np.isfinite(inverse_neff)
                      & (inverse_neff > 0) & np.isfinite(neff) & (neff > 2))
        neff = np.where(valid_test, neff, np.nan)
        dof = neff - 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            statistic = r * np.sqrt(dof / (1.0 - r**2))
        p = 2.0 * t_dist.sf(np.abs(statistic), df=dof)
        p = np.where(valid_test, p, np.nan)
        critical_t = t_dist.ppf(1.0 - contour_alpha / 2.0, df=dof)
        rcrit = critical_t / np.sqrt(critical_t**2 + dof)
        r_out[start:stop] = r
        neff_out[start:stop] = neff
        rcrit_out[start:stop] = rcrit
        p_out[start:stop] = p

    r = r_out.reshape(shape)
    neff_map = neff_out.reshape(shape)
    r_crit_map = rcrit_out.reshape(shape)
    p_value = p_out.reshape(shape)
    sig = np.isfinite(p_value) & (p_value < alpha)
    return r, sig, neff_map, r_crit_map, p_value

# =============================================================================
# 6. PHYSICAL DIAGNOSTICS
# =============================================================================

def rws_stretching_monthly(u_monthly, v_monthly, lon_wind, lat_wind, years):
    """Retain the supplied MetPy dx/dy stretching diagnostic, in s^-2."""
    if u_monthly.shape != v_monthly.shape:
        raise ValueError("Wind component shapes differ.")
    nlat = len(lat_wind)
    nlon = len(lon_wind)

    if nlat < 3 or nlon < 3:
        raise ValueError(
            "At least three latitude and longitude points are required."
        )

    # Calculate on nonpolar rows to avoid singular zonal distances at the poles.
    # Polar output rows remain NaN.
    valid_lat = np.flatnonzero(
        np.abs(lat_wind) < 90.0 - 1e-8
    )

    if (
        len(valid_lat) < 3
        or np.any(np.diff(valid_lat) != 1)
    ):
        raise ValueError(
            "At least three consecutive nonpolar latitude rows are required."
        )

    lat_calc = lat_wind[valid_lat]

    # Grid increments retain the actual coordinate orientation.
    dx, dy = mpcalc.lat_lon_grid_deltas(
        lon_wind,
        lat_calc,
    )

    # Coriolis parameter, broadcast over longitude.
    f = mpcalc.coriolis_parameter(
        lat_calc * units.degree
    ).to("1 / second")[:, None]

    rws_monthly = np.full(
        u_monthly.shape,
        np.nan,
        dtype=float,
    )

    for year_index in range(len(years)):
        print(
            f"Calculating RWS stretching term: "
            f"{years[year_index]}"
        )

        for month_index in range(12):
            u = (
                u_monthly[year_index, month_index, valid_lat, :]
                * units("m / second")
            )
            v = (
                v_monthly[year_index, month_index, valid_lat, :]
                * units("m / second")
            )

            # Relative vorticity and horizontal divergence.
            zeta = mpcalc.vorticity(
                u,
                v,
                dx=dx,
                dy=dy,
                x_dim=-1,
                y_dim=-2,
            )

            div = mpcalc.divergence(
                u,
                v,
                dx=dx,
                dy=dy,
                x_dim=-1,
                y_dim=-2,
            )

            # Original diagnostic: stretching term only, in s^-2.
            eta = zeta + f
            stretching = -eta * div

            rws_monthly[
                year_index,
                month_index,
                valid_lat,
                :
            ] = stretching.to("1 / second**2").magnitude
    return rws_monthly


def meridional_sst_gradient(annual_sst, lat):
    """Signed meridional gradient of annual SST anomalies, in degC/100 km."""
    lat_rad = np.deg2rad(np.asarray(lat, dtype=float))
    if len(lat_rad) < 3:
        raise ValueError("At least three SST latitude rows are required.")
    gradient = np.full_like(annual_sst, np.nan, dtype=float)
    for j in range(1, len(lat_rad) - 1):
        dy = EARTH_RADIUS * (lat_rad[j + 1] - lat_rad[j - 1])
        gradient[:, j, :] = (annual_sst[:, j + 1, :] - annual_sst[:, j - 1, :]) / dy
    dy = EARTH_RADIUS * (lat_rad[-1] - lat_rad[-2])
    gradient[:, -1, :] = (annual_sst[:, -1, :] - annual_sst[:, -2, :]) / dy
    dy = EARTH_RADIUS * (lat_rad[1] - lat_rad[0])
    gradient[:, 0, :] = (annual_sst[:, 1, :] - annual_sst[:, 0, :]) / dy
    return gradient * 1e5


def matching_grid(lon_a, lat_a, lon_b, lat_b):
    return (lon_a.shape == lon_b.shape and lat_a.shape == lat_b.shape
            and np.allclose(lon_a, lon_b) and np.allclose(lat_a, lat_b))


# =============================================================================
# 7. SAVE REPRODUCIBLE NUMERICAL OUTPUTS
# =============================================================================

def save_field_results(name, annual, lon, lat, years, index, units_label):
    r, sig, neff, rcrit, p = significance_with_neff(annual, index)
    dataset = xr.Dataset({
        "r": (("lat", "lon"), r),
        "p_directional": (("lat", "lon"), p / 2.0),
        "p_two_sided": (("lat", "lon"), p),
        "significant": (("lat", "lon"), sig.astype(np.int8)),
        "neff": (("lat", "lon"), neff),
        "effective_dof": (("lat", "lon"), neff - 2.),
        "r_critical": (("lat", "lon"), rcrit),
        "n_pairs": (("lat", "lon"),
                    (np.isfinite(annual) & np.isfinite(index[:, None, None])).sum(axis=0).astype(np.int32)),
    }, coords={"lat": lat, "lon": lon})
    dataset.lat.attrs.update(units="degrees_north")
    dataset.lon.attrs.update(units="degrees_east")
    dataset["p_directional"].attrs["description"] = "Single-tail probability for the observed sign"
    dataset["p_two_sided"].attrs["description"] = "Two-sided p value used for stippling"
    dataset.attrs.update({
        "index_column": INDEX_COLUMN,
        "analysis_period": f"{years[0]}-{years[-1]}",
        "index_year_label_offset": INDEX_YEAR_LABEL_OFFSET,
        "diagnostic": name,
        "annual_field_units": units_label,
        "preprocessing": "Monthly climatology removed; available-month annual means; annual linear trend removed",
        "minimum_valid_months": MIN_VALID_MONTHS,
        "test": "Two-sided t test; df=Neff-2",
        "neff_method": "Full-lag weighted product of individual-series autocorrelations, capped at pair count",
        "stippling_two_sided_alpha": STIPPLE_ALPHA,
        "contour_two_sided_alpha": CONTOUR_ALPHA,
        "multiple_testing": "Not adjusted",
        "era5_sampling": f"Exact native-grid points at {ERA5_GRID_STEP:g}-degree spacing before diagnostics",
    })
    if name == "stretching":
        dataset.attrs["diagnostic_definition"] = "-(f+relative_vorticity)*divergence; stretching term only"
        dataset.attrs["derivative_method"] = "MetPy vorticity/divergence with dx/dy from lat_lon_grid_deltas; retained input method"
    if name == "precip":
        dataset.attrs["precipitation_convention"] = "Unit conversion only; input accumulation/averaging convention retained"
    if SAVE_STATISTICS:
        dataset.to_netcdf(OUTPUT_DIR / f"{name}_correlation_statistics.nc", engine="netcdf4")
    if SAVE_ANNUAL_FIELDS:
        xr.DataArray(
            annual, dims=("year", "lat", "lon"),
            coords={"year": years, "lat": lat, "lon": lon}, name=name,
            attrs={"units": units_label, "preprocessing": dataset.attrs["preprocessing"]},
        ).to_netcdf(OUTPUT_DIR / f"{name}_annual_anomaly_detrended.nc", engine="netcdf4")
    return dataset


def write_analysis_metadata():
    names = [key for key in globals() if key.isupper()]
    def serializable(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, dict):
            return {str(k): serializable(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [serializable(v) for v in value]
        return value
    versions = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "xarray", "scipy", "matplotlib", "cartopy", "netCDF4", "metpy"):
        versions[package] = importlib.metadata.version(package)
    metadata = {"settings": {name: serializable(globals()[name]) for name in names},
                "software_versions": versions,
                "methods_note": "RWS stretching term only. Pointwise significance uses two-sided t tests with df=Neff-2."}
    (OUTPUT_DIR / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )


# =============================================================================
# 8. PLOTTING
# =============================================================================

def base_map():
    west, east, south, north = MAP_EXTENT
    fig = plt.figure(figsize=FIGSIZE, dpi=FIG_DPI)
    ax = fig.add_subplot(*SUBPLOT_LAYOUT,
                         projection=ccrs.PlateCarree(central_longitude=CENTRAL_LONGITUDE))
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, zorder=1)
    ax.add_feature(cfeature.LAND, edgecolor="black", facecolor="dimgray", zorder=3)
    ax.set_xticks(np.arange(west, east, XTICK_STEP), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(south, north + .01, YTICK_STEP), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(ticker.LongitudeFormatter())
    ax.yaxis.set_major_formatter(ticker.LatitudeFormatter())
    ax.tick_params(labelsize=10)
    return fig, ax


def cyclic_fields(dataset, names):
    lon = dataset.lon.values
    if (len(lon) >= 3 and np.allclose(np.diff(lon), np.diff(lon)[0])
            and np.isclose(len(lon) * np.diff(lon)[0], 360.)):
        result = {}
        for name in names:
            result[name], new_lon = add_cyclic_point(dataset[name].values, coord=lon, axis=-1)
        return np.meshgrid(new_lon, dataset.lat.values), result
    return np.meshgrid(lon, dataset.lat.values), {name: dataset[name].values for name in names}


def add_map_annotations(ax, lon2d, lat2d, r, significant):
    if np.any(significant):
        ax.contourf(lon2d, lat2d, np.where(significant, 1., np.nan),
                    levels=[.5, 1.5], hatches=[".."], colors="none",
                    transform=ccrs.PlateCarree(), zorder=1)
    if SHADE_SOUTHERN_MISSING:
        mask = (lat2d <= MISSING_SHADE_LATITUDE) & np.isnan(r)
        if mask.any():
            ax.contourf(lon2d, lat2d, np.where(mask, 1., np.nan),
                        levels=[.5, 1.5], colors=["silver"],
                        transform=ccrs.PlateCarree(), zorder=.5)
    if REGION_BOX is not None:
        lon0, lat0, width, height = REGION_BOX
        ax.add_patch(patches.Rectangle(
            (lon0, lat0), width, height, linewidth=1.5, linestyle="-",
            edgecolor="royalblue", facecolor="none",
            transform=ccrs.PlateCarree(), zorder=30))


def save_and_show(fig, stem):
    fig.tight_layout()
    if SAVE_FIGURE:
        for extension in FIGURE_FORMATS:
            path = OUTPUT_DIR / f"{stem}.{extension}"
            fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
            print(f"Figure saved to: {path}")
    if SHOW_FIGURE:
        plt.show()
    plt.close(fig)


def add_significance_contours(ax, lon2d, lat2d, r, r_critical):
    for boundary, linestyle in ((r - r_critical, "-"), (r + r_critical, "--")):
        finite = boundary[np.isfinite(boundary)]
        if finite.size and finite.min() < 0 < finite.max():
            ax.contour(lon2d, lat2d, boundary, levels=[0], colors="black",
                       linewidths=1.2, linestyles=linestyle,
                       transform=ccrs.PlateCarree(), zorder=2)


def plot_single(dataset, key, title, levels):
    (lon2d, lat2d), fields = cyclic_fields(dataset, ("r", "significant", "r_critical"))
    r = fields["r"]
    fig, ax = base_map()
    filled = ax.contourf(lon2d, lat2d, r, levels=levels,
                         cmap=FIELD_CMAP, extend="both",
                         transform=ccrs.PlateCarree(), zorder=0)
    add_map_annotations(ax, lon2d, lat2d, r, fields["significant"] > .5)
    if REFERENCE_CONTOUR_MODE == "neff":
        add_significance_contours(ax, lon2d, lat2d, r, fields["r_critical"])
    elif REFERENCE_CONTOUR_MODE == "fixed":
        finite = r[np.isfinite(r)]
        selected = [value for value in FIXED_REFERENCE_LEVELS
                    if finite.size and finite.min() < value < finite.max()]
        if selected:
            ax.contour(lon2d, lat2d, r, levels=selected, colors="black",
                       linewidths=1.5, linestyles="solid",
                       transform=ccrs.PlateCarree(), zorder=4)
    ax.set_title(title, fontsize=11, pad=8)
    cbar = fig.colorbar(filled, ax=ax, orientation="vertical", shrink=.9, extend="both")
    cbar.ax.tick_params(labelsize=9)
    save_and_show(fig, OUTPUT_STEMS[key])


def plot_precip_slp(precip, slp):
    if not matching_grid(precip.lon.values, precip.lat.values, slp.lon.values, slp.lat.values):
        raise ValueError("Precipitation and SLP plotting grids differ.")
    (lon2d, lat2d), pp = cyclic_fields(precip, ("r", "significant", "r_critical"))
    _, ss = cyclic_fields(slp, ("r",))
    fig, ax = base_map()
    filled = ax.contourf(lon2d, lat2d, pp["r"], levels=PRECIP_LEVELS,
                         cmap=PRECIP_CMAP, extend="both",
                         transform=ccrs.PlateCarree(), zorder=0)
    add_map_annotations(ax, lon2d, lat2d, pp["r"], pp["significant"] > .5)
    add_significance_contours(ax, lon2d, lat2d, pp["r"], pp["r_critical"])
    if np.isfinite(ss["r"]).any():
        contour = ax.contour(lon2d, lat2d, ss["r"], levels=SLP_LEVELS,
                             colors="firebrick", linewidths=1.0,
                             transform=ccrs.PlateCarree(), zorder=1.5)
        ax.clabel(contour, inline=True, fontsize=8, fmt="%.1f",
                  colors="WhiteSmoke", use_clabeltext=True, zorder=3)
    cbar = fig.colorbar(filled, ax=ax, orientation="vertical", shrink=.9, pad=.04, extend="both")
    cbar.set_label("Precipitation correlation (r)", fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    ax.set_title(f"(c) {INDEX_LABEL} vs precipitation (filled) and SLP (red contours)", fontsize=11, pad=8)
    save_and_show(fig, OUTPUT_STEMS["precip_slp"])


#%% ==========================================================================
# 9. MAIN WORKFLOW
# =============================================================================

def main():
    validate_settings()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": FONT_FAMILY, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.unicode_minus": False})
    write_analysis_metadata()
    index, years = read_index()
    results = {}

    monthly, lon, lat = read_sst(years)
    annual = preprocess_monthly(monthly, years, ice_value=ICE_VALUE)
    del monthly
    results["sst"] = save_field_results("sst", annual, lon, lat, years, index, "degC")
    gradient = meridional_sst_gradient(annual, lat)
    results["gradient"] = save_field_results("gradient", gradient, lon, lat, years, index, "degC per 100 km")
    del annual, gradient

    u, lon_u, lat_u, _ = read_era5_var(
        WIND_FILE, WIND_U_VARIABLE, years, "wind", WIND_PRESSURE_HPA, WIND_UNITS_OVERRIDE)
    v, lon_v, lat_v, _ = read_era5_var(
        WIND_FILE, WIND_V_VARIABLE, years, "wind", WIND_PRESSURE_HPA, WIND_UNITS_OVERRIDE)
    if not matching_grid(lon_u, lat_u, lon_v, lat_v):
        raise ValueError("The u and v components do not share the same sampled grid.")
    monthly = rws_stretching_monthly(u, v, lon_u, lat_u, years)
    del u, v
    annual = preprocess_monthly(monthly, years)
    del monthly
    results["stretching"] = save_field_results("stretching", annual, lon_u, lat_u, years, index, "s-2")
    del annual

    for name, path, variable, kind, override in (
        ("precip", PRECIP_FILE, PRECIP_VARIABLE, "precip", PRECIP_UNITS_OVERRIDE),
        ("slp", SLP_FILE, SLP_VARIABLE, "slp", SLP_UNITS_OVERRIDE),
    ):
        monthly, lon, lat, output_units = read_era5_var(path, variable, years, kind, units_override=override)
        annual = preprocess_monthly(monthly, years)
        del monthly
        results[name] = save_field_results(name, annual, lon, lat, years, index, output_units)
        del annual

    if SAVE_FIGURE or SHOW_FIGURE:
        plot_single(results["sst"], "sst", f"(a) {INDEX_LABEL} vs SST", SST_LEVELS)
        plot_single(results["gradient"], "gradient", f"(b) {INDEX_LABEL} vs meridional SST gradient", GRADIENT_LEVELS)
        plot_precip_slp(results["precip"], results["slp"])
        plot_single(results["stretching"], "stretching", f"(d) {INDEX_LABEL} vs RWS stretching term", STRETCHING_LEVELS)
    print(f"Finished. Outputs: {OUTPUT_DIR.resolve()}")
    return results


if __name__ == "__main__":
    results = main()

