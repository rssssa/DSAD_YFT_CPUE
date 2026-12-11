# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Annual CPUE/environmental table preparation for reproducible GAM analyses.

Dependencies: numpy, pandas, xarray, netCDF4 (Python >=3.10).
Edit SETTINGS, then run this file in Spyder, or use --config study.json.
Use --write-config study.json to export editable example settings.
Use --self-test for synthetic tests without any real input data.

Input data:
- IATTC EPO monthly yellowfin tuna (YFT) catch and fishing-effort records (CSV).
- WCPFC WCPO monthly YFT catch and fishing-effort records (CSV).
- ERA5 monthly mean 10-m zonal wind component (u10; NetCDF).
- ERSSTv5 monthly sea surface temperature (SST; NetCDF files).
- EN4 monthly ocean temperature profiles (NetCDF files), used to derive D20.

Study years and target 5-degree subdomains are configurable; array dimensions,
annual row counts, field selections and output periods are derived from them.

Annual means independently use valid months per variable with configurable
minimum coverage. Annual rows are (year,lat,lon).
"""
from pathlib import Path
from contextlib import contextmanager
import shutil
import sys
import tempfile
import warnings
import numpy as np
import pandas as pd
import xarray as xr

# =============================================================================
# 1. SETTINGS: all user-editable pat hs and study settings are centralized here
# Relative paths are resolved against this script (or the JSON config directory).
# Grid ranges use [first_label, last_label], BOTH INCLUSIVE, step GRID_STEP.
# =============================================================================
import argparse
import json

BASE_DIR = Path(__file__).resolve().parent

# Input datasets: use paths relative to the project directory.
# IATTC Eastern Pacific Ocean (EPO) monthly YFT catch and fishing-effort records.
# Expected fields are defined in process_epo().
SETTINGS = {
    "EPO_CSV": "data/fisheries/epo.csv",

    # WCPFC Western and Central Pacific Ocean (WCPO) monthly YFT catch
    # and fishing-effort records. Expected fields are defined in process_wcpo().
    "WCPO_CSV": "data/fisheries/wcpo.csv",

    # ERA5 monthly mean 10-m zonal wind component (u10), in NetCDF format.
    "WIND_FILE": "data/era5/u10_monthly.nc",

    # Directory containing monthly ERSSTv5 sea surface temperature (SST)
    # NetCDF files. Filenames are selected using SST_PATTERN below.
    "SST_DIR": "data/ersst",

    # Directory containing monthly EN4 ocean temperature profile NetCDF files.
    # Filenames are selected using EN4_PATTERN below; temperature is used
    # to calculate the depth of the 20-degC isotherm (D20).
    "EN4_DIR": "data/en4",

    # Output directories for processed CPUE, environmental fields, and GAM tables.
    "CPUE_OUTPUT_DIR": "outputs/cpue",
    "OUTPUT_DIR": "outputs/environment",
    "GAM_OUTPUT_DIR": "outputs/gam",

    "NETCDF_READ_CACHE": None,  # None: an OS temporary ASCII directory

    # Study period and spatial-domain settings.
    "START_YEAR": 1970,
    "END_YEAR": 2021,
    "GRID_STEP": 5.0,  # source CPUE cell size; keep 5 for these datasets
    "TARGET_LAT_RANGE": [-20, 20],
    "TARGET_LON_RANGE": [140, 275],  # degrees east, 0..360
    "FULL_LAT_RANGE": [-55, 45],
    "FULL_LON_RANGE": [105, 285],
    "EPO_LAT_RANGE": [-50, 45],
    "EPO_LON_RANGE": [210, 285],
    "WCPO_LAT_RANGE": [-55, 40],
    "WCPO_LON_RANGE": [105, 225],
    "SOURCE_SEAM_LON": 210.0,
    "OUTLIER_SIGMA": 3.0,

    # Input filename patterns and NetCDF variable names.
    "SST_PATTERN": "ersst.v5.*.nc",
    "EN4_PATTERN": "EN.4.2.2.f.analysis.g10.*.nc",
    "SST_VAR": "sst",
    "WIND_VAR": "u10",
    "EN4_VAR": "temperature",

    "POINT_METHOD": "nearest",
    "MAX_POINT_OFFSET": {"sst": 1.01, "u10": 0.51, "D20": 0.51},
    "SAVE_NATIVE_FIELDS": False,
    "ISOTHERM_TEMPERATURE": 20.0,
    "MAX_ISOTHERM_DEPTH": 315.0,
    "SST_UNITS_OVERRIDE": None,
    "EN4_UNITS_OVERRIDE": None,
    "MIN_VALID_MONTHS_PER_YEAR": 1,
    "REBUILD_FROM_RAW": True,

    # Optional previously generated NetCDF inputs. Leave as None to rebuild
    # these datasets from the raw CSV and environmental source files above.
    "CPUE_INPUT_FILE": None,
    "ENVIRONMENT_INPUT_FILE": None
}


def regular_axis(bounds, step):
    """Create a validated regular axis with inclusive endpoints."""
    lo, hi = map(float, bounds)
    n = (hi-lo)/step
    if not np.isfinite([lo, hi, step]).all() or step<=0 or hi<lo or not np.isclose(n, round(n)):
        raise ValueError(f'Invalid regular grid range {bounds}, step={step}')
    return lo + np.arange(int(round(n))+1)*step


def coordinate_label(value, axis):
    """WCPFC southwest-corner token (e.g. 05S, 00N, 180W, 175W)."""
    value = float(value)
    if axis == 'lat':
        return f'{abs(int(value)):02d}' + ('S' if value<0 else 'N')
    return f'{int(value) if value<180 else int(360-value)}' + ('E' if value<180 else 'W')


def apply_settings(config=None, base_dir=None):
    """Validate a configuration and derive every grid/period from it."""
    base_dir = Path(base_dir or BASE_DIR).resolve()
    config = dict(SETTINGS if config is None else config)
    if set(config) != set(SETTINGS):
        raise ValueError('Config must contain exactly the supported settings keys')
    if not isinstance(config['START_YEAR'], int) or not isinstance(config['END_YEAR'], int) or config['END_YEAR']<config['START_YEAR']:
        raise ValueError('START_YEAR and END_YEAR must be ordered integer years')
    if not np.isclose(config['GRID_STEP'], 5):
        raise ValueError('These IATTC/WCPFC data require 5-degree source cells')
    if config['OUTLIER_SIGMA']<=0:
        raise ValueError('OUTLIER_SIGMA must be positive')
    for key in ['REBUILD_FROM_RAW', 'SAVE_NATIVE_FIELDS']:
        if not isinstance(config[key], bool):
            raise ValueError(f'{key} must be a JSON boolean')
    globals().update(config)
    paths = ['EPO_CSV','WCPO_CSV','WIND_FILE','SST_DIR','EN4_DIR',
             'CPUE_OUTPUT_DIR','OUTPUT_DIR','GAM_OUTPUT_DIR']
    for key in paths:
        path = Path(config[key]).expanduser()
        globals()[key] = path if path.is_absolute() else base_dir/path
    for key in ['CPUE_INPUT_FILE', 'ENVIRONMENT_INPUT_FILE']:
        path = Path(config[key]).expanduser() if config[key] else None
        globals()[key] = (path if path.is_absolute() else base_dir/path) if path else None
    cache = config['NETCDF_READ_CACHE']
    globals()['NETCDF_READ_CACHE'] = Path(cache).expanduser() if cache else (Path(tempfile.gettempdir())/'yft_netcdf_read_cache' if str(Path(tempfile.gettempdir())).isascii() else BASE_DIR/'netcdf_read_cache')
    if not globals()['NETCDF_READ_CACHE'].is_absolute():
        globals()['NETCDF_READ_CACHE'] = base_dir/globals()['NETCDF_READ_CACHE']
    for name in ['TARGET','FULL','EPO','WCPO']:
        for axis in ['LAT','LON']:
            globals()[f'{name}_{axis}'] = regular_axis(config[f'{name}_{axis}_RANGE'], config['GRID_STEP'])
    for axis in ['LAT','LON']:
        full = globals()[f'FULL_{axis}']
        if not np.isin(globals()[f'TARGET_{axis}'], full).all():
            raise ValueError(f'Target {axis} must be a subset of the full CPUE grid')
        if not np.isin(globals()[f'EPO_{axis}'],full).all() or not np.isin(globals()[f'WCPO_{axis}'],full).all():
            raise ValueError(f'Source {axis} labels must fit inside full CPUE bounds')
    if TARGET_LAT.min() < -90 or TARGET_LAT.max()>90 or FULL_LON.min()<0 or FULL_LON.max()>=360:
        raise ValueError('Latitude must be valid and longitude must use a non-wrapping 0..360 interval')
    globals()['ACTIVE_CONFIG'] = config
    globals()['CPUE_REFERENCE_FILE'] = None
    globals()['_NETCDF_PATH_FALLBACK_WARNED'] = False


apply_settings()

# =============================================================================
# 2. COORDINATE AND UNIT HANDLING
# =============================================================================
@contextmanager
def open_netcdf_compatible(path):
    """Distinguish truly missing files from backend non-ASCII path failures.

    Retry an existing non-ASCII source via a byte-for-byte temporary copy at
    an ASCII path. Delete the copy after closing it. Scientific values and
    CF decoding are unchanged; missing files are never silently skipped.
    """
    global _NETCDF_PATH_FALLBACK_WARNED
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Python cannot find the input file: {path}. Check the directory and filename.")
    options = {"decode_cf": True, "mask_and_scale": True}
    try:
        dataset = xr.open_dataset(str(path), **options)
    except OSError as original_error:
        if str(path).isascii():
            raise
        cache = NETCDF_READ_CACHE.resolve()
        if not str(cache).isascii():
            raise ValueError("NETCDF_READ_CACHE must be an entirely ASCII path") from original_error
        cache.mkdir(parents=True, exist_ok=True)
        if not _NETCDF_PATH_FALLBACK_WARNED:
            print("NetCDF path compatibility: retrying existing non-ASCII paths via temporary ASCII filenames.")
            _NETCDF_PATH_FALLBACK_WARNED = True
        with tempfile.TemporaryDirectory(prefix="nc_read_", dir=cache) as tmp:
            local = Path(tmp) / "input.nc"
            shutil.copyfile(path, local)
            try:
                dataset = xr.open_dataset(str(local), **options)
            except OSError as retry_error:
                raise OSError(
                    f"NetCDF reading failed both at the original path and at an ASCII copy: {path}. "
                    "Check the file format, integrity and read permissions."
                ) from retry_error
            try:
                yield dataset
            finally:
                dataset.close()
        return
    try:
        yield dataset
    finally:
        dataset.close()


def normalize_dimensions(da):
    aliases = {
        "valid_time": "time", "latitude": "lat", "longitude": "lon",
        "lev": "depth", "deptht": "depth",
    }
    for old, new in aliases.items():
        if old in da.dims and new not in da.dims:
            da = da.rename({old: new})
    # ERA5 expver fields can have complementary missing values.
    if "expver" in da.dims:
        parts = [da.isel(expver=i, drop=True) for i in range(da.sizes["expver"])]
        combined = parts[0]
        for part in parts[1:]:
            combined = combined.combine_first(part)
        combined.attrs = da.attrs.copy()
        da = combined
    for dim in list(da.dims):
        if dim not in {"time", "lat", "lon", "depth"}:
            if da.sizes[dim] != 1:
                raise ValueError(f"Unexpected non-singleton dimension {dim}: {da.sizes[dim]}")
            da = da.isel({dim: 0}, drop=True)
    for dim in ["time", "lat", "lon"]:
        if dim not in da.dims:
            raise ValueError(f"Required dimension {dim!r} not found in {da.dims}")
    if da["lat"].ndim != 1 or da["lon"].ndim != 1:
        raise ValueError("This script expects one-dimensional latitude/longitude coordinates")
    da = da.assign_coords(lon=np.mod(da["lon"], 360.0)).sortby("lon").sortby("lat")
    # Remove a repeated 360/0 endpoint, rather than duplicate its data.
    _, indices = np.unique(da["lon"].values, return_index=True)
    return da.isel(lon=np.sort(indices)).sortby("time")


def temperature_celsius(da, override=None):
    units = override if override is not None else da.attrs.get("units", "")
    key = str(units).lower().replace("_", "").replace(" ", "").replace("°", "")
    celsius = {"c", "degc", "degreec", "degreesc", "celsius", "degreecelsius", "degreescelsius"}
    kelvin = {"k", "degk", "degreek", "degreesk", "kelvin", "degreekelvin", "degreeskelvin"}
    if key in kelvin:
        result = da - 273.15
    elif key in celsius:
        result = da.copy()
    else:
        raise ValueError(f"Unrecognized decoded temperature units {units!r}; check metadata and set the unit override")
    result = result.astype(np.float32).load()
    values = result.values
    finite = values[np.isfinite(values)]
    if finite.size and (finite.min() < -10 or finite.max() > 60):
        raise ValueError(
            f"Implausible decoded ocean temperature range {finite.min():.2f}..{finite.max():.2f} degC. "
            "Check units, CF add_offset/scale_factor, and the unit override."
        )
    result.attrs = da.attrs.copy()
    result.attrs["units"] = "degC"
    return result


def depth_in_metres(da):
    if "depth" not in da.dims:
        raise ValueError("EN4 temperature must have a depth dimension")
    units = str(da["depth"].attrs.get("units", "")).lower().strip()
    if units in {"m", "meter", "meters", "metre", "metres"}:
        factor = 1.0
    elif units in {"cm", "centimeter", "centimeters", "centimetre", "centimetres"}:
        factor = 0.01
    else:
        raise ValueError(f"Unrecognized depth units {units!r}; EN4 depth must be in metres")
    depth = da["depth"].values.astype(float) * factor
    if str(da["depth"].attrs.get("positive", "down")).lower() == "up":
        depth = -depth
    da = da.assign_coords(depth=depth).sortby("depth")
    depth = da["depth"].values
    if len(depth) < 2 or not np.isfinite(depth).all() or np.any(depth < 0) or np.any(np.diff(depth) <= 0):
        raise ValueError("Depth must contain at least two distinct, nonnegative levels")
    da["depth"].attrs.update(units="m", positive="down")
    return da


# =============================================================================
# 3. KEEP A NATIVE-RESOLUTION REGIONAL FIELD, WITHOUT POINT SAMPLING
# =============================================================================
def native_window(month):
    """Crop a rectangle plus one guard point; retain every native grid point."""
    for name, labels in [("lat", TARGET_LAT), ("lon", TARGET_LON)]:
        axis = month[name].values.astype(float)
        if (axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all()
                or np.any(np.diff(axis) <= 0)):
            raise ValueError(f"Native {name} coordinates must be finite and increasing")
        if labels[0] < axis[0] - 1e-8 or labels[-1] > axis[-1] + 1e-8:
            raise ValueError(f"Native {name} coverage does not contain all requested CPUE points")
        start = max(0, int(np.searchsorted(axis, labels[0], side="left")) - 1)
        stop = min(len(axis), int(np.searchsorted(axis, labels[-1], side="right")) + 1)
        month = month.isel({name: slice(start, stop)})
    return month


# =============================================================================
# 4. PHYSICAL FIELDS: SST, U10, AND D20
# =============================================================================
def sst_field(month):
    if "depth" in month.dims:
        if month.sizes["depth"] != 1:
            raise ValueError("SST has more than one depth level")
        month = month.isel(depth=0, drop=True)
    month = native_window(month)
    return temperature_celsius(month, SST_UNITS_OVERRIDE)


def wind_field(month):
    if "depth" in month.dims:
        raise ValueError("u10 should not have multiple vertical levels")
    result = native_window(month).astype(np.float32).load()
    result.attrs["units"] = "m s-1"
    return result


def isotherm_depth(temperature, depth, threshold=20.0, max_depth=315.0):
    """Shallowest bracketed downward crossing; vectorized over lat/lon."""
    values = np.asarray(temperature, dtype=float)
    depth = np.asarray(depth, dtype=float)
    if values.ndim != 3 or values.shape[0] != len(depth) or len(depth) < 2:
        raise ValueError("Expected temperature(depth, lat, lon) with at least two depths")
    upper, lower = values[:-1], values[1:]
    crossing = (np.isfinite(upper) & np.isfinite(lower)
                & (upper > threshold) & (lower <= threshold))
    has_crossing = crossing.any(axis=0)
    first = crossing.argmax(axis=0)
    idx = first[None, :, :]
    t0 = np.take_along_axis(upper, idx, axis=0)[0]
    t1 = np.take_along_axis(lower, idx, axis=0)[0]
    z0, z1 = depth[:-1][first], depth[1:][first]
    with np.errstate(invalid="ignore", divide="ignore"):
        estimate = z0 + (threshold - t0) * (z1 - z0) / (t1 - t0)
    # The shallowest sampled level must bracket the upper warm layer.
    valid = has_crossing & np.isfinite(values[0]) & (values[0] > threshold)
    result = np.where(valid, estimate, np.nan)
    exact_top = np.isfinite(values[0]) & (values[0] == threshold)
    result[exact_top] = depth[0]
    result[(result < 0) | (result > max_depth)] = np.nan
    return result.astype(np.float32)


def d20_field(month):
    month = native_window(month)
    month = depth_in_metres(month)
    depth = month["depth"].values
    # Retain one bracketing level below the requested maximum depth.
    nlevels = min(len(depth), int(np.searchsorted(depth, MAX_ISOTHERM_DEPTH, side="right")) + 1)
    if nlevels < 2:
        raise ValueError("MAX_ISOTHERM_DEPTH is above the available bracketing levels")
    month = month.isel(depth=slice(0, nlevels))
    month = temperature_celsius(month, EN4_UNITS_OVERRIDE).transpose("depth", "lat", "lon")
    result = isotherm_depth(month.values, month["depth"].values,
                            ISOTHERM_TEMPERATURE, MAX_ISOTHERM_DEPTH)
    native_d20 = xr.DataArray(result, dims=("lat", "lon"),
                        coords={"lat": month["lat"], "lon": month["lon"]},
                        attrs={"units": "m", "long_name": "20 degC potential-temperature isotherm depth"})
    return native_d20


# =============================================================================
# 4. READ BY ACTUAL MONTH; PROCESS ONE MONTH AT A TIME
# =============================================================================
def read_monthly(files, variable, transform, start_year, end_year):
    expected = pd.period_range(f"{start_year}-01", f"{end_year}-12", freq="M")
    expected_keys = expected.year.to_numpy() * 12 + expected.month.to_numpy() - 1
    position = {int(key): i for i, key in enumerate(expected_keys)}
    seen = np.zeros(len(expected), dtype=bool)
    data = None
    lat = lon = attrs = None
    for path in files:
        with open_netcdf_compatible(path) as dataset:
            if variable not in dataset:
                raise KeyError(f"{path.name}: variable {variable!r} not found")
            array = normalize_dimensions(dataset[variable])
            keys = (array["time"].dt.year.values * 12 + array["time"].dt.month.values - 1)
            for key in np.unique(keys):
                if int(key) not in position:
                    continue
                index = position[int(key)]
                if seen[index]:
                    raise ValueError(f"Duplicate source month {expected[index]} at {path.name}; check the file collection")
                sample = array.isel(time=np.flatnonzero(keys == key)).mean(
                    dim="time", skipna=True, keep_attrs=True,
                )
                result = transform(sample).transpose("lat", "lon").load()
                if data is None:
                    lat, lon = result["lat"].values.copy(), result["lon"].values.copy()
                    attrs = result.attrs.copy()
                    data = np.full((len(expected), len(lat), len(lon)), np.nan, dtype=np.float32)
                if not np.array_equal(lat, result["lat"].values) or not np.array_equal(lon, result["lon"].values):
                    raise ValueError(f"Spatial grid changed between months in {path.name}")
                data[index] = result.values
                seen[index] = True
                if seen.sum() % 60 == 0:
                    print(f"{variable}: {seen.sum()}/{len(expected)} months")
    if not seen.all():
        missing = expected[~seen].astype(str).tolist()
        raise ValueError(f"{variable}: missing source months: {missing[:24]} (total {len(missing)})")
    return xr.DataArray(data, dims=("time", "lat", "lon"),
                        coords={"time": expected.to_timestamp(), "lat": lat, "lon": lon},
                        attrs=attrs, name=variable)


# =============================================================================
# 5. REMOVE CALENDAR-MONTH CYCLE AND LINEAR TREND, RESPECTING NaNs
# =============================================================================
def environmental_anomalies(field, name):
    """Subtract each calendar month's period climatology; retain trends and NaNs."""
    field = field.transpose('time','lat','lon')
    if np.isinf(field.values).any():
        raise ValueError(f'{name}: infinite physical values')
    climatology = field.groupby('time.month').mean('time', skipna=True, keep_attrs=True)
    climatology = climatology.reindex(month=np.arange(1,13))
    anomaly = field.groupby('time.month') - climatology
    # groupby adds an auxiliary month(time) coordinate; climatology needs month(12).
    if 'month' in anomaly.coords:
        anomaly = anomaly.drop_vars('month')
    result = xr.Dataset({f'{name}_anom': anomaly.astype(np.float32),
                         f'{name}_monthly_climatology': climatology.astype(np.float32)})
    for key in result.data_vars:
        result[key].attrs.update(units=field.attrs.get('units',''))
    result.attrs.update(
        preprocessing='Calendar-month climatology subtraction only; no detrending or standardization',
        anomaly_reference_period=f'{START_YEAR}-{END_YEAR}',
        missing_values='NaNs retained; zero anomalies retained')
    return result


def load_cpue_grid():
    """Validate CPUE against fixed targets; optionally retain monthly CPUE."""
    reference = None
    if CPUE_REFERENCE_FILE is not None:
        if not Path(CPUE_REFERENCE_FILE).is_file():
            raise FileNotFoundError(
                f"CPUE reference not found: {CPUE_REFERENCE_FILE}. "
                "Correct the path, or explicitly set CPUE_REFERENCE_FILE=None "
                "to use the TARGET_LAT/TARGET_LON settings."
            )
        with open_netcdf_compatible(CPUE_REFERENCE_FILE) as source:
            for name, expected in [("lat", TARGET_LAT), ("lon", TARGET_LON)]:
                if not np.array_equal(source[name].values, expected):
                    raise ValueError(
                        f"CPUE {name} coordinates do not match the fixed TARGET_{name.upper()}. "
                        "Targets are not overwritten; check the CPUE file and its coordinate convention."
                    )
            years = np.arange(START_YEAR, END_YEAR + 1)
            months = np.arange(1, 13)
            selected = source.sel(year=years, month=months)
            fields = {}
            for original, target in [("CPUE_original", "cpue_original")]:
                if original in selected:
                    fields[target] = selected[original].transpose(
                        "year", "month", "lat", "lon"
                    ).load()
            reference = xr.Dataset(fields)
        print(f"CPUE axes match fixed target coordinates: {CPUE_REFERENCE_FILE}")
    else:
        print("Using explicitly configured CPUE southwest-corner label arrays")
    for name, axis, low, high in [("lat", TARGET_LAT, -90, 90),
                                  ("lon", TARGET_LON, 0, 360)]:
        if (np.ndim(axis) != 1 or len(axis) == 0 or not np.isfinite(axis).all()
                or np.any(np.diff(axis) <= 0)
                or not np.allclose(np.diff(axis), GRID_STEP, rtol=0, atol=1e-8)
                or axis[0] < low or axis[-1] + GRID_STEP > high):
            raise ValueError(f"Invalid regular CPUE southwest-corner {name} labels: {axis}")
    if POINT_METHOD not in {"nearest", "exact"}:
        raise ValueError("POINT_METHOD must be nearest or exact")
    if not np.isclose(GRID_STEP, 5.0):
        raise ValueError("This workflow requires 5-degree CPUE cells")
    return reference


def to_year_month(source, target_labels=True):
    """Unstack verified chronological months without a blind reshape."""
    dates = pd.date_range(f"{START_YEAR}-01-01", f"{END_YEAR}-12-01", freq="MS")
    if not np.array_equal(source["time"].values, dates.to_numpy()):
        raise ValueError("Monthly dates differ from the complete requested calendar")
    coords = {"year": np.arange(START_YEAR, END_YEAR + 1),
              "month": np.arange(1, 13),
              "lat": source["lat"].values, "lon": source["lon"].values}
    output = xr.Dataset(coords=coords, attrs=source.attrs.copy())
    shape = (len(coords["year"]), 12, len(coords["lat"]), len(coords["lon"]))
    for name, array in source.data_vars.items():
        if "time" in array.dims:
            values = array.transpose("time", "lat", "lon").values.reshape(shape)
            output[name] = xr.DataArray(values, dims=("year", "month", "lat", "lon"),
                                       coords=coords, attrs=array.attrs.copy())
        else:
            output[name] = array
    output["time_of_month"] = (("year", "month"), dates.to_numpy().reshape(shape[:2]))
    output["lat"].attrs.update(units="degrees_north")
    output["lon"].attrs.update(units="degrees_east")
    if target_labels:
        output["lat"].attrs["long_name"] = "CPUE matching label and requested sampling latitude; actual source latitudes saved separately"
        output["lon"].attrs["long_name"] = "CPUE matching label and requested sampling longitude; actual source longitudes saved separately"
    return output


def point_indices(native, requested, method, max_offset):
    """Choose coordinates only, independent of data/NaNs; ties go south/west."""
    native = np.asarray(native, dtype=float)
    requested = np.asarray(requested, dtype=float)
    if (len(native) == 0 or not np.isfinite(native).all()
            or np.any(np.diff(native) <= 0)):
        raise ValueError("Sampling requires finite increasing native coordinates")
    if requested.min() < native[0] - 1e-8 or requested.max() > native[-1] + 1e-8:
        raise ValueError("Requested sampling coordinates are outside native coverage")
    indices = []
    for desired in requested:
        distance = np.abs(native - desired)
        # Native coordinates are sorted; the first tie is the smaller coordinate.
        index = int(np.flatnonzero(np.isclose(distance, distance.min(), rtol=0, atol=1e-10))[0])
        if method == "exact" and distance[index] > 1e-8:
            raise ValueError(f"Exact sampling: requested coordinate {desired} is absent; closest is {native[index]}")
        if method not in {"exact", "nearest"}:
            raise ValueError(f"Unknown point method {method}")
        if distance[index] > max_offset + 1e-8:
            raise ValueError(f"Sampling offset {distance[index]} exceeds configured maximum {max_offset}; check source grid and MAX_POINT_OFFSET")
        indices.append(index)
    return np.asarray(indices, dtype=int)


def sample_completed_fields(native_fields, name):
    """Only now sample anomaly and monthly climatology fields."""
    max_offset = MAX_POINT_OFFSET[name]
    ilat = point_indices(native_fields["lat"], TARGET_LAT, POINT_METHOD, max_offset)
    ilon = point_indices(native_fields["lon"], TARGET_LON, POINT_METHOD, max_offset)
    actual_lat = native_fields["lat"].values[ilat].copy()
    actual_lon = native_fields["lon"].values[ilon].copy()
    sampled = native_fields.isel(lat=ilat, lon=ilon).assign_coords(lat=TARGET_LAT, lon=TARGET_LON)
    sampled[f"{name}_source_lat"] = (("lat",), actual_lat)
    sampled[f"{name}_source_lon"] = (("lon",), actual_lon)
    sampled[f"{name}_source_lat"].attrs.update(units="degrees_north", description="Actual native point latitude; not CPUE target label")
    sampled[f"{name}_source_lon"].attrs.update(units="degrees_east", description="Actual native point longitude; not CPUE target label")
    for key in sampled.data_vars:
        if "source_lat" not in key and "source_lon" not in key:
            sampled[key].attrs.update(horizontal_processing=f"Point sampling AFTER native-grid physical field generation and monthly climatology subtraction; {POINT_METHOD}; ties to lower coordinate")
    lat, lon = np.meshgrid(TARGET_LAT, TARGET_LON, indexing="ij")
    slat, slon = np.meshgrid(actual_lat, actual_lon, indexing="ij")
    mapping = pd.DataFrame({"variable": name, "lat": lat.ravel(), "lon": lon.ravel(),
                            "source_lat": slat.ravel(), "source_lon": slon.ravel(),
                            "lat_offset": (slat - lat).ravel(), "lon_offset": (slon - lon).ravel()})
    mapping["is_exact"] = np.isclose(mapping["lat_offset"], 0) & np.isclose(mapping["lon_offset"], 0)
    print(f"{name}: native field {native_fields[f"{name}_anom"].shape} -> sampled {sampled[f"{name}_anom"].shape}; "
          f"maximum point offset lat={np.max(np.abs(actual_lat - TARGET_LAT)):.3f}, "
          f"lon={np.max(np.abs(actual_lon - TARGET_LON)):.3f} degrees")
    return sampled, mapping


def process_source(files, variable, transform, name):
    native = read_monthly(files, variable, transform, START_YEAR, END_YEAR)
    native_fields = environmental_anomalies(native, name)
    if SAVE_NATIVE_FIELDS:
        native_output = to_year_month(native_fields, target_labels=False)
        encoding = {key: {"zlib": True, "complevel": 2} for key in native_output.data_vars if key != "time_of_month"}
        native_output.to_netcdf(OUTPUT_DIR / f"{name}_native_before_sampling_{START_YEAR}_{END_YEAR}.nc",
                                engine="netcdf4", encoding=encoding)
    return sample_completed_fields(native_fields, name)


def save_outputs(output):
    period = f"{START_YEAR}_{END_YEAR}"
    path = OUTPUT_DIR / f"Environment_CPUE_5deg_{period}.nc"
    encoding = {key: {"zlib": True, "complevel": 2}
                for key in output.data_vars if key != "time_of_month"}
    output.to_netcdf(path, engine="netcdf4", encoding=encoding)
    # Export only monthly fields: climatology/source-coordinate variables must
    # not expand CSV rows or be mistaken for monthly observations.
    names = [key for key in output.data_vars
             if output[key].dims == ("year", "month", "lat", "lon")]
    table = output[names].to_dataframe().reset_index()
    for name in ["sst", "u10", "D20"]:
        for axis in ["lat", "lon"]:
            key = f"{name}_source_{axis}"
            lookup = pd.Series(output[key].values, index=output[axis].values)
            table[key] = table[axis].map(lookup)
    table.to_csv(OUTPUT_DIR / f"GAM_environment_{period}.csv", index=False,
                 encoding="utf-8-sig", na_rep="NA")
    arrays = {name: output[name].values for name in names}
    arrays.update({name: output[name].values for name in ["year", "month", "lat", "lon"]})
    arrays.update({key: output[key].values for key in output.data_vars if "_source_" in key})
    np.savez_compressed(OUTPUT_DIR / f"Environment_CPUE_5deg_{period}.npz", **arrays)
    print(f"Saved: {path}")
    print(f"GAM table: {len(table):,} rows; missing values retained")
    return table


def environment_main():
    if END_YEAR < START_YEAR:
        raise ValueError("END_YEAR must not precede START_YEAR")
    cpue = load_cpue_grid()
    if not WIND_FILE.is_file():
        raise FileNotFoundError(WIND_FILE)
    sst_files = sorted(SST_DIR.glob(SST_PATTERN))
    en4_files = sorted(EN4_DIR.glob(EN4_PATTERN))
    if not sst_files or not en4_files:
        raise FileNotFoundError("No matching ERSST or EN4 files; check paths and filename patterns")
    # Catch first-file access/variable errors before lengthy monthly processing.
    for first_file, variable in [(sst_files[0], SST_VAR), (WIND_FILE, WIND_VAR),
                                  (en4_files[0], EN4_VAR)]:
        with open_netcdf_compatible(first_file) as check:
            if variable not in check:
                raise KeyError(f"{first_file}: variable {variable!r} not found")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sst_output, sst_mapping = process_source(sst_files, SST_VAR, sst_field, "sst")
    wind_output, wind_mapping = process_source([WIND_FILE], WIND_VAR, wind_field, "u10")
    d20_output, d20_mapping = process_source(en4_files, EN4_VAR, d20_field, "D20")
    combined = xr.merge([sst_output, wind_output, d20_output], join="exact",
                        compat="equals", combine_attrs="drop_conflicts")
    output = to_year_month(combined)
    if cpue is not None and cpue.data_vars:
        output = xr.merge([output, cpue], join="exact", compat="equals",
                          combine_attrs="override")
    output.attrs.update(
        title="Monthly SST, zonal 10-m wind and D20 point-sampled at CPUE target labels",
        processing_period=f"{START_YEAR}-01 through {END_YEAR}-12; no temporal lag applied",
        target_coordinate_convention="CPUE southwest-corner labels used directly as requested point coordinates; no +2.5-degree shift",
        horizontal_method=f"{POINT_METHOD} native-point sampling on each axis; equal-distance ties go to lower coordinate; no horizontal interpolation or averaging",
        actual_coordinates="Each variable's true source coordinates are saved as <variable>_source_lat/lon and in sampling_coordinates CSV",
        processing_order="Native-resolution monthly physical fields -> calendar-month anomalies without detrending -> point sampling -> year/month layout",
        isotherm_temperature_degC=ISOTHERM_TEMPERATURE,
        maximum_isotherm_depth_m=MAX_ISOTHERM_DEPTH,
        vertical_method="First adjacent warm-to-cold crossing, linear interpolation; no extrapolation",
        D20_operation_order="Native-grid D20 first, then monthly climatology subtraction, then point sampling; no detrending",
        source_files=f"SST: {SST_DIR}/{SST_PATTERN}; u10: {WIND_FILE}; EN4: {EN4_DIR}/{EN4_PATTERN}",
        software_versions=f"Python {sys.version.split()[0]}; numpy {np.__version__}; pandas {pd.__version__}; xarray {xr.__version__}",
    )
    mapping = pd.concat([sst_mapping, wind_mapping, d20_mapping], ignore_index=True)
    mapping.to_csv(OUTPUT_DIR / f"sampling_coordinates_{START_YEAR}_{END_YEAR}.csv",
                   index=False, encoding="utf-8-sig")
    gam_table = save_outputs(output)
    for name in ["sst", "u10", "D20"]:
        print(f"{name} monthly anomaly:", output[f"{name}_anom"].shape)
    return output, gam_table





def test_netcdf_path_compatibility():
    """Simulate the Windows Unicode-path backend failure, on any OS."""
    global NETCDF_READ_CACHE, _NETCDF_PATH_FALLBACK_WARNED
    saved_cache = NETCDF_READ_CACHE
    saved_warning = _NETCDF_PATH_FALLBACK_WARNED
    original_open = xr.open_dataset
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            NETCDF_READ_CACHE = root / "ascii_cache"
            source = root / "中文目录" / "input.nc"
            source.parent.mkdir()
            ascii_source = root / "source_ascii.nc"
            xr.Dataset({"test": ("x", [0., 2., np.nan])}).to_netcdf(ascii_source)
            shutil.copyfile(ascii_source, source)
            def simulated_open(path, *args, **kwargs):
                if not str(path).isascii():
                    raise FileNotFoundError("Simulated backend Unicode-path failure")
                return original_open(path, *args, **kwargs)
            xr.open_dataset = simulated_open
            with open_netcdf_compatible(source) as ds:
                np.testing.assert_allclose(ds["test"].values, [0., 2., np.nan], equal_nan=True)
            assert not list(NETCDF_READ_CACHE.iterdir())
            try:
                with open_netcdf_compatible(source.parent / "missing.nc"):
                    pass
            except FileNotFoundError as error:
                assert "Python cannot find" in str(error)
            else:
                raise AssertionError("A truly missing file must fail, not be skipped")
    finally:
        xr.open_dataset = original_open
        NETCDF_READ_CACHE = saved_cache
        _NETCDF_PATH_FALLBACK_WARNED = saved_warning


def test_spatial_and_pipeline():
    """Synthetic native grids with known answers; no user data required."""
    changed = ["TARGET_LAT", "TARGET_LON", "START_YEAR", "END_YEAR", "POINT_METHOD",
               "SST_DIR", "EN4_DIR", "WIND_FILE", "OUTPUT_DIR", "CPUE_REFERENCE_FILE",
               "SAVE_NATIVE_FIELDS"]
    settings = {key: globals()[key] for key in changed}
    try:
        globals().update(TARGET_LAT=np.array([0., 5.]), TARGET_LON=np.array([140., 145.]),
                         POINT_METHOD="nearest", SAVE_NATIVE_FIELDS=True)
        np.testing.assert_array_equal(point_indices(np.arange(11), [0, 5], "exact", .51), [0, 5])
        np.testing.assert_array_equal(point_indices([140, 142, 144, 146], [140, 145], "nearest", 1.01), [0, 2])
        np.testing.assert_array_equal(point_indices([-20, -18, -16, -14], [-15], "nearest", 1.01), [2])
        try:
            point_indices([140, 142, 144, 146], [145], "exact", 1.01)
        except ValueError:
            pass
        else:
            raise AssertionError("Exact mode must reject missing SST target coordinates")
        native = xr.DataArray(np.arange(12.).reshape(1, 3, 4), dims=("time", "lat", "lon"),
            coords={"time": [pd.Timestamp("2000-01-01")], "lat": [0, 4, 6], "lon": [140, 142, 144, 146]})
        native.values[0, 1, 2] = np.nan
        sampled, _ = sample_completed_fields(native.to_dataset(name="sst_anom"), "sst")
        assert np.isnan(sampled["sst_anom"].values[0, 1, 1])
        assert sampled["sst_anom"].values[0, 0, 0] == 0
        # Full pipeline: 2-degree SST, 1-degree wind/EN4, reversed filenames,
        # descending native latitude, known CPUE zero and missing values.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            globals().update(START_YEAR=2000, END_YEAR=2001, SST_DIR=root / "sst",
                             EN4_DIR=root / "en4", WIND_FILE=root / "wind.nc",
                             OUTPUT_DIR=root / "out", CPUE_REFERENCE_FILE=root / "cpue.nc")
            SST_DIR.mkdir()
            EN4_DIR.mkdir()
            dates = pd.date_range("2000-01-01", periods=24, freq="MS")
            lat2, lon2 = np.arange(-2., 14., 2.), np.arange(138., 154., 2.)
            lat1, lon1 = np.arange(-1., 12.), np.arange(139., 152.)
            for index, date in enumerate(dates):
                signal = np.sin(2 * np.pi * index / 12) + .3 * index / 12
                sst_values = 25 + signal + .01 * lat2[None, :, None] + .001 * lon2[None, None, :]
                sst = xr.DataArray(sst_values,
                    dims=("time", "lat", "lon"), coords={"time": [date], "lat": lat2, "lon": lon2},
                    attrs={"units": "degC"})
                sst.to_dataset(name=SST_VAR).to_netcdf(SST_DIR / f"ersst.v5.{23-index:04d}.nc")
                depth = np.array([0., 50., 100., 200.])
                temp = np.broadcast_to((25 - .1 * depth + .1 * signal)[None, :, None, None],
                                       (1, 4, len(lat1), len(lon1))).copy() + 273.15
                temp += .001 * lat1[None, None, :, None] + .0001 * lon1[None, None, None, :]
                en4 = xr.DataArray(temp, dims=("time", "depth", "lat", "lon"),
                    coords={"time": [date], "depth": depth, "lat": lat1, "lon": lon1}, attrs={"units": "K"})
                en4["depth"].attrs.update(units="m", positive="down")
                en4.to_dataset(name=EN4_VAR).to_netcdf(EN4_DIR / f"EN.4.2.2.f.analysis.g10.{23-index:04d}.nc")
            wind_values = np.arange(24.)[:, None, None] + .01 * lat1[::-1][None, :, None] + .001 * lon1[None, None, :]
            wind = xr.DataArray(wind_values,
                dims=("time", "latitude", "longitude"),
                coords={"time": dates, "latitude": lat1[::-1], "longitude": lon1}, attrs={"units": "m s-1"})
            wind.to_dataset(name=WIND_VAR).to_netcdf(WIND_FILE)
            cpue = np.full((2, 12, 2, 2), 6.)
            cpue[0, 0, 0, 0], cpue[1, 1, 1, 1] = 0, np.nan
            ref = xr.Dataset({"CPUE_original": (("year", "month", "lat", "lon"), cpue)},
                coords={"year": [2000, 2001], "month": np.arange(1, 13), "lat": [0., 5.], "lon": [140., 145.]})
            ref.to_netcdf(CPUE_REFERENCE_FILE)
            output, table = environment_main()
            assert output["sst_anom"].shape == (2, 12, 2, 2) and len(table) == 96
            np.testing.assert_allclose(output["u10_anom"].values[:, :, 1, 1].ravel(), np.repeat([-6.,6.],12), atol=1e-5)
            s = np.sin(2 * np.pi * np.arange(24) / 12) + .3 * np.arange(24) / 12
            np.testing.assert_allclose(output["sst_anom"].values[:, :, 1, 1].ravel(), np.repeat([-.15,.15],12), atol=2e-5)
            np.testing.assert_allclose(output["D20_anom"].values[:, :, 1, 1].ravel(), np.repeat([-.15,.15],12), atol=5e-4)
            for name in ["sst", "u10", "D20"]:
                assert not any("detrended" in key or "linear_trend" in key for key in output.data_vars)
            assert output["cpue_original"].values[0, 0, 0, 0] == 0
            assert np.isnan(output["cpue_original"].values[1, 1, 1, 1])
            np.testing.assert_array_equal(output["sst_source_lat"], [0, 4])
            np.testing.assert_array_equal(output["sst_source_lon"], [140, 144])
            np.testing.assert_array_equal(output["u10_source_lat"], [0, 5])
            with xr.open_dataset(OUTPUT_DIR / "sst_native_before_sampling_2000_2001.nc") as before:
                assert before["sst_anom"].shape == (2, 12, 5, 5)
                np.testing.assert_allclose(before["sst_anom"].sel(lat=4, lon=144), output["sst_anom"].isel(lat=1, lon=1))
            with xr.open_dataset(OUTPUT_DIR / "Environment_CPUE_5deg_2000_2001.nc") as saved:
                xr.testing.assert_allclose(saved["D20_anom"], output["D20_anom"])
                assert saved["time_of_month"].values[1, 11] == np.datetime64("2001-12-01")
            assert len(pd.read_csv(OUTPUT_DIR / "GAM_environment_2000_2001.csv")) == 96
            assert len(pd.read_csv(OUTPUT_DIR / "sampling_coordinates_2000_2001.csv")) == 12
            assert table.loc[(table["lat"] == 5) & (table["lon"] == 145), "sst_source_lon"].eq(144).all()
            with np.load(OUTPUT_DIR / "Environment_CPUE_5deg_2000_2001.npz") as saved:
                np.testing.assert_array_equal(saved["u10_anom"], output["u10_anom"].values)
            # A mismatched CPUE reference must never change the chosen targets.
            ref.assign_coords(lon=[140., 146.]).to_netcdf(CPUE_REFERENCE_FILE)
            try:
                load_cpue_grid()
            except ValueError as error:
                assert "do not match" in str(error)
            else:
                raise AssertionError("Mismatched CPUE axes must fail without overwriting targets")
            np.testing.assert_array_equal(TARGET_LON, [140., 145.])
    finally:
        globals().update(settings)




# CPUE PROCESSING
def require_columns(df, columns, source):
    missing = sorted(set(columns).difference(df.columns))
    if missing:
        raise ValueError(f'{source}: missing columns {missing}')

def three_sigma_filter(df, column='YFTCPUE', sigma=OUTLIER_SIGMA):
    """Apply the original pooled mean +/- sigma*SD rule, retaining true zeros.

    Mean and sample SD are still computed from all finite cell CPUE values.
    An observed zero is explicitly retained even if outside the interval.
    Rejected nonzero observations become missing on subsequent reindexing.
    """
    x = pd.to_numeric(df[column], errors='coerce')
    finite = np.isfinite(x)
    mean = x.loc[finite].mean()
    std = x.loc[finite].std()
    if not np.isfinite(std) or std == 0:
        return df.loc[finite].copy()
    keep = finite & (x.eq(0) | ((x - mean).abs() <= sigma * std))
    return df.loc[keep].copy()

def aggregate_valid_records(df, keys, catch_col, effort_col, hooks_per_effort_unit, source):
    """Exclude invalid records, aggregate counts/effort, then calculate CPUE.

    The catch-versus-effort check compares FISH COUNTS with actual hooks;
    it does not compare the derived CPUE rate with a hook count.
    """
    catch = df[catch_col]
    effort = df[effort_col]
    valid = np.isfinite(catch) & np.isfinite(effort) & catch.ge(0) & effort.gt(0) & catch.le(effort * hooks_per_effort_unit)
    print(f'{source} record QC: {len(df):,} -> {int(valid.sum()):,}')
    grouped = df.loc[valid].groupby(keys, as_index=False)[[catch_col, effort_col]].sum()
    grouped['YFTCPUE'] = grouped[catch_col] / (grouped[effort_col] * hooks_per_effort_unit) * 1000.0
    return grouped

def records_to_grid(df, year_col, month_col, lat_col, lon_col, lat_labels, lon_labels):
    """Keep observed zeros; reindex missing year-month-cells to NaN."""
    keys = [year_col, month_col, lat_col, lon_col]
    index = pd.MultiIndex.from_product([np.arange(START_YEAR, END_YEAR + 1), np.arange(1, 13), lat_labels, lon_labels], names=keys)
    indexed = df.set_index(keys)['YFTCPUE']
    if not indexed.index.is_unique:
        raise ValueError('Duplicate year-month-cell records after aggregation')
    return indexed.reindex(index).to_numpy(dtype=float).reshape(len(np.arange(START_YEAR, END_YEAR + 1)), 12, len(lat_labels), len(lon_labels))

def print_coverage(label, arr):
    print(f'{label}: shape={arr.shape}, valid={np.isfinite(arr).sum():,}, missing={np.isnan(arr).sum():,}, zero={np.count_nonzero(arr == 0):,}')

def process_epo():
    epo = pd.read_csv(EPO_CSV)
    columns = ['Year', 'Month', 'LatC5', 'LonC5', 'YFTn', 'Hooks']
    require_columns(epo, columns, 'EPO')
    epo = epo[columns].copy()
    for col in columns:
        epo[col] = pd.to_numeric(epo[col], errors='coerce')
    epo = epo.loc[epo['Year'].isin(np.arange(START_YEAR, END_YEAR + 1)) & epo['Month'].isin(np.arange(1, 13)) & np.isfinite(epo['LatC5']) & np.isfinite(epo['LonC5'])].copy()
    epo = aggregate_valid_records(epo, ['Year', 'Month', 'LatC5', 'LonC5'], 'YFTn', 'Hooks', 1.0, 'EPO')
    before = len(epo)
    epo = three_sigma_filter(epo, sigma=OUTLIER_SIGMA)
    print(f'EPO 3-sigma filter: {before:,} -> {len(epo):,} cells')
    for center_col, corner_col, labels in [('LonC5', 'lon_sw', EPO_LON - 360.0), ('LatC5', 'lat_sw', EPO_LAT)]:
        corner = epo[center_col].to_numpy(dtype=float) - 2.5
        on_grid = np.isclose(corner / 5.0, np.round(corner / 5.0), rtol=0, atol=1e-08)
        if not np.all(on_grid):
            bad = epo.loc[~on_grid, center_col].drop_duplicates().tolist()
            raise ValueError(f'EPO {center_col} is inconsistent with 5-degree cell centers (corner + 2.5 degrees): {bad[:10]}')
        epo[corner_col] = (np.round(corner / 5.0) * 5.0).astype(int)
        outside = ~epo[corner_col].isin(labels)
        if outside.any():
            bad = epo.loc[outside, center_col].drop_duplicates().tolist()
            raise ValueError(f'EPO {center_col} lies outside the configured EPO grid after relabeling: {bad[:10]}. Check EPO_LAT/EPO_LON.')
    grid = records_to_grid(epo, 'Year', 'Month', 'lat_sw', 'lon_sw', EPO_LAT, EPO_LON - 360.0)
    print_coverage('EPO after center-to-southwest relabeling', grid)
    return grid

def process_wcpo():
    wcpo = pd.read_csv(WCPO_CSV)
    require_columns(wcpo, ['yy', 'mm', 'lat_short', 'lon_short', 'yft_n', 'hhooks'], 'WCPO')
    for col in ['yy', 'mm', 'yft_n', 'hhooks']:
        wcpo[col] = pd.to_numeric(wcpo[col], errors='coerce')
    wcpo = wcpo.loc[wcpo['yy'].isin(np.arange(START_YEAR, END_YEAR + 1)) & wcpo['mm'].isin(np.arange(1, 13))].copy()
    wcpo = wcpo.loc[wcpo['yft_n'].le(wcpo['hhooks'])].copy()
    wcpo = aggregate_valid_records(wcpo, ['yy', 'mm', 'lat_short', 'lon_short'], 'yft_n', 'hhooks', 100.0, 'WCPO')
    before = len(wcpo)
    wcpo = three_sigma_filter(wcpo, sigma=OUTLIER_SIGMA)
    print(f'WCPO 3-sigma filter: {before} -> {len(wcpo)} records')
    grid = records_to_grid(wcpo, 'yy', 'mm', 'lat_short', 'lon_short', [coordinate_label(x, 'lat') for x in WCPO_LAT], [coordinate_label(x, 'lon') for x in WCPO_LON])
    print_coverage('WCPO observed grid', grid)
    return grid

def merge_pacific(epo, wcpo):
    """Coordinate-based source merge; no fixed array dimensions or slice indices."""
    coords = {'year': np.arange(START_YEAR, END_YEAR+1), 'month': np.arange(1,13)}
    east = xr.DataArray(epo, dims=('year','month','lat','lon'),
        coords={**coords, 'lat': EPO_LAT, 'lon': EPO_LON})
    west = xr.DataArray(wcpo, dims=('year','month','lat','lon'),
        coords={**coords, 'lat': WCPO_LAT, 'lon': WCPO_LON})
    east = east.reindex(lat=FULL_LAT, lon=FULL_LON)
    west = west.reindex(lat=FULL_LAT, lon=FULL_LON)
    selected = xr.where(east.lon >= SOURCE_SEAM_LON, east, west)
    merged = selected.transpose('year','month','lat','lon').values
    print_coverage('Merged full Pacific CPUE', merged)
    return merged






def extract_target(pacific):
    """按坐标选取研究区，避免直接依赖数组切片位置。"""
    field = xr.DataArray(pacific, dims=('year', 'month', 'lat', 'lon'), coords={'year': np.arange(START_YEAR, END_YEAR + 1), 'month': np.arange(1, 13), 'lat': FULL_LAT, 'lon': FULL_LON})
    selected = field.sel(lat=TARGET_LAT, lon=TARGET_LON).copy(deep=True)
    expected = (len(np.arange(START_YEAR, END_YEAR + 1)), 12, len(TARGET_LAT), len(TARGET_LON))
    if selected.shape != expected:
        raise ValueError(f'CPUE shape {selected.shape}, expected {expected}')
    return selected

def process_cpue():
    """Export quality-controlled observed CPUE only; never fill missing cells."""
    for path in [EPO_CSV, WCPO_CSV]:
        if not path.is_file():
            raise FileNotFoundError(path)
    original = extract_target(merge_pacific(process_epo(), process_wcpo()))
    original.attrs.update(units='fish per 1000 hooks',
        description='Quality-controlled, aggregated observed CPUE; no missing-value filling')
    output = original.to_dataset(name='CPUE_original')
    output.attrs.update(
        period=f'{START_YEAR}-{END_YEAR}',
        cpue_method='Aggregate valid catch and actual hooks before CPUE calculation',
        wcpo_qc='Record filter yft_n<=hhooks; actual hooks=100*hhooks',
        epo_coordinates='Centers minus 2.5 degrees; southwest-corner relabeling',
        quality_control=f'Pooled {OUTLIER_SIGMA}-sigma screening per source; zeros retained',
        filling='None', anomaly_calculation='None', detrending='None')
    CPUE_OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    output.to_netcdf(CPUE_OUTPUT_DIR/f'YFT_CPUE_original_monthly_{START_YEAR}_{END_YEAR}.nc',
                     engine='netcdf4',encoding={'CPUE_original':{'zlib':True,'complevel':2}})
    return output

# =============================================================================
# INTEGRATED ANNUAL TABLE AND REPRODUCIBILITY OUTPUTS
# =============================================================================
def build_annual_gam_table(environment, cpue_dataset):
    """Strict coordinate alignment, independent month means, then complete cases."""
    if not isinstance(MIN_VALID_MONTHS_PER_YEAR, int) or not 1 <= MIN_VALID_MONTHS_PER_YEAR <= 12:
        raise ValueError('MIN_VALID_MONTHS_PER_YEAR must be an integer from 1 to 12')
    axes = {'year': np.arange(START_YEAR, END_YEAR + 1),
            'month': np.arange(1, 13), 'lat': TARGET_LAT, 'lon': TARGET_LON}
    specification = [
        ('cpue', cpue_dataset, 'CPUE_original'),
        ('sst', environment, 'sst_anom'),
        ('u', environment, 'u10_anom'),
        ('thermocline', environment, 'D20_anom')]
    monthly = []
    for label, dataset, variable in specification:
        if variable not in dataset:
            raise KeyError(f'Required source variable not found: {variable}')
        array = dataset[variable]
        if set(array.dims) != set(axes):
            raise ValueError(f'{variable}: expected dimensions {tuple(axes)}, got {array.dims}')
        for axis, expected in axes.items():
            actual = np.asarray(array[axis].values)
            if len(np.unique(actual)) != len(actual):
                raise ValueError(f'{variable}: duplicate {axis} labels')
            if not np.isin(expected, actual).all():
                raise ValueError(f'{variable}: {axis} labels do not cover the requested complete domain')
        array = array.sel(**axes).transpose('year', 'month', 'lat', 'lon').rename(label)
        if np.isinf(array.values).any():
            raise ValueError(f'{variable}: infinite input values; inspect the source')
        if label == 'cpue' and bool((array < 0).any()):
            raise ValueError('Raw CPUE response cannot contain negative values')
        monthly.append(array)
    monthly = xr.align(*monthly, join='exact', copy=False)
    annual = xr.Dataset()
    coverage = xr.Dataset()
    for array in monthly:
        count = np.isfinite(array).sum('month').astype(np.int16)
        mean = array.mean('month', skipna=True, keep_attrs=True)
        annual[array.name] = mean.where(count >= MIN_VALID_MONTHS_PER_YEAR).transpose('year', 'lat', 'lon')
        coverage[f'{array.name}_valid_months'] = count.transpose('year', 'lat', 'lon')
    annual.attrs.update(
        time_aggregation='Independent arithmetic mean over valid calendar months for each variable',
        minimum_valid_months=int(MIN_VALID_MONTHS_PER_YEAR),
        cpue_source_variable='CPUE_original',
        environmental_suffix='anom', environmental_detrending='None',
        response_transform='None; raw annual CPUE retained',
        temporal_alignment='Same calendar year; no temporal lag',
        spatial_alignment='Exact target-label matching; actual environmental source coordinates exported separately')
    columns = ['year', 'lat', 'lon', 'cpue', 'sst', 'u', 'thermocline']
    all_rows = annual.to_dataframe(dim_order=['year', 'lat', 'lon']).reset_index()[columns]
    mask = np.isfinite(all_rows[columns[3:]].to_numpy(dtype=float)).all(axis=1)
    model_rows = all_rows.loc[mask].reset_index(drop=True)
    audit = coverage.to_dataframe(dim_order=['year', 'lat', 'lon']).reset_index()
    audit['included_in_model_table'] = mask
    expected_rows = len(axes['year']) * len(TARGET_LAT) * len(TARGET_LON)
    if len(all_rows) != expected_rows or all_rows.duplicated(['year', 'lat', 'lon']).any():
        raise AssertionError('Unexpected annual row count or duplicate keys')
    return annual, all_rows, model_rows, audit


def run_pipeline():
    import json
    import platform
    import hashlib
    period = f'{START_YEAR}_{END_YEAR}'
    cpue_file = CPUE_INPUT_FILE or CPUE_OUTPUT_DIR / f'YFT_CPUE_original_monthly_{period}.nc'
    environment_file = ENVIRONMENT_INPUT_FILE or OUTPUT_DIR / f'Environment_CPUE_5deg_{period}.nc'
    if REBUILD_FROM_RAW:
        if CPUE_INPUT_FILE is not None or ENVIRONMENT_INPUT_FILE is not None:
            raise ValueError('Input NetCDF overrides require REBUILD_FROM_RAW=False')
        # Preflight every source collection before costly processing begins.
        for path in [EPO_CSV, WCPO_CSV, WIND_FILE]:
            if not path.is_file():
                raise FileNotFoundError(path)
        if not list(SST_DIR.glob(SST_PATTERN)) or not list(EN4_DIR.glob(EN4_PATTERN)):
            raise FileNotFoundError('No SST or EN4 files match configured patterns')
        cpue_dataset = process_cpue()
        environment, _ = environment_main()
    else:
        with open_netcdf_compatible(cpue_file) as source:
            cpue_dataset = source.load()
        with open_netcdf_compatible(environment_file) as source:
            environment = source.load()
    annual, all_rows, model_rows, audit = build_annual_gam_table(environment, cpue_dataset)
    GAM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    annual.to_netcdf(GAM_OUTPUT_DIR / f'GAM_annual_fields_{period}.nc', engine='netcdf4')
    all_rows.to_csv(GAM_OUTPUT_DIR / f'GAM_annual_{period}_all.csv', index=False,
                    encoding='utf-8-sig', na_rep='NA')
    model_file = GAM_OUTPUT_DIR / f'GAM_annual_{period}.csv'
    model_rows.to_csv(model_file, index=False, encoding='utf-8-sig')
    audit.to_csv(GAM_OUTPUT_DIR / f'GAM_annual_month_coverage_{period}.csv',
                 index=False, encoding='utf-8-sig')
    maps = []
    for name in ['sst', 'u10', 'D20']:
        if any(f'{name}_source_{axis}' not in environment for axis in ['lat', 'lon']):
            raise KeyError(f'Missing actual sampling coordinates for {name}')
        lat, lon = np.meshgrid(TARGET_LAT, TARGET_LON, indexing='ij')
        slat, slon = np.meshgrid(
            environment[f'{name}_source_lat'].sel(lat=TARGET_LAT).values,
            environment[f'{name}_source_lon'].sel(lon=TARGET_LON).values, indexing='ij')
        maps.append(pd.DataFrame({'variable': name, 'lat': lat.ravel(), 'lon': lon.ravel(),
                                  'source_lat': slat.ravel(), 'source_lon': slon.ravel(),
                                  'lat_offset': (slat-lat).ravel(), 'lon_offset': (slon-lon).ravel()}))
    pd.concat(maps, ignore_index=True).to_csv(
        GAM_OUTPUT_DIR / f'sampling_coordinates_{period}.csv', index=False, encoding='utf-8-sig')
    configuration = dict(annual.attrs)
    configuration['study_settings'] = ACTIVE_CONFIG
    configuration.update(
        start_year=START_YEAR, end_year=END_YEAR,
        target_lat=TARGET_LAT.tolist(), target_lon=TARGET_LON.tolist(),
        rebuild_from_raw=REBUILD_FROM_RAW,
        cpue_file=str(cpue_file), environment_file=str(environment_file),
        epo_csv=str(EPO_CSV), wcpo_csv=str(WCPO_CSV),
        sst_directory=str(SST_DIR), en4_directory=str(EN4_DIR), wind_file=str(WIND_FILE),
        full_rows=len(all_rows), complete_rows=len(model_rows),
        excluded_rows=len(all_rows)-len(model_rows),
        wcpo_record_filter='yft_n <= hhooks; actual hooks = hhooks*100',
        python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, xarray=xr.__version__,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (GAM_OUTPUT_DIR / f'GAM_preparation_metadata_{period}.json').write_text(
        json.dumps(configuration, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Annual fields:', dict(annual.sizes))
    print('Full rows:', len(all_rows), '; complete rows:', len(model_rows),
          '; removed rows:', len(all_rows)-len(model_rows))
    print(model_rows.head(10).to_string(index=False))
    print('GAM annual table:', model_file)
    if model_rows.empty:
        raise ValueError('No complete annual observations; inspect coverage and source fields')
    return annual, model_rows








def self_test():
    # Seasonal cycle + known trend: anomalies retain the trend by construction.
    dates = pd.date_range('2000-01-01', periods=24, freq='MS')
    y = np.sin(2*np.pi*np.arange(24)/12) + .3*np.arange(24)/12
    field = xr.DataArray(y[:,None,None],dims=('time','lat','lon'),
        coords={'time':dates,'lat':[0],'lon':[140]},attrs={'units':'degC'})
    result = environmental_anomalies(field,'test')
    np.testing.assert_allclose(result.test_anom.values.ravel(),np.repeat([-.15,.15],12),atol=1e-6)
    assert set(result.data_vars)=={'test_anom','test_monthly_climatology'}
    np.testing.assert_allclose(isotherm_depth(np.array([[[22.]],[[18.]]]),[10,110]),60)
    test_netcdf_path_compatibility()
    test_spatial_and_pipeline()
    print('ENVIRONMENTAL ANOMALY TESTS PASSED; TRENDS RETAINED')


def test_reduced_workflow():
    original = dict(ACTIVE_CONFIG)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(SETTINGS)
            cfg.update(START_YEAR=2000,END_YEAR=2001,
                FULL_LAT_RANGE=[-5,5],FULL_LON_RANGE=[195,215],
                EPO_LAT_RANGE=[-5,5],EPO_LON_RANGE=[210,215],
                WCPO_LAT_RANGE=[-5,5],WCPO_LON_RANGE=[195,215],
                TARGET_LAT_RANGE=[0,5],TARGET_LON_RANGE=[200,210])
            apply_settings(cfg,tmp)
            EPO_CSV.parent.mkdir(parents=True,exist_ok=True)
            pd.DataFrame({'Year':[2000,2000],'Month':[1,1],
                'LatC5':[2.5,2.5],'LonC5':[-147.5,-142.5],
                'YFTn':[0,2],'Hooks':[100,100]}).to_csv(EPO_CSV,index=False)
            pd.DataFrame({'yy':[2000]*4,'mm':[1]*4,'lat_short':['00N']*4,
                'lon_short':['160W','155W','150W','145W'],
                'yft_n':[0,2,3,1],'hhooks':[2,2,2,0]}).to_csv(WCPO_CSV,index=False)
            cp = process_cpue()
            assert set(cp.data_vars)=={'CPUE_original'}
            assert cp.CPUE_original.shape==(2,12,2,3)
            assert int(np.isfinite(cp.CPUE_original).sum())==3
            assert cp.CPUE_original.sel(year=2000,month=1,lat=0,lon=200)==0
            assert cp.CPUE_original.sel(year=2000,month=1,lat=0,lon=205)==10
            en = xr.Dataset()
            for name in ['sst','u10','D20']:
                en[f'{name}_anom']=xr.ones_like(cp.CPUE_original)
                en[f'{name}_source_lat']=('lat',TARGET_LAT.copy())
                en[f'{name}_source_lon']=('lon',TARGET_LON.copy())
            OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
            en.to_netcdf(OUTPUT_DIR/'Environment_CPUE_5deg_2000_2001.nc')
            globals()['REBUILD_FROM_RAW']=False
            annual,table=run_pipeline()
            assert annual.cpue.shape==(2,2,3) and len(table)==3
            assert set(annual.data_vars)=={'cpue','sst','u','thermocline'}
            assert len(pd.read_csv(GAM_OUTPUT_DIR/'GAM_annual_2000_2001_all.csv'))==12
            assert annual.cpue.sel(year=2000,lat=0,lon=200)==0
            globals()['MIN_VALID_MONTHS_PER_YEAR']=12
            _,_,valid,_=build_annual_gam_table(en,cp)
            assert valid.empty
            try:
                build_annual_gam_table(en.assign_coords(lon=[200,205,211]),cp)
            except ValueError:
                pass
            else:
                raise AssertionError('Coordinate mismatch must fail')
    finally:
        apply_settings(original)
    print('ORIGINAL CPUE AND ANNUAL EXPORT TESTS PASSED; NO FILLING')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='JSON settings; relative paths use its directory')
    parser.add_argument('--write-config', type=Path, help='Write editable default JSON and exit')
    parser.add_argument('--self-test', action='store_true', help='Run synthetic tests and exit')
    args = parser.parse_args()
    if args.write_config:
        if args.write_config.exists():
            raise FileExistsError(args.write_config)
        args.write_config.parent.mkdir(parents=True, exist_ok=True)
        args.write_config.write_text(json.dumps(SETTINGS, indent=2), encoding='utf-8')
        print('Example configuration:', args.write_config)
        return None
    if args.self_test:
        self_test()
        test_reduced_workflow()
        return None
    if args.config:
        overrides = json.loads(args.config.read_text(encoding='utf-8-sig'))
        unknown = set(overrides)-set(SETTINGS)
        if unknown:
            raise ValueError(f'Unknown configuration keys: {sorted(unknown)}')
        apply_settings({**SETTINGS, **overrides}, args.config.resolve().parent)
    return run_pipeline()


if __name__ == '__main__':
    result = main()
    if result is not None:
        annual_fields, gam_data = result