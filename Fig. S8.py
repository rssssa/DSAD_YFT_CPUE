# -*- coding: utf-8 -*-
"""
ENSO-adjusted partial-correlation analysis of SWIDI and atmospheric/oceanic fields.

This script calculates grid-point partial correlations between the annual
SWIDI index and lagged 12-month climate fields while controlling for the
concurrent annual ENSO index. It retains the original temporal windows,
monthly preprocessing, spatial domains, radial-wind calculation, and figure
layout of the source analysis.

For each grid point, both SWIDI and the climate response are linearly
residualized against the same-year ENSO index. The partial correlation is
then calculated as the Pearson correlation between the two residual series.

The default ENSO alignment is ENSO(Y) with SWIDI(Y), where Y is the SWIDI
reference year. This is configurable through ENSO_YEAR_OFFSET.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from scipy.stats import t as student_t

# =============================================================================
# ANALYSIS OVERVIEW
# =============================================================================
# Temporal convention:
#   SWIDI is indexed by reference year Y (1969–2020). The SWID reference
#   window starts in April(Y), corresponding to the three-month displacement
#   specified in the source analysis. Climate response windows start at
#   April(Y) + 0, 3, 6, or 9 months and each cover 12 consecutive months.
#
# ENSO adjustment:
#   The annual ENSO index is matched to the SWIDI reference year by default
#   (ENSO(Y) with SWIDI(Y)). At each grid point, OLS residualization with an
#   intercept is used to remove the linear association with ENSO from both
#   SWIDI and the climate response. The partial correlation is the correlation
#   between these two residual series. Change ENSO_YEAR_OFFSET if the intended
#   annual alignment differs.
#
# Monthly field preprocessing:
#   Remove the calendar-month climatology and linearly detrend each grid-point
#   monthly anomaly series before constructing the 12-month response means.
#   SWIDI is linearly detrended and standardized. ENSO detrending is configurable.
#
# Significance:
#   Pointwise two-sided t tests use df = N_eff - k - 2, where k = 1 control
#   variable (ENSO), giving df = N_eff - 3. N_eff is estimated from the full
#   weighted sum of products of the lagged autocorrelations of the residualized
#   SWIDI and response series. No spatial multiple-testing adjustment is applied.
#
# Mapping:
#   Shading shows partial correlation coefficients (r_partial).
#   The 10-m wind arrows show partial regression slopes (m s-1 per SWIDI SD)
#   after linear adjustment for ENSO; they are not correlation vectors.
#
# Outputs:
#   Partial-correlation maps (PDF/PNG) and grid-point statistics (NetCDF).
# =============================================================================

# ------------------------------ USER SETTINGS -------------------------------
# Project directory (the directory containing this script)
PROJECT_DIR = Path(__file__).resolve().parent

# Root directory containing all input datasets
DATA_DIR = PROJECT_DIR / 'data'

# Input CSV file containing the annual SWID index and its corresponding years.
# The CSV should include the columns specified by SWIDI_COLUMN and SWIDI_YEAR_COLUMN.
SWIDI_CSV = DATA_DIR / 'indices' / 'annual_swidi_index.csv'
SWIDI_COLUMN = 'SWID'
SWIDI_YEAR_COLUMN = 'year'  # set None ONLY if rows are exactly in chronological order
CSV_ENCODING = 'gbk'

# Annual ENSO index used as the concurrent control variable.
# By default, ENSO is read from the same CSV as SWIDI. If it is stored in a
# separate file, change ENSO_CSV and ENSO_YEAR_COLUMN accordingly.
ENSO_CSV = SWIDI_CSV
ENSO_COLUMN = 'N34'  # e.g. annual Niño-3.4 index; change to the actual column name
ENSO_YEAR_COLUMN = SWIDI_YEAR_COLUMN
ENSO_YEAR_OFFSET = 0  # 0 means ENSO(Y) is paired with SWIDI(Y)
ENSO_DETREND = True   # set False if the supplied ENSO series is already detrended
ENSO_STANDARDIZE = True

# Input ERA5 NetCDF file containing monthly mean sea-level pressure (msl)
# and 10-m zonal and meridional wind components (u10 and v10).
WIND_SLP_FILE = DATA_DIR / 'era5' / 'wind_slp_monthly.nc'

# Input NetCDF file containing monthly 925-hPa zonal (u) and meridional (v) winds.
WIND925_FILE = DATA_DIR / 'era5' / 'wind_925hpa_monthly.nc'
WIND925_U_VARIABLE = 'u'
WIND925_V_VARIABLE = 'v'
WIND925_LEVEL_HPA = 925

# Directory containing monthly ERSSTv5 sea surface temperature (SST) NetCDF files.
# Files must retain the original ersst.v5.YYYYMM.nc naming convention.
SST_DIR = DATA_DIR / 'sst'
SST_GLOB = 'ersst.v5.*.nc'

# Directory for generated partial-correlation fields (NetCDF) and figures (PDF/PNG).
OUTPUT_DIR = PROJECT_DIR / 'output' / 'SWIDI_ENSO_adjusted_partial_correlation'
START_YEAR, END_YEAR = 1969, 2020  # DSAD reference years; YFT response 1970–2021
SWID_ANCHOR_MONTH = 4  # Apr(Y): DSAD leads SWID by 3 months
# SWIDI rows must be aligned to DSAD reference years Y=1969–2020.
LAGS = (0, 3, 6, 9)
# Physical definition of radial wind: outward from a FIXED geographic centre.
# Replace the example centre with the centre defined in your manuscript.
RADIAL_CENTER_LON, RADIAL_CENTER_LAT = 65.0, -30.0  # EXAMPLE ONLY: replace
MAP_EXTENT = (20, 290, -60, 30)  # lon W/E in degrees east, lat S/N
# Restrict processing to domain, with margin for plotting; avoids global ERA5 load.
DATA_EXTENT = (15, 295, -65, 35)
ALPHA = 0.05
MIN_VALID_MONTHS = 12
MIN_VALID_YEARS = 12
QUIVER_STRIDE = 5
QUIVER_SCALE = 7.0
QUIVER_KEY = 0.3
ONLY_SIGNIFICANT_VECTORS = False
# Partial correlation coefficients are dimensionless and bounded by [-1, 1].
PARTIAL_CORR_LEVELS = np.arange(-1.0, 1.01, 0.1)
FIG_DPI = 300

plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10,
                     'axes.linewidth': 0.8, 'pdf.fonttype': 42,
                     'ps.fonttype': 42, 'axes.unicode_minus': False})


def standardize_coordinates(da):
    rename = {}
    for target, names in {'time': ('time', 'valid_time', 'date'),
                          'lat': ('lat', 'latitude'),
                          'lon': ('lon', 'longitude')}.items():
        name = next((k for k in names if k in da.coords or k in da.dims), None)
        if name is None:
            raise ValueError(f'{da.name}: missing {target} coordinate')
        if name != target:
            rename[name] = target
    da = da.rename(rename)
    for dim in tuple(da.dims):
        if dim not in ('time', 'lat', 'lon'):
            if da.sizes[dim] != 1:
                raise ValueError(f'{da.name}: select extra dimension {dim} explicitly')
            da = da.isel({dim: 0}, drop=True)
    da = da.transpose('time', 'lat', 'lon')
    da = da.assign_coords(lon=da.lon % 360).sortby('lon').sortby('lat')
    if np.unique(da.lon).size != da.sizes['lon']:
        raise ValueError('Duplicate longitude after normalization')
    return da


def spatial_subset(da):
    west, east, south, north = DATA_EXTENT
    if west >= east:
        raise ValueError('DATA_EXTENT must not cross the 0/360 seam')
    return da.sel(lon=slice(west, east), lat=slice(south, north))


def ensure_monthly(da):
    months = pd.DatetimeIndex(da.time.values).to_period('M')
    if len(months) == 0:
        raise ValueError(f'{da.name}: empty monthly field')
    if months.has_duplicates or not months.is_monotonic_increasing:
        raise ValueError(f'{da.name}: duplicate or unordered months')
    if not months.equals(pd.period_range(months[0], months[-1], freq='M')):
        raise ValueError(f'{da.name}: missing monthly timestamps')
    start = pd.Period(f'{START_YEAR}-{SWID_ANCHOR_MONTH:02d}', freq='M')
    end = start + (END_YEAR - START_YEAR) * 12 + 11 + max(LAGS)
    if months[0] > start or months[-1] < end:
        raise ValueError(f'{da.name}: needs complete monthly coverage {start} to {end}')
    return da


def read_era5(var):
    with xr.open_dataset(WIND_SLP_FILE) as ds:
        if var not in ds:
            raise KeyError(f'{var} not in {WIND_SLP_FILE}; found {list(ds.data_vars)}')
        da = spatial_subset(standardize_coordinates(ds[var]))
        da = da.sel(time=slice(f'{START_YEAR}-01-01',
                               f'{END_YEAR + 2}-12-31')).load()
        units = str(da.attrs.get('units', '')).lower().replace(' ', '')
    ensure_monthly(da)
    if var == 'msl':
        if units in ('pa', 'pascal', 'pascals'):
            da = da / 100.0
        elif units not in ('hpa', 'mbar', 'millibar'):
            raise ValueError(f'msl units {units!r} not recognized')
        da.attrs['units'] = 'hPa'
    elif units not in ('m/s', 'ms-1', 'ms**-1', 'm.s-1'):
        raise ValueError(f'{var} units {units!r} not recognized')
    return da


def read_925_wind(component):
    """Read genuine 925-hPa u/v; never substitute 10-m wind."""
    var = WIND925_U_VARIABLE if component == 'u' else WIND925_V_VARIABLE
    if not WIND925_FILE.is_file():
        raise FileNotFoundError(f'925-hPa wind file not found: {WIND925_FILE}')
    with xr.open_dataset(WIND925_FILE) as ds:
        if var not in ds:
            raise KeyError(f'{var!r} not found in {WIND925_FILE}; available: {list(ds.data_vars)}')
        da = ds[var]
        level_names = ('pressure_level', 'level', 'plev', 'isobaricInhPa', 'isobaricInPa')
        level_name = next((name for name in level_names if name in da.coords), None)
        if level_name is not None:
            levels = np.asarray(da[level_name].values, dtype=float)
            target = WIND925_LEVEL_HPA * (100 if np.nanmax(levels) > 2000 else 1)
            if not np.any(np.isclose(levels, target)):
                raise ValueError(f'{var}: 925 hPa not present in {level_name}: {levels}')
            da = da.sel({level_name: levels[np.argmin(abs(levels-target))]})
        else:
            # Single-level files are allowed only if metadata explicitly identifies 925 hPa.
            meta = ' '.join(str(da.attrs.get(k, '')) for k in
                            ('long_name', 'standard_name', 'level', 'pressure_level', 'description'))
            meta += ' ' + ' '.join(str(ds.attrs.get(k, '')) for k in ('level', 'description'))
            if '925' not in meta:
                raise ValueError(f'{var}: no pressure-level coordinate or explicit 925-hPa metadata; '
                                 'cannot verify that these are 925-hPa winds')
        da = spatial_subset(standardize_coordinates(da))
        da = da.sel(time=slice(f'{START_YEAR}-01-01', f'{END_YEAR + 2}-12-31')).load()
        units = str(da.attrs.get('units', '')).lower().replace(' ', '')
    ensure_monthly(da)
    if units not in ('m/s', 'ms-1', 'ms**-1', 'm.s-1'):
        raise ValueError(f'{var}: unrecognized 925-hPa wind units {units!r}')
    return da


def read_ersst():
    files = sorted(SST_DIR.glob(SST_GLOB))
    if not files:
        raise FileNotFoundError(f'No SST files in {SST_DIR}')
    # Explicit YYYYMM parsing ensures chronological selection, no blind reshape.
    monthly_files = {}
    import re
    for path in files:
        match = re.fullmatch(r'ersst\.v5\.(\d{6})\.nc', path.name)
        if match:
            if match.group(1) in monthly_files:
                raise ValueError('Duplicate ERSST month')
            monthly_files[match.group(1)] = path
    start = pd.Period(f'{START_YEAR}-{SWID_ANCHOR_MONTH:02d}', freq='M')
    end = start + (END_YEAR - START_YEAR) * 12 + 11 + max(LAGS)
    months = pd.period_range(start, end, freq='M')
    arrays = []
    for month in months:
        key = month.strftime('%Y%m')
        if key not in monthly_files:
            raise FileNotFoundError(f'Missing ERSST file for {key}')
        with xr.open_dataset(monthly_files[key]) as ds:
            raw = ds['sst'].squeeze(drop=True)
            lat_name = 'lat' if 'lat' in raw.coords else 'latitude'
            lon_name = 'lon' if 'lon' in raw.coords else 'longitude'
            da = raw.rename({lat_name: 'lat', lon_name: 'lon'}).transpose('lat', 'lon')
            da = da.assign_coords(lon=da.lon % 360).sortby('lon').sortby('lat')
            west, east, south, north = DATA_EXTENT
            da = da.sel(lon=slice(west, east), lat=slice(south, north)).load()
            # ERSST sea-ice sentinel; do not replace missing ocean with zero.
            da = da.where(~np.isclose(da, -1.8, atol=1e-6))
            arrays.append(da.expand_dims(time=[month.to_timestamp()]))
    out = xr.concat(arrays, dim='time')
    ensure_monthly(out)
    return out


def monthly_anomaly_detrend(da):
    da = da.groupby('time.month') - da.groupby('time.month').mean('time', skipna=True)
    def detrend(y):
        y = np.asarray(y, float)
        good = np.isfinite(y)
        z = np.full(y.shape, np.nan)
        if good.sum() >= 3:
            x = np.arange(y.size, dtype=float)
            z[good] = y[good] - np.polyval(np.polyfit(x[good], y[good], 1), x[good])
        return z
    return xr.apply_ufunc(detrend, da, input_core_dims=[['time']],
                          output_core_dims=[['time']], vectorize=True,
                          dask='parallelized', output_dtypes=[float],
                          dask_gufunc_kwargs={'allow_rechunk': True}).transpose('time', 'lat', 'lon')


def annual_window(da, lag):
    out = []
    for year in range(START_YEAR, END_YEAR + 1):
        start = pd.Period(f'{year}-{SWID_ANCHOR_MONTH:02d}', freq='M') + lag
        expected = pd.period_range(start, periods=12, freq='M')
        begin, end = expected[0], expected[-1]
        window = da.sel(time=slice(begin.to_timestamp(), end.to_timestamp(how='end')))
        actual = pd.DatetimeIndex(window.time.values).to_period('M')
        if not actual.equals(expected):
            raise ValueError(f'Incomplete lag {lag} months, index year {year}')
        avg = window.mean('time', skipna=True).where(window.count('time') >= MIN_VALID_MONTHS)
        out.append(avg.expand_dims(year=[year]))
    return xr.concat(out, dim='year')


def read_annual_index(csv_path, value_column, year_column, name,
                      year_offset=0, detrend=True, standardize=True):
    """
    Read an annual index and align it to the SWIDI reference-year coordinate.

    `year_offset=0` pairs the value labelled year Y with SWIDI reference year Y.
    For example, `year_offset=-1` pairs the value from year Y-1 with SWIDI(Y).
    If `year_column` is None, rows must be in exact chronological order over
    the required source years.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f'Index CSV not found: {csv_path}')

    df = pd.read_csv(csv_path, encoding=CSV_ENCODING)
    if value_column not in df.columns:
        raise KeyError(
            f'Column {value_column!r} not found in {csv_path}. '
            f'Available columns: {list(df.columns)}'
        )

    reference_years = np.arange(START_YEAR, END_YEAR + 1, dtype=int)
    source_years = reference_years + int(year_offset)

    if year_column is None:
        if len(df) != len(reference_years):
            raise ValueError(
                f'{csv_path}: without a year column, the CSV must contain '
                f'exactly {len(reference_years)} rows in chronological order.'
            )
        values = pd.to_numeric(
            df[value_column], errors='coerce'
        ).to_numpy(dtype=float)
    else:
        if year_column not in df.columns:
            raise KeyError(
                f'Year column {year_column!r} not found in {csv_path}.'
            )
        year_values = pd.to_numeric(df[year_column], errors='raise').to_numpy()
        if not np.isfinite(year_values).all():
            raise ValueError(f'{csv_path}: year column contains non-finite values.')
        if not np.allclose(year_values, np.round(year_values)):
            raise ValueError(f'{csv_path}: year column must contain integer years.')
        year_values = np.round(year_values).astype(int)
        if pd.Index(year_values).has_duplicates:
            raise ValueError(f'{csv_path}: duplicate years in {year_column!r}.')

        value_series = pd.Series(
            pd.to_numeric(df[value_column], errors='coerce').to_numpy(dtype=float),
            index=year_values
        )
        missing_years = source_years[~np.isin(source_years, value_series.index)]
        if missing_years.size:
            raise ValueError(
                f'{csv_path}: missing required years '
                f'{missing_years.tolist()} for {name}.'
            )
        values = value_series.reindex(source_years).to_numpy(dtype=float)

    valid = np.isfinite(values)
    if valid.sum() < MIN_VALID_YEARS:
        raise ValueError(
            f'{name}: only {valid.sum()} valid annual values; '
            f'at least {MIN_VALID_YEARS} are required.'
        )

    processed = values.copy()

    if detrend:
        processed[valid] = (
            values[valid]
            - np.polyval(
                np.polyfit(source_years[valid], values[valid], 1),
                source_years[valid]
            )
        )

    if standardize:
        mean_value = np.mean(processed[valid])
        sd_value = np.std(processed[valid], ddof=1)
        if not np.isfinite(sd_value) or sd_value <= 0:
            raise ValueError(f'{name}: zero or invalid standard deviation.')
        processed[valid] = (processed[valid] - mean_value) / sd_value

    return xr.DataArray(
        processed,
        dims=['year'],
        coords={'year': reference_years},
        name=name
    )


def read_swidi():
    """Read, linearly detrend, and standardize SWIDI."""
    return read_annual_index(
        csv_path=SWIDI_CSV,
        value_column=SWIDI_COLUMN,
        year_column=SWIDI_YEAR_COLUMN,
        name='SWIDI_standardized',
        year_offset=0,
        detrend=True,
        standardize=True
    )


def read_enso():
    """Read the annual ENSO control index and align it to SWIDI reference years."""
    return read_annual_index(
        csv_path=ENSO_CSV,
        value_column=ENSO_COLUMN,
        year_column=ENSO_YEAR_COLUMN,
        name='ENSO_control',
        year_offset=ENSO_YEAR_OFFSET,
        detrend=ENSO_DETREND,
        standardize=ENSO_STANDARDIZE
    )


def partial_correlation_neff(x, z, y):
    """
    Calculate grid-point partial correlations between x and y, controlling z.

    At each grid point:
      1. Select years with valid x (SWIDI), z (ENSO), and y (field) values.
      2. Regress x and y separately on an intercept and z.
      3. Correlate the two residual series to obtain the partial correlation.
      4. Calculate the partial regression slope of y on x, conditional on z.
      5. Estimate N_eff from the full weighted lagged-autocorrelation product
         of the residualized x and y series.

    With one control variable, the effective degrees of freedom are
    df = N_eff - 1 - 2 = N_eff - 3.
    """
    if not np.array_equal(y.year.values, x.year.values):
        raise ValueError('SWIDI years and response-window years are misaligned.')
    if not np.array_equal(y.year.values, z.year.values):
        raise ValueError('ENSO years and response-window years are misaligned.')

    yy = y.values.astype(float)
    xx = x.values.astype(float)
    zz = z.values.astype(float)

    nt, nlat, nlon = yy.shape
    yy = yy.reshape(nt, -1)
    x2 = np.broadcast_to(xx[:, None], yy.shape)
    z2 = np.broadcast_to(zz[:, None], yy.shape)

    valid = np.isfinite(yy) & np.isfinite(x2) & np.isfinite(z2)
    n = valid.sum(axis=0).astype(float)

    xsum = np.where(valid, x2, 0.0).sum(axis=0)
    ysum = np.where(valid, yy, 0.0).sum(axis=0)
    zsum = np.where(valid, z2, 0.0).sum(axis=0)

    mx = np.divide(xsum, n, out=np.full_like(xsum, np.nan), where=n > 0)
    my = np.divide(ysum, n, out=np.full_like(ysum, np.nan), where=n > 0)
    mz = np.divide(zsum, n, out=np.full_like(zsum, np.nan), where=n > 0)

    dx = np.where(valid, x2 - mx, 0.0)
    dy = np.where(valid, yy - my, 0.0)
    dz = np.where(valid, z2 - mz, 0.0)

    szz = (dz * dz).sum(axis=0)
    sxz = (dx * dz).sum(axis=0)
    syz = (dy * dz).sum(axis=0)

    with np.errstate(divide='ignore', invalid='ignore'):
        beta_xz = sxz / szz
        beta_yz = syz / szz

    # Residualize both variables against the same-year ENSO index.
    rx = np.where(valid, dx - beta_xz[None, :] * dz, np.nan)
    ry = np.where(valid, dy - beta_yz[None, :] * dz, np.nan)

    sxx = np.nansum(rx * rx, axis=0)
    syy = np.nansum(ry * ry, axis=0)
    sxy = np.nansum(rx * ry, axis=0)

    with np.errstate(divide='ignore', invalid='ignore'):
        partial_slope = sxy / sxx
        partial_r = sxy / np.sqrt(sxx * syy)

    def acf_at_lag(residual, lag):
        # Use pairs separated by exactly `lag` calendar years.
        pair_valid = (
            np.isfinite(residual[:-lag])
            & np.isfinite(residual[lag:])
        )
        n_pair = pair_valid.sum(axis=0)

        first = np.where(pair_valid, residual[:-lag], 0.0)
        second = np.where(pair_valid, residual[lag:], 0.0)

        mean_first = np.divide(
            first.sum(axis=0),
            n_pair,
            out=np.zeros(first.shape[1], dtype=float),
            where=n_pair > 0
        )
        mean_second = np.divide(
            second.sum(axis=0),
            n_pair,
            out=np.zeros(second.shape[1], dtype=float),
            where=n_pair > 0
        )

        first_centered = np.where(
            pair_valid, residual[:-lag] - mean_first, 0.0
        )
        second_centered = np.where(
            pair_valid, residual[lag:] - mean_second, 0.0
        )

        denominator = np.sqrt(
            (first_centered * first_centered).sum(axis=0)
            * (second_centered * second_centered).sum(axis=0)
        )
        with np.errstate(divide='ignore', invalid='ignore'):
            rho = (
                first_centered * second_centered
            ).sum(axis=0) / denominator

        return np.where(n_pair >= 3, rho, np.nan)

    weighted_sum = np.zeros(yy.shape[1], dtype=float)
    r1_x = np.full(yy.shape[1], np.nan)
    r1_y = np.full(yy.shape[1], np.nan)

    for lag_year in range(1, nt - 1):
        rho_x = acf_at_lag(rx, lag_year)
        rho_y = acf_at_lag(ry, lag_year)

        if lag_year == 1:
            r1_x, r1_y = rho_x, rho_y

        usable = np.isfinite(rho_x) & np.isfinite(rho_y)
        weight = 1.0 - lag_year / np.maximum(n, 1.0)
        weighted_sum += np.where(
            usable & (weight > 0),
            weight * np.nan_to_num(rho_x * rho_y),
            0.0
        )

    with np.errstate(divide='ignore', invalid='ignore'):
        inverse_neff = (1.0 + 2.0 * weighted_sum) / n
        neff = 1.0 / inverse_neff

    neff = np.where(
        (inverse_neff > 0) & np.isfinite(neff),
        np.minimum(neff, n),
        np.nan
    )

    # One control variable: df = N_eff - 1 - 2.
    df = neff - 3.0

    with np.errstate(divide='ignore', invalid='ignore'):
        clipped_r = np.clip(partial_r, -1.0 + 1e-12, 1.0 - 1e-12)
        t_stat = clipped_r * np.sqrt(df / (1.0 - clipped_r**2))
        p_value = 2.0 * student_t.sf(np.abs(t_stat), df=df)

    bad = (
        (n < MIN_VALID_YEARS)
        | (szz <= 0)
        | (sxx <= 0)
        | (syy <= 0)
        | ~np.isfinite(neff)
        | (neff <= 3.0)
        | ~np.isfinite(partial_r)
    )

    output = {
        'partial_slope': partial_slope,
        'partial_r': partial_r,
        'p': p_value,
        'neff': neff,
        'df': df,
        'n': n,
        'r1_swidi_residual': r1_x,
        'r1_field_residual': r1_y
    }

    coords = {'lat': y.lat, 'lon': y.lon}
    result = xr.Dataset({
        name: xr.DataArray(
            np.where(bad, np.nan, values).reshape(nlat, nlon),
            dims=('lat', 'lon'),
            coords=coords
        )
        for name, values in output.items()
    })

    result['partial_r'].attrs.update({
        'long_name': 'Partial correlation coefficient between SWIDI and field controlling for ENSO',
        'units': '1'
    })
    result['partial_slope'].attrs.update({
        'long_name': 'Partial regression slope of field on standardized SWIDI controlling for ENSO'
    })
    result['p'].attrs.update({
        'long_name': 'Two-sided pointwise p value based on effective degrees of freedom'
    })
    result.attrs.update({
        'control_variable': str(z.name),
        'number_of_control_variables': 1,
        'degrees_of_freedom': 'N_eff - 3',
        'partial_correlation_method': (
            'Residualize SWIDI and the response field separately against an '
            'intercept and the annual ENSO control index; correlate residuals.'
        ),
        'effective_sample_size_method': (
            'Full weighted sum of products of residual-series autocorrelations '
            'over calendar-year lags; N_eff capped at the number of valid triplets.'
        ),
        'multiple_testing': 'No spatial multiple-testing adjustment; p values are pointwise.'
    })
    return result


def radial_wind(u, v):
    """Project east/north winds on local outward radial bearing from fixed centre."""
    if not u.lat.equals(v.lat) or not u.lon.equals(v.lon):
        raise ValueError('U/V wind grids differ')
    lat = np.deg2rad(u.lat.values)[:, None]
    lon = np.deg2rad(u.lon.values)[None, :]
    lat0 = np.deg2rad(RADIAL_CENTER_LAT)
    lon0 = np.deg2rad(RADIAL_CENTER_LON)
    dl = (lon - lon0 + np.pi) % (2*np.pi) - np.pi
    # Local azimuth of great-circle path from centre toward each point.
    east = np.sin(dl) * np.cos(lat)
    north = np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(dl)
    norm = np.hypot(east, north)
    ue = np.divide(east, norm, out=np.full_like(east, np.nan), where=norm > 1e-12)
    vn = np.divide(north, norm, out=np.full_like(north, np.nan), where=norm > 1e-12)
    return u * xr.DataArray(ue, dims=['lat', 'lon'], coords={'lat': u.lat, 'lon': u.lon}) + \
           v * xr.DataArray(vn, dims=['lat', 'lon'], coords={'lat': v.lat, 'lon': v.lon})


def base_ax(ax, title):
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor='#e5e5e5', edgecolor='none', zorder=8)
    ax.coastlines(linewidth=0.55, zorder=9)
    ax.set_xticks(np.arange(30, 291, 60), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(-60, 31, 30), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(labelsize=8, direction='out')
    ax.set_title(title, loc='left', fontsize=10)


def stipple(ax, ds):
    mask = xr.where(ds.p < ALPHA, 1.0, np.nan)
    if bool(np.isfinite(mask.values).any()):
        ax.contourf(mask.lon, mask.lat, mask, levels=[0.5, 1.5],
                    colors='none', hatches=['..'], transform=ccrs.PlateCarree(), zorder=5)


def plot_four(regs, filename, levels, label, vector_regs=None):
    """Plot partial-correlation fields and, where applicable, adjusted wind vectors."""
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 6.6), dpi=FIG_DPI,
        subplot_kw={'projection': ccrs.PlateCarree(central_longitude=120)}
    )
    last = None
    letters = {
        'Fig4_radial_ENSO_adjusted': 'abcd',
        'FigS5_slp_ENSO_adjusted': 'bcde',
        'Fig4_sst_wind_ENSO_adjusted': 'efgh'
    }[filename]

    for i, (lag, ax) in enumerate(zip(LAGS, axes.flat)):
        ds = regs[lag]
        base_ax(ax, f'({letters[i]})  Lag {lag} months')

        # Shading always represents the dimensionless partial correlation.
        last = ax.contourf(
            ds.lon, ds.lat, ds.partial_r,
            levels=levels, cmap='RdBu_r', extend='both',
            transform=ccrs.PlateCarree(), zorder=1
        )
        stipple(ax, ds)

        if vector_regs is not None:
            ureg, vreg = vector_regs[lag]
            # Wind arrows show adjusted partial regression slopes (m s-1 per SD),
            # not the dimensionless partial correlation coefficients.
            uu = ureg.partial_slope.values.copy()
            vv = vreg.partial_slope.values.copy()

            if ONLY_SIGNIFICANT_VECTORS:
                good = (ureg.p.values < ALPHA) & (vreg.p.values < ALPHA)
                uu[~good] = np.nan
                vv[~good] = np.nan

            stride = QUIVER_STRIDE
            q = ax.quiver(
                ureg.lon.values[::stride],
                ureg.lat.values[::stride],
                uu[::stride, ::stride],
                vv[::stride, ::stride],
                transform=ccrs.PlateCarree(),
                color='black', width=0.002, scale=QUIVER_SCALE, zorder=6
            )
            ax.quiverkey(
                q, 0.78, 1.07, QUIVER_KEY,
                f'{QUIVER_KEY:g} m s$^{{-1}}$ / SWIDI SD',
                coordinates='axes', labelpos='E'
            )

    cb = fig.colorbar(
        last, ax=list(axes.flat), orientation='horizontal',
        fraction=0.045, pad=0.07, aspect=35
    )
    cb.set_label(label)

    path = OUTPUT_DIR / f'{filename}.pdf'
    fig.savefig(path, dpi=FIG_DPI, bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'), dpi=FIG_DPI, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', path)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    swidi = read_swidi()
    enso = read_enso()

    if not np.array_equal(swidi.year.values, enso.year.values):
        raise ValueError('SWIDI and ENSO reference-year coordinates do not match.')

    print(
        f'SWID reference window starts in month {SWID_ANCHOR_MONTH} '
        f'of each index year.'
    )
    print(
        f'ENSO control alignment: ENSO(Y + {ENSO_YEAR_OFFSET}) '
        f'with SWIDI reference year Y.'
    )
    print('Reading ERA5 wind and SLP; spatially subset to analysis domain...')

    u = monthly_anomaly_detrend(read_era5('u10'))
    v = monthly_anomaly_detrend(read_era5('v10'))
    slp = monthly_anomaly_detrend(read_era5('msl'))

    print('Reading ERSST monthly files...')
    sst = monthly_anomaly_detrend(read_ersst())

    print('Reading independent 925-hPa wind fields for radial wind...')
    u925 = monthly_anomaly_detrend(read_925_wind('u'))
    v925 = monthly_anomaly_detrend(read_925_wind('v'))
    radial = radial_wind(u925, v925)

    fields = {
        'radial': radial,
        'slp': slp,
        'sst': sst,
        'u10': u,
        'v10': v
    }
    results = {name: {} for name in fields}

    # Save the exact annual index pairing used in the partial-correlation analysis.
    alignment = pd.DataFrame({
        'swidi_reference_year': swidi.year.values,
        'enso_source_year': swidi.year.values + ENSO_YEAR_OFFSET,
        'swidi_standardized': swidi.values,
        'enso_control': enso.values
    })
    alignment.to_csv(
        OUTPUT_DIR / 'SWIDI_ENSO_year_alignment.csv',
        index=False
    )

    for lag in LAGS:
        print(f'Processing lag = {lag} months...')
        for name, field in fields.items():
            annual = annual_window(field, lag)
            result = partial_correlation_neff(swidi, enso, annual)

            units = {
                'radial': 'm s-1 (925 hPa)',
                'slp': 'hPa',
                'sst': 'deg C',
                'u10': 'm s-1',
                'v10': 'm s-1'
            }[name]

            result.attrs.update({
                'predictor': 'Linearly detrended and standardized annual SWIDI',
                'control_variable': (
                    f'Annual ENSO index from source year Y + {ENSO_YEAR_OFFSET}'
                ),
                'lag_months': int(lag),
                'reference_years': f'{START_YEAR}-{END_YEAR}',
                'response_window': (
                    f'{SWID_ANCHOR_MONTH:02d}(Y)+{lag} months through '
                    'the following 12 consecutive months'
                ),
                'response_units': units,
                'significance': (
                    f'Pointwise two-sided t tests; df=N_eff-3 for one control '
                    f'variable; stippling marks p < {ALPHA:g}.'
                ),
                'effective_sample_size': (
                    'Full weighted sum of products of residualized SWIDI and '
                    'response autocorrelations over calendar-year lags.'
                ),
                'multiple_testing': 'No spatial multiple-testing adjustment.',
                'radial_center': (
                    f'{RADIAL_CENTER_LON} E, {RADIAL_CENTER_LAT} '
                    'degrees latitude'
                ),
                'radial_wind_level_hPa': 925 if name == 'radial' else -1
            })

            output_file = (
                OUTPUT_DIR
                / f'SWIDI_{name}_lag{lag:02d}_partial_correlation_ENSO_adjusted.nc'
            )
            result.to_netcdf(output_file)
            results[name][lag] = result
            print(f'Saved: {output_file}')

    plot_four(
        results['radial'],
        'Fig4_radial_ENSO_adjusted',
        PARTIAL_CORR_LEVELS,
        'Partial correlation coefficient (r), controlling for ENSO'
    )
    plot_four(
        results['slp'],
        'FigS5_slp_ENSO_adjusted',
        PARTIAL_CORR_LEVELS,
        'Partial correlation coefficient (r), controlling for ENSO'
    )
    plot_four(
        results['sst'],
        'Fig4_sst_wind_ENSO_adjusted',
        PARTIAL_CORR_LEVELS,
        'Partial correlation coefficient (r), controlling for ENSO',
        vector_regs={
            lag: (results['u10'][lag], results['v10'][lag])
            for lag in LAGS
        }
    )

    print(
        'Finished. Partial-correlation maps, NetCDF statistics, and '
        'index-alignment table saved in:',
        OUTPUT_DIR
    )


if __name__ == '__main__':
    main()