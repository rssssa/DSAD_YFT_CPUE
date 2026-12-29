# -*- coding: utf-8 -*-
"""
@author: zgj
"""
# =============================================================================
# SWIDI–atmospheric/oceanic lagged regression (0, 3, 6, 9 months)
#
# Temporal convention:
# DSAD is indexed by year Y (1969–2020). A three-month displacement
# places the SWID reference window at April(Y)–March(Y+1).
# Response windows are shifted 0, 3, 6, or 9 months from that anchor.
# A 12-month response window is used at each lag, not a single month.
# All windows and index years are explicitly checked before regression.
#
# Monthly preprocessing: remove calendar-month climatology and detrend
# each grid-point monthly anomaly series. SWIDI is detrended and
# standardized; slopes are expressed per one SWIDI standard deviation.
# Significance: grid-point two-sided t tests with df = N_eff - 2.
# N_eff uses the full weighted sum of products of predictor and response
# autocorrelations over calendar-year lags. Stippling marks p < 0.05.
# Pointwise p values are not adjusted for multiple comparisons.
#
# Outputs: Fig. 4a–d 925-hPa radial wind, Fig. S5b–e SLP, Fig. 4e–h SST/10-m wind;
# grid-point slopes, correlations, p values and N_eff as NetCDF.
# =============================================================================
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from scipy.stats import t as student_t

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

# Directory for generated regression fields (NetCDF) and figures (PDF/PNG).
OUTPUT_DIR = PROJECT_DIR / 'output' / 'SWIDI_lagged_regression'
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
SST_LEVELS = np.arange(-0.4, 0.401, 0.04)   # deg C / SWIDI SD
SLP_LEVELS = np.arange(-2.4, 2.401, 0.2)   # hPa / SWIDI SD
RADIAL_LEVELS = np.arange(-0.8, 0.801, 0.08)  # m s-1 / SWIDI SD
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


def read_swidi():
    df = pd.read_csv(SWIDI_CSV, encoding=CSV_ENCODING)
    if SWIDI_COLUMN not in df:
        raise KeyError(f'Missing SWIDI column {SWIDI_COLUMN}')
    years = np.arange(START_YEAR, END_YEAR + 1)
    if SWIDI_YEAR_COLUMN is None:
        if len(df) != len(years):
            raise ValueError('No year column: row count must match analysis years')
        values = pd.to_numeric(df[SWIDI_COLUMN], errors='coerce').to_numpy(float)
    else:
        if SWIDI_YEAR_COLUMN not in df:
            raise KeyError(f'Year column {SWIDI_YEAR_COLUMN!r} missing; change setting')
        if df[SWIDI_YEAR_COLUMN].duplicated().any():
            raise ValueError('Duplicate SWIDI years')
        index = df.set_index(SWIDI_YEAR_COLUMN)
        if not np.isin(years, index.index).all():
            raise ValueError('SWIDI years incomplete')
        values = pd.to_numeric(index.loc[years, SWIDI_COLUMN], errors='coerce').to_numpy(float)
    good = np.isfinite(values)
    if good.sum() < MIN_VALID_YEARS:
        raise ValueError('Too few valid SWIDI years')
    # Detrend predictor to match detrended responses, then standardize.
    detrended = np.full_like(values, np.nan)
    detrended[good] = values[good] - np.polyval(np.polyfit(years[good], values[good], 1), years[good])
    sd = np.std(detrended[good], ddof=1)
    if sd <= 0:
        raise ValueError('SWIDI has zero variance')
    return xr.DataArray((detrended - np.nanmean(detrended)) / sd,
                        dims=['year'], coords={'year': years}, name='SWIDI_standardized')


def regression_neff(x, y):
    """Grid-point OLS and full-lag weighted-autocorrelation effective sample size."""
    # The year coordinate is shared; lat/lon are response-only dimensions.
    if not np.array_equal(y.year.values, x.year.values):
        raise ValueError('SWIDI years and response-window years are misaligned')
    # Arrays (year, grid) for efficient vectorization, no Python grid loops.
    yy = y.values.astype(float)
    xx = x.values.astype(float)
    nt, nlat, nlon = yy.shape
    yy = yy.reshape(nt, -1)
    x2 = np.broadcast_to(xx[:, None], yy.shape)
    valid = np.isfinite(yy) & np.isfinite(x2)
    n = valid.sum(axis=0)
    xsum = np.where(valid, x2, 0).sum(axis=0)
    ysum = np.where(valid, yy, 0).sum(axis=0)
    mx = np.divide(xsum, n, out=np.full_like(xsum, np.nan), where=n > 0)
    my = np.divide(ysum, n, out=np.full_like(ysum, np.nan), where=n > 0)
    dx = np.where(valid, x2 - mx, 0)
    dy = np.where(valid, yy - my, 0)
    sxx = (dx * dx).sum(axis=0)
    syy = (dy * dy).sum(axis=0)
    sxy = (dx * dy).sum(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        slope = sxy / sxx
        r = sxy / np.sqrt(sxx * syy)
    def acf_at_lag(z, lag):
        # Correlation between values separated by exactly `lag` calendar years.
        pairs = valid[:-lag] & valid[lag:]
        n_pair = pairs.sum(axis=0)
        aa = np.where(pairs, z[:-lag], 0.0)
        bb = np.where(pairs, z[lag:], 0.0)
        ma = np.divide(aa.sum(axis=0), n_pair, out=np.zeros(aa.shape[1]), where=n_pair > 0)
        mb = np.divide(bb.sum(axis=0), n_pair, out=np.zeros(bb.shape[1]), where=n_pair > 0)
        aa = np.where(pairs, z[:-lag] - ma, 0.0)
        bb = np.where(pairs, z[lag:] - mb, 0.0)
        with np.errstate(divide='ignore', invalid='ignore'):
            rho = (aa * bb).sum(axis=0) / np.sqrt((aa * aa).sum(axis=0) * (bb * bb).sum(axis=0))
        return np.where(n_pair >= 3, rho, np.nan)

    weighted_sum = np.zeros(yy.shape[1], dtype=float)
    r1x = np.full(yy.shape[1], np.nan)
    r1y = np.full(yy.shape[1], np.nan)
    for lag_year in range(1, nt - 1):
        rho_x = acf_at_lag(x2, lag_year)
        rho_y = acf_at_lag(yy, lag_year)
        if lag_year == 1:
            r1x, r1y = rho_x, rho_y
        usable = np.isfinite(rho_x) & np.isfinite(rho_y)
        # Formula used in the earlier DSAD spatial-correlation analysis.
        weight = 1.0 - lag_year / np.maximum(n, 1)
        weighted_sum += np.where(usable & (weight > 0),
                                 weight * np.nan_to_num(rho_x * rho_y), 0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        inverse_neff = (1.0 + 2.0 * weighted_sum) / n
        neff = 1.0 / inverse_neff
    neff = np.where((inverse_neff > 0) & np.isfinite(neff),
                    np.minimum(neff, n), np.nan)
    df = neff - 2
    with np.errstate(divide='ignore', invalid='ignore'):
        tstat = r * np.sqrt(df / (1 - r*r))
    p = 2.0 * student_t.sf(np.abs(tstat), df=df)
    bad = (n < MIN_VALID_YEARS) | (sxx <= 0) | (syy <= 0) | ~np.isfinite(neff) | (neff <= 2)
    data = {'slope': slope, 'r': r, 'p': p, 'neff': neff,
            'n': n.astype(float), 'r1_index': r1x, 'r1_field': r1y}
    coords = {'lat': y.lat, 'lon': y.lon}
    return xr.Dataset({name: xr.DataArray(np.where(bad, np.nan, values).reshape(nlat, nlon),
                                    dims=('lat', 'lon'), coords=coords)
                       for name, values in data.items()})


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
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6), dpi=FIG_DPI,
                             subplot_kw={'projection': ccrs.PlateCarree(central_longitude=120)})
    last = None
    letters = {'Fig4_radial': 'abcd', 'FigS5_slp': 'bcde', 'Fig4_sst_wind': 'efgh'}[filename]
    for i, (lag, ax) in enumerate(zip(LAGS, axes.flat)):
        ds = regs[lag]
        base_ax(ax, f'({letters[i]})  Lag {lag} months')
        last = ax.contourf(ds.lon, ds.lat, ds.slope, levels=levels,
                           cmap='RdBu_r', extend='both', transform=ccrs.PlateCarree(), zorder=1)
        stipple(ax, ds)
        if vector_regs is not None:
            ureg, vreg = vector_regs[lag]
            # Native wind grid; no fabricated coordinate arrays.
            uu, vv = ureg.slope.values.copy(), vreg.slope.values.copy()
            if ONLY_SIGNIFICANT_VECTORS:
                good = (ureg.p.values < ALPHA) & (vreg.p.values < ALPHA)
                uu[~good] = np.nan
                vv[~good] = np.nan
            stride = QUIVER_STRIDE
            q = ax.quiver(ureg.lon.values[::stride], ureg.lat.values[::stride],
                          uu[::stride, ::stride], vv[::stride, ::stride],
                          transform=ccrs.PlateCarree(), color='black', width=0.002,
                          scale=QUIVER_SCALE, zorder=6)
            ax.quiverkey(q, 0.78, 1.07, QUIVER_KEY,
                         f'{QUIVER_KEY:g} m s$^{{-1}}$ / SD', coordinates='axes', labelpos='E')
    cb = fig.colorbar(last, ax=list(axes.flat), orientation='horizontal',
                      fraction=0.045, pad=0.07, aspect=35)
    cb.set_label(label)
    path = OUTPUT_DIR / f'{filename}.pdf'
    fig.savefig(path, dpi=FIG_DPI, bbox_inches='tight')
    fig.savefig(path.with_suffix('.png'), dpi=FIG_DPI, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', path)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    index = read_swidi()
    print(f'SWID reference window starts in month {SWID_ANCHOR_MONTH} of each index year.')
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
    fields = {'radial': radial, 'slp': slp, 'sst': sst, 'u10': u, 'v10': v}
    results = {name: {} for name in fields}
    for lag in LAGS:
        print(f'Lag {lag} months')
        for name, field in fields.items():
            annual = annual_window(field, lag)
            reg = regression_neff(index, annual)
            reg.attrs.update({'predictor': 'detrended standardized annual SWIDI',
                              'lag_months': lag,
                              'response_window': f'{SWID_ANCHOR_MONTH:02d}(Y)+{lag} through next 12 months',
                              'units': {'radial': 'm s-1 (925 hPa)', 'slp': 'hPa',
                                        'sst': 'deg C', 'u10': 'm s-1', 'v10': 'm s-1'}[name],
                              'significance': (
                                  'Pointwise two-sided t tests with df=N_eff-2; '
                                  'N_eff estimated from weighted lagged autocorrelations; '
                                  f'stippling marks p < {ALPHA:g}'
                              ),
                              'radial_center': f'{RADIAL_CENTER_LON} E, {RADIAL_CENTER_LAT} N',
                              'radial_wind_level_hPa': 925 if name == 'radial' else -1})
            reg.to_netcdf(OUTPUT_DIR / f'SWIDI_{name}_lag{lag:02d}_regression.nc')
            results[name][lag] = reg
    plot_four(results['radial'], 'Fig4_radial', RADIAL_LEVELS,
              '925-hPa radial wind regression (m s$^{-1}$ per SWIDI SD)')
    plot_four(results['slp'], 'FigS5_slp', SLP_LEVELS,
              'SLP regression (hPa per SWIDI SD)')
    plot_four(results['sst'], 'Fig4_sst_wind', SST_LEVELS,
              'SST regression ($^\\circ$C per SWIDI SD)',
              vector_regs={lag: (results['u10'][lag], results['v10'][lag]) for lag in LAGS})
    print('Finished. All regression fields and maps saved in:', OUTPUT_DIR)


if __name__ == '__main__':
    main()
