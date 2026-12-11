# -*- coding: utf-8 -*-
"""
@author: zgj
"""
# =============================================================================
# DSAD-related ocean–atmosphere composite analysis (1969–2020)
#
# Input:
# Monthly SST, sea-level pressure (SLP), 10-m zonal and meridional
# winds, surface sensible heat flux, high cloud cover, downward
# longwave radiation, and 500- and 1000-hPa geopotential heights.
#
# Preprocessing:
# Monthly climatology removal -> grid-point linear detrending of
# monthly anomalies -> 12-month averaging for each DSAD event year.
#
# Composite analysis:
# Positive and negative DSAD event years are specified explicitly.
# Composite differences are calculated as positive minus negative
# DSAD event means for each atmospheric and oceanic variable.
#
# Time windows:
# Fig. 3b: contemporaneous January–December of DSAD year Y.
# Fig. 3c–f: lagged March(Y)–February(Y+1) 12-month means.
#
# Figure diagnostics:
# Fig. 3b: SST anomaly composite difference (shading).
# Fig. 3c: SST anomalies (shading), SLP anomalies (contours),
#          and 10-m wind anomalies (vectors).
# Fig. 3d: surface sensible heat flux anomalies (shading) and
#          500–1000-hPa atmospheric thickness anomalies (contours).
# Fig. 3e: high cloud cover anomalies (shading).
# Fig. 3f: downward longwave radiation anomalies (shading).
#
# Atmospheric thickness:
# Thickness = Z500 - Z1000, where Z500 and Z1000 are geopotential
# heights at 500 and 1000 hPa, respectively, calculated for the
# same March–February averaging window.
#
# Statistical significance:
# A two-sided Welch's t-test compares positive and negative DSAD
# event samples independently at each grid cell.
# Significant composite differences are indicated by stippling
# (p < 0.05; unadjusted for multiple testing).
# Wind vectors are displayed only where both wind components
# individually satisfy p < 0.05; this is not a joint vector test.
#
# Outputs:
# Fig. 3b–f composite maps (PDF and PNG).
# Annual-window anomaly fields and composite statistics (NetCDF).
#
# All composites use 12-month means, with complete monthly
# coverage required at each grid cell.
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
from scipy.stats import ttest_ind
# =============================================================================
# 0. USER SETTINGS
# =============================================================================
START_YEAR, END_YEAR = 1969, 2020
LAG_START_MONTH = 3
WINDOW_LENGTH = 12
ALPHA = 0.05
# Explicit event years are required; no events are inferred automatically.
POSITIVE_YEARS = []
NEGATIVE_YEARS = []

# Project directory (the directory containing this script)
PROJECT_DIR = Path(__file__).resolve().parent

# Root directory containing all input datasets
DATA_DIR = PROJECT_DIR / 'data'

# Input monthly ERSSTv5 sea surface temperature (SST) NetCDF files.
# Place the monthly files in the "sst" subdirectory.
SST_DIR = DATA_DIR / 'sst'

# Input ERA5 NetCDF file containing monthly mean sea-level pressure (msl)
# and 10-m zonal and meridional wind components (u10 and v10).
ERA5_WIND_SLP_FILE = DATA_DIR / 'era5' / 'wind_slp_data.nc'

# Input ERA5 NetCDF file containing monthly surface sensible heat flux (sshf).
ERA5_SHF_FILE = DATA_DIR / 'era5' / 'sensible_heat_flux_data.nc'

# Input ERA5 NetCDF file containing monthly high cloud cover (hcc).
ERA5_HCC_FILE = DATA_DIR / 'era5' / 'high_cloud_cover_data.nc'

# Input ERA5 NetCDF file containing monthly downward longwave radiation (strd).
ERA5_LWR_FILE = DATA_DIR / 'era5' / 'downward_longwave_radiation_data.nc'

# Input NetCDF file containing monthly geopotential height (hgt)
# at both 500 and 1000 hPa.
NCEP_HGT_FILE = DATA_DIR / 'ncep' / 'geopotential_height_data.nc'

# Map each analysis variable to its input file and NetCDF variable name.
INPUTS = {
    'SST': (SST_DIR, 'sst'),
    'SLP': (ERA5_WIND_SLP_FILE, 'msl'),
    'U10': (ERA5_WIND_SLP_FILE, 'u10'),
    'V10': (ERA5_WIND_SLP_FILE, 'v10'),
    'SHF': (ERA5_SHF_FILE, 'sshf'),
    'HCC': (ERA5_HCC_FILE, 'hcc'),
    'LWR': (ERA5_LWR_FILE, 'strd'),
    'HGT500': (NCEP_HGT_FILE, 'hgt'),
    'HGT1000': (NCEP_HGT_FILE, 'hgt'),
}
SST_DIR = INPUTS['SST'][0]
SST_GLOB = 'ersst.v5.*.nc'
SST_MASK_MINUS_1P8 = True  # Same explicit ice-mask setting as code 1.

# Directory for generated figures, statistics, and NetCDF outputs.
OUTPUT_DIR = PROJECT_DIR / 'output' / 'DSAD_composite1'
MAP_EXTENT = (20, 85, -60, -10)  # Example domain; freely editable
CENTRAL_LONGITUDE = 20
SST_LEVELS = np.arange(-0.8, 0.81, 0.1)  # K; anomaly differences equal deg C
SLP_LEVELS = np.array([-4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4])  # hPa
WIND_STRIDE = 5  # quiver thinning on the native wind grid
WIND_SCALE = 15  # quiver scale; adjust after inspecting actual data
QUIVER_REFERENCE = 1.0  # m/s
PLOT_ONLY_SIGNIFICANT_WIND = True  # both components require p < ALPHA
MIN_VALID_MONTHS = WINDOW_LENGTH  # require complete monthly window at each cell
FIG_DPI = 300
# Units and ERA5 monthly accumulation handling must match actual files.
# For ERA5 monthly-mean accumulated fluxes (J m-2 per day), divide by 86400.
# If files already contain W m-2, use 'W_m2'. If monthly totals, use 'monthly_total_J_m2'.
SHF_INPUT_UNIT = 'J_m2_per_day'  # CHECK metadata before running
LWR_INPUT_UNIT = 'J_m2_per_day'  # CHECK metadata before running
# ERA5 sensible heat flux convention is positive downward; flip if plotting upward flux.
SHF_UPWARD_POSITIVE = False
# Only wind components separately significant at p<0.05 are drawn when True.
# This is NOT a joint vector significance test.
PLOT_ONLY_SIGNIFICANT_WIND = True
SHF_LEVELS = np.arange(-12, 12.1, 2)
THICKNESS_LEVELS = np.array([-60,-40,-20,-10,10,20,40,60])
HCC_LEVELS = np.arange(-0.12, 0.121, 0.02)
LWR_LEVELS = np.arange(-12, 12.1, 2)
# Map extent is an example; change for final paper figures.
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10,
                     'axes.linewidth': 0.8, 'pdf.fonttype': 42,
                     'ps.fonttype': 42, 'axes.unicode_minus': False})

def validate_events():
    pos = np.asarray(POSITIVE_YEARS, dtype=int)
    neg = np.asarray(NEGATIVE_YEARS, dtype=int)
    if len(pos) < 2 or len(neg) < 2:
        raise ValueError('Set at least two verified positive and two negative DSAD event years.')
    if len(np.unique(pos)) != len(pos) or len(np.unique(neg)) != len(neg):
        raise ValueError('Duplicate event years detected.')
    if np.intersect1d(pos, neg).size:
        raise ValueError('Positive and negative event years overlap.')
    allowed = np.arange(START_YEAR, END_YEAR + 1)
    if not np.isin(np.r_[pos, neg], allowed).all():
        raise ValueError('Event years must be inside START_YEAR..END_YEAR.')
    return pos, neg

def standardize(da):
    renames = {}
    for target, candidates in {'time': ('time', 'valid_time', 'date'),
                               'lat': ('lat', 'latitude'),
                               'lon': ('lon', 'longitude')}.items():
        found = next((k for k in candidates if k in da.coords), None)
        if found is None:
            raise ValueError(f'Missing {target} coordinate in {da.name}.')
        if found != target:
            renames[found] = target
    da = da.rename(renames)
    for dim in list(da.dims):
        if dim not in ('time', 'lat', 'lon'):
            if da.sizes[dim] != 1:
                raise ValueError(f'Unexpected non-singleton dimension {dim} in {da.name}.')
            da = da.isel({dim: 0}, drop=True)
    da = da.transpose('time', 'lat', 'lon')
    da = da.assign_coords(lon=np.mod(da.lon, 360)).sortby('lon').sortby('lat')
    if np.unique(da.lon.values).size != da.sizes['lon']:
        raise ValueError('Duplicate longitudes; inspect the input grid.')
    if np.unique(da.time.values).size != da.sizes['time']:
        raise ValueError('Duplicate timestamps detected.')
    months = da.time.dt.year.values.astype(int) * 12 + da.time.dt.month.values.astype(int)
    if np.unique(months).size != months.size:
        raise ValueError('More than one record per calendar month; monthly means are required.')
    if not np.all(np.diff(months) == 1):
        raise ValueError('Missing calendar months or unsorted time coordinate.')
    return da

def detrend_series(y):
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    result = np.full_like(y, np.nan)
    if ok.sum() < 3:
        return result
    x = np.arange(y.size, dtype=float)
    p = np.polyfit(x[ok], y[ok], 1)
    result[ok] = y[ok] - np.polyval(p, x[ok])
    return result

def monthly_anomalies(da):
    da = da.groupby('time.month') - da.groupby('time.month').mean('time', skipna=True)
    return xr.apply_ufunc(detrend_series, da, input_core_dims=[['time']],
                          output_core_dims=[['time']], vectorize=True,
                          dask='parallelized', output_dtypes=[float],
                          dask_gufunc_kwargs={'allow_rechunk': True}).transpose('time', 'lat', 'lon')

def lagged_fields(da, start_month=LAG_START_MONTH):
    if not 1 <= start_month <= 12 or WINDOW_LENGTH < 1:
        raise ValueError('Invalid lag start month or window length.')
    fields = []
    for year in range(START_YEAR, END_YEAR + 1):
        begin = pd.Period(year=year, month=start_month, freq='M')
        expected = pd.period_range(begin, periods=WINDOW_LENGTH, freq='M')
        end = expected[-1]
        window = da.sel(time=slice(f'{begin.year}-{begin.month:02d}-01',
                                   f'{end.year}-{end.month:02d}-28'))
        actual = pd.PeriodIndex(pd.to_datetime(window.time.values), freq='M')
        if not actual.equals(expected):
            raise ValueError(f'Window for DSAD year {year} is not complete: {begin}..{end}.')
        # Strict per-grid coverage prevents unequal month counts across event years.
        annual = window.mean('time', skipna=True).where(window.count('time') >= MIN_VALID_MONTHS)
        fields.append(annual.expand_dims(year=[year]))
    return xr.concat(fields, dim='year')

def composites(fields, positive, negative):
    a = fields.sel(year=positive)
    b = fields.sel(year=negative)
    difference = a.mean('year', skipna=True) - b.mean('year', skipna=True)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        p = xr.apply_ufunc(lambda x, y: ttest_ind(x, y, axis=-1, equal_var=False,
                                                   nan_policy='omit').pvalue,
                           a, b, input_core_dims=[['year'], ['year']],
                           output_core_dims=[[]], vectorize=True,
                           dask='parallelized', output_dtypes=[float],
                           dask_gufunc_kwargs={'allow_rechunk': True})
    return xr.Dataset({'difference': difference, 'p_value': p,
                       'positive_mean': a.mean('year', skipna=True),
                       'negative_mean': b.mean('year', skipna=True)})

def read_variable(name):
    path, var = INPUTS[name]
    if not path.is_file():
        raise FileNotFoundError(f'{name}: {path}')
    with xr.open_dataset(path) as ds:
        if var not in ds:
            raise KeyError(f'{var} not found in {path}; available: {list(ds.data_vars)}')
        da = ds[var]
        # Explicitly select pressure level before standardization.
        if name in ('HGT500', 'HGT1000'):
            lev = next((k for k in ('level', 'pressure_level', 'plev', 'isobaricInhPa')
                        if k in da.coords), None)
            if lev is None:
                raise ValueError(f'{name}: pressure-level coordinate missing.')
            target = 500 if name == 'HGT500' else 1000
            lev_values = np.asarray(da[lev].values, dtype=float)
            target_value = target * 100 if np.nanmax(lev_values) > 2000 else target
            if not np.any(np.isclose(lev_values, target_value)):
                raise ValueError(f'{name}: level {target} hPa not available.')
            da = da.sel({lev: target_value})
        da = standardize(da).load()
        units = str(da.attrs.get('units', '')).lower().replace(' ', '')
    if name == 'SLP':
        if units in ('pa', 'pascal', 'pascals'):
            da = da / 100.0
        elif units not in ('hpa', 'millibar', 'mbar'):
            raise ValueError(f'Unrecognized SLP units: {units!r}; expected Pa or hPa.')
        da.attrs['units'] = 'hPa'
    if name == 'SST':
        if units not in ('k', 'kelvin', 'degc', 'celsius', 'degree_celsius', 'degrees_celsius'):
            raise ValueError(f'Unrecognized SST units: {units!r}; inspect input file.')
        # No offset conversion needed for anomaly differences (1 K = 1 deg C).
    if name in ('U10', 'V10') and units not in ('ms**-1', 'ms-1', 'm/s', 'm.s-1'):
        raise ValueError(f'Unrecognized {name} units: {units!r}; expected m/s.')
    if name in ('HGT500', 'HGT1000'):
        if units in ('m', 'gpm', 'meter', 'metre', 'meters', 'metres'):
            pass
        elif units in ('m**2s**-2', 'm2s-2', 'm^2s^-2', 'm2/s2'):
            da = da / 9.80665
        else:
            raise ValueError(f'{name}: unrecognized height/geopotential units {units!r}.')
        da.attrs['units'] = 'm'
    if name == 'HCC' and units not in ('1', 'fraction', '', '0-1', '%', 'percent'):
        raise ValueError(f'HCC: check units {units!r}.')
    if name == 'HCC' and units in ('%', 'percent'):
        da = da / 100.0
    if name in ('SHF', 'LWR'):
        mode = SHF_INPUT_UNIT if name == 'SHF' else LWR_INPUT_UNIT
        if mode == 'J_m2_per_day':
            da = da / 86400.0
        elif mode == 'monthly_total_J_m2':
            # Calendar month totals to mean W m-2; uses actual month lengths.
            seconds = da.time.dt.days_in_month * 86400.0
            da = da / seconds
        elif mode != 'W_m2':
            raise ValueError(f'{name}: unsupported input-unit mode {mode}.')
        if name == 'SHF' and SHF_UPWARD_POSITIVE:
            da = -da
        da.attrs['units'] = 'W m-2'
    return da

def plot_base(title):
    fig = plt.figure(figsize=(9.0, 5.7), dpi=FIG_DPI)
    ax = fig.add_subplot(111, projection=ccrs.PlateCarree(central_longitude=CENTRAL_LONGITUDE))
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7, zorder=8)
    ax.add_feature(cfeature.LAND, edgecolor='black', facecolor='dimgray', zorder=9)
    west, east, south, north = MAP_EXTENT
    ax.set_xticks(np.arange(west, east + 1, 15), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(south, north + 1, 10), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(direction='out', labelsize=10)
    ax.set_title(title, fontsize=11, pad=16)
    return fig, ax

def shade(ax, result, levels, label, cmap='RdBu_r'):
    da = result['difference']
    cf = ax.contourf(da.lon, da.lat, da, levels=levels, cmap=cmap,
                     extend='both', transform=ccrs.PlateCarree(), zorder=1)
    # p<0.05 hatched grid cells, unadjusted Welch test.
    sig = xr.where(result['p_value'] < ALPHA, 1.0, np.nan)
    if bool(np.isfinite(sig.values).any()):
        ax.contourf(sig.lon, sig.lat, sig, levels=[0.5, 1.5], colors='none',
                    hatches=['..'], transform=ccrs.PlateCarree(), zorder=2)
    return cf, label

def contours(ax, result, levels, color='0.3'):
    da = result['difference']
    cs = ax.contour(da.lon, da.lat, da, levels=levels, colors=color,
                    linewidths=0.85, transform=ccrs.PlateCarree(), zorder=4)
    ax.clabel(cs, fmt='%g', inline=True, fontsize=7, colors='black')

def finish(fig, ax, shading, filename):
    cf, label = shading
    cb = fig.colorbar(cf, ax=ax, orientation='vertical', shrink=0.88, pad=0.035)
    cb.set_label(label, fontsize=10)
    fig.savefig(OUTPUT_DIR / f'{filename}.pdf', dpi=FIG_DPI, bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / f'{filename}.png', dpi=FIG_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {filename}.pdf / .png')

def plot_figures(lag, contemporary):
    # Fig3b: no lag, January--December of the DSAD event year.
    fig, ax = plot_base('(b) SSTA composite difference (no lag)')
    sh = shade(ax, contemporary, SST_LEVELS, 'SST difference (°C)')
    finish(fig, ax, sh, 'Fig3b')

    # Fig3c: lagged SST (shading), SLP (contours), U10/V10 (vectors).
    fig, ax = plot_base('(c) SST, SLP and 10-m wind (lagged)')
    sh = shade(ax, lag['SST'], SST_LEVELS, 'SST difference (°C)')
    contours(ax, lag['SLP'], SLP_LEVELS)
    u, v = lag['U10'], lag['V10']
    if not (u.lat.equals(v.lat) and u.lon.equals(v.lon)):
        raise ValueError('U10 and V10 must have matching grids.')
    uu, vv = u['difference'].values.copy(), v['difference'].values.copy()
    if PLOT_ONLY_SIGNIFICANT_WIND:
        good = (u['p_value'].values < ALPHA) & (v['p_value'].values < ALPHA)
        uu[~good], vv[~good] = np.nan, np.nan
    q = ax.quiver(u.lon.values[::WIND_STRIDE], u.lat.values[::WIND_STRIDE],
                  uu[::WIND_STRIDE, ::WIND_STRIDE], vv[::WIND_STRIDE, ::WIND_STRIDE],
                  transform=ccrs.PlateCarree(), color='black', width=0.003,
                  headwidth=4, headlength=5, scale=WIND_SCALE, zorder=6)
    ax.quiverkey(q, 0.80, 1.04, QUIVER_REFERENCE,
                 f'{QUIVER_REFERENCE:g} m/s', labelpos='E', coordinates='axes')
    finish(fig, ax, sh, 'Fig3c')

    # Fig3d: SHF shading, 500-1000 hPa thickness contours.
    fig, ax = plot_base('(d) Sensible heat flux and atmospheric thickness (lagged)')
    sh = shade(ax, lag['SHF'], SHF_LEVELS, 'Sensible heat flux difference (W m$^{-2}$)')
    contours(ax, lag['THICKNESS'], THICKNESS_LEVELS)
    finish(fig, ax, sh, 'Fig3d')

    # Fig3e: high cloud cover.
    fig, ax = plot_base('(e) High cloud cover (lagged)')
    sh = shade(ax, lag['HCC'], HCC_LEVELS, 'High cloud cover difference (fraction)')
    finish(fig, ax, sh, 'Fig3e')

    # Fig3f: downward longwave radiation.
    fig, ax = plot_base('(f) Downward longwave radiation (lagged)')
    sh = shade(ax, lag['LWR'], LWR_LEVELS, 'Downward longwave radiation difference (W m$^{-2}$)')
    finish(fig, ax, sh, 'Fig3f')

def save_result(name, fields, result, window_label, pos, neg):
    result.attrs.update({
        'variable': name, 'time_window': window_label,
        'positive_event_years': ','.join(map(str, pos)),
        'negative_event_years': ','.join(map(str, neg)),
        'composite_definition': 'positive minus negative',
        'test': 'two-sided Welch t test; unadjusted gridpoint p values',
        'preprocessing': 'remove monthly climatology, then detrend monthly anomalies',
        'min_valid_months_per_window': MIN_VALID_MONTHS,
    })
    fields.to_netcdf(OUTPUT_DIR / f'{name}_{window_label}_fields.nc')
    result.to_netcdf(OUTPUT_DIR / f'{name}_{window_label}_composite.nc')

def main():
    pos, neg = validate_events()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    lag = {}
    for name in ('SST', 'SLP', 'U10', 'V10', 'SHF', 'HCC', 'LWR', 'HGT500', 'HGT1000'):
        print(f'Processing {name}...')
        monthly = monthly_anomalies(read_variable(name))
        fields = lagged_fields(monthly, start_month=LAG_START_MONTH)
        result = composites(fields, pos, neg)
        save_result(name, fields, result, 'lag_Mar_Feb', pos, neg)
        lag[name] = result
        if name == 'SST':
            # Same monthly anomalies; only the averaging window differs.
            ssta_fields = lagged_fields(monthly, start_month=1)
            contemporary = composites(ssta_fields, pos, neg)
            save_result('SSTA', ssta_fields, contemporary, 'no_lag_Jan_Dec', pos, neg)

    # Thickness anomaly = hgt500 anomaly - hgt1000 anomaly for each
    # corresponding March--February 12-month window (units: m or gpm).
    h500 = xr.open_dataarray(OUTPUT_DIR / 'HGT500_lag_Mar_Feb_fields.nc')
    h1000 = xr.open_dataarray(OUTPUT_DIR / 'HGT1000_lag_Mar_Feb_fields.nc')
    # Strict exact-grid alignment: no implicit interpolation or coordinate intersection.
    if not (h500.lat.equals(h1000.lat) and h500.lon.equals(h1000.lon)
            and h500.year.equals(h1000.year)):
        raise ValueError('HGT500 and HGT1000 grids/years differ; regrid explicitly before thickness.')
    thickness_fields = h500 - h1000
    thickness_fields.name = 'thickness_anomaly'
    thickness = composites(thickness_fields, pos, neg)
    save_result('THICKNESS', thickness_fields, thickness, 'lag_Mar_Feb', pos, neg)
    lag['THICKNESS'] = thickness
    h500.close()
    h1000.close()
    plot_figures(lag, contemporary)
    print('Finished: Fig3b, Fig3c, Fig3d, Fig3e, Fig3f.')

if __name__ == '__main__':
    main()