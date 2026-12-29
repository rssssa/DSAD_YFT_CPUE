# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Reproducible DSAD-related SST composite analysis and SWID field-significance test.

Purpose
-------
Calculate the positive-minus-negative composite difference in monthly
ERSSTv5 sea-surface temperature (SST) anomalies for explicitly specified
DSAD event years. The SST averaging window is configurable and defaults
to April of the DSAD event year through March of the following year.

The script performs grid-cell-wise two-sided Welch tests and a two-sided,
equal-tail AR(1)-based Monte Carlo field test for the predefined
southwestern Indian Ocean (SWID) boxes.

Input data
----------
1. Monthly gridded ERSSTv5 SST files, with one NetCDF file per month.
   By default, files are expected in the project data directory and to
   follow the filename convention ersst.v5.YYYYMM.nc.
2. A CSV file containing the annual DSAD index and its year labels.
   The CSV column names and year-label offset are configurable below.

Suggested project layout
------------------------
project_directory/\n    DSAD_SST_composite_SWID_field_test_CEE.py\n    data/\n        ersstv5_monthly/\n            ersst.v5.YYYYMM.nc\n        indices/\n            annual_climate_indices.csv\n    output/

Analysis workflow
-----------------
1. Validate the explicitly specified positive and negative DSAD event years.
2. Read and validate the required monthly ERSSTv5 files.
3. Remove the monthly climatology and linearly detrend monthly SST anomalies
   at each grid cell.
4. Construct the configured lagged annual SST fields.
5. Calculate positive-event and negative-event means and their difference.
6. Apply two-sided Welch tests at each grid cell.
7. Evaluate SWID field significance using a two-sided, equal-tail Monte
   Carlo test of the expected-sign significant-cell count under Gaussian
   AR(1) surrogate indices.
8. Save the gridded results, Monte Carlo summaries, metadata, and figures.

Statistical notes
-----------------
The grid-cell Welch-test p values are unadjusted pointwise values.
The field-level Monte Carlo statistic is the count of cells with the
predefined expected sign and pointwise p value below ALPHA within the
specified SWID regions. Its two-sided p value is calculated as twice the
smaller of the empirical upper- and lower-tail probabilities, capped at
one. Thus, an unusually low count can also be statistically significant;
the direction of the departure is reported separately. The AR(1) surrogate
procedure and its settings are recorded in the output metadata.

Dependencies
------------
Python 3.9 or later; numpy, pandas, xarray, matplotlib, cartopy, scipy.

The SST preprocessing, event-year definitions, spatial domains, and
pointwise Welch tests are retained from the supplied analysis script.
The field-level Monte Carlo test is explicitly changed to a two-sided,
equal-tail test of departures in either direction.
"""

from pathlib import Path
import re
import tempfile
import warnings

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from scipy.stats import t as student_t, ttest_ind


# =============================================================================
# 0. Analysis settings and input configuration
# =============================================================================
START_YEAR, END_YEAR = 1969, 2020
LAG_START_MONTH = 4  # Apr(Y) through Mar(Y+1): +3 months relative to January.
WINDOW_LENGTH = 12
ALPHA = 0.05
# Explicit event years are required; no events are inferred automatically.
# Positive DSAD event years (explicitly specified).
POSITIVE_YEARS = [
    1985, 1989, 1993, 1994, 1996,
    1997, 1998, 1999, 2000, 2020
]

# Negative DSAD event years (explicitly specified).
NEGATIVE_YEARS = [
    1972, 1977, 1978, 1980, 2001,
    2002, 2005, 2010, 2014, 2015
]

# Resolve all project paths relative to this script, not the current
# working directory. This makes the code portable across computers.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / 'data'
SST_DIR = DATA_DIR / 'ersstv5_monthly'
DSAD_CSV = DATA_DIR / 'indices' / 'annual_climate_indices.csv'

SST_VARIABLE = 'sst'
SST_GLOB = 'ersst.v5.*.nc'
SST_MASK_MINUS_1P8 = True
OUTPUT_DIR = PROJECT_DIR / 'output' / 'DSAD_SST_SWID_lag3_MC'
OUTPUT_STEM = 'SST_SWID_lagged_composite'
FIGURE_DIR = None  # None uses OUTPUT_DIR / 'figures'.
PLOT_ONLY = False  # True redraws the saved composite and null counts.
MAP_EXTENT = (20, 85, -60, -10)
DATA_EXTENT = MAP_EXTENT
CENTRAL_LONGITUDE = 20
SST_LEVELS = np.linspace(-0.4, 0.4, 17)
MIN_VALID_MONTHS = WINDOW_LENGTH
FIG_DPI = 300
# Bounds are (west, east, south, north) in degrees east/north.
SWID_POLES = (
    ('south', (30, 60, -55, -40), +1),
    ('north', (46, 81, -30, -16), -1),
)

# The annual index CSV must contain one row per year and the two columns
# specified below. Values are aligned to the SST reference year using
# DSAD_CSV_YEAR_OFFSET; no index values are inferred from event labels.
DSAD_COLUMN = 'Dipole'
DSAD_YEAR_COLUMN = 'year'
# A value of 1 means that the CSV label Y+1 stores the DSAD index for year Y.
DSAD_CSV_YEAR_OFFSET = 1
CSV_ENCODING = 'gbk'
FIELD_ALPHA = 0.05
N_SIMULATIONS = 10000
MC_SEED = 20261026
MC_BATCH_SIZE = 250

plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10,
                     'axes.linewidth': 0.8, 'pdf.fonttype': 42,
                     'ps.fonttype': 42, 'axes.unicode_minus': False})


def validate_events():
    for group in (POSITIVE_YEARS, NEGATIVE_YEARS):
        values = np.asarray(group, dtype=float)
        if values.ndim != 1 or not np.all(np.isfinite(values)) or not np.all(values == np.round(values)):
            raise ValueError('Event years must be finite integers, without fractional years.')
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


def lagged_fields(da, start_month):
    if not 1 <= start_month <= 12 or WINDOW_LENGTH < 1:
        raise ValueError('Invalid lag start month or window length.')
    fields = []
    # Integer calendar-month positions support Gregorian and CF calendars
    # (including 360_day) without converting cftime objects to pandas dates.
    month_numbers = (da.time.dt.year.values.astype(int) * 12
                     + da.time.dt.month.values.astype(int) - 1)
    for year in range(START_YEAR, END_YEAR + 1):
        begin = year * 12 + start_month - 1
        expected = np.arange(begin, begin + WINDOW_LENGTH)
        positions = np.flatnonzero((month_numbers >= begin)
                                    & (month_numbers < begin + WINDOW_LENGTH))
        window = da.isel(time=positions)
        if not np.array_equal(month_numbers[positions], expected):
            raise ValueError(f'Window for DSAD year {year} is not complete: '
                             f'start month {start_month}, {WINDOW_LENGTH} months.')
        # Strict per-grid coverage prevents unequal month counts across event years.
        annual = window.mean('time', skipna=True).where(window.count('time') >= MIN_VALID_MONTHS)
        fields.append(annual.expand_dims(year=[year]))
    return xr.concat(fields, dim='year')


def calendar_month_index(time_coord):
    """Return monthly labels without converting cftime dates to pandas dates.

    Only year and month define the labels. In particular, a native 360_day
    February 30 is retained as a February record, with its native date and
    calendar left unchanged on the DataArray itself.
    """
    if time_coord.ndim not in (0, 1):
        raise ValueError('Monthly time coordinates must be scalar or one-dimensional.')
    years = np.atleast_1d(time_coord.dt.year.values)
    months = np.atleast_1d(time_coord.dt.month.values)
    if (not np.isfinite(years).all() or not np.isfinite(months).all()
            or np.any((months < 1) | (months > 12))):
        raise ValueError('Time coordinate contains missing or invalid year/month values.')
    return pd.PeriodIndex(
        [f'{int(year):04d}-{int(month):02d}' for year, month in zip(years, months)],
        freq='M',
    )


def required_input_months():
    """Use the previous climatology period extended through the last lagged month."""
    if START_YEAR > END_YEAR or not 1 <= LAG_START_MONTH <= 12 or WINDOW_LENGTH < 1:
        raise ValueError('Invalid analysis years, lag start month, or window length.')
    first = pd.Period(year=START_YEAR, month=1, freq='M')
    lag_last = (pd.Period(year=END_YEAR, month=LAG_START_MONTH, freq='M')
                + WINDOW_LENGTH - 1)
    last = max(pd.Period(year=END_YEAR, month=12, freq='M'), lag_last)
    return pd.period_range(first, last, freq='M')


def ensure_monthly(da):
    expected = required_input_months()
    actual = calendar_month_index(da.time)
    if not actual.equals(expected):
        raise ValueError(
            f'{da.name}: needs exactly one monthly record from '
            f'{expected[0]} to {expected[-1]}; check missing or duplicate months.'
        )
    return da


def subset_input_domain(da):
    west, east, south, north = DATA_EXTENT
    if not (0 <= west < east <= 360 and -90 <= south < north <= 90):
        raise ValueError('DATA_EXTENT must be (west, east, south, north), '
                         'with 0 <= west < east <= 360 and south < north.')
    out = da.sel(lon=slice(west, east), lat=slice(south, north))
    if out.sizes['lat'] == 0 or out.sizes['lon'] == 0:
        raise ValueError(f'{da.name}: DATA_EXTENT contains no input grid points.')
    return out


def read_ersst():
    """Read one ERSST file per actual required calendar month, in order."""
    path, var = Path(SST_DIR), SST_VARIABLE
    if not path.is_dir():
        raise FileNotFoundError(f'ERSST directory not found: {path}')
    files = sorted(path.glob(SST_GLOB))
    if not files:
        raise FileNotFoundError(f'No files matching {SST_GLOB!r} in {path}')
    monthly_files = {}
    for file in files:
        match = re.fullmatch(r'ersst\.v5\.(\d{6})\.nc', file.name)
        if match:
            key = match.group(1)
            if key in monthly_files:
                raise ValueError(f'Duplicate ERSST month {key}')
            monthly_files[key] = file

    arrays = []
    for month in required_input_months():
        key = month.strftime('%Y%m')
        if key not in monthly_files:
            raise FileNotFoundError(f'Missing ERSST file for {key} in {path}')
        with xr.open_dataset(monthly_files[key]) as ds:
            if var not in ds:
                raise KeyError(f'{var!r} not found in {monthly_files[key]}')
            raw = ds[var]
            # Validate any native time coordinate against the filename before
            # replacing it with a common month-start timestamp for concatenation.
            time_name = next((k for k in ('time', 'valid_time', 'date')
                              if k in raw.coords), None)
            if time_name is not None:
                file_months = calendar_month_index(raw[time_name])
                if len(file_months) != 1 or file_months[0] != month:
                    raise ValueError(f'ERSST filename/time mismatch: {monthly_files[key]}')
            raw = raw.squeeze(drop=True)
            lat_name = next((k for k in ('lat', 'latitude') if k in raw.coords), None)
            lon_name = next((k for k in ('lon', 'longitude') if k in raw.coords), None)
            if lat_name is None or lon_name is None:
                raise ValueError(f'Missing latitude/longitude in {monthly_files[key]}')
            renames = {old: new for old, new in ((lat_name, 'lat'), (lon_name, 'lon'))
                       if old != new}
            da = raw.rename(renames).transpose('lat', 'lon')
            da = da.assign_coords(lon=da.lon % 360).sortby('lon').sortby('lat')
            if np.unique(da.lon.values).size != da.sizes['lon']:
                raise ValueError(f'Duplicate longitude in {monthly_files[key]}')
            da = subset_input_domain(da).load()
            units = str(da.attrs.get('units', '')).lower().replace(' ', '')
            if units in ('k', 'kelvin'):
                da = da - 273.15
            elif units not in ('degc', 'deg_c', 'c', 'celsius', 'degree_c',
                               'degrees_c', 'degree_celsius', 'degrees_celsius'):
                raise ValueError(f'Unrecognized ERSST units {units!r} in {monthly_files[key]}')
            if SST_MASK_MINUS_1P8:
                da = da.where(~np.isclose(da, -1.8, rtol=0, atol=1e-6))
            da.attrs['units'] = 'degC'
            arrays.append(da.expand_dims(time=[month.to_timestamp()]))
    out = xr.concat(arrays, dim='time', join='exact')
    out.name = var
    out.attrs['units'] = 'degC'
    ensure_monthly(out)
    return out


def window_label(start_month, kind='lag'):
    """Derive filenames from the actual averaging window."""
    months = ('Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
              'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec')
    end_month = (start_month + WINDOW_LENGTH - 2) % 12
    return f'{kind}_{months[start_month - 1]}_{months[end_month]}'


def welch_statistics(positive_values, negative_values):
    """Same analytical two-sided Welch test as supplied, over the last axis."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        test = ttest_ind(positive_values, negative_values, axis=-1,
                         equal_var=False, nan_policy='omit', alternative='two-sided')
    return np.asarray(test.statistic, dtype=float), np.asarray(test.pvalue, dtype=float)


def composites(fields, positive, negative):
    """Positive-minus-negative means and independent-sample Welch p-values."""
    if set(fields.dims) != {'year', 'lat', 'lon'}:
        raise ValueError('Composite fields must have year, lat and lon dimensions.')
    fields = fields.transpose('year', 'lat', 'lon').where(np.isfinite(fields))
    if np.unique(fields.year.values).size != fields.sizes['year']:
        raise ValueError('Duplicate annual labels in composite fields.')
    a = fields.sel(year=positive)
    b = fields.sel(year=negative)
    positive_mean = a.mean('year', skipna=True)
    negative_mean = b.mean('year', skipna=True)
    n_positive, n_negative = a.count('year'), b.count('year')
    # The samples have different event years, so they must not share a
    # dimension called year inside apply_ufunc. Spatial alignment stays exact.
    t_statistic, p = xr.apply_ufunc(
        welch_statistics,
        a.rename({'year': 'positive_sample'}),
        b.rename({'year': 'negative_sample'}),
        input_core_dims=[['positive_sample'], ['negative_sample']],
        output_core_dims=[[], []], vectorize=False, join='exact',
        dask='parallelized', output_dtypes=[float, float],
        dask_gufunc_kwargs={'allow_rechunk': True})
    usable = (n_positive >= 2) & (n_negative >= 2)
    p, t_statistic = p.where(usable), t_statistic.where(usable)
    result = xr.Dataset({
        'difference': positive_mean - negative_mean,
        'p_value': p, 't_statistic': t_statistic,
        'positive_mean': positive_mean, 'negative_mean': negative_mean,
        'n_positive': n_positive, 'n_negative': n_negative,
        'Welch_significant': (p < ALPHA).astype('int8')})
    result.p_value.attrs.update({
        'long_name': 'unadjusted pointwise two-sided Welch t-test p-value',
        'equal_var': 'False', 'alternative': 'two-sided', 'nan_policy': 'omit'})
    result.t_statistic.attrs['sign_convention'] = 'positive events minus negative events'
    result.attrs['test_method'] = 'Welch_ttest'
    return result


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
    ax.set_title(title, loc='left', fontsize=11, pad=16)
    return fig, ax


def shade(ax, result, levels, label, cmap='RdBu_r', value_scale=1.0):
    # Scale the display only; saved physical values and Welch p stay unchanged.
    da = result['difference'] * value_scale
    cf = ax.contourf(da.lon, da.lat, da, levels=levels, cmap=cmap,
                     extend='both', transform=ccrs.PlateCarree(), zorder=1)
    # Scalar stippling: unadjusted pointwise two-sided Welch p < ALPHA.
    sig = xr.where(result['p_value'] < ALPHA, 1.0, np.nan)
    if bool(np.isfinite(sig.values).any()):
        ax.contourf(sig.lon, sig.lat, sig, levels=[0.5, 1.5], colors='none',
                    hatches=['..'], transform=ccrs.PlateCarree(), zorder=2)
    return cf, label


def figure_output_directory():
    """Resolve an absolute figure directory without moving cached statistics."""
    folder = Path(FIGURE_DIR) if FIGURE_DIR is not None else OUTPUT_DIR / 'figures'
    return folder.expanduser().resolve()


def save_figure_file(fig, filename, suffix):
    """Render to a new binary file; replace the requested name after closing.

    Passing a writable handle avoids Pillow reopening the PNG target with
    w+b. A fresh temporary name also avoids opening a stale target directly.
    If an existing target cannot be replaced, keep the complete new file
    under its unique name and report the actual saved path.
    """
    folder = figure_output_directory()
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f'{filename}.{suffix}'
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w+b', prefix=f'{filename}_',
                                         suffix=f'.{suffix}', dir=str(folder),
                                         delete=False) as stream:
            temporary = Path(stream.name)
            fig.savefig(stream, format=suffix, dpi=FIG_DPI, bbox_inches='tight')
        try:
            temporary.replace(target)
        except OSError as exc:
            # The completed uniquely named image is usable; do not delete it.
            print(f'Could not replace {target.name}: {exc}. '
                  f'The new figure was saved as {temporary.name}.')
            saved = temporary
            temporary = None
        else:
            saved = target
            temporary = None
    except OSError as exc:
        raise OSError(f'Could not save {suffix.upper()} in {folder!s}: {exc}. '
                      'Set FIGURE_DIR to an existing writable local folder.') from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print('Saved:', saved)
    return saved


def finish(fig, ax, shading, filename, p_field_two_sided):
    cf, label = shading
    cb = fig.colorbar(cf, ax=ax, orientation='vertical', shrink=0.88, pad=0.035)
    cb.set_label(label, fontsize=10)
    note = (f'Dots: pointwise two-sided Welch p < {ALPHA:g}. '
            f'Circles: expected-sign significant cells. '
            f'Two-sided field Monte Carlo p = {p_field_two_sided:.4f} '
            f'(either-tail departure in the cell count).')
    fig.text(0.5, 0.015, note, ha='center', va='top', fontsize=7)
    try:
        save_figure_file(fig, filename, 'pdf')
        save_figure_file(fig, filename, 'png')
    finally:
        plt.close(fig)


def read_dsad_index(years):
    table = pd.read_csv(DSAD_CSV, encoding=CSV_ENCODING)
    required = {DSAD_YEAR_COLUMN, DSAD_COLUMN}
    if not required.issubset(table.columns):
        raise ValueError(f'{DSAD_CSV}: missing columns {sorted(required - set(table.columns))}.')
    labels = pd.to_numeric(table[DSAD_YEAR_COLUMN], errors='raise').to_numpy(dtype=float)
    if not np.isfinite(labels).all() or not np.equal(labels, np.floor(labels)).all():
        raise ValueError(f'{DSAD_CSV}: expected finite integer year labels.')
    values = pd.to_numeric(table[DSAD_COLUMN], errors='coerce').to_numpy(dtype=float)
    index = pd.Series(values, index=labels.astype(int))
    if not index.index.is_unique:
        raise ValueError(f'{DSAD_CSV}: duplicate year labels.')
    expected_labels = years + DSAD_CSV_YEAR_OFFSET
    values = index.reindex(expected_labels).to_numpy(dtype=float)
    if not np.isfinite(values).all():
        bad_labels = expected_labels[~np.isfinite(values)]
        raise ValueError(f'{DSAD_CSV}: missing or invalid {DSAD_COLUMN} for CSV labels {bad_labels}.')
    return values


def swid_box_codes(lon, lat):
    codes = np.zeros((lat.size, lon.size), dtype=np.int8)
    for code, (name, bounds, _) in enumerate(SWID_POLES, 1):
        west, east, south, north = bounds
        mask = ((lat[:, None] >= south) & (lat[:, None] <= north)
                & (lon[None, :] >= west) & (lon[None, :] <= east))
        if not mask.any() or np.any(codes[mask]):
            raise ValueError(f'SWID box {name!r} is empty or overlaps another box.')
        codes[mask] = code
    return codes


def draw_ar1(rng, n_draws, n_years, phi):
    """Shared stationary Gaussian DSAD surrogates on the annual index axis."""
    samples = rng.standard_normal((n_draws, n_years))
    scale = np.sqrt(1.0 - phi**2)
    for year in range(1, n_years):
        samples[:, year] = phi * samples[:, year - 1] + scale * samples[:, year]
    return samples


def sample_moments(samples):
    """Compute per-draw, per-cell moments over finite event-year samples."""
    valid = np.isfinite(samples)
    counts = valid.sum(axis=1)
    mean = np.sum(np.where(valid, samples, 0.0), axis=1) / np.maximum(counts, 1)
    squared = np.where(valid, (samples - mean[:, None, :])**2, 0.0)
    variance = np.sum(squared, axis=1) / np.maximum(counts - 1, 1)
    return counts, mean, variance


def simulated_composites(annual, positive_indices, negative_indices):
    """Evaluate the same two-sided Welch test for each draw and SST cell."""
    n_pos, mean_pos, var_pos = sample_moments(annual[positive_indices])
    n_neg, mean_neg, var_neg = sample_moments(annual[negative_indices])
    delta = np.where((n_pos > 0) & (n_neg > 0), mean_pos - mean_neg, np.nan)
    v_pos = var_pos / np.maximum(n_pos, 1)
    v_neg = var_neg / np.maximum(n_neg, 1)
    variance = v_pos + v_neg
    with np.errstate(invalid='ignore', divide='ignore'):
        dof = variance**2 / (
            v_pos**2 / np.maximum(n_pos - 1, 1) + v_neg**2 / np.maximum(n_neg - 1, 1)
        )
        # SciPy's Welch convention when both group variances are zero.
        dof = np.where(variance == 0, 1.0, dof)
        p = 2.0 * student_t.sf(np.abs(delta / np.sqrt(variance)), df=dof)
    return delta, np.where((n_pos >= 2) & (n_neg >= 2), p, np.nan)


def count_cells(marked, codes):
    return np.column_stack(
        [marked.sum(axis=1)]
        + [marked[:, codes == code].sum(axis=1) for code in range(1, len(SWID_POLES) + 1)]
    )


def two_sided_mc_pvalues(null_counts, observed_counts):
    """Two-sided equal-tail Monte Carlo p-values for discrete count statistics.

    The +1 correction includes the observed statistic in the Monte Carlo
    reference distribution. Inclusive tails make the test conservative
    when the null distribution is discrete or contains ties.
    """
    n_simulations = null_counts.shape[0]
    upper_exceedances = np.sum(null_counts >= observed_counts, axis=0)
    lower_exceedances = np.sum(null_counts <= observed_counts, axis=0)

    p_upper = (upper_exceedances + 1.0) / (n_simulations + 1.0)
    p_lower = (lower_exceedances + 1.0) / (n_simulations + 1.0)
    p_two_sided = np.minimum(1.0, 2.0 * np.minimum(p_upper, p_lower))

    return (
        upper_exceedances,
        lower_exceedances,
        p_upper,
        p_lower,
        p_two_sided,
    )


def monte_carlo_field_test(annual, difference, p_value, box_codes, index, n_pos, n_neg,
                           n_simulations=N_SIMULATIONS, seed=MC_SEED, batch_size=MC_BATCH_SIZE):
    """Count matching-sign Welch-significant cells under observed and AR(1) event years."""
    n_years = annual.shape[0]
    if index.shape != (n_years,) or not np.isfinite(index).all():
        raise ValueError('DSAD index must contain one finite value per SST reference year.')
    if n_pos < 2 or n_neg < 2 or n_pos + n_neg > n_years:
        raise ValueError('Invalid positive and negative event sample sizes.')
    if n_simulations < 1 or batch_size < 1:
        raise ValueError('Monte Carlo simulation and batch sizes must be positive.')
    if np.std(index[:-1]) == 0 or np.std(index[1:]) == 0:
        raise ValueError('DSAD index has no variance over a lag-1 segment.')
    phi = float(np.corrcoef(index[:-1], index[1:])[0, 1])
    if not np.isfinite(phi) or not -1 < phi < 1:
        raise ValueError('Cannot fit a stationary AR(1) model to the DSAD index.')

    flat_annual = annual.reshape(n_years, -1)
    eligible = (box_codes.ravel() > 0) & (np.isfinite(flat_annual).sum(axis=0) >= 4)
    codes = box_codes.ravel()[eligible]
    for code, (name, _, _) in enumerate(SWID_POLES, 1):
        if not np.any(codes == code):
            raise ValueError(f'No SST cells with at least four valid years in the {name} box.')
    sst = flat_annual[:, eligible]
    signs = np.array([pole[2] for pole in SWID_POLES])[codes - 1]
    observed_p = p_value.ravel()[eligible]
    marked = (difference.ravel()[eligible] * signs > 0) & (observed_p < ALPHA)
    observed_counts = count_cells(marked[None, :], codes)[0]
    tested = count_cells(np.isfinite(observed_p)[None, :], codes)[0]
    if np.any(tested[1:] == 0):
        raise ValueError('Each SWID box needs at least one valid observed Welch test.')

    rng = np.random.default_rng(seed)
    null_counts = np.empty((n_simulations, len(observed_counts)), dtype=int)
    for first in range(0, n_simulations, batch_size):
        last = min(first + batch_size, n_simulations)
        ranks = np.argsort(draw_ar1(rng, last - first, n_years, phi), axis=1)
        # Each draw applies one common pair of event groups to the entire SST field.
        delta, p = simulated_composites(sst, ranks[:, -n_pos:], ranks[:, :n_neg])
        null_counts[first:last] = count_cells((delta * signs > 0) & (p < ALPHA), codes)
        if last % 2000 == 0 or last == n_simulations:
            print(f'Field Monte Carlo progress: {last}/{n_simulations}')

    (
        upper_exceedances,
        lower_exceedances,
        p_upper,
        p_lower,
        p_field_two_sided,
    ) = two_sided_mc_pvalues(null_counts, observed_counts)

    # Equal-tail two-sided critical limits for the null count distribution.
    sorted_null = np.sort(null_counts, axis=0)
    lower_rank = int(np.floor((FIELD_ALPHA / 2.0) * (n_simulations - 1)))
    upper_rank = int(np.ceil((1.0 - FIELD_ALPHA / 2.0) * (n_simulations - 1)))
    lower_rank = np.clip(lower_rank, 0, n_simulations - 1)
    upper_rank = np.clip(upper_rank, 0, n_simulations - 1)
    lower_critical_count = sorted_null[lower_rank]
    upper_critical_count = sorted_null[upper_rank]

    scopes = ['combined', *(name for name, _, _ in SWID_POLES)]
    departure_tail = np.where(
        p_upper < p_lower, 'upper',
        np.where(p_lower < p_upper, 'lower', 'balanced')
    )
    summary = pd.DataFrame({
        'scope': scopes,
        'observed_count': observed_counts,
        'usable_sst_cells': count_cells(np.ones_like(marked)[None, :], codes)[0],
        'observed_testable_cells': tested,
        'null_lower_critical_count': lower_critical_count,
        'null_upper_critical_count': upper_critical_count,
        'MC_upper_exceedances_with_ties': upper_exceedances,
        'MC_lower_exceedances_with_ties': lower_exceedances,
        'p_field_upper': p_upper,
        'p_field_lower': p_lower,
        'p_field_two_sided': p_field_two_sided,
        'field_departure_tail': departure_tail,
        'field_significant_two_sided': p_field_two_sided <= FIELD_ALPHA,
        'AR1_phi_DSAD': phi,
        'positive_event_count': n_pos,
        'negative_event_count': n_neg,
        'MC_simulations': n_simulations,
        'local_alpha': ALPHA,
        'field_alpha_two_sided': FIELD_ALPHA,
        'field_test': 'two-sided equal-tail Monte Carlo test',
    })
    observed_marks = np.zeros(box_codes.size, dtype=bool)
    observed_marks[eligible] = marked
    return summary, pd.DataFrame(null_counts, columns=scopes), observed_marks.reshape(box_codes.shape)


def analysis_metadata(pos, neg):
    return {
        'time_window': window_label(LAG_START_MONTH),
        'analysis_start_year': START_YEAR,
        'analysis_end_year': END_YEAR,
        'window_start_month': LAG_START_MONTH,
        'window_length_months': WINDOW_LENGTH,
        'min_valid_months_per_window': MIN_VALID_MONTHS,
        'sst_mask_minus_1p8': int(SST_MASK_MINUS_1P8),
        'positive_event_years': ','.join(map(str, sorted(pos))),
        'negative_event_years': ','.join(map(str, sorted(neg))),
        'data_extent': ','.join(map(str, DATA_EXTENT)),
        'SWID_boxes': repr(SWID_POLES),
        'local_alpha': ALPHA,
        'field_alpha_two_sided': FIELD_ALPHA,
        'field_test_method': (
            'Two-sided equal-tail Monte Carlo test: '
            'min(1, 2*min(p_upper, p_lower))'
        ),
        'MC_simulations': N_SIMULATIONS,
        'MC_seed': MC_SEED,
        'DSAD_CSV_YEAR_OFFSET': DSAD_CSV_YEAR_OFFSET,
        'DSAD_column': DSAD_COLUMN,
    }


def plot_results(result, summary, null_counts, filename):
    combined = summary.iloc[0]
    fig, ax = plot_base('(c) SSTA composite difference (April–March)')
    shading = shade(ax, result, SST_LEVELS, 'SST difference (°C)')
    for _, (west, east, south, north), _ in SWID_POLES:
        ax.add_patch(Rectangle((west, south), east - west, north - south,
                               fill=False, edgecolor='black', linewidth=1.2,
                               transform=ccrs.PlateCarree(), zorder=6))
    lon, lat = np.meshgrid(result.lon, result.lat)
    counted = result['counted_in_field'].values.astype(bool)
    ax.scatter(lon[counted], lat[counted], facecolors='none', edgecolors='black', s=15,
               linewidths=0.55, transform=ccrs.PlateCarree(), zorder=7)
    finish(fig, ax, shading, filename, combined['p_field_two_sided'])

    fig, ax = plt.subplots(figsize=(6.0, 4.0), dpi=FIG_DPI)
    ax.hist(
        null_counts['combined'], bins=40, density=True,
        color='0.7', edgecolor='white',
    )
    ax.axvline(combined['observed_count'], color='#B24A3A', label='Observed count')
    ax.axvline(combined['null_lower_critical_count'], color='0.25',
               linestyle='--', label=f'Lower {100 * FIELD_ALPHA / 2:g}th percentile')
    ax.axvline(combined['null_upper_critical_count'], color='0.25',
               linestyle=':', label=f'Upper {100 * (1 - FIELD_ALPHA / 2):g}th percentile')
    ax.set_xlabel('Significant cells with the expected sign in the two SWID boxes')
    ax.set_ylabel('Probability density')
    ax.set_title(
        f'SWID two-sided field test (p = {combined["p_field_two_sided"]:.4f}; '
        f'{combined["field_departure_tail"]}-tail departure)'
    )
    ax.legend(frameon=False)
    try:
        save_figure_file(fig, f'{filename}_null_distribution', 'pdf')
        save_figure_file(fig, f'{filename}_null_distribution', 'png')
    finally:
        plt.close(fig)


def main():
    pos, neg = validate_events()
    if not 0 < ALPHA < 1 or not 0 < FIELD_ALPHA < 1:
        raise ValueError('ALPHA and FIELD_ALPHA must be between zero and one.')
    if not 1 <= MIN_VALID_MONTHS <= WINDOW_LENGTH:
        raise ValueError('MIN_VALID_MONTHS must be between 1 and WINDOW_LENGTH.')
    months = required_input_months()
    label = window_label(LAG_START_MONTH)
    filename = OUTPUT_STEM
    composite_path = OUTPUT_DIR / f'SST_{label}_composite.nc'
    summary_path = OUTPUT_DIR / 'SWID_field_MC_summary.csv'
    null_path = OUTPUT_DIR / 'SWID_field_MC_null_counts.csv'
    metadata = analysis_metadata(pos, neg)

    if PLOT_ONLY:
        with xr.open_dataset(composite_path) as saved:
            if any(saved.attrs.get(key) != value for key, value in metadata.items()):
                raise ValueError('Saved composite settings differ. Recalculate with PLOT_ONLY=False.')
            result = saved.load()
        summary = pd.read_csv(summary_path)
        null_counts = pd.read_csv(null_path)
    else:
        print(f'Required ERSST input: {months[0]} through {months[-1]}.')
        years = np.arange(START_YEAR, END_YEAR + 1)
        index = read_dsad_index(years)
        fields = lagged_fields(monthly_anomalies(read_ersst()), start_month=LAG_START_MONTH)
        if not np.array_equal(fields.year.values, years):
            raise ValueError('SST reference years differ from DSAD reference years.')
        result = composites(fields, pos, neg)
        box_codes = swid_box_codes(result.lon.values, result.lat.values)
        summary, null_counts, counted = monte_carlo_field_test(
            fields.values, result.difference.values, result.p_value.values,
            box_codes, index, len(pos), len(neg),
            n_simulations=N_SIMULATIONS, seed=MC_SEED, batch_size=MC_BATCH_SIZE,
        )
        result['swid_box_code'] = (('lat', 'lon'), box_codes)
        result['swid_box_code'].attrs['codes'] = '0: outside, 1: south, 2: north'
        result['counted_in_field'] = (('lat', 'lon'), counted.astype(np.int8))
        result.attrs.update(metadata)
        result.attrs.update({
            'composite_definition': 'positive minus negative',
            'preprocessing': 'remove monthly climatology, detrend monthly anomalies, then average',
            'field_null': 'Gaussian AR(1) DSAD index with fixed-count upper and lower ranked event groups',
            'field_statistic': (
                'count of expected-sign cells with two-sided Welch p below local_alpha'
            ),
            'field_test': (
                'two-sided equal-tail Monte Carlo test using upper and lower '
                'null-distribution tails'
            ),
            **{f'field_p_two_sided_{row.scope}': float(row.p_field_two_sided) for row in summary.itertuples(index=False)},
        })
        for variable in ('difference', 'positive_mean', 'negative_mean'):
            result[variable].attrs['units'] = 'degC'
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        result.to_netcdf(composite_path)
        summary.to_csv(summary_path, index=False, encoding='utf-8-sig')
        null_counts.to_csv(null_path, index=False, encoding='utf-8-sig')

    print('\nSWID FIELD MONTE CARLO TEST')
    print(summary[[
        'scope', 'observed_count', 'usable_sst_cells',
        'null_lower_critical_count', 'null_upper_critical_count',
        'p_field_upper', 'p_field_lower', 'p_field_two_sided',
        'field_departure_tail'
    ]].to_string(index=False))
    print(f'Output directory: {OUTPUT_DIR}')
    plot_results(result, summary, null_counts, filename)


if __name__ == '__main__':
    main()
