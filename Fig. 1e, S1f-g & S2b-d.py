# -*- coding: utf-8 -*-
"""
@author: zgj
"""
# =============================================================================
# DSAD-related tropical Pacific YFT CPUE composite analysis (1970–2021)
#
# Input: monthly YFT CPUE (fish per 1,000 hooks) on a 5° x 5° grid,
#        140°E–85°W and 20°S–20°N, for 1970–2021.
#
# Processing:
# Monthly CPUE -> annual mean CPUE -> positive/negative DSAD event selection
# -> event-group mean fields -> positive-minus-negative composite difference.
#
# Significance:
# Two-sided Welch independent-samples t-test at each grid cell, comparing
# positive and negative DSAD event samples (p < 0.10 for stippling).
# The test does not correct for spatial multiple comparisons or temporal
# dependence among selected event years.
#
# Outputs:
# (a) Positive-minus-negative composite difference (PDF).
# (b) Positive-event composite mean (PDF).
# (c) Negative-event composite mean (PDF).
# Composite differences and p values are also exported as NetCDF.
#
# NOTE: Annual mean CPUE values are used; no climatological anomaly or
# detrending is applied. Enter the confirmed DSAD event years below.
# =============================================================================

from pathlib import Path
import warnings
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl import ticker
from scipy.stats import ttest_ind

# =============================================================================
# 0. USER SETTINGS
# =============================================================================
# Project directory (the directory containing this script)
PROJECT_DIR = Path(__file__).resolve().parent

# Input NPY files containing monthly YFT CPUE data.
# Expected dimensions: year, month, latitude, longitude.
# Replace the generic filenames with the corresponding input filenames.
DATA_DIR = PROJECT_DIR / 'data'
INPUT_FILES = {
    'original': DATA_DIR / 'original_data.npy',
    'interpolated': DATA_DIR / 'interpolated_data.npy',
}

# Select the CPUE dataset to analyse: 'original' or 'interpolated'.
# The default is 'interpolated' to preserve the previous workflow.
DATA_TYPE = 'interpolated'

if DATA_TYPE not in INPUT_FILES:
    raise ValueError("DATA_TYPE must be either 'original' or 'interpolated'.")

INPUT_NPY = INPUT_FILES[DATA_TYPE]

# Directory for generated output files.
# The selected data type is included in each output filename to avoid overwriting
# results when the analysis is run separately for the two datasets.
OUTPUT_DIR = PROJECT_DIR / 'output'
OUTPUT_DIFF = OUTPUT_DIR / f'composite_difference_{DATA_TYPE}.pdf'
OUTPUT_POS = OUTPUT_DIR / f'composite_positive_{DATA_TYPE}.pdf'
OUTPUT_NEG = OUTPUT_DIR / f'composite_negative_{DATA_TYPE}.pdf'
OUTPUT_NETCDF = OUTPUT_DIR / f'DSAD_YFT_CPUE_composites_{DATA_TYPE}_1970_2021.nc'
SAVE_FIGURE = True
SAVE_NETCDF = True

START_YEAR, END_YEAR = 1970, 2021
TARGET_LON = np.arange(140, 280, 5)  # 140E–275E, 28 points
TARGET_LAT = np.arange(-20, 25, 5)   # 20S–20N, 9 points

# Fill in confirmed DSAD event years; years refer to CPUE years in this script.
# If your DSAD index is dated t-1 and CPUE is dated t, shift the DSAD event
# years by +1 explicitly BEFORE entering them here.
POSITIVE_YEARS = []
NEGATIVE_YEARS = []

ALPHA = 0.10
FIGURE_DPI = 300
FIGURE_SIZE = (9, 5.5)
DIFF_LEVELS = np.arange(-1.0, 1.21, 0.2)
MEAN_LEVELS = np.arange(0.0, 8.1, 0.5)  # edit to suit actual CPUE range

plt.rcParams.update({
    'font.family': 'Times New Roman',
    'font.size': 10,
    'axes.linewidth': 0.8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.unicode_minus': False,
})

# =============================================================================
# 1. Validate event years and read monthly CPUE
# =============================================================================
def validate_event_years(event_years, name, available_years):
    values = np.asarray(event_years)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError(f'{name} must contain at least two event years.')
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer))
           for v in event_years):
        raise ValueError(f'{name} must contain integer years.')
    years = values.astype(int)
    if len(np.unique(years)) != len(years):
        raise ValueError(f'{name} contains duplicate years: {years.tolist()}')
    invalid = np.setdiff1d(years, available_years)
    if invalid.size:
        raise ValueError(f'{name} contains years outside the CPUE record: {invalid.tolist()}')
    return years


def read_annual_cpue():
    if not INPUT_NPY.is_file():
        raise FileNotFoundError(f'CPUE input not found: {INPUT_NPY}')
    monthly = np.load(INPUT_NPY, allow_pickle=False)
    expected = (END_YEAR - START_YEAR + 1, 12,
                len(TARGET_LAT), len(TARGET_LON))
    if monthly.shape != expected:
        raise ValueError(f'Input shape {monthly.shape}, expected {expected}.')
    monthly = np.asarray(monthly, dtype=float)
    # Only finite CPUE values are used. Preserve valid zero catches.
    monthly[~np.isfinite(monthly)] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        annual = np.nanmean(monthly, axis=1)
    return annual

# =============================================================================
# 2. Composite means and grid-point Welch significance
# =============================================================================
def calculate_composites(annual, years, positive_years, negative_years):
    positive = annual[np.isin(years, positive_years)]
    negative = annual[np.isin(years, negative_years)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        composite_positive = np.nanmean(positive, axis=0)
        composite_negative = np.nanmean(negative, axis=0)
        # Two-sided Welch t-test: positive versus negative events.
        _, p_value = ttest_ind(
            positive, negative, axis=0, equal_var=False,
            nan_policy='omit', alternative='two-sided'
        )
    difference = composite_positive - composite_negative
    n_positive = np.isfinite(positive).sum(axis=0)
    n_negative = np.isfinite(negative).sum(axis=0)
    # Both groups must have >= 2 valid observations at each grid point.
    sufficient = (n_positive >= 2) & (n_negative >= 2)
    p_value = np.where(sufficient, p_value, np.nan)
    significance = np.isfinite(p_value) & (p_value < ALPHA)
    return composite_positive, composite_negative, difference, p_value, significance, n_positive, n_negative

# =============================================================================
# 3. Plot helper
# =============================================================================
def plot_composite(field, title, output_path, levels, colorbar_label,
                   sig_mask=None, cmap='RdBu_r'):
    lon2d, lat2d = np.meshgrid(TARGET_LON, TARGET_LAT)
    fig = plt.figure(figsize=FIGURE_SIZE, dpi=FIGURE_DPI)
    ax = fig.add_subplot(1, 1, 1,
                         projection=ccrs.PlateCarree(central_longitude=175))
    ax.set_extent([140, 275, -20, 20], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, zorder=3, linewidth=0.7)
    ax.add_feature(cfeature.LAND, edgecolor='black',
                   facecolor='dimgray', zorder=4, linewidth=0.5)
    ax.set_xticks(np.arange(140, 276, 30), crs=ccrs.PlateCarree())
    ax.set_yticks(np.arange(-20, 21, 10), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(ticker.LongitudeFormatter())
    ax.yaxis.set_major_formatter(ticker.LatitudeFormatter())
    ax.tick_params(labelsize=10, direction='out')

    filled = ax.contourf(lon2d, lat2d, field, levels=levels,
                         extend='both', transform=ccrs.PlateCarree(),
                         cmap=cmap, zorder=1)
    if sig_mask is not None and np.any(sig_mask):
        # Use a masked array so that hatching is restricted to p < ALPHA.
        hatched = np.ma.masked_where(~sig_mask, np.ones(sig_mask.shape))
        ax.contourf(lon2d, lat2d, hatched, levels=[0.5, 1.5],
                    hatches=['..'], colors='none',
                    transform=ccrs.PlateCarree(), zorder=2)

    ax.set_title(title, fontsize=11, pad=8)
    cbar = fig.colorbar(filled, ax=ax, orientation='vertical',
                        shrink=0.8, pad=0.04)
    cbar.set_label(colorbar_label, fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    fig.tight_layout()
    if SAVE_FIGURE:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, format='pdf', dpi=FIGURE_DPI,
                    bbox_inches='tight')
        print(f'Figure saved: {output_path}')
    plt.close(fig)

# =============================================================================
# 4. Main analysis
# =============================================================================
def main():
    years = np.arange(START_YEAR, END_YEAR + 1)
    positive_years = validate_event_years(POSITIVE_YEARS, 'POSITIVE_YEARS', years)
    negative_years = validate_event_years(NEGATIVE_YEARS, 'NEGATIVE_YEARS', years)
    overlap = np.intersect1d(positive_years, negative_years)
    if overlap.size:
        raise ValueError(f'Positive and negative events overlap: {overlap.tolist()}')

    annual = read_annual_cpue()
    (comp_pos, comp_neg, comp_diff, p_diff, sig_diff,
     n_pos, n_neg) = calculate_composites(
         annual, years, positive_years, negative_years
     )
    print(f'Positive event years ({len(positive_years)}): {positive_years.tolist()}')
    print(f'Negative event years ({len(negative_years)}): {negative_years.tolist()}')
    print(f'Grid cells with Welch p < {ALPHA}: {int(sig_diff.sum())}')

    units = 'fish per 1,000 hooks'
    if SAVE_NETCDF:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        ds = xr.Dataset(
            data_vars={
                'positive_composite': (('lat', 'lon'), comp_pos),
                'negative_composite': (('lat', 'lon'), comp_neg),
                'composite_difference': (('lat', 'lon'), comp_diff),
                'welch_p_value': (('lat', 'lon'), p_diff),
                'positive_sample_count': (('lat', 'lon'), n_pos.astype('int32')),
                'negative_sample_count': (('lat', 'lon'), n_neg.astype('int32')),
            },
            coords={'lat': TARGET_LAT, 'lon': TARGET_LON},
            attrs={
                'description': 'YFT CPUE composite analysis by DSAD event years',
                'analysis_years': f'{START_YEAR}-{END_YEAR}',
                'positive_event_years': ','.join(map(str, positive_years)),
                'negative_event_years': ','.join(map(str, negative_years)),
                'significance_test': 'two-sided Welch independent-samples t-test',
                'alpha': ALPHA,
                'preprocessing': 'Monthly-to-annual mean; no anomaly or detrending',
                'event_alignment': 'Event years correspond directly to CPUE years',
            },
        )
        for variable in ['positive_composite', 'negative_composite', 'composite_difference']:
            ds[variable].attrs['units'] = units
        ds.to_netcdf(OUTPUT_NETCDF)
        print(f'Composite data saved: {OUTPUT_NETCDF}')

    plot_composite(comp_diff, '(a) Composite difference (positive - negative)',
                   OUTPUT_DIFF, DIFF_LEVELS,
                   f'YFT CPUE difference ({units})', sig_mask=sig_diff)
    plot_composite(comp_pos, '(b) Strong positive DSAD composite',
                   OUTPUT_POS, MEAN_LEVELS, f'YFT CPUE ({units})')
    plot_composite(comp_neg, '(c) Strong negative DSAD composite',
                   OUTPUT_NEG, MEAN_LEVELS, f'YFT CPUE ({units})')


if __name__ == '__main__':
    main()
