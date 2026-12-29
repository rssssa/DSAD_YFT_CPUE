# -*- coding: utf-8 -*-
"""
@author: zgj
"""
# =============================================================================
# Tropical Pacific YFT CPUE preprocessing (1970–2021).
# Aggregate catch and effort by year, month and cell for each data source.
# Apply source-specific 3-sigma screening, align coordinates and merge grids.
# Fill monthly gaps on the merged Pacific grid before cropping the study area.
# Detrend each tropical cell's monthly series, then average by year and region.
# =============================================================================
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import convolve
# =============================================================================
# 1. User settings
# =============================================================================
# Project directory (the directory containing this script)
PROJECT_DIR = Path(__file__).resolve().parent

# Input CSV file: eastern Pacific YFT catch and effort data (IATTC)
EPO_CSV = PROJECT_DIR / "input_data_1.csv"

# Input CSV file: western and central Pacific YFT catch and effort data (WCPFC)
WCPO_CSV = PROJECT_DIR / "input_data_2.csv"

# Directory for generated output files
OUTPUT_DIR = PROJECT_DIR / "outputs"
START_YEAR, END_YEAR = 1970, 2021
OUTLIER_SIGMA = 3.0

YEARS = np.arange(START_YEAR, END_YEAR + 1)
MONTHS = np.arange(1, 13)
WCPO_LON_LABELS = [
    "105E", "110E", "115E", "120E", "125E", "130E", "135E",
    "140E", "145E", "150E", "155E", "160E", "165E", "170E",
    "175E", "180W", "175W", "170W", "165W", "160W", "155W",
    "150W", "145W", "140W", "135W",
]
WCPO_LAT_LABELS = [
    "55S", "50S", "45S", "40S", "35S", "30S", "25S", "20S",
    "15S", "10S", "05S", "00N", "05N", "10N", "15N", "20N",
    "25N", "30N", "35N", "40N",
]
EPO_LON = np.arange(-150, -70, 5)  # 16 points
EPO_LAT = np.arange(-50, 50, 5)   # 20 points
PACIFIC_LON = np.arange(105, 290, 5)  # 37 points
PACIFIC_LAT = np.arange(-55, 50, 5)   # 21 points
TARGET_LON = np.arange(140, 280, 5)
TARGET_LAT = np.arange(-20, 25, 5)

# =============================================================================
# 2. QUALITY CONTROL AND GRID MAPPING
# =============================================================================
def require_columns(df, columns, source):
    missing = sorted(set(columns).difference(df.columns))
    if missing:
        raise ValueError(f"{source}: missing columns {missing}")


def three_sigma_filter(df, column="YFTCPUE", sigma=OUTLIER_SIGMA):
    """Apply the original pooled mean +/- sigma*SD rule, retaining true zeros.

    Mean and sample SD are still computed from all finite cell CPUE values.
    An observed zero is explicitly retained even if outside the interval.
    Rejected nonzero observations become missing on subsequent reindexing.
    """
    x = pd.to_numeric(df[column], errors="coerce")
    finite = np.isfinite(x)
    mean = x.loc[finite].mean()
    std = x.loc[finite].std()
    if not np.isfinite(std) or std == 0:
        return df.loc[finite].copy()
    keep = finite & (x.eq(0) | ((x - mean).abs() <= sigma * std))
    return df.loc[keep].copy()


def aggregate_valid_records(df, keys, catch_col, effort_col,
                            hooks_per_effort_unit, source):
    """Exclude invalid records, aggregate counts/effort, then calculate CPUE.

    The catch-versus-effort check compares FISH COUNTS with actual hooks;
    it does not compare the derived CPUE rate with a hook count.
    """
    catch = df[catch_col]
    effort = df[effort_col]
    valid = (
        np.isfinite(catch)
        & np.isfinite(effort)
        & catch.ge(0)
        & effort.gt(0)
        & catch.le(effort * hooks_per_effort_unit)
    )
    print(f"{source} record QC: {len(df):,} -> {int(valid.sum()):,}")
    grouped = (
        df.loc[valid]
        .groupby(keys, as_index=False)[[catch_col, effort_col]]
        .sum()
    )
    grouped["YFTCPUE"] = (
        grouped[catch_col]
        / (grouped[effort_col] * hooks_per_effort_unit)
        * 1000.0
    )
    return grouped


def records_to_grid(df, year_col, month_col, lat_col, lon_col,
                    lat_labels, lon_labels):
    """Keep observed zeros; reindex missing year-month-cells to NaN."""
    keys = [year_col, month_col, lat_col, lon_col]
    index = pd.MultiIndex.from_product(
        [YEARS, MONTHS, lat_labels, lon_labels], names=keys,
    )
    indexed = df.set_index(keys)["YFTCPUE"]
    if not indexed.index.is_unique:
        raise ValueError("Duplicate year-month-cell records after aggregation")
    return indexed.reindex(index).to_numpy(dtype=float).reshape(
        len(YEARS), 12, len(lat_labels), len(lon_labels)
    )


def print_coverage(label, arr):
    print(
        f"{label}: shape={arr.shape}, valid={np.isfinite(arr).sum():,}, "
        f"missing={np.isnan(arr).sum():,}, zero={np.count_nonzero(arr == 0):,}"
    )


# =============================================================================
# 3. EPO
# =============================================================================
def process_epo():
    epo = pd.read_csv(EPO_CSV)
    columns = ["Year", "Month", "LatC5", "LonC5", "YFTn", "Hooks"]
    require_columns(epo, columns, "EPO")
    epo = epo[columns].copy()
    for col in columns:
        epo[col] = pd.to_numeric(epo[col], errors="coerce")
    epo = epo.loc[
        epo["Year"].isin(YEARS)
        & epo["Month"].isin(MONTHS)
        & np.isfinite(epo["LatC5"])
        & np.isfinite(epo["LonC5"])
    ].copy()

    epo = aggregate_valid_records(
        epo, ["Year", "Month", "LatC5", "LonC5"],
        "YFTn", "Hooks", 1.0, "EPO",
    )
    before = len(epo)
    epo = three_sigma_filter(epo)
    print(f"EPO 3-sigma filter: {before:,} -> {len(epo):,} cells")

    # Relabel the SAME 5-degree cells, using the documented coordinate meaning.
    # Example: center (-147.5, 2.5) -> southwest corner (-150, 0).
    # CPUE values are not interpolated, averaged, or reassigned to neighbors.
    for center_col, corner_col, labels in [
        ("LonC5", "lon_sw", EPO_LON),
        ("LatC5", "lat_sw", EPO_LAT),
    ]:
        corner = epo[center_col].to_numpy(dtype=float) - 2.5
        # Rounding below only removes floating-point noise AFTER validating
        # the exact center-to-corner conversion; it is not nearest gridding.
        on_grid = np.isclose(
            corner / 5.0, np.round(corner / 5.0), rtol=0, atol=1e-8
        )
        if not np.all(on_grid):
            bad = epo.loc[~on_grid, center_col].drop_duplicates().tolist()
            raise ValueError(
                f"EPO {center_col} is inconsistent with 5-degree cell "
                f"centers (corner + 2.5 degrees): {bad[:10]}"
            )
        epo[corner_col] = (np.round(corner / 5.0) * 5.0).astype(int)
        outside = ~epo[corner_col].isin(labels)
        if outside.any():
            bad = epo.loc[outside, center_col].drop_duplicates().tolist()
            raise ValueError(
                f"EPO {center_col} lies outside the configured EPO grid "
                f"after relabeling: {bad[:10]}. Check EPO_LAT/EPO_LON."
            )

    # Fixed target axes also retain completely absent source rows/columns as
    # NaN. A valid zero is preserved; no nearest-neighbor stage is performed.
    grid = records_to_grid(
        epo, "Year", "Month", "lat_sw", "lon_sw", EPO_LAT, EPO_LON,
    )
    print_coverage("EPO after center-to-southwest relabeling", grid)
    return grid

# =============================================================================
# 4. WCPO data
# =============================================================================
def process_wcpo():
    wcpo = pd.read_csv(WCPO_CSV)
    keys = ["yy", "mm", "lat_short", "lon_short"]
    require_columns(wcpo, [*keys, "yft_n", "hhooks"], "WCPO")
    for column in ("yy", "mm", "yft_n", "hhooks"):
        wcpo[column] = pd.to_numeric(wcpo[column], errors="coerce")
    wcpo = wcpo.loc[
        wcpo["yy"].isin(YEARS) & wcpo["mm"].isin(MONTHS)
    ].copy()

    # Each hhooks unit represents 100 hooks. Check catch against actual hooks
    # before summing records and converting the cell CPUE to fish per 1000 hooks.
    wcpo = aggregate_valid_records(
        wcpo, keys, "yft_n", "hhooks", 100.0, "WCPO",
    )
    before = len(wcpo)
    wcpo = three_sigma_filter(wcpo)
    print(f"WCPO 3-sigma filter: {before:,} -> {len(wcpo):,} cells")
    grid = records_to_grid(wcpo, "yy", "mm", "lat_short", "lon_short",
                           WCPO_LAT_LABELS, WCPO_LON_LABELS)
    print_coverage("WCPO observed grid", grid)
    return grid

# =============================================================================
# 5. MERGE ON THE ORIGINAL PACIFIC GRID
# =============================================================================
def merge_pacific(epo, wcpo):
    # WCPO covers -55 to 40 latitude; append the 45-degree row.
    wcpo_extended = np.full((len(YEARS), 12, 21, 25), np.nan)
    wcpo_extended[:, :, :20, :] = wcpo
    # EPO covers -50 to 45 latitude; prepend the -55-degree row.
    epo_extended = np.full((len(YEARS), 12, 21, 16), np.nan)
    epo_extended[:, :, 1:, :] = epo
    # WCPO 105--205E (21 columns); EPO 210--285E (16 columns).
    merged = np.concatenate(
        [wcpo_extended[:, :, :, :21], epo_extended], axis=-1
    )
    expected = (len(YEARS), 12, len(PACIFIC_LAT), len(PACIFIC_LON))
    if merged.shape != expected:
        raise ValueError(f"Merged shape {merged.shape}, expected {expected}")
    print_coverage("Merged Pacific CPUE", merged)
    return merged


# =============================================================================
# 6. ITERATIVE MONTHLY GAP FILLING
# =============================================================================
def interpolate_3d_iterative(data, max_iter=50):
    """Fill NaNs from the previous iteration's 3 x 3 x 3 neighbourhood."""
    # Combine year and month so December and January are adjacent.
    nlat, nlon = data.shape[-2:]
    filled = np.array(data, dtype=float, copy=True).reshape(-1, nlat, nlon)
    kernel = np.ones((3, 3, 3), dtype=np.int16)
    kernel[1, 1, 1] = 0

    for iteration in range(1, max_iter + 1):
        missing = np.isnan(filled)
        if not missing.any():
            break
        valid = ~missing
        # Zero padding excludes neighbours outside the domain and time record.
        counts = convolve(valid.astype(np.int16), kernel, mode="constant", cval=0)
        to_fill = missing & (counts > 0)
        if not to_fill.any():
            break
        totals = convolve(
            np.where(valid, filled, 0.0), kernel, mode="constant", cval=0
        )
        filled[to_fill] = totals[to_fill] / counts[to_fill]
        print(f"Iteration {iteration}: filled {int(to_fill.sum()):,} cells")

    return filled.reshape(data.shape)


# =============================================================================
# 7. MONTHLY DETRENDING
# =============================================================================
def detrend_monthly_cpue(cpue):
    """Subtract each grid cell's least-squares line over consecutive months."""
    nlat, nlon = cpue.shape[-2:]
    monthly = cpue.reshape(-1, nlat * nlon)
    month_index = np.arange(monthly.shape[0], dtype=float)
    detrended = np.full(monthly.shape, np.nan)

    for cell_index in range(monthly.shape[1]):
        values = monthly[:, cell_index]
        valid = np.isfinite(values)
        if valid.sum() < 2:
            continue
        time = month_index[valid]
        slope, intercept = np.polyfit(time, values[valid], deg=1)
        detrended[valid, cell_index] = values[valid] - (slope * time + intercept)

    return detrended.reshape(cpue.shape)


# =============================================================================
# 8. ORIGINAL FIGURE STYLE AND GEOMETRY
# =============================================================================
def plot_original_style(equapaci_climate, output_path):
    # Imported here so data-processing functions can also be used without maps.
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl import ticker
    from matplotlib.colors import ListedColormap

    custom_cmap = ListedColormap([
        "#F7F7F7", "#D1E5F0", "#92C5DE",
        "#4393C3", "#2166AC", "#053061",
    ])
    lon, lat = np.meshgrid(TARGET_LON, TARGET_LAT)
    fig = plt.figure(figsize=(18, 8), dpi=300)
    leftlon, rightlon, lowerlat, upperlat = 140, 275, -20, 20
    ax = fig.add_subplot(
        2, 2, 1, projection=ccrs.PlateCarree(central_longitude=175)
    )
    ax.set_extent(
        [leftlon, rightlon, lowerlat, upperlat], crs=ccrs.PlateCarree()
    )
    ax.add_feature(cfeature.COASTLINE, zorder=1)
    ax.add_feature(
        cfeature.LAND, edgecolor="black", facecolor="dimgray", zorder=20
    )
    ax.set_xticks(
        np.arange(leftlon, rightlon, 30), crs=ccrs.PlateCarree()
    )
    ax.set_yticks(
        np.arange(lowerlat, upperlat + 5, 10), crs=ccrs.PlateCarree()
    )
    ax.xaxis.set_major_formatter(ticker.LongitudeFormatter())
    ax.yaxis.set_major_formatter(ticker.LatitudeFormatter())
    filled = ax.contourf(
        lon, lat, equapaci_climate, levels=np.arange(0, 9, 1),
        transform=ccrs.PlateCarree(), cmap=custom_cmap,
    )
    cbar = fig.colorbar(filled, ax=[ax], orientation="vertical", shrink=0.5)
    cbar.set_ticks(np.arange(1, 8, 2))
    fig.savefig(str(output_path))
    plt.show()
    plt.close(fig)
    
# =============================================================================
# 9. Preprocess, interpolate, export, and generate FigS1c / Fig1a
# =============================================================================
def main():
    import xarray as xr

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    epo = process_epo()
    wcpo = process_wcpo()
    pacific = merge_pacific(epo, wcpo)
    pacific_filled = interpolate_3d_iterative(pacific, max_iter=50)
    print_coverage("Merged Pacific CPUE after gap filling", pacific_filled)

    pacific_coords = {
        "year": YEARS, "month": MONTHS, "lat": PACIFIC_LAT, "lon": PACIFIC_LON,
    }
    dims = ("year", "month", "lat", "lon")
    original = xr.DataArray(pacific, dims=dims, coords=pacific_coords).sel(
        lat=TARGET_LAT, lon=TARGET_LON,
    )
    interpolated = xr.DataArray(
        pacific_filled, dims=dims, coords=pacific_coords,
    ).sel(lat=TARGET_LAT, lon=TARGET_LON)
    print_coverage("Tropical Pacific CPUE after gap filling", interpolated.values)

    detrended = interpolated.copy(data=detrend_monthly_cpue(interpolated.values))
    annual_detrended = detrended.mean(dim="month", skipna=True)
    regional_series = annual_detrended.mean(dim=("lat", "lon"), skipna=True)

    # The climatology panels show CPUE levels before monthly detrending.
    original_climatology = original.mean(dim="month", skipna=True).mean(
        dim="year", skipna=True,
    )
    interpolated_climatology = interpolated.mean(dim="month", skipna=True).mean(
        dim="year", skipna=True,
    )

    output = xr.Dataset({
        "CPUE_original": original,
        "CPUE_interpolated": interpolated,
        "CPUE_monthly_detrended": detrended,
        "CPUE_annual_detrended": annual_detrended,
        "yft_inter": regional_series,
        "climatology_original": original_climatology,
        "climatology_interpolated": interpolated_climatology,
    })
    output.attrs["method"] = (
        "Source-specific monthly cell CPUE and pooled 3-sigma screening, "
        "EPO cell-centre to southwest-corner relabelling, Pacific grid merge, "
        "iterative 3x3x3 gap filling on the merged grid (maximum 50 iterations), "
        "tropical extraction, per-cell monthly linear detrending, "
        "within-cell annual means and unweighted spatial means."
    )
    output["yft_inter"].attrs["description"] = (
        "Annual regional mean of the monthly CPUE residuals after per-cell "
        "least-squares detrending."
    )
    output.attrs["effort_screening"] = (
        "Catch must be finite and between zero and the actual number of hooks. "
        "Effort must be finite and positive. IATTC Hooks is reported in hooks "
        "and WCPFC hhooks is reported in hundreds of hooks."
    )
    for var in output.data_vars:
        output[var].attrs["units"] = "fish per 1000 hooks"

    period = f"{START_YEAR}_{END_YEAR}"
    output.to_netcdf(OUTPUT_DIR / f"YFT_CPUE_original_interpolated_{period}.nc")
    series_path = OUTPUT_DIR / f"YFT_CPUE_annual_series_{period}.csv"
    output["yft_inter"].to_dataframe().to_csv(series_path, na_rep="NA")
    output["climatology_original"].to_dataframe().to_csv(
        OUTPUT_DIR / "FigS1c_original_climatology.csv"
    )
    output["climatology_interpolated"].to_dataframe().to_csv(
        OUTPUT_DIR / "Fig1a_interpolated_climatology.csv"
    )
    print(f"Saved annual regional series: {series_path}")

    plot_original_style(original_climatology.values, OUTPUT_DIR / "FigS1c.pdf")
    plot_original_style(interpolated_climatology.values, OUTPUT_DIR / "Fig1a.pdf")
    print("Saved original climatology: FigS1c.pdf")
    print("Saved interpolated climatology: Fig1a.pdf")
    return output


if __name__ == "__main__":
    main()
