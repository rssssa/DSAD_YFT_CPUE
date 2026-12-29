# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Climatological Walker circulation and SWIDI-related Walker circulation
regression at a 9-month displacement of the response window.

Input data
----------
1. Monthly pressure-level zonal wind (u), meridional wind (v), and vertical
   pressure velocity (omega) in NetCDF format. Each file must contain monthly
   data on a global, regular latitude-longitude grid and pressure levels
   covering TOP_HPA–BOTTOM_HPA. The default variable names correspond to
   NCEP/NCAR Reanalysis 1: uwnd, vwnd, and omega.
2. An annual climate-index CSV file containing a year column and an annual
   SWID/SWIDI column. Under the default settings, CSV years 1970–2021 are
   mapped to SWID-window reference years 1969–2020 using an offset of -1.
   The index values are not shifted in time or detrended again.

Walker circulation calculation
-------------------------------
The global horizontal wind field is decomposed using a spherical-harmonic
Helmholtz decomposition. The divergent zonal wind (u_chi), rather than the
total zonal wind, is averaged over the 5°S–5°N latitude band. The Walker
mass streamfunction is then calculated by vertically integrating the
latitude-averaged divergent zonal wind from the uppermost supplied pressure
level, with Psi(p_top) = 0.

Temporal alignment
------------------
The SWID reference window is April of year Y through March of year Y+1.
The response-window displacement is defined relative to the START of this
12-month SWID window. For the requested 9-month displacement, the Walker
response field is averaged over January–December of year Y+1. Thus, for
reference years 1969–2020, the response fields cover calendar years
1970–2021. Importantly, this response window overlaps January–March of the
corresponding April–March SWID window. It is a 9-month displacement of the
window start, not a 9-month delay after the end of the full SWID averaging
period.

Panel (a)
---------
The climatological Walker circulation is the 1970–2021 mean of the annual
January–December response-window fields. Shading represents the mass
streamfunction; arrows represent the divergent zonal wind and the
display-scaled vertical pressure velocity.

Panel (b)
---------
For each longitude and pressure level, the annual Walker circulation
anomalies in the January–December response windows are regressed onto the
standardized SWIDI series. Shading represents the mass-streamfunction
regression coefficient; arrows represent the regression coefficients of
the divergent zonal wind and vertical pressure velocity. Dots indicate
pointwise two-sided HAC p values below POINTWISE_ALPHA. Field significance
and multiple-testing correction are not assessed.

Field preprocessing and inference
----------------------------------
Each response window is an equally weighted mean of 12 complete monthly
means. The annual climatology is removed and, when enabled, a linear trend
is removed separately at each grid point. SWIDI is standardized using its
sample standard deviation (ddof=1). Regression coefficients are therefore
expressed per one standard deviation of SWIDI. Uncertainty is estimated
using a Bartlett/Newey–West HAC approximation; HAC_MAXLAG is expressed in
annual samples (years), not months.

Outputs
-------
- A combined two-panel climatology/regression figure in PDF and PNG formats.
- Monthly and annual Walker circulation fields in NetCDF format.
- Annual anomalies and lag-9 regression coefficients, standard errors,
  and pointwise p values in NetCDF format.
- The calendar-pairing table, the standardized SWIDI series, and a JSON
  record of analysis settings and methods.

Dependencies
------------
Python 3.10 or later; numpy, pandas, scipy, xarray, netCDF4, matplotlib,
and either Skyborn or windspharm for spherical-harmonic wind decomposition.

Run instructions
----------------
Place the three monthly meteorological NetCDF files and the annual index CSV
in the project data directory, review USER SETTINGS, and run this script.
Optional command-line checks are available: --self-test, --check-backend,
--audit-only, and --demo. Synthetic-demo outputs are not observations.
"""
from pathlib import Path
import argparse
import importlib
from importlib.metadata import version, PackageNotFoundError
import json
import sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import detrend
from scipy.stats import t as student_t

# =========================== USER SETTINGS ===========================
# Project-relative paths make the script portable across computers.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# Input 1–3: monthly global pressure-level wind and vertical-velocity fields.
U_FILE = DATA_DIR / "monthly_zonal_wind.nc"
V_FILE = DATA_DIR / "monthly_meridional_wind.nc"
OMEGA_FILE = DATA_DIR / "monthly_vertical_velocity.nc"

# Input 4: annual climate-index CSV.
INDEX_CSV = DATA_DIR / "annual_climate_index.csv"

# Output directory.
OUTPUT_DIR = PROJECT_DIR / "output" / "walker_climatology_SWIDI_regression"

# Input variable names (NCEP/NCAR Reanalysis 1 defaults).
U_VAR, V_VAR, OMEGA_VAR = "uwnd", "vwnd", "omega"
DATA_SOURCE = "NCEP/NCAR Reanalysis 1"
WIND_BACKEND = "auto"  # "auto", "skyborn", or "windspharm"

# Annual index columns and calendar-year mapping.
INDEX_YEAR_COL, INDEX_VALUE_COL = "year", "SWID"
INDEX_YEAR_OFFSET = -1  # CSV years 1970–2021 map to SWID reference years 1969–2020.
START_YEAR, END_YEAR = 1969, 2020
SWID_START_MONTH = 4
WINDOW_MONTHS = 12

# Analysis settings.
REMOVE_LINEAR_TREND = True
LAGS_MONTHS = (9,)  # Only the 9-month response-window displacement is analysed.
LAT_BAND = (-5.0, 5.0)
LON_RANGE = (100.0, 280.0)  # 0–360° longitude: 100°E–80°W.
TOP_HPA, BOTTOM_HPA = 100.0, 1000.0
BATCH_MONTHS = 12
GLOBAL_GRID_STEP_DEG = 2.5  # Exact coordinate subsampling; None retains the native grid.
HAC_MAXLAG = 1  # HAC lag in annual samples (years), not monthly time steps.
POINTWISE_ALPHA = 0.05
SHOW_POINTWISE_DOTS = True

# Arrow display settings. The omega multiplier is for visualization only.
OMEGA_DISPLAY_FACTOR = 50.0
QUIVER_KEY_LENGTH_INCHES = 0.28
QUIVER_ARROW_WIDTH_INCHES = 0.010
CLIM_QUIVER_REFERENCE = None
REG_QUIVER_REFERENCE = None

# Set overrides only if units are absent or cannot be interpreted automatically.
OMEGA_UNITS_OVERRIDE = None
PRESSURE_UNITS_OVERRIDE = None

EARTH_RADIUS = 6_371_200.0
GRAVITY = 9.80665
FIGURE_DPI = 300
SAVE_MONTHLY_SECTIONS = True
SAVE_PDF = True
# =====================================================================


def canonicalize(da, pressure_units_override=None):
    """统一NCEP/ERA5坐标；不猜测非单例ensemble/expver，不填补全球风缺测。"""
    aliases = {"valid_time": "time", "pressure_level": "level", "plev": "level",
               "latitude": "lat", "longitude": "lon"}
    da = da.rename({k: v for k, v in aliases.items() if k in da.dims and k != v})
    for dim in tuple(da.dims):
        if dim not in ("time", "level", "lat", "lon"):
            if da.sizes[dim] != 1:
                raise ValueError(f"{dim}有多个值，请先选择成员/合并版本：{da.sizes[dim]}")
            da = da.isel({dim: 0}, drop=True)
    if set(da.dims) != {"time", "level", "lat", "lon"}:
        raise ValueError(f"需要time,level,lat,lon四维，实际为{da.dims}")
    dates = pd.DatetimeIndex(da.time.values).to_period("M")
    if dates.has_duplicates:
        raise ValueError("同一年月有多条记录；本程序要求月平均数据。")
    da = da.assign_coords(time=dates.to_timestamp()).sortby("time")
    dates = pd.DatetimeIndex(da.time.values).to_period("M")
    if not dates.equals(pd.period_range(dates[0], dates[-1], freq="M")):
        raise ValueError("月场中存在缺月；请先处理缺月，不能用行号代替日历配对。")
    units = str(pressure_units_override or da.level.attrs.get("units", "")).lower()
    if units in ("pa", "pascal", "pascals"):
        da = da.assign_coords(level=da.level.values / 100.0)
    elif units not in ("hpa", "millibar", "millibars", "mbar", "mb"):
        raise ValueError("无法识别气压单位；请设置PRESSURE_UNITS_OVERRIDE。")
    da.level.attrs["units"] = "hPa"
    da = da.assign_coords(lon=da.lon.values % 360.0).sortby("lon")
    lon = da.lon.values
    duplicate = np.where(np.isclose(np.diff(lon), 0.0))[0]
    if len(duplicate):
        keep = np.ones(len(lon), dtype=bool)
        for j in duplicate:
            if not np.allclose(da.isel(lon=j).values, da.isel(lon=j+1).values,
                               equal_nan=True):
                raise ValueError("循环经度端点数据不一致，不能自动删除。")
            keep[j+1] = False
        da = da.isel(lon=np.flatnonzero(keep))
    if len(np.unique(da.level)) != da.sizes["level"]:
        raise ValueError("气压层重复。")
    if len(np.unique(da.lat)) != da.sizes["lat"]:
        raise ValueError("纬度重复。")
    return da.sortby("level").sortby("lat", ascending=False).transpose(
        "time", "level", "lat", "lon")


def validate_global_grid(da):
    lat, lon = da.lat.values, da.lon.values
    if len(lat) < 5 or not np.allclose(lat, np.linspace(90, -90, len(lat)), atol=1e-5):
        raise ValueError("本实现要求包含90N到90S的全球等间距纬网；不能先裁剪热带。")
    if len(lon) < 8 or not np.allclose(np.diff(lon), 360.0/len(lon), atol=1e-5):
        raise ValueError("本实现要求无重复端点、覆盖整圈的等间距全球经度。")


def select_global_grid(da):
    """从对齐的全球细网格精确抽点；不插值、不把区域风扩展成全球风。"""
    validate_global_grid(da)
    if GLOBAL_GRID_STEP_DEG is None:
        return da
    step = float(GLOBAL_GRID_STEP_DEG)
    if step <= 0 or not np.isclose(180/step, round(180/step)):
        raise ValueError("GLOBAL_GRID_STEP_DEG应整除180，如2.5、2、1；或设None。")
    lat = np.linspace(90., -90., int(round(180/step))+1)
    lon = np.arange(int(round(360/step))) * step
    for name, target in (("lat", lat), ("lon", lon)):
        found = da[name].to_index().get_indexer(target, method="nearest", tolerance=1e-5)
        if (found < 0).any():
            raise ValueError(f"输入{name}网格不包含目标{step:g}度网格。请更改"
                             "GLOBAL_GRID_STEP_DEG或设None；程序不静默插值。")
        da = da.isel({name: found})
    validate_global_grid(da)
    return da


def latitude_mean(da, south=-5.0, north=5.0):
    """沿phi积分再除总纬宽；边界插值，避免粗网格时纬宽被取错。"""
    if not south < north:
        raise ValueError("south必须小于north。")
    field = da.sortby("lat")
    lat = field.lat.values
    if lat[0] > south or lat[-1] < north:
        raise ValueError("数据未覆盖目标纬带。")
    inner = lat[(lat > south) & (lat < north)]
    points = np.r_[south, inner, north]
    field = field.interp(lat=points)
    ax = field.get_axis_num("lat")
    values = trapezoid(field.values, x=np.deg2rad(points), axis=ax) / np.deg2rad(north-south)
    dims = tuple(d for d in field.dims if d != "lat")
    return xr.DataArray(values, dims=dims,
                        coords={d: field[d] for d in dims}, attrs=da.attrs)


def mass_streamfunction(uchi_bar, south=-5.0, north=5.0, radius=EARTH_RADIUS):
    """从输入最顶层向下积分，显式设Psi(p_top)=0；level坐标单位hPa。"""
    field = uchi_bar.sortby("level")
    p = np.asarray(field.level.values, dtype=float) * 100.0
    if len(p) < 2 or np.any(np.diff(p) <= 0):
        raise ValueError("需要至少两个互不重复、向下增大的气压层。")
    values = cumulative_trapezoid(field.values, x=p,
                                 axis=field.get_axis_num("level"), initial=0.0)
    values *= radius * np.deg2rad(north-south) / GRAVITY
    result = xr.DataArray(values, coords=field.coords, dims=field.dims, name="psi")
    result.attrs = {"units": "kg s-1", "top_boundary_hPa": float(p[0]/100),
                    "boundary_condition": "psi=0 at the uppermost supplied level",
                    "latitude_band": f"{south} to {north} degrees",
                    "formula": "a*Delta_phi/g * integral(p_top,p) mean_phi(u_chi) dp"}
    return result


def read_index(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip().lstrip("\ufeff").strip() for c in df.columns]
    normalize = lambda name: "".join(str(name).split()).casefold()
    lookup = {}
    for col in df.columns:
        key = normalize(col)
        if key in lookup:
            raise ValueError(f"CSV列名在忽略空格和大小写后重复：{df.columns.tolist()}")
        lookup[key] = col

    def find_column(preferred, aliases=()):
        for candidate in (preferred, *aliases):
            if normalize(candidate) in lookup:
                return lookup[normalize(candidate)]
        raise ValueError(
            f"CSV中找不到{preferred!r}列。实际列名为：{df.columns.tolist()}。\n"
            "请将SETTINGS里的INDEX_YEAR_COL和INDEX_VALUE_COL设为实际列名。"
            "默认接受year（忽略大小写/空格）及SWIDI或SWID。")

    year_col = find_column(INDEX_YEAR_COL)
    aliases = ("SWID", "SWIDI") if normalize(INDEX_VALUE_COL) in ("swid", "swidi") else ()
    value_col = find_column(INDEX_VALUE_COL, aliases)
    if int(INDEX_YEAR_OFFSET) != INDEX_YEAR_OFFSET:
        raise ValueError("INDEX_YEAR_OFFSET须为整数年，例如-1或0。")
    yy = pd.to_numeric(df[year_col], errors="raise").to_numpy(float)
    if not np.isfinite(yy).all() or not np.all(yy == np.floor(yy)):
        raise ValueError("year必须是无缺测的整数年份。")
    values = pd.to_numeric(df[value_col], errors="raise").to_numpy(float)
    reference_years = yy.astype(int)+int(INDEX_YEAR_OFFSET)
    s = pd.Series(values, index=reference_years, name="SWIDI").sort_index()
    if s.index.has_duplicates or not np.isfinite(s.to_numpy()).all():
        raise ValueError("指数年份重复或有缺测/无穷值；请先处理。")
    expected = np.arange(START_YEAR, END_YEAR+1)
    if not np.array_equal(s.index.to_numpy(), expected):
        raise ValueError(
            f"CSV年份加INDEX_YEAR_OFFSET={INDEX_YEAR_OFFSET}后，须恰好对应"
            f"{START_YEAR}-{END_YEAR}年，共{len(expected)}行。"
            f"目前CSV年份为{int(yy.min())}-{int(yy.max())}。\n"
            "若CSV沿用YFT年份1970-2021，offset应为-1；"
            "若CSV已是SWID窗口起始年1969-2020，offset应为0。"
            "不要为适配CSV标签而把START_YEAR/END_YEAR改成YFT年份。")
    sd = float(s.std(ddof=1))
    if len(s) < 24 or not np.isfinite(sd) or sd <= 0:
        raise ValueError("SWIDI没有变化。")
    # 仅用于统一回归单位；不对已经处理的SWIDI重复去趋势。
    result = (s-s.mean())/sd
    result.name = "SWIDI_std"
    result.attrs = {"raw_mean": float(s.mean()), "raw_sd_ddof1": sd,
                    "window_start_month": SWID_START_MONTH,
                    "csv_year_offset": int(INDEX_YEAR_OFFSET),
                    "csv_year_column": year_col, "csv_index_column": value_col}
    print(f"指数列识别：年份={year_col!r}；SWID指数={value_col!r}。")
    print(f"CSV年份{int(yy.min())}-{int(yy.max())}，内部参考年份"
          f"{s.index.min()}-{s.index.max()}；SWIDI数值不移动、不再次滞后。", flush=True)
    return result


def window_calendar(years):
    """用实际日历构造12个月窗口；year为SWID窗口起始年。"""
    if WINDOW_MONTHS != 12 or not 1 <= SWID_START_MONTH <= 12:
        raise ValueError("本研究应使用12个月窗口及有效起始月份。")
    if len(set(LAGS_MONTHS)) != len(LAGS_MONTHS) or not LAGS_MONTHS:
        raise ValueError("LAGS_MONTHS不能为空或重复。")
    rows = []
    for lag in LAGS_MONTHS:
        if int(lag) != lag or lag < 0:
            raise ValueError("lag必须为非负整数月数。")
        for year in years:
            start = pd.Period(year=int(year), month=SWID_START_MONTH, freq="M")
            field_start = start+int(lag)
            months = pd.period_range(field_start, periods=WINDOW_MONTHS, freq="M")
            rows.append({"lag_months": int(lag), "reference_year": int(year),
                         "DSAD_start": f"{year}-01", "DSAD_end": f"{year}-12",
                         "SWID_start": str(start), "SWID_end": str(start+11),
                         "field_start": str(field_start), "field_end": str(months[-1]),
                         "field_months": ";".join(months.astype(str))})
    return pd.DataFrame(rows)


def print_calendar(calendar):
    records = []
    for lag, part in calendar.groupby("lag_months", sort=False):
        first, last = part.iloc[0], part.iloc[-1]
        records.append({"lag_months": lag, "N": len(part),
                        "first_SWID": first.SWID_start+" / "+first.SWID_end,
                        "first_field": first.field_start+" / "+first.field_end,
                        "last_field": last.field_start+" / "+last.field_end})
    print("\n12个月窗口配对；lag是环境场相对SWID窗口的后移月份：")
    print(pd.DataFrame(records).to_string(index=False), flush=True)


def annual_window_means(raw, calendar):
    """每个lag/年精确提取12个完整月份并等权平均，返回lag×year×level×lon。"""
    periods = pd.DatetimeIndex(raw.time.values).to_period("M")
    if periods.has_duplicates:
        raise ValueError("剖面场存在重复年月。")
    parts = []
    for lag, plan in calendar.groupby("lag_months", sort=False):
        indices = []
        for row in plan.itertuples(index=False):
            months = pd.period_range(row.field_start, row.field_end, freq="M")
            loc = periods.get_indexer(months)
            if len(months) != 12 or (loc < 0).any():
                missing = months[loc < 0].astype(str).tolist()
                raise ValueError(
                    f"The 12-month window is incomplete for lag={lag}, "
                    f"year={row.reference_year}; missing months: {missing}."
                )
            indices.append(loc)
        take = xr.DataArray(np.asarray(indices), dims=("year", "window_month"),
                            coords={"year": plan.reference_year.to_numpy(),
                                    "window_month": np.arange(1, 13)})
        part = raw.isel(time=take).mean("window_month", skipna=False)
        for coord in ("time", "window_month"):
            if coord in part.coords:
                part = part.drop_vars(coord)
        parts.append(part.expand_dims(lag=[int(lag)]))
    result = xr.concat(parts, dim="lag").transpose("lag", "year", "level", "lon")
    shape = (result.sizes["lag"], result.sizes["year"])
    result = result.assign_coords(
        window_start=(("lag", "year"), calendar.field_start.to_numpy().reshape(shape)),
        window_end=(("lag", "year"), calendar.field_end.to_numpy().reshape(shape)))
    result.year.attrs["description"] = "SWID window-start reference year; lag9 field calendar year is year+1"
    result.window_start.attrs["description"] = "first included monthly mean, YYYY-MM"
    result.window_end.attrs["description"] = "last included monthly mean, YYYY-MM"
    if not all(np.isfinite(result[name].values).all() for name in result.data_vars):
        raise ValueError("年度窗口平均后含缺测；本实现要求完整剖面，不以缺测月代替12月平均。")
    result.attrs["month_weighting"] = "equal weight for 12 monthly means; no missing months"
    return result


def annual_anomalies(raw):
    """每种lag分别对52年场去均值和可选线性趋势；不改动SWIDI。"""
    result = raw-raw.mean("year")
    if not np.isfinite(result.values).all():
        raise ValueError("年度剖面场含缺测，不能直接去趋势。")
    if REMOVE_LINEAR_TREND:
        result = xr.DataArray(detrend(result.values, axis=result.get_axis_num("year")),
                              coords=result.coords, dims=result.dims, attrs=result.attrs)
    return result


def regression_hac(x, y, maxlag):
    """OLS斜率及Bartlett/Newey-West近似逐点双侧p值；y为(sample,...）。"""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 24 or y.shape[0] != n or not np.isfinite(y).all() or not np.isfinite(x).all():
        raise ValueError("回归至少需24个完整样本，且x/y长度一致。")
    if int(maxlag) != maxlag or maxlag < 0 or maxlag > n-3:
        raise ValueError("HAC_MAXLAG须为0至N-3的整数，单位为年。")
    xc, yc = x-x.mean(), y-y.mean(axis=0)
    sxx = float(xc @ xc)
    if sxx <= np.finfo(float).eps:
        raise ValueError("配对后的指数方差为0。")
    xx = xc.reshape((n,) + (1,)*(y.ndim-1))
    beta = np.sum(xx*yc, axis=0)/sxx
    residual = yc-xx*beta
    score = xx*residual
    m = min(int(maxlag), n-3)
    meat = np.sum(score*score, axis=0)
    for j in range(1, m+1):
        meat += 2*(1-j/(m+1))*np.sum(score[j:]*score[:-j], axis=0)
    se = np.sqrt(np.maximum(meat, 0)*n/(n-2)/sxx**2)
    stat = np.divide(np.abs(beta), se, out=np.zeros_like(beta), where=se > 0)
    stat = np.where((se == 0) & (np.abs(beta) > 0), np.inf, stat)
    p = 2*student_t.sf(stat, df=n-2)
    return beta, se, p


def omega_pa_per_second(da):
    """统一NCEP的Pascal/s和ERA5的Pa s**-1；不将m/s当成omega。"""
    units = str(OMEGA_UNITS_OVERRIDE or da.attrs.get("units", "")).lower()
    units = (units.replace(" ", "").replace("**", "^")
             .replace("pascals", "pa").replace("pascal", "pa"))
    if units in ("pas-1", "pas^-1", "pa/s"):
        factor = 1.0
    elif units in ("hpas-1", "hpas^-1", "hpa/s", "millibar/s", "mb/s"):
        factor = 100.0
    else:
        raise ValueError(f"无法识别omega单位{da.attrs.get('units')!r}。需要Pa/s，"
                         "不接受m/s；必要时设置OMEGA_UNITS_OVERRIDE。")
    result = da if factor == 1.0 else da*factor
    result.attrs = dict(da.attrs)
    result.attrs["units"] = "Pa s-1"
    return result


def vectorwind_backend():
    """选择实际球谐后端；失败时报告当前解释器，避免把依赖装到另一个环境。"""
    modules = {"windspharm": "windspharm.standard",
               "skyborn": "skyborn.windspharm.standard"}
    if WIND_BACKEND not in ("auto", *modules):
        raise ValueError("WIND_BACKEND必须为auto、skyborn或windspharm。")
    choices = tuple(modules) if WIND_BACKEND == "auto" else (WIND_BACKEND,)
    errors = []
    for name in choices:
        try:
            cls = importlib.import_module(modules[name]).VectorWind
        except (ImportError, OSError) as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
        else:
            try:
                package_version = version(name)
            except PackageNotFoundError:
                package_version = "unknown"
            return cls, f"{name} {package_version}"
    detail = "\n".join(errors)
    raise ImportError(
        "当前Python环境没有可用的球面风分解后端。\n"
        f"解释器：{sys.executable}\n"
        "Windows可在同一环境安装：\n"
        f'  "{sys.executable}" -m pip install --only-binary=:all: skyborn==0.4.5\n'
        "安装后重启Spyder内核，再运行本文件。\n"
        "原始加载错误：\n"+detail)


def check_spherical_backend():
    """用梯度风+旋转风的已知分解验证真实球谐后端，包含多时间样本。"""
    VectorWind, tag = vectorwind_backend()
    lat = np.linspace(90, -90, 37)
    lon = np.arange(0, 360, 5.)
    phi, lam = np.deg2rad(lat)[:, None], np.deg2rad(lon)[None, :]
    # 速度势chi=3*a*cos(phi)*sin(lambda)的梯度；旋转部分u=-2*cos(phi)。
    true_u = np.broadcast_to(3*np.cos(lam), (len(lat), len(lon)))
    true_v = -3*np.sin(phi)*np.sin(lam)
    rotational_u = -2*np.cos(phi)*np.ones_like(lam)
    factors = np.array([1., -0.5, 2.])
    u = (true_u+rotational_u)[..., None]*factors
    v = true_v[..., None]*factors
    uc, vc = VectorWind(u, v, gridtype="regular", rsphere=EARTH_RADIUS,
                        legfunc="computed").irrotationalcomponent()
    np.testing.assert_allclose(uc[1:-1], (true_u[..., None]*factors)[1:-1], atol=0.04)
    np.testing.assert_allclose(vc[1:-1], (true_v[..., None]*factors)[1:-1], atol=0.04)
    print(f"PASS: real spherical Helmholtz decomposition ({tag}), including 3-D batches")
    print(f"Python: {sys.executable}")
    return tag


def load_equatorial_fields():
    for file in (U_FILE, V_FILE, OMEGA_FILE):
        if not file.exists():
            raise FileNotFoundError(f"Input file not found; check USER SETTINGS: {file}")
    VectorWind, backend_tag = vectorwind_backend()
    print(f"Spherical wind-decomposition backend: {backend_tag}", flush=True)
    with xr.open_dataset(U_FILE) as ud, xr.open_dataset(V_FILE) as vd, xr.open_dataset(OMEGA_FILE) as wd:
        u = canonicalize(ud[U_VAR], PRESSURE_UNITS_OVERRIDE)
        v = canonicalize(vd[V_VAR], PRESSURE_UNITS_OVERRIDE)
        w = canonicalize(wd[OMEGA_VAR], PRESSURE_UNITS_OVERRIDE)
        u, v = xr.align(u, v, join="exact")
        u = select_global_grid(u)
        v = v.sel(lat=u.lat, lon=u.lon)
        print(f"全球风分解使用网格：{u.sizes['lat']}纬度 × {u.sizes['lon']}经度。", flush=True)
        w = omega_pa_per_second(w)
        levels = u.level.where((u.level >= TOP_HPA) & (u.level <= BOTTOM_HPA), drop=True).values
        if len(levels) < 2 or not np.isclose(levels[0], TOP_HPA):
            raise ValueError("输入未覆盖TOP_HPA或气压层不足。")
        w = w.sel(level=levels)
        if len(np.intersect1d(u.time, w.time)) == 0:
            raise ValueError("u/v与omega没有共同月份。")
        times = np.intersect1d(u.time.values, w.time.values)
        plan = window_calendar(np.arange(START_YEAR, END_YEAR+1))
        first = pd.Period(plan.field_start.min(), freq="M").to_timestamp()
        last = pd.Period(plan.field_end.max(), freq="M").to_timestamp()
        times = times[(times >= first.to_datetime64()) & (times <= last.to_datetime64())]
        available = pd.DatetimeIndex(times).to_period("M")
        required = pd.period_range(first, last, freq="M")
        missing = required.difference(available)
        if len(missing):
            raise ValueError(f"u/v/omega共同时间范围缺少必要月份：{missing.astype(str).tolist()}")
        u, v, w = u.sel(time=times, level=levels), v.sel(time=times, level=levels), w.sel(time=times)
        periods = pd.DatetimeIndex(times).to_period("M")
        if np.any(np.diff(periods.asi8) != 1):
            raise ValueError("共同月场不是连续序列。")
        lonmask = (u.lon.values >= LON_RANGE[0]) & (u.lon.values <= LON_RANGE[1])
        lons = u.lon.values[lonmask]
        if len(lons) < 3:
            raise ValueError("目标经度范围内的网格点不足，请检查LON_RANGE。")
        out = np.empty((len(times), len(levels), len(lons)), dtype=np.float64)
        for j, level in enumerate(levels):
            print(f"全球风分解：{level:g} hPa ({j+1}/{len(levels)})", flush=True)
            for start in range(0, len(times), BATCH_MONTHS):
                sl = slice(start, start+BATCH_MONTHS)
                a = u.isel(time=sl, level=j).transpose("lat", "lon", "time").values
                b = v.isel(time=sl, level=j).transpose("lat", "lon", "time").values
                if not np.isfinite(a).all() or not np.isfinite(b).all():
                    raise ValueError("全球u/v存在缺测；不能用0填补后进行球谐分解。")
                wind = VectorWind(a, b, gridtype="regular", rsphere=EARTH_RADIUS,
                                  legfunc="computed")
                uc, _ = wind.irrotationalcomponent()
                uc = xr.DataArray(uc, dims=("lat", "lon", "time"),
                                   coords={"lat": u.lat, "lon": u.lon, "time": u.time.isel(time=sl)})
                out[sl, j, :] = latitude_mean(uc, *LAT_BAND).transpose("time", "lon").values[:, lonmask]
        ubar = xr.DataArray(out, dims=("time", "level", "lon"),
                            coords={"time": times, "level": levels, "lon": lons}, name="uchi")
        # omega可先裁剪纬带，经度必须与u_chi输出一致，不静默进行垂直插值。
        w = w.sel(lon=lons).where((w.lat >= LAT_BAND[0]-5) & (w.lat <= LAT_BAND[1]+5), drop=True)
        wbar = latitude_mean(w.load(), *LAT_BAND).transpose("time", "level", "lon")
    ubar.attrs["units"] = "m s-1"
    wbar.attrs["units"] = "Pa s-1"
    psi = mass_streamfunction(ubar, *LAT_BAND)
    return xr.Dataset({"uchi": ubar, "omega": wbar, "psi": psi},
                      attrs={"wind_backend": backend_tag,
                             "wind_decomposition": "global spherical harmonic Helmholtz decomposition"})


def analyse(raw, index, outdir, demo=False):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if not np.array_equal(index.index.to_numpy(), np.arange(START_YEAR, END_YEAR+1)):
        raise ValueError("指数必须按配置的完整参考年份排序，不能静默减少样本。")
    calendar = window_calendar(index.index)
    print_calendar(calendar)
    calendar["SWIDI_std"] = calendar.reference_year.map(index)
    if "csv_year_offset" in index.attrs:
        calendar["CSV_year"] = calendar.reference_year-index.attrs["csv_year_offset"]
    annual = annual_window_means(raw, calendar)
    fields = xr.Dataset({name: annual_anomalies(annual[name]) for name in ("uchi", "omega", "psi")})
    m = int(HAC_MAXLAG)
    if m != HAC_MAXLAG:
        raise ValueError("HAC_MAXLAG须为整数年。")
    products = []
    for lag in LAGS_MONTHS:
        data = {}
        for name in ("uchi", "omega", "psi"):
            y = fields[name].sel(lag=lag, year=index.index.to_numpy()).transpose("year", "level", "lon")
            beta, se, p = regression_hac(index.values, y.values, m)
            for suffix, values in (("slope", beta), ("se", se), ("p", p)):
                data[f"{name}_{suffix}"] = (("level", "lon"), values)
            data[f"{name}_clim"] = (("level", "lon"), annual[name].sel(lag=lag).mean("year").values)
        part = xr.Dataset(data, coords={"level": raw.level, "lon": raw.lon}).expand_dims(lag=[lag])
        part["n_pairs"] = ("lag", [len(index)])
        products.append(part)
    result = xr.concat(products, dim="lag")
    result.attrs.update({"regression": "12-month window-mean field on standardized annual SWIDI, with intercept",
                          "data_source": "synthetic demo" if demo else DATA_SOURCE,
                          "wind_backend": "not used in synthetic demo" if demo else raw.attrs.get("wind_backend", "unknown"),
                          "reference_years": f"{START_YEAR}-{END_YEAR}",
                          "SWID_window": f"12 months beginning in month {SWID_START_MONTH} of reference year",
                          "lag_definition": ("lag-9 response window is January-December of Y+1; the 12-month field window is shifted 9 months relative to the start of the April-March SWID window and overlaps January-March of that window"),
                          "interpretation": ("the lag-9 response window overlaps January-March of the corresponding April-March SWID window; this is not a 9-month delay after the end of the SWID averaging period"),
                          "field_preprocessing": "12 equal-weight monthly means, annual climatology removed; "
                              + ("linear trend removed separately for each lag" if REMOVE_LINEAR_TREND else "no detrending"),
                          "index_preprocessing": "already preprocessed; standardized once, sample SD ddof=1",
                          "index_raw_mean": float(index.attrs.get("raw_mean", np.nan)),
                          "index_raw_sd": float(index.attrs.get("raw_sd_ddof1", np.nan)),
                          "index_csv_year_offset": int(index.attrs.get("csv_year_offset", 0)),
                          "index_csv_year_column": index.attrs.get("csv_year_column", "not used in demo"),
                          "index_csv_value_column": index.attrs.get("csv_index_column", "not used in demo"),
                          "inference": f"approximate pointwise two-sided HAC t test, maxlag={m}",
                          "HAC_lag_units": "annual samples (years)",
                          "field_significance": "not assessed",
                          "top_boundary": str(raw.psi.attrs.get("boundary_condition")),
                          "top_boundary_hPa": float(raw.level.min()),
                          "latitude_band": str(LAT_BAND), "synthetic_demo": str(bool(demo))})
    for name, unit in (("uchi", "m s-1"), ("omega", "Pa s-1"), ("psi", "kg s-1")):
        annual[name].attrs["units"] = unit
        fields[name].attrs["units"] = unit
        result[f"{name}_clim"].attrs["units"] = unit
        result[f"{name}_slope"].attrs["units"] = unit+" per 1 SWIDI sample SD"
        result[f"{name}_se"].attrs["units"] = unit+" per 1 SWIDI sample SD"
        result[f"{name}_p"].attrs["description"] = "pointwise approximate two-sided HAC p value"
    if SAVE_MONTHLY_SECTIONS:
        raw.to_netcdf(outdir/"equatorial_monthly_fields.nc")
    annual.attrs.update(dict(result.attrs))
    annual.to_netcdf(outdir/"equatorial_annual_window_means.nc")
    fields.attrs.update(dict(result.attrs))
    fields.to_netcdf(outdir/"equatorial_annual_window_anomalies.nc")
    result.to_netcdf(outdir/"SWIDI_lag9_regression.nc")
    calendar.to_csv(outdir/"calendar_pairing.csv", index=False, encoding="utf-8-sig")
    used = pd.DataFrame({"reference_year": index.index, "SWIDI_std": index.values})
    if "csv_year_offset" in index.attrs:
        used["CSV_year"] = used.reference_year-index.attrs["csv_year_offset"]
    used.to_csv(outdir/"SWIDI_used.csv", index=False)
    (outdir/"methods.json").write_text(json.dumps(dict(result.attrs), ensure_ascii=False, indent=2), encoding="utf-8")
    plot_results(annual, result, outdir, demo)
    print(f"Completed: {outdir.resolve()}; N={len(index)}; HAC maximum lag={m} year(s).", flush=True)
    return result


def plot_results(raw, result, outdir, demo=False):
    """Create a two-panel figure: Walker climatology and lag-9 SWIDI regression."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    lag = 9
    if tuple(result.lag.values.astype(int)) != (lag,):
        raise ValueError("This figure routine requires exactly one lag: 9 months.")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": False,
    })

    lon = result.lon.values
    pressure = result.level.values
    clim = raw.sel(lag=lag).mean("year")
    reg = result.sel(lag=lag)

    fig, axes = plt.subplots(
        1, 2, figsize=(14.0, 4.8),
        squeeze=True, constrained_layout=True
    )
    ax_a, ax_b = axes

    def decorate(ax):
        ticks = np.arange(np.ceil(lon.min() / 30) * 30, lon.max() + 1, 30)
        labels = [
            f"{value:g}°E" if value < 180
            else ("180°" if value == 180 else f"{360-value:g}°W")
            for value in ticks
        ]
        ax.set_xticks(ticks, labels)
        ax.set_xlim(lon.min(), lon.max())
        ax.set_ylim(pressure.max(), pressure.min())
        pressure_ticks = [
            value for value in (1000, 850, 700, 500, 300, 200, 100)
            if pressure.min() <= value <= pressure.max()
        ]
        ax.set_yticks(pressure_ticks)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Pressure (hPa)")
        ax.tick_params(axis="both", which="major", direction="in",
                       length=4, width=0.8)

    def draw_arrows(ax, u_field, omega_field, scale):
        lon_slice = slice(None, None, 5)
        return ax.quiver(
            lon[lon_slice], pressure,
            u_field[:, lon_slice],
            -OMEGA_DISPLAY_FACTOR * omega_field[:, lon_slice],
            angles="uv",
            scale_units="inches",
            scale=scale,
            units="inches",
            width=QUIVER_ARROW_WIDTH_INCHES,
            headwidth=3.5,
            headlength=4,
            color="black",
            zorder=4,
        )

    def get_quiver_scale(u_field, omega_field, reference=None):
        if QUIVER_KEY_LENGTH_INCHES <= 0:
            raise ValueError("QUIVER_KEY_LENGTH_INCHES must be positive.")
        vector_length = np.hypot(
            u_field, OMEGA_DISPLAY_FACTOR * omega_field
        )
        if reference is None:
            reference = max(float(np.nanpercentile(vector_length, 90)), 1e-6)
            power = 10 ** np.floor(np.log10(reference))
            reference = max(round(reference / power) * power, power)
        reference = float(reference)
        if not np.isfinite(reference) or reference <= 0:
            raise ValueError("The quiver reference value must be positive.")
        return reference / QUIVER_KEY_LENGTH_INCHES, reference

    def add_quiver_key(ax, q, reference, label):
        key = ax.quiverkey(
            q, 0.88, 1.035, reference, label,
            color="black", labelpos="E", coordinates="axes",
            fontproperties={"size": 8},
        )
        key.set_clip_on(False)
        key.text.set_clip_on(False)

    # Panel (a): climatological Walker circulation for the lag-9 windows.
    clim_psi = clim.psi.values / 1e10
    clim_limit = max(float(np.nanmax(np.abs(clim_psi))), 1e-6)
    clim_levels = MaxNLocator(nbins=11, symmetric=True).tick_values(
        -clim_limit, clim_limit
    )
    image_a = ax_a.contourf(
        lon, pressure, clim_psi,
        levels=clim_levels, cmap="RdBu_r", extend="both",
    )

    scale_a, reference_a = get_quiver_scale(
        clim.uchi.values, clim.omega.values, CLIM_QUIVER_REFERENCE
    )
    q_a = draw_arrows(ax_a, clim.uchi.values, clim.omega.values, scale_a)
    add_quiver_key(
        ax_a, q_a, reference_a,
        f"{reference_a:g} m s$^{{-1}}$ (horizontal)",
    )

    decorate(ax_a)
    ax_a.set_title(
        f"(a) Climatological Walker circulation ({START_YEAR+1}–{END_YEAR+1})",
        loc="left", pad=24,
    )
    colorbar_a = fig.colorbar(
        image_a, ax=ax_a, orientation="horizontal",
        pad=0.19, fraction=0.075, aspect=32,
    )
    colorbar_a.set_label(r"Mass streamfunction ($10^{10}$ kg s$^{-1}$)")

    # Panel (b): regression of lag-9 Walker circulation fields onto SWIDI.
    reg_psi = reg.psi_slope.values / 1e10
    reg_limit = max(float(np.nanmax(np.abs(reg_psi))), 1e-6)
    reg_levels = MaxNLocator(nbins=11, symmetric=True).tick_values(
        -reg_limit, reg_limit
    )
    image_b = ax_b.contourf(
        lon, pressure, reg_psi,
        levels=reg_levels, cmap="RdBu_r", extend="both",
    )

    # Overlay climatological mass-streamfunction contours for context.
    contour_limit = float(np.nanmax(np.abs(clim_psi)))
    if np.isfinite(contour_limit) and contour_limit > 0:
        contour_levels = contour_limit * np.array(
            [-0.75, -0.50, -0.25, 0.25, 0.50, 0.75]
        )
        ax_b.contour(
            lon, pressure, clim_psi,
            levels=contour_levels, colors="0.45",
            linewidths=0.65,
            linestyles=[
                "dashed" if value < 0 else "solid"
                for value in contour_levels
            ],
            zorder=2,
        )

    # Pointwise HAC significance of the mass-streamfunction regression.
    if SHOW_POINTWISE_DOTS:
        xx, yy = np.meshgrid(lon, pressure)
        significant = reg.psi_p.values < POINTWISE_ALPHA
        significant[:, np.arange(len(lon)) % 3 != 0] = False
        ax_b.scatter(
            xx[significant], yy[significant],
            s=3, c="black", alpha=0.65, linewidths=0, zorder=3,
        )

    scale_b, reference_b = get_quiver_scale(
        reg.uchi_slope.values,
        reg.omega_slope.values,
        REG_QUIVER_REFERENCE,
    )
    q_b = draw_arrows(
        ax_b, reg.uchi_slope.values, reg.omega_slope.values, scale_b
    )
    add_quiver_key(
        ax_b, q_b, reference_b,
        f"{reference_b:g} m s$^{{-1}}$ per SD SWIDI",
    )

    decorate(ax_b)
    ax_b.set_title(
        "(b) SWIDI regression of Walker circulation (lag-9 response window)",
        loc="left", pad=24,
    )
    colorbar_b = fig.colorbar(
        image_b, ax=ax_b, orientation="horizontal",
        pad=0.19, fraction=0.075, aspect=32,
    )
    colorbar_b.set_label(
        r"Regression of mass streamfunction "
        r"($10^{10}$ kg s$^{-1}$ per 1 SD SWIDI)"
    )

    note = (
        "Arrows: divergent zonal wind and display-scaled vertical velocity "
        f"(-{OMEGA_DISPLAY_FACTOR:g} × omega). "
        "Panel (b) dots: pointwise two-sided HAC p < "
        f"{POINTWISE_ALPHA:g}; field significance is not assessed."
    )
    fig.supxlabel(note, fontsize=8)

    suffix = "_SYNTHETIC_DEMO" if demo else ""
    figure_stem = f"Walker_climatology_and_SWIDI_lag9{suffix}"
    fig.savefig(
        outdir / f"{figure_stem}.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
    )
    if SAVE_PDF:
        fig.savefig(outdir / f"{figure_stem}.pdf", bbox_inches="tight")
    plt.close(fig)



def synthetic_demo(outdir):
    """已知lag9年度窗口的理想化剖面；跳过全球风分解，不冒充真实观测。"""
    rng = np.random.default_rng(20261030)
    dates = pd.date_range(f"{START_YEAR}-01-01", f"{END_YEAR+1}-12-01", freq="MS")
    p = np.array([100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000.])
    lon = np.arange(100, 281, 2.5)
    s = (p-100)/900
    phase = np.deg2rad(lon-180)
    u0 = 3*np.cos(np.pi*s[:, None])*np.cos(phase[None, :])
    w0 = 3*90_000/(np.pi*EARTH_RADIUS)*np.sin(np.pi*s[:, None])*np.sin(phase[None, :])
    years = np.arange(START_YEAR, END_YEAR+1)
    x = rng.normal(size=len(years))
    for i in range(1, len(x)):
        x[i] = 0.4*x[i-1]+x[i]
    x = detrend(x)
    x = (x-x.mean())/x.std(ddof=1)
    # y年的SWID注入y+1年1-12月的环流；相邻窗口因平均时段重叠也会有关联。
    lookup = dict(zip(years+1, x))
    lagged = np.array([lookup.get(int(y), 0.0) for y in dates.year])
    seasonal = np.sin(2*np.pi*np.arange(len(dates))/12)
    factor = 1-0.20*lagged+0.08*seasonal
    u = factor[:, None, None]*u0 + rng.normal(scale=0.05, size=(len(dates), len(p), len(lon)))
    w = factor[:, None, None]*w0 + rng.normal(scale=0.0002, size=u.shape)
    coords = {"time": dates, "level": p, "lon": lon}
    ua = xr.DataArray(u, dims=("time", "level", "lon"), coords=coords)
    wa = xr.DataArray(w, dims=ua.dims, coords=coords)
    raw = xr.Dataset({"uchi": ua, "omega": wa, "psi": mass_streamfunction(ua, *LAT_BAND)})
    index = pd.Series(x, index=years)
    index.attrs = {"raw_mean": 0.0, "raw_sd_ddof1": 1.0}
    return analyse(raw, index, outdir, demo=True)


def self_test():
    for unit in ("Pascal/s", "Pa s-1", "Pa s**-1", "Pa/s"):
        test = xr.DataArray([-.02, .01], attrs={"units": unit})
        np.testing.assert_allclose(omega_pa_per_second(test), [-.02, .01])
    test = xr.DataArray([-.0002, .0001], attrs={"units": "hPa/s"})
    np.testing.assert_allclose(omega_pa_per_second(test), [-.02, .01])
    da = xr.DataArray(np.full((2, 3, 5, 2), 2.0), dims=("time", "level", "lat", "lon"),
                      coords={"time": pd.date_range("2000-01-01", periods=2, freq="MS"),
                              "level": [100., 500., 1000.], "lat": [-10., -4., 0., 4., 10.], "lon": [100., 180.]})
    avg = latitude_mean(da, -5, 5)
    np.testing.assert_allclose(avg, 2)
    psi = mass_streamfunction(avg)
    expected = EARTH_RADIUS*np.deg2rad(10)/GRAVITY*2*90_000
    np.testing.assert_allclose(psi.sel(level=1000), expected)
    np.testing.assert_allclose(psi.sel(level=100), 0)
    years = np.arange(START_YEAR, END_YEAR+1)
    plan = window_calendar(years)
    # Verify the lag-9 response windows against the explicitly defined calendar.
    if (START_YEAR == 1969 and END_YEAR == 2020 and SWID_START_MONTH == 4
            and LAGS_MONTHS == (9,)):
        first = plan[(plan.lag_months == 9) & (plan.reference_year == 1969)].iloc[0]
        last = plan[(plan.lag_months == 9) & (plan.reference_year == 2020)].iloc[0]
        assert (first.field_start, first.field_end) == ("1970-01", "1970-12")
        assert (last.field_start, last.field_end) == ("2021-01", "2021-12")
        assert (plan.groupby("lag_months").size() == 52).all()
    dates = pd.date_range(f"{START_YEAR}-01-01", f"{END_YEAR+1}-12-01", freq="MS")
    # 月值为连续月序号，其12月平均有独立的解析答案。
    calendar_field = xr.Dataset({"test": (("time", "level", "lon"),
        np.arange(len(dates), dtype=float)[:, None, None])},
        coords={"time": dates, "level": [500.], "lon": [180.]})
    annual = annual_window_means(calendar_field, plan)
    for row in plan.itertuples(index=False):
        offset = (pd.Period(row.field_start, freq="M")-pd.Period(dates[0], freq="M")).n
        actual = annual.test.sel(lag=row.lag_months, year=row.reference_year).item()
        np.testing.assert_allclose(actual, offset+5.5)
    broken = calendar_field.isel(time=np.arange(len(dates)) != 15)
    try:
        annual_window_means(broken, plan)
    except ValueError as exc:
        assert "incomplete" in str(exc)
    else:
        raise AssertionError("Missing months must raise an error; samples must not be silently shifted or dropped.")
    r = np.random.default_rng(17)
    xx = r.normal(size=240)
    yy = 1.3+2.5*xx[:, None] + r.normal(scale=0.02, size=(240, 2))
    beta, se, pv = regression_hac(xx, yy, 12)
    np.testing.assert_allclose(beta, 2.5, atol=0.01)
    assert (se > 0).all() and (pv < 1e-6).all()
    # 与OLS独立求解比较系数；不同HAC阶数不应改变OLS系数。
    direct = np.linalg.lstsq(np.c_[np.ones(len(xx)), xx], yy, rcond=None)[0][1]
    np.testing.assert_allclose(beta, direct)
    np.testing.assert_allclose(beta, regression_hac(xx, yy, 1)[0])
    try:
        vectorwind_backend()
    except ImportError:
        print("SKIP: no spherical backend installed; use --check-backend after installing one")
    else:
        check_spherical_backend()
    # 用完整矩阵sandwich公式独立核对HAC标准误。
    design = np.c_[np.ones(len(xx)), xx]
    coeff = np.linalg.lstsq(design, yy, rcond=None)[0]
    resid = yy-design@coeff
    bread = np.linalg.inv(design.T@design)
    for j in range(yy.shape[1]):
        scores = design*resid[:, j, None]
        meat = scores.T@scores
        for k in range(1, 13):
            cross = scores[k:].T@scores[:-k]
            meat += (1-k/13)*(cross+cross.T)
        covariance = bread@meat@bread*len(xx)/(len(xx)-2)
        np.testing.assert_allclose(se[j], np.sqrt(covariance[1, 1]), rtol=1e-10)
    print("PASS: 12-month windows, 52 annual samples, 2021-12 endpoint, missing-month rejection,")
    print("      latitude width, pressure integration, top boundary, OLS and independent HAC covariance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--check-backend", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.check_backend:
        check_spherical_backend()
    elif args.audit_only:
        outdir = args.output or OUTPUT_DIR
        outdir.mkdir(parents=True, exist_ok=True)
        calendar = window_calendar(np.arange(START_YEAR, END_YEAR+1))
        print_calendar(calendar)
        calendar.to_csv(outdir/"calendar_pairing_plan.csv", index=False, encoding="utf-8-sig")
        print(f"配对计划已保存：{outdir.resolve()}")
    elif args.demo:
        synthetic_demo(args.output or Path("walker_synthetic_demo"))
    else:
        swidi = read_index(INDEX_CSV)
        print_calendar(window_calendar(swidi.index))
        analyse(load_equatorial_fields(), swidi, args.output or OUTPUT_DIR)
