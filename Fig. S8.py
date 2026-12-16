#DSAD-YFT CPUE expanding-window conditional hindcasts
# -*- coding: utf-8 -*-
"""
DSAD-YFT CPUE expanding-window conditional hindcasts
===================================================

Fifteen forecasting schemes (evaluated over the years specified in VALIDATION_WINDOWS):
    The original seven schemes are retained, and eight schemes using ENSO(t)
    are added. The eight added schemes comprise four baselines and their
    corresponding DSAD(t-1)-augmented versions.

New ENSO(t) schemes:
    ENSO(t)
    ENSO(t) + CPUE(t-1)
    ENSO(t) + ENSO(t-1)
    ENSO(t) + ENSO(t-1) + CPUE(t-1)
    Each of the four schemes above is also fitted with DSAD(t-1).

Input CSV columns:
    year, YFT_CPUE, N34_1970, N34, DSADI

Assumed input alignment:
    YFT_CPUE : regional-mean YFT CPUE anomaly in year t
    N34_1970 : Niño 3.4 index in year t
    N34      : Niño 3.4 index in year t-1
    DSADI    : DSAD index in year t-1

IMPORTANT INTERPRETATION:
    Models containing ENSO(t) are contemporaneous conditional hindcasts,
    because the target-year ENSO index is used to estimate YFT CPUE(t).
    They are not one-year-ahead operational forecasts available before year t.

CPUE(t-1) is matched by calendar year, not by shifting rows after
dropping missing values.

All fitted models:
    - use OLS with an intercept;
    - estimate predictor means and standard deviations from training
      data at each forecast origin only;
    - use the same common complete-case training years at each origin.

The paired individual-year (non-block) bootstrap intervals are approximate
conditional intervals based on the already-generated paired forecast errors.
Each validation year is resampled independently with replacement, using the
same resampled indices for both models. Models are not refitted within
bootstrap resamples, so model-fitting uncertainty is not included. This
procedure does not preserve temporal autocorrelation and therefore relies
on an approximate independence assumption for the resampled annual errors.
The validation period is configurable through VALIDATION_WINDOWS.

The figure output includes one combined figure with RMSE and Delta RMSE panels.
No time-series line plots or annual forecast-error line plots are generated.

IMPORTANT:
If detrending, standardization, EOF estimation, index-region selection, or
other preprocessing used the full record, interpret the results as
conditional hindcasts given those preprocessed series, not fully
leakage-free operational forecasts.

The script prints model performance, paired comparisons, fold-wise
coefficients, predictions, and training-window information. All stdout/stderr
messages are saved to full_analysis_log.txt. PNG figures are exported at
500 dpi, with vector PDF versions.
"""

from pathlib import Path
import json
import sys
import platform
import warnings
import traceback

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# 0. USER SETTINGS
# =============================================================================

INPUT_CSV = Path("input_data.csv")
OUTPUT_DIR = Path("hindcast_results")

VALIDATION_WINDOWS = [
    (2000, 2021),
]

TRAIN_START_YEAR = None       # None = all eligible years before target year
MIN_TRAIN_ROWS = 20

YEAR_COLUMN = "year"
CPUE_COLUMN = "YFT_CPUE"
ENSO_T0_COLUMN = "N34_1970"   # ENSO(t)
ENSO_T1_COLUMN = "N34"        # ENSO(t-1)
DSAD_T1_COLUMN = "DSADI"      # DSAD(t-1)

BOOTSTRAP_REPS = 5000
RANDOM_SEED = 20261207

MAKE_FIGURES = True
SHOW_FIGURES = True           # True: display figures directly in Python/Spyder
SAVE_PNG = True
SAVE_PDF = True
FIGURE_DPI = 500
LOG_FILENAME = "full_analysis_log.txt"

PRINT_ALL_PREDICTIONS = True
PRINT_ALL_COEFFICIENTS = True
PRINT_ALL_TRAINING_WINDOWS = True
PRINT_ALL_PAIRED_COMPARISONS = True

PREPROCESSING_NOTE = (
    "Input climate indices and CPUE anomalies are used as supplied. If "
    "detrending, standardization, EOF estimation, index selection, or other "
    "preprocessing used the full record, results are conditional hindcasts "
    "given those series, not fully leakage-free operational forecasts. "
    "Models using ENSO(t) additionally condition on target-year ENSO and "
    "must not be interpreted as forecasts issued before year t."
)


# =============================================================================
# 1. MODEL DEFINITIONS
# =============================================================================

# All models use OLS with an intercept. CPUE(t-1) is matched by calendar year.
# Models containing ENSO(t) are contemporaneous conditional hindcasts.

MODEL_FEATURES = {
    # Original seven schemes (retained)
    "M0_CPUE_OLS": ["CPUE_lag1"],
    "ENSO_t1": ["N34_lag1"],
    "DSAD_t1": ["DSADI_lag1"],
    "ENSO_t1_DSAD": ["N34_lag1", "DSADI_lag1"],
    "M1_CPUE_DSAD": ["CPUE_lag1", "DSADI_lag1"],
    "A2_CPUE_ENSO_t1": ["CPUE_lag1", "N34_lag1"],
    "A2_CPUE_ENSO_t1_DSAD": ["CPUE_lag1", "N34_lag1", "DSADI_lag1"],

    # Four new ENSO(t) baseline schemes
    "ENSO_t0": ["N34_t0"],
    "ENSO_t0_CPUE": ["N34_t0", "CPUE_lag1"],
    "ENSO_t0_ENSO_t1": ["N34_t0", "N34_lag1"],
    "ENSO_t0_ENSO_t1_CPUE": ["N34_t0", "N34_lag1", "CPUE_lag1"],

    # The same four schemes with DSAD(t-1) added
    "ENSO_t0_DSAD": ["N34_t0", "DSADI_lag1"],
    "ENSO_t0_CPUE_DSAD": ["N34_t0", "CPUE_lag1", "DSADI_lag1"],
    "ENSO_t0_ENSO_t1_DSAD": ["N34_t0", "N34_lag1", "DSADI_lag1"],
    "ENSO_t0_ENSO_t1_CPUE_DSAD": [
        "N34_t0", "N34_lag1", "CPUE_lag1", "DSADI_lag1"
    ],
}

MODELS = list(MODEL_FEATURES.keys())

# Fixed order for the RMSE bar chart, following the user's requested sequence:
# a=ENSO(t), b=ENSO(t-1), c=CPUE(t-1), d=DSAD(t-1)
# a, b, d, c, a+d, b+d, c+d, a+b, a+b+d, a+c, a+c+d,
# b+c, b+c+d, a+b+c, a+b+c+d
BAR_MODEL_ORDER = [
    "ENSO_t0",                         # a
    "ENSO_t1",                         # b
    "DSAD_t1",                         # d
    "M0_CPUE_OLS",                     # c
    "ENSO_t0_DSAD",                    # a + d
    "ENSO_t1_DSAD",                    # b + d
    "M1_CPUE_DSAD",                   # c + d
    "ENSO_t0_ENSO_t1",                 # a + b
    "ENSO_t0_ENSO_t1_DSAD",            # a + b + d
    "ENSO_t0_CPUE",                    # a + c
    "ENSO_t0_CPUE_DSAD",               # a + c + d
    "A2_CPUE_ENSO_t1",                 # b + c
    "A2_CPUE_ENSO_t1_DSAD",            # b + c + d
    "ENSO_t0_ENSO_t1_CPUE",            # a + b + c
    "ENSO_t0_ENSO_t1_CPUE_DSAD",       # a + b + c + d
]

BAR_LABELS = {
    "DSAD_t1": "DSAD(t−1)",
    "ENSO_t1": "ENSO(t−1)",
    "ENSO_t1_DSAD": "ENSO(t−1) + DSAD(t−1)",
    "M0_CPUE_OLS": "CPUE(t−1) (OLS)",
    "M1_CPUE_DSAD": "CPUE(t−1) + DSAD(t−1)",
    "A2_CPUE_ENSO_t1": "CPUE(t−1) + ENSO(t−1)",
    "A2_CPUE_ENSO_t1_DSAD": "CPUE(t−1) + ENSO(t−1) + DSAD(t−1)",
    "ENSO_t0": "ENSO(t)",
    "ENSO_t0_CPUE": "ENSO(t) + CPUE(t−1)",
    "ENSO_t0_ENSO_t1": "ENSO(t) + ENSO(t−1)",
    "ENSO_t0_ENSO_t1_CPUE": "ENSO(t) + ENSO(t−1) + CPUE(t−1)",
    "ENSO_t0_DSAD": "ENSO(t) + DSAD(t−1)",
    "ENSO_t0_CPUE_DSAD": "ENSO(t) + CPUE(t−1) + DSAD(t−1)",
    "ENSO_t0_ENSO_t1_DSAD": "ENSO(t) + ENSO(t−1) + DSAD(t−1)",
    "ENSO_t0_ENSO_t1_CPUE_DSAD": (
        "ENSO(t) + ENSO(t−1) + CPUE(t−1) + DSAD(t−1)"
    ),
}

MODEL_LABELS = {
    "M0_CPUE_OLS": "M0: CPUE(t-1), OLS",
    "ENSO_t1": "ENSO(t-1) alone",
    "DSAD_t1": "DSAD(t-1) alone",
    "ENSO_t1_DSAD": "ENSO(t-1) + DSAD(t-1)",
    "M1_CPUE_DSAD": "M1: CPUE(t-1) + DSAD(t-1)",
    "A2_CPUE_ENSO_t1": "CPUE(t-1) + ENSO(t-1)",
    "A2_CPUE_ENSO_t1_DSAD": "CPUE(t-1) + ENSO(t-1) + DSAD(t-1)",
    "ENSO_t0": "ENSO(t) alone",
    "ENSO_t0_CPUE": "ENSO(t) + CPUE(t-1)",
    "ENSO_t0_ENSO_t1": "ENSO(t) + ENSO(t-1)",
    "ENSO_t0_ENSO_t1_CPUE": "ENSO(t) + ENSO(t-1) + CPUE(t-1)",
    "ENSO_t0_DSAD": "ENSO(t) + DSAD(t-1)",
    "ENSO_t0_CPUE_DSAD": "ENSO(t) + CPUE(t-1) + DSAD(t-1)",
    "ENSO_t0_ENSO_t1_DSAD": "ENSO(t) + ENSO(t-1) + DSAD(t-1)",
    "ENSO_t0_ENSO_t1_CPUE_DSAD": (
        "ENSO(t) + ENSO(t-1) + CPUE(t-1) + DSAD(t-1)"
    ),
}

PLOT_LABELS = BAR_LABELS.copy()

# Retain the six user-specified core colours and use related tints/shades
# for the additional ENSO(t) schemes.
MODEL_COLORS = {
    "M0_CPUE_OLS": "#C55645",
    "M1_CPUE_DSAD": "#972D36",
    "A2_CPUE_ENSO_t1": "#73ABCF",
    "A2_CPUE_ENSO_t1_DSAD": "#354898",
    "ENSO_t1": "#FAAE5F",
    "DSAD_t1": "#6B6B6B",
    "ENSO_t1_DSAD": "#A8B4DB",
    "ENSO_t0": "#D98B7D",
    "ENSO_t0_CPUE": "#A9CFE3",
    "ENSO_t0_ENSO_t1": "#F7C98F",
    "ENSO_t0_ENSO_t1_CPUE": "#969696",
    "ENSO_t0_DSAD": "#B34C5A",
    "ENSO_t0_CPUE_DSAD": "#4777AE",
    "ENSO_t0_ENSO_t1_DSAD": "#D99A45",
    "ENSO_t0_ENSO_t1_CPUE_DSAD": "#383838",
}

FEATURE_LABELS = {
    "CPUE_lag1": "CPUE(t-1)",
    "N34_t0": "ENSO(t)",
    "N34_lag1": "ENSO(t-1)",
    "DSADI_lag1": "DSAD(t-1)",
}

# All models use the same complete-case years for fair comparisons.
ALL_REQUIRED_COLUMNS = [
    "YFT_CPUE", "CPUE_lag1", "N34_t0", "N34_lag1", "DSADI_lag1"
]

# Positive Delta_RMSE means the candidate (DSAD-added) model has lower RMSE.
PAIRED_COMPARISONS = [
    # Original DSAD increment comparisons
    (
        "M0_CPUE_OLS", "M1_CPUE_DSAD",
        "Added_DSAD_beyond_M0_CPUE_OLS"
    ),
    (
        "A2_CPUE_ENSO_t1", "A2_CPUE_ENSO_t1_DSAD",
        "Added_DSAD_beyond_A2_ENSO_t1"
    ),
    (
        "ENSO_t1", "ENSO_t1_DSAD",
        "Added_DSAD_beyond_ENSO_t1_alone"
    ),

    # New ENSO(t)-based DSAD increment comparisons
    (
        "ENSO_t0", "ENSO_t0_DSAD",
        "Added_DSAD_beyond_ENSO_t0_alone"
    ),
    (
        "ENSO_t0_CPUE", "ENSO_t0_CPUE_DSAD",
        "Added_DSAD_beyond_ENSO_t0_CPUE"
    ),
    (
        "ENSO_t0_ENSO_t1", "ENSO_t0_ENSO_t1_DSAD",
        "Added_DSAD_beyond_ENSO_t0_ENSO_t1"
    ),
    (
        "ENSO_t0_ENSO_t1_CPUE", "ENSO_t0_ENSO_t1_CPUE_DSAD",
        "Added_DSAD_beyond_ENSO_t0_ENSO_t1_CPUE"
    ),

    # Retain the original comparisons of adding ENSO(t-1)
    (
        "M0_CPUE_OLS", "A2_CPUE_ENSO_t1",
        "Added_ENSO_t1_beyond_M0"
    ),
    (
        "M1_CPUE_DSAD", "A2_CPUE_ENSO_t1_DSAD",
        "Added_ENSO_t1_beyond_M1"
    ),
]

# =============================================================================
# 2. GENERAL UTILITIES
# =============================================================================

def print_section(title):
    line = "=" * 100
    print("\n" + line)
    print(title)
    print(line)


def print_dataframe(title, df, max_rows=None, float_format="%.5f"):
    print(f"\n--- {title} ---")
    if df is None or len(df) == 0:
        print("[No rows]")
        return
    with pd.option_context(
        "display.max_rows", max_rows if max_rows is not None else None,
        "display.max_columns", None,
        "display.width", 240,
        "display.max_colwidth", 80,
    ):
        print(df.to_string(index=False, float_format=lambda x: float_format % x))


def save_figure(fig, outdir, stem):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if SAVE_PNG:
        path = outdir / f"{stem}.png"
        fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"[Figure saved] {path}")
    if SAVE_PDF:
        path = outdir / f"{stem}.pdf"
        fig.savefig(path, bbox_inches="tight")
        print(f"[Figure saved] {path}")


# =============================================================================
# 3. READ AND ALIGN INPUT DATA
# =============================================================================

def read_input(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Input CSV not found:\n{path}\n"
            "Please edit INPUT_CSV in section 0."
        )

    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="gb18030")

    return df


def prepare_data(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected in the input CSV.")

    required_original = [
        YEAR_COLUMN,
        CPUE_COLUMN,
        ENSO_T0_COLUMN,
        ENSO_T1_COLUMN,
        DSAD_T1_COLUMN,
    ]

    missing = [col for col in required_original if col not in df.columns]
    if missing:
        raise ValueError(
            f"Missing input columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    if len(set(required_original)) != len(required_original):
        raise ValueError("The five input column names must be different.")

    df = df[required_original].rename(columns={
        YEAR_COLUMN: "year",
        CPUE_COLUMN: "YFT_CPUE",
        ENSO_T0_COLUMN: "N34_t0",
        ENSO_T1_COLUMN: "N34_lag1",
        DSAD_T1_COLUMN: "DSADI_lag1",
    })

    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="raise")

    years = df["year"].to_numpy(dtype=float)
    if (
        not np.all(np.isfinite(years))
        or np.any(years != np.floor(years))
    ):
        raise ValueError("The year column must contain integer, non-missing years.")

    df["year"] = df["year"].astype(int)

    if df["year"].duplicated().any():
        duplicates = df.loc[df["year"].duplicated(False), "year"].tolist()
        raise ValueError(f"Duplicate target years found: {duplicates}")

    df = df.sort_values("year").reset_index(drop=True)

    numeric_cols = [c for c in df.columns if c != "year"]
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    # Match CPUE(t-1) by previous calendar year.
    cpue_by_year = df.set_index("year")["YFT_CPUE"]
    df["CPUE_lag1"] = cpue_by_year.reindex(df["year"] - 1).to_numpy()

    df["CPUE_lag_year"] = df["year"] - 1
    df["ENSO_t0_year_assumed"] = df["year"]
    df["ENSO_t1_year_assumed"] = df["year"] - 1
    df["DSAD_t1_year_assumed"] = df["year"] - 1

    df["eligible_common"] = df[ALL_REQUIRED_COLUMNS].notna().all(axis=1)

    return df


def print_input_diagnostics(data, input_csv):
    print_section("INPUT DATA AND ALIGNMENT DIAGNOSTICS")

    print(f"Input CSV: {Path(input_csv).resolve()}")
    print(f"Python version: {sys.version.split()[0]}")
    print(f"Platform: {platform.platform()}")
    print(f"NumPy version: {np.__version__}")
    print(f"Pandas version: {pd.__version__}")
    print(f"Matplotlib version: {plt.matplotlib.__version__}")

    print(f"\\nNumber of rows: {len(data)}")
    print(f"Year range: {data['year'].min()}-{data['year'].max()}")
    print(f"Number of unique years: {data['year'].nunique()}")
    print(f"Number of common complete-case years: {int(data['eligible_common'].sum())}")

    print("\nInput variable alignment:")
    print("  YFT_CPUE  : target-year regional-mean YFT CPUE anomaly, year t")
    print("  N34_1970  : Niño 3.4 index at t")
    print("  N34       : Niño 3.4 index at t-1")
    print("  DSADI     : DSAD index at t-1")
    print("  CPUE_lag1 : YFT CPUE matched from the previous calendar year")

    print("\nMissing values after deriving CPUE(t-1):")
    missing = data[
        ["YFT_CPUE", "CPUE_lag1", "N34_t0", "N34_lag1", "DSADI_lag1"]
    ].isna().sum()
    print(missing.to_string())

    print("\nCommon complete-case year range:")
    common_years = data.loc[data["eligible_common"], "year"]
    if len(common_years):
        print(
            f"  First={common_years.min()}, last={common_years.max()}, "
            f"N={len(common_years)}"
        )
        print(f"  Complete-case years: {common_years.tolist()}")
    else:
        print("  No common complete-case years.")

    print("\nModel formulas:")
    for model in MODELS:
        terms = " + ".join(FEATURE_LABELS[x] for x in MODEL_FEATURES[model])
        print(f"  {model}: CPUE(t) = intercept + {terms} + error")

    print("\nValidation windows:")
    for start, end in VALIDATION_WINDOWS:
        print(f"  {start}-{end}: {end - start + 1} target years")

    print("\nPreprocessing caution:")
    print("  " + PREPROCESSING_NOTE)


# =============================================================================
# 4. OLS FITTING
# =============================================================================

def fit_predict_ols(train, test, features, model_name, target_year):
    """
    OLS with intercept.

    Predictors are standardized using training-set means and SDs only.
    Returned raw-unit coefficients are algebraically equivalent to fitting
    ordinary least squares directly to the unstandardized predictors.
    """
    x = train[features].to_numpy(dtype=float)
    y = train["YFT_CPUE"].to_numpy(dtype=float)
    x_new = test[features].to_numpy(dtype=float)

    if len(y) <= len(features) + 1:
        raise ValueError(
            f"Insufficient training sample for {model_name} at {target_year}: "
            f"N={len(y)}, predictors={len(features)}."
        )

    means = x.mean(axis=0)
    scales = x.std(axis=0, ddof=0)
    y_sd = float(np.std(y, ddof=0))

    tolerance = (
        100 * np.finfo(float).eps
        * np.maximum(1.0, np.max(np.abs(x), axis=0))
    )
    if np.any(scales <= tolerance):
        bad = [features[i] for i in np.where(scales <= tolerance)[0]]
        raise ValueError(
            f"Insufficient variation in predictors {bad} "
            f"for {model_name}, target year {target_year}."
        )

    z = (x - means) / scales
    z_new = (x_new - means) / scales

    design = np.column_stack([np.ones(len(z)), z])
    new_design = np.r_[1.0, z_new]

    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)

    if rank < design.shape[1]:
        raise ValueError(
            f"Perfect or near-perfect collinearity in {model_name}, "
            f"target year {target_year}. Features={features}"
        )

    prediction = float(new_design @ beta)

    # Convert standardized-predictor coefficients to original input units.
    raw_slopes = beta[1:] / scales
    raw_intercept = float(beta[0] - raw_slopes @ means)

    coefficient_records = [{
        "test_year": int(target_year),
        "Model": model_name,
        "Term": "Intercept",
        "Coefficient_raw_units": raw_intercept,
        "Coefficient_per_SD_predictor": np.nan,
        "Fully_standardized_beta": np.nan,
        "Training_predictor_mean": np.nan,
        "Training_predictor_SD": np.nan,
        "Training_response_SD": y_sd,
        "N_train": int(len(train)),
    }]

    for j, feature in enumerate(features):
        beta_per_sd = float(beta[j + 1])
        fully_standardized = (
            float(beta_per_sd / y_sd) if y_sd > 0 else np.nan
        )

        coefficient_records.append({
            "test_year": int(target_year),
            "Model": model_name,
            "Term": feature,
            "Coefficient_raw_units": float(raw_slopes[j]),
            "Coefficient_per_SD_predictor": beta_per_sd,
            "Fully_standardized_beta": fully_standardized,
            "Training_predictor_mean": float(means[j]),
            "Training_predictor_SD": float(scales[j]),
            "Training_response_SD": y_sd,
            "N_train": int(len(train)),
        })

    return prediction, coefficient_records


# =============================================================================
# 5. EXPANDING-WINDOW CONDITIONAL HINDCASTS
# =============================================================================

def expanding_hindcast(
    data,
    start,
    end,
    min_train=20,
    train_start=None,
):
    if start > end:
        raise ValueError("Validation start year must not exceed end year.")

    requested_years = np.arange(start, end + 1)
    available_years = set(data["year"].tolist())
    absent = sorted(set(requested_years) - available_years)

    if absent:
        raise ValueError(f"Missing target years in input CSV: {absent}")

    indexed = data.set_index("year")

    test_rows = indexed.loc[requested_years]
    invalid = test_rows.index[
        ~test_rows["eligible_common"]
    ].tolist()

    if invalid:
        raise ValueError(
            "Validation years lack one or more required values "
            "(CPUE, CPUE(t-1), ENSO(t), ENSO(t-1), or DSAD(t-1)): "
            f"{invalid}. No interpolation or silent deletion is performed."
        )

    prediction_rows = []
    coefficient_rows = []
    training_window_rows = []

    for target_year in requested_years:
        test = indexed.loc[target_year]

        eligible = (
            data["year"].lt(target_year)
            & data["eligible_common"]
        )

        if train_start is not None:
            eligible &= data["year"].ge(train_start)

        train = data.loc[eligible].copy()
        train = train.sort_values("year")

        if len(train) < min_train:
            raise ValueError(
                f"Only {len(train)} common complete-case training years "
                f"are available for target year {target_year}; "
                f"minimum required is {min_train}."
            )

        if not train["year"].lt(target_year).all():
            raise RuntimeError(
                "Training data include the target year or a future year."
            )

        row = {
            "year": int(target_year),
            "Observed": float(test["YFT_CPUE"]),
            "CPUE_lag1": float(test["CPUE_lag1"]),
            "N34_t0": float(test["N34_t0"]),
            "N34_lag1": float(test["N34_lag1"]),
            "DSADI_lag1": float(test["DSADI_lag1"]),
            "train_start_year": int(train["year"].min()),
            "train_end_year": int(train["year"].max()),
            "N_train_common": int(len(train)),
        }

        # Every model, including M0, is fitted by OLS with an intercept.
        for model, features in MODEL_FEATURES.items():
            prediction, records = fit_predict_ols(
                train=train,
                test=test,
                features=features,
                model_name=model,
                target_year=target_year,
            )
            row[model] = prediction
            coefficient_rows.extend(records)

        training_years = train["year"].astype(int).tolist()
        training_window_rows.append({
            "test_year": int(target_year),
            "train_start_year": int(train["year"].min()),
            "train_end_year": int(train["year"].max()),
            "N_train_common": int(len(train)),
            "training_target_years": ",".join(map(str, training_years)),
        })

        prediction_rows.append(row)

    predictions = pd.DataFrame(prediction_rows)

    for model in MODELS:
        predictions[f"{model}_error"] = (
            predictions[model] - predictions["Observed"]
        )

    return (
        predictions,
        pd.DataFrame(coefficient_rows),
        pd.DataFrame(training_window_rows),
    )


# =============================================================================
# 6. PERFORMANCE METRICS
# =============================================================================

def performance_table(predictions):
    observed = predictions["Observed"].to_numpy(dtype=float)

    m0_prediction = predictions["M0_CPUE_OLS"].to_numpy(dtype=float)
    mse_m0 = float(np.mean((m0_prediction - observed) ** 2))

    rows = []

    for model in MODELS:
        predicted = predictions[model].to_numpy(dtype=float)
        error = predicted - observed
        mse = float(np.mean(error ** 2))

        forecast_r = np.nan
        if (
            len(observed) > 1
            and np.std(observed) > 0
            and np.std(predicted) > 0
        ):
            forecast_r = float(np.corrcoef(observed, predicted)[0, 1])

        rows.append({
            "Model": model,
            "Forecasting_scheme": MODEL_LABELS[model],
            "N_test": int(len(observed)),
            "First_test_year": int(predictions["year"].min()),
            "Last_test_year": int(predictions["year"].max()),
            "Forecast_r": forecast_r,
            "MSE": mse,
            "RMSE": float(np.sqrt(mse)),
            "MAE": float(np.mean(np.abs(error))),
            "Bias_pred_minus_obs": float(np.mean(error)),
            "MSE_skill_vs_M0": (
                float(1 - mse / mse_m0) if mse_m0 > 0 else np.nan
            ),
        })

    return pd.DataFrame(rows)


# =============================================================================
# 7. PAIRED COMPARISONS AND INDIVIDUAL-YEAR (NON-BLOCK) BOOTSTRAP
# =============================================================================

def paired_comparisons(
    predictions,
    reps=5000,
    seed=20261207,
):
    """
    Compare paired out-of-sample forecast errors using an individual-year
    paired bootstrap (without blocks).

    Each validation year is sampled independently with replacement.
    The same resampled year indices are applied to the reference and
    candidate models, preserving the pairing between their forecast errors.

    Important assumptions and limitations:
      1. This non-block procedure does not preserve serial dependence between
         adjacent validation years. Its interpretation therefore relies on
         annual paired losses being approximately independent.
      2. Forecast models are not refitted in bootstrap replicates. The
         intervals are conditional on the already-generated hindcasts and
         do not include training-stage parameter-estimation uncertainty.
    """
    if reps < 0 or (0 < reps < 200):
        raise ValueError("BOOTSTRAP_REPS must be 0 or at least 200.")

    n = len(predictions)
    years = predictions["year"].to_numpy(dtype=int)

    if reps == 0:
        status = "disabled"
        indices = None
    elif n < 8:
        status = "skipped_fewer_than_8_years"
        indices = None
    elif len(np.unique(years)) != n:
        status = "skipped_duplicate_validation_years"
        indices = None
    else:
        status = "paired_individual_year_non_block_bootstrap_conditional"
        rng = np.random.default_rng(seed)
        # Resample individual years with replacement. The same indices are
        # used for both models to preserve paired forecast-error comparisons.
        indices = rng.integers(0, n, size=(reps, n))

    observed = predictions["Observed"].to_numpy(dtype=float)
    rows = []

    for reference, candidate, purpose in PAIRED_COMPARISONS:
        err_ref = predictions[reference].to_numpy(dtype=float) - observed
        err_candidate = predictions[candidate].to_numpy(dtype=float) - observed

        loss_ref = err_ref ** 2
        loss_candidate = err_candidate ** 2

        mse_ref = float(loss_ref.mean())
        mse_candidate = float(loss_candidate.mean())
        rmse_ref = float(np.sqrt(mse_ref))
        rmse_candidate = float(np.sqrt(mse_candidate))

        mae_ref = float(np.mean(np.abs(err_ref)))
        mae_candidate = float(np.mean(np.abs(err_candidate)))

        # Lag-1 autocorrelation of the paired squared-loss difference is
        # reported as a diagnostic for the independence assumption. It is
        # descriptive only and is not used to alter the bootstrap procedure.
        loss_difference = loss_ref - loss_candidate
        if (
            len(loss_difference) > 2
            and np.std(loss_difference[:-1]) > 0
            and np.std(loss_difference[1:]) > 0
        ):
            lag1_acf_loss_difference = float(
                np.corrcoef(
                    loss_difference[:-1],
                    loss_difference[1:],
                )[0, 1]
            )
        else:
            lag1_acf_loss_difference = np.nan

        row = {
            "Comparison": purpose,
            "Reference": reference,
            "Candidate": candidate,
            "N_test": int(n),
            "RMSE_reference": rmse_ref,
            "RMSE_candidate": rmse_candidate,
            "Delta_RMSE_ref_minus_candidate": rmse_ref - rmse_candidate,
            "RMSE_reduction_percent": (
                100 * (1 - rmse_candidate / rmse_ref)
                if rmse_ref > 0 else np.nan
            ),
            "MAE_reference": mae_ref,
            "MAE_candidate": mae_candidate,
            "Delta_MAE_ref_minus_candidate": mae_ref - mae_candidate,
            "Delta_RMSE_CI95_low": np.nan,
            "Delta_RMSE_CI95_high": np.nan,
            "Delta_MSE": mse_ref - mse_candidate,
            "Delta_MSE_CI95_low": np.nan,
            "Delta_MSE_CI95_high": np.nan,
            "Bootstrap_prob_candidate_lower_RMSE": np.nan,
            "Lag1_ACF_paired_squared_loss_difference": lag1_acf_loss_difference,
            "CI_status": status,
            "Bootstrap_method": "Paired individual-year bootstrap; no blocks",
            "Bootstrap_reps_used": int(reps if indices is not None else 0),
        }

        if indices is not None:
            mse_ref_boot = loss_ref[indices].mean(axis=1)
            mse_candidate_boot = loss_candidate[indices].mean(axis=1)

            delta_rmse_boot = (
                np.sqrt(mse_ref_boot) - np.sqrt(mse_candidate_boot)
            )
            delta_mse_boot = mse_ref_boot - mse_candidate_boot

            ci_rmse = np.quantile(delta_rmse_boot, [0.025, 0.975])
            ci_mse = np.quantile(delta_mse_boot, [0.025, 0.975])

            row["Delta_RMSE_CI95_low"] = float(ci_rmse[0])
            row["Delta_RMSE_CI95_high"] = float(ci_rmse[1])
            row["Delta_MSE_CI95_low"] = float(ci_mse[0])
            row["Delta_MSE_CI95_high"] = float(ci_mse[1])
            row["Bootstrap_prob_candidate_lower_RMSE"] = float(
                np.mean(delta_rmse_boot > 0)
            )

        rows.append(row)

    return pd.DataFrame(rows)


# =============================================================================
# 8. TABLE FORMATTING
# =============================================================================

def paper_table(performance):
    return performance[
        [
            "Forecasting_scheme",
            "Forecast_r",
            "RMSE",
            "MAE",
            "MSE_skill_vs_M0",
        ]
    ].rename(columns={
        "Forecasting_scheme": "Forecasting scheme",
        "Forecast_r": "Forecast correlation",
        "MSE_skill_vs_M0": "MSE skill vs M0",
    })


def table_to_markdown(table):
    lines = [
        "| Forecasting scheme | Forecast correlation | RMSE | MAE | MSE skill vs M0 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for row in table.itertuples(index=False, name=None):
        scheme, corr, rmse, mae, skill = row
        vals = [
            f"{v:.4f}" if pd.notna(v) else "—"
            for v in (corr, rmse, mae, skill)
        ]
        lines.append("| " + " | ".join([scheme, *vals]) + " |")

    return "\n".join(lines) + "\n"


# =============================================================================
# 9. FIGURES
# =============================================================================

def set_plot_style():
    """Consistent, clean, publication-style plotting defaults."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 10,
        "axes.labelsize": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": False,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": FIGURE_DPI,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "lines.solid_capstyle": "round",
    })


def save_figure(fig, outdir, stem):
    """Save PNG at 500 dpi and also export a vector PDF."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if SAVE_PNG:
        path = outdir / f"{stem}.png"
        fig.savefig(
            path,
            dpi=FIGURE_DPI,
            bbox_inches="tight",
            facecolor="white",
            edgecolor="none",
        )
        print(f"[Figure saved, {FIGURE_DPI} dpi] {path}")

    if SAVE_PDF:
        path = outdir / f"{stem}.pdf"
        fig.savefig(
            path,
            bbox_inches="tight",
            facecolor="white",
            edgecolor="none",
        )
        print(f"[Vector PDF saved] {path}")


def primary_dsad_comparisons(comparisons):
    """
    Return the seven prespecified DSAD-increment comparisons in the requested
    order: single-predictor, two-predictor, and three-predictor baselines.
    """
    primary_names = [
        # Single predictor + DSAD(t-1)
        "Added_DSAD_beyond_ENSO_t0_alone",       # ENSO(t) + DSAD(t-1)
        "Added_DSAD_beyond_ENSO_t1_alone",       # ENSO(t-1) + DSAD(t-1)
        "Added_DSAD_beyond_M0_CPUE_OLS",         # CPUE(t-1) + DSAD(t-1)

        # Two predictors + DSAD(t-1)
        "Added_DSAD_beyond_ENSO_t0_ENSO_t1",     # ENSO(t) + ENSO(t-1) + DSAD(t-1)
        "Added_DSAD_beyond_ENSO_t0_CPUE",        # ENSO(t) + CPUE(t-1) + DSAD(t-1)
        "Added_DSAD_beyond_A2_ENSO_t1",          # ENSO(t-1) + CPUE(t-1) + DSAD(t-1)

        # Three predictors + DSAD(t-1)
        "Added_DSAD_beyond_ENSO_t0_ENSO_t1_CPUE",
    ]
    result = comparisons[
        comparisons["Comparison"].isin(primary_names)
    ].copy()
    order = {name: i for i, name in enumerate(primary_names)}
    result["_order"] = result["Comparison"].map(order)
    return result.sort_values("_order").drop(columns="_order")


def draw_rmse_delta_figure(performance, comparisons, outdir, window_label):
    """Create one figure with RMSE for all 15 schemes and seven DSAD increments."""
    set_plot_style()
    perf = (
        performance.set_index("Model")
        .loc[BAR_MODEL_ORDER]
        .reset_index()
    )
    comp = primary_dsad_comparisons(comparisons)

    comparison_labels = {
        "Added_DSAD_beyond_M0_CPUE_OLS":
            "CPUE(t−1) (OLS) → + DSAD(t−1)",
        "Added_DSAD_beyond_A2_ENSO_t1":
            "ENSO(t−1) + CPUE(t−1) → + DSAD(t−1)",
        "Added_DSAD_beyond_ENSO_t1_alone":
            "ENSO(t−1) → + DSAD(t−1)",
        "Added_DSAD_beyond_ENSO_t0_alone":
            "ENSO(t) → + DSAD(t−1)",
        "Added_DSAD_beyond_ENSO_t0_CPUE":
            "ENSO(t) + CPUE(t−1) → + DSAD(t−1)",
        "Added_DSAD_beyond_ENSO_t0_ENSO_t1":
            "ENSO(t) + ENSO(t−1) → + DSAD(t−1)",
        "Added_DSAD_beyond_ENSO_t0_ENSO_t1_CPUE":
            "ENSO(t) + ENSO(t−1) + CPUE(t−1) → + DSAD(t−1)",
    }

    comparison_to_candidate = {
        "Added_DSAD_beyond_M0_CPUE_OLS": "M1_CPUE_DSAD",
        "Added_DSAD_beyond_A2_ENSO_t1": "A2_CPUE_ENSO_t1_DSAD",
        "Added_DSAD_beyond_ENSO_t1_alone": "ENSO_t1_DSAD",
        "Added_DSAD_beyond_ENSO_t0_alone": "ENSO_t0_DSAD",
        "Added_DSAD_beyond_ENSO_t0_CPUE": "ENSO_t0_CPUE_DSAD",
        "Added_DSAD_beyond_ENSO_t0_ENSO_t1": "ENSO_t0_ENSO_t1_DSAD",
        "Added_DSAD_beyond_ENSO_t0_ENSO_t1_CPUE":
            "ENSO_t0_ENSO_t1_CPUE_DSAD",
    }

    fig, (ax_rmse, ax_delta) = plt.subplots(
        1, 2,
        figsize=(21.0, 9.0),
        gridspec_kw={"width_ratios": [1.22, 1.18]},
    )

    # Panel (a): out-of-sample RMSE across all 15 schemes.
    y_rmse = np.arange(len(perf))
    rmse_colors = [MODEL_COLORS[m] for m in perf["Model"]]
    bars = ax_rmse.barh(
        y_rmse,
        perf["RMSE"].to_numpy(float),
        color=rmse_colors,
        height=0.68,
        edgecolor="white",
        linewidth=0.7,
    )
    ax_rmse.set_yticks(
        y_rmse,
        [BAR_LABELS[m] for m in perf["Model"]],
    )
    ax_rmse.invert_yaxis()
    ax_rmse.tick_params(axis="y", labelsize=7.3)
    ax_rmse.set_xlabel("RMSE (lower is better)")
    ax_rmse.set_title("(a) Out-of-sample RMSE", loc="left", pad=10)
    ax_rmse.grid(axis="x", color="#E5E9EC", linewidth=0.8)
    ax_rmse.set_axisbelow(True)
    ax_rmse.bar_label(bars, fmt="%.3f", padding=3, fontsize=7.2)
    ax_rmse.margins(x=0.16)

    # Panel (b): DSAD additions ordered from single- to three-predictor baselines.
    y_delta = np.arange(len(comp))[::-1]
    delta = comp["Delta_RMSE_ref_minus_candidate"].to_numpy(float)
    low = comp["Delta_RMSE_CI95_low"].to_numpy(float)
    high = comp["Delta_RMSE_CI95_high"].to_numpy(float)

    ax_delta.axvline(
        0, color="#30383D", linewidth=1.0, linestyle="--", zorder=1
    )

    for i, yi in enumerate(y_delta):
        comparison_name = comp.iloc[i]["Comparison"]
        candidate_model = comparison_to_candidate.get(comparison_name)
        point_color = MODEL_COLORS.get(candidate_model, "#6B6B6B")

        if np.isfinite(low[i]) and np.isfinite(high[i]):
            ax_delta.hlines(
                yi, low[i], high[i],
                color=point_color, linewidth=2.5, zorder=2, alpha=0.9,
            )
            ax_delta.plot(
                [low[i], high[i]], [yi, yi], "|",
                color=point_color, markersize=10, markeredgewidth=1.4,
            )

        ax_delta.scatter(
            delta[i], yi, s=78, color=point_color,
            edgecolor="white", linewidth=0.9, zorder=3,
        )

        ci_text = (
            f"95% CI [{low[i]:.3f}, {high[i]:.3f}]"
            if np.isfinite(low[i]) and np.isfinite(high[i])
            else "95% CI unavailable"
        )
        ax_delta.annotate(
            f"{delta[i]:+.3f}  ({ci_text})",
            (delta[i], yi),
            xytext=(6, 8),
            textcoords="offset points",
            fontsize=7.0,
            color="#343A40",
        )

    ax_delta.set_yticks(
        y_delta,
        [comparison_labels.get(x, x) for x in comp["Comparison"]],
    )
    ax_delta.tick_params(axis="y", labelsize=7.5)
    ax_delta.set_xlabel(
        "ΔRMSE = RMSE(reference model) − RMSE(DSAD-added model)"
    )
    ax_delta.set_title(
        "(b) Incremental contribution of DSAD(t−1)",
        loc="left",
        pad=10,
    )
    ax_delta.grid(axis="x", color="#E5E9EC", linewidth=0.8)
    ax_delta.set_axisbelow(True)
    ax_delta.margins(x=0.25, y=0.48)

    fig.text(
        0.58, 0.025,
        "95% paired individual-year bootstrap CI; no temporal blocks. "
        "Positive ΔRMSE indicates lower error after adding DSAD.",
        fontsize=7.2,
        color="#4F565B",
        ha="left",
    )

    fig.suptitle(
        f"Out-of-sample conditional hindcast performance ({window_label})",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.subplots_adjust(
        left=0.24, right=0.99, top=0.94, bottom=0.14, wspace=0.58,
    )

    save_figure(
        fig, outdir,
        f"03_RMSE_and_Delta_RMSE_combined_{window_label}",
    )
    return fig

def make_window_figures(predictions, performance, comparisons, outdir, window_label):
    """Generate only the combined RMSE and Delta-RMSE figure.

    The two annual line plots (observed versus hindcast series, and annual
    forecast errors) are intentionally omitted. All hindcast calculations,
    performance metrics, paired comparisons, and tabular exports are retained.
    """
    draw_rmse_delta_figure(
        performance=performance,
        comparisons=comparisons,
        outdir=outdir,
        window_label=window_label,
    )


# =============================================================================
# 10. CONSOLE REPORTS
# =============================================================================

def print_model_performance(window_label, predictions, performance):
    print_section(f"FORECAST PERFORMANCE: {window_label}")

    print(f"Validation years: {predictions['year'].min()}-{predictions['year'].max()}")
    print(f"Number of verification years: {len(predictions)}")
    print(
        "M0 is an OLS-calibrated CPUE(t-1) model: "
        "CPUE(t) = intercept + beta1*CPUE(t-1) + error."
    )

    display = performance[
        [
            "Model",
            "Forecast_r",
            "RMSE",
            "MAE",
            "Bias_pred_minus_obs",
            "MSE_skill_vs_M0",
        ]
    ].copy()

    print_dataframe(
        "All fifteen models: forecast correlation, RMSE, MAE, bias, and MSE skill vs M0",
        display,
    )

    print("\nRankings:")
    for metric in ["RMSE", "MAE"]:
        ranking = performance.sort_values(metric)[
            ["Model", metric]
        ].reset_index(drop=True)
        ranking.insert(0, "Rank", np.arange(1, len(ranking) + 1))
        print_dataframe(f"Ranking by {metric} (lower is better)", ranking)


def print_full_predictions(window_label, predictions):
    if not PRINT_ALL_PREDICTIONS:
        return

    print_section(f"ALL YEAR-BY-YEAR PREDICTIONS: {window_label}")

    columns = [
        "year",
        "Observed",
        "CPUE_lag1",
        "N34_t0",
        "N34_lag1",
        "DSADI_lag1",
        *MODELS,
    ]
    print_dataframe("Observed values, predictors, and all model hindcasts",
                    predictions[columns])

    error_columns = [
        "year",
        *[f"{m}_error" for m in MODELS],
    ]
    print_dataframe("Year-by-year forecast errors (prediction - observation)",
                    predictions[error_columns])


def print_full_coefficients(window_label, coefficients):
    if not PRINT_ALL_COEFFICIENTS:
        return

    print_section(f"ALL EXPANDING-WINDOW OLS COEFFICIENTS: {window_label}")

    print(
        "Coefficient_raw_units: coefficient in original predictor units.\n"
        "Coefficient_per_SD_predictor: change in predicted CPUE for a 1-SD "
        "increase in that predictor, using the training-window SD.\n"
        "Fully_standardized_beta: predictor and response both standardized.\n"
        "Intercept is reported in original units."
    )

    print_dataframe(
        "Fold-wise intercepts and predictor coefficients",
        coefficients.sort_values(["test_year", "Model", "Term"]),
    )


def print_training_windows(window_label, training_windows):
    if not PRINT_ALL_TRAINING_WINDOWS:
        return

    print_section(f"EXPANDING TRAINING WINDOWS: {window_label}")

    display = training_windows.drop(columns=["training_target_years"]).copy()
    print_dataframe("Training period and sample size at each forecast origin", display)

    print("\nExact training target years used at each forecast origin:")
    for row in training_windows.itertuples(index=False):
        print(
            f"  Target {row.test_year}: N={row.N_train_common}; "
            f"training years={row.training_target_years}"
        )


def print_all_comparisons(window_label, comparisons):
    print_section(f"ALL PAIRED MODEL COMPARISONS: {window_label}")

    print(
        "Delta_RMSE = RMSE(reference) - RMSE(candidate).\n"
        "Positive Delta_RMSE means the candidate model has lower RMSE.\n"
        "Negative Delta_RMSE means the candidate model has higher RMSE.\n"
        "Bootstrap resamples individual years with replacement (no blocks); "
        "temporal autocorrelation is not preserved.\n"
        "Lag-1 ACF of paired squared-loss differences is reported as a "
        "diagnostic of the independence assumption."
    )

    if PRINT_ALL_PAIRED_COMPARISONS:
        print_dataframe("All paired comparisons and bootstrap intervals", comparisons)

    key = comparisons[
        comparisons["Comparison"].isin([
            "Added_DSAD_beyond_M0_CPUE_OLS",
            "Added_DSAD_beyond_A2_ENSO_t1",
            "Added_DSAD_beyond_ENSO_t1_alone",
            "Added_DSAD_beyond_ENSO_t0_alone",
            "Added_DSAD_beyond_ENSO_t0_CPUE",
            "Added_DSAD_beyond_ENSO_t0_ENSO_t1",
            "Added_DSAD_beyond_ENSO_t0_ENSO_t1_CPUE",
        ])
    ]

    print_dataframe("Seven primary tests of incremental DSAD prediction skill", key)


# =============================================================================
# 11. RUN THE CONFIGURED VALIDATION WINDOW(S)
# =============================================================================

def _run_analysis(input_csv=INPUT_CSV, output_dir=OUTPUT_DIR):
    input_csv = Path(input_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = read_input(input_csv)
    data = prepare_data(raw)

    print_input_diagnostics(data, input_csv)

    all_predictions = []
    all_performance = []
    all_comparisons = []
    all_coefficients = []
    all_training_windows = []

    for start, end in VALIDATION_WINDOWS:
        window_label = f"{start}_{end}"
        window_dir = output_dir / window_label
        window_dir.mkdir(parents=True, exist_ok=True)

        print_section(f"START VALIDATION WINDOW {window_label}")

        predictions, coefficients, training_windows = expanding_hindcast(
            data=data,
            start=start,
            end=end,
            min_train=MIN_TRAIN_ROWS,
            train_start=TRAIN_START_YEAR,
        )

        performance = performance_table(predictions)

        comparisons = paired_comparisons(
            predictions=predictions,
            reps=BOOTSTRAP_REPS,
            seed=RANDOM_SEED + start,
        )

        # Add validation-window identifier.
        predictions.insert(0, "Validation_window", window_label)
        performance.insert(0, "Validation_window", window_label)
        comparisons.insert(0, "Validation_window", window_label)
        coefficients.insert(0, "Validation_window", window_label)
        training_windows.insert(0, "Validation_window", window_label)

        # Print complete results directly to Python console.
        print_model_performance(window_label, predictions, performance)
        print_full_predictions(window_label, predictions)
        print_full_coefficients(window_label, coefficients)
        print_training_windows(window_label, training_windows)
        print_all_comparisons(window_label, comparisons)

        # Save detailed window-specific outputs.
        predictions.to_csv(
            window_dir / "out_of_sample_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )
        performance.to_csv(
            window_dir / "forecast_performance.csv",
            index=False,
            encoding="utf-8-sig",
        )
        comparisons.to_csv(
            window_dir / "paired_model_comparisons.csv",
            index=False,
            encoding="utf-8-sig",
        )
        coefficients.to_csv(
            window_dir / "fold_coefficients.csv",
            index=False,
            encoding="utf-8-sig",
        )
        training_windows.to_csv(
            window_dir / "training_windows.csv",
            index=False,
            encoding="utf-8-sig",
        )
        paper_table(performance).to_csv(
            window_dir / "paper_performance_table.csv",
            index=False,
            encoding="utf-8-sig",
        )
        (window_dir / "paper_performance_table.md").write_text(
            table_to_markdown(paper_table(performance)),
            encoding="utf-8",
        )

        # Only the combined RMSE and Delta-RMSE figure is generated.
        if MAKE_FIGURES:
            make_window_figures(
                predictions=predictions,
                performance=performance,
                comparisons=comparisons,
                outdir=window_dir,
                window_label=window_label,
            )

        all_predictions.append(predictions)
        all_performance.append(performance)
        all_comparisons.append(comparisons)
        all_coefficients.append(coefficients)
        all_training_windows.append(training_windows)

    # Combine results across all configured validation windows.
    combined_predictions = pd.concat(all_predictions, ignore_index=True)
    combined_performance = pd.concat(all_performance, ignore_index=True)
    combined_comparisons = pd.concat(all_comparisons, ignore_index=True)
    combined_coefficients = pd.concat(all_coefficients, ignore_index=True)
    combined_training_windows = pd.concat(all_training_windows, ignore_index=True)

    validation_label = "_and_".join(
        f"{start}_{end}" for start, end in VALIDATION_WINDOWS
    )

    combined_predictions.to_csv(
        output_dir / f"{validation_label}_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_performance.to_csv(
        output_dir / f"{validation_label}_performance.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_comparisons.to_csv(
        output_dir / f"{validation_label}_paired_comparisons.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_coefficients.to_csv(
        output_dir / f"{validation_label}_coefficients.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_training_windows.to_csv(
        output_dir / f"{validation_label}_training_windows.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Final console summary for the single validation window.
    print_section(f"FINAL RESULTS: VALIDATION WINDOW(S) {validation_label}")

    print_dataframe(
        f"Forecast performance for {validation_label}",
        combined_performance[
            [
                "Validation_window",
                "Model",
                "N_test",
                "Forecast_r",
                "RMSE",
                "MAE",
                "Bias_pred_minus_obs",
                "MSE_skill_vs_M0",
            ]
        ],
    )

    print_dataframe(
        f"Paired model comparisons for {validation_label}",
        combined_comparisons,
    )

    print_dataframe(
        f"Fold-wise OLS coefficients for {validation_label}",
        combined_coefficients.sort_values(
            ["test_year", "Model", "Term"]
        ),
    )

    print_dataframe(
        f"Training-window information for {validation_label}",
        combined_training_windows.drop(columns=["training_target_years"]),
    )

    settings = {
        "input_csv": str(input_csv),
        "output_dir": str(output_dir),
        "validation_windows": [list(x) for x in VALIDATION_WINDOWS],
        "training_method": "expanding window; training target year < test year",
        "train_start_year": TRAIN_START_YEAR,
        "minimum_training_rows": MIN_TRAIN_ROWS,
        "common_complete_case_training": True,
        "M0_definition": "CPUE(t) = b0 + b1*CPUE(t-1) + error",
        "M1_definition": (
            "CPUE(t) = b0 + b1*CPUE(t-1) + b2*DSAD(t-1) + error"
        ),
        "all_CPUE_lag_models_use_OLS_intercept": True,
        "direct_persistence_forecast_used": False,
        "input_alignment": {
            "YFT_CPUE": "year t",
            "N34_t0": "Niño 3.4 at t (contemporaneous conditional hindcast predictor)",
            "N34_lag1": "Niño 3.4 at t-1",
            "DSADI_lag1": "DSAD at t-1",
            "CPUE_lag1": "YFT CPUE at previous calendar year",
        },
        "common_complete_case_columns": ALL_REQUIRED_COLUMNS,
        "ENSO_t0_interpretation": (
            "Models using ENSO(t) are contemporaneous conditional hindcasts, "
            "not forecasts available before target year t."
        ),
        "models": MODEL_FEATURES,
        "paired_comparisons": PAIRED_COMPARISONS,
        "bootstrap_reps": BOOTSTRAP_REPS,
        "bootstrap_method": "paired individual-year non-block bootstrap",
        "bootstrap_note": (
            "Approximate conditional paired-error intervals. Individual "
            "validation years are sampled independently with replacement, "
            "using identical indices for both models. This does not preserve "
            "temporal autocorrelation and relies on approximate independence "
            "of annual paired losses. Models are not refitted within bootstrap "
            "samples, so training-stage parameter-estimation uncertainty is "
            "not included."
        ),
        "validation_window_note": (
            "Validation windows are specified in VALIDATION_WINDOWS."
        ),
        "preprocessing_note": PREPROCESSING_NOTE,
        "random_seed_base": RANDOM_SEED,
    }

    with open(output_dir / "settings.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)

    print_section("OUTPUT FILES")
    print(f"Output directory: {output_dir.resolve()}")
    print(f"Summary files for validation window(s) {validation_label}:")
    for filename in [
        f"{validation_label}_predictions.csv",
        f"{validation_label}_performance.csv",
        f"{validation_label}_paired_comparisons.csv",
        f"{validation_label}_coefficients.csv",
        f"{validation_label}_training_windows.csv",
        "settings.json",
    ]:
        print(f"  {output_dir / filename}")

    print("\nDetailed files in each validation-window subfolder include:")
    print("  out_of_sample_predictions.csv")
    print("  forecast_performance.csv")
    print("  paired_model_comparisons.csv")
    print("  fold_coefficients.csv")
    print("  training_windows.csv")
    print("  paper_performance_table.csv / .md")
    if MAKE_FIGURES:
        print("  combined RMSE and Delta-RMSE figure in PNG and PDF formats")

    print_section("ANALYSIS FINISHED")

    if MAKE_FIGURES and SHOW_FIGURES:
        print(
            "Displaying all generated figures. Close the figure windows "
            "to finish the script."
        )
        plt.show()

    return {
        "data": data,
        "predictions": combined_predictions,
        "performance": combined_performance,
        "comparisons": combined_comparisons,
        "coefficients": combined_coefficients,
        "training_windows": combined_training_windows,
        "output_dir": output_dir,
    }


# =============================================================================
# 12. LOGGING: MIRROR ALL CONSOLE OUTPUT TO A TXT FILE
# =============================================================================

class TeeStream:
    """Write text simultaneously to the console and a UTF-8 log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            stream.write(message)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(
            getattr(stream, "isatty", lambda: False)()
            for stream in self.streams
        )

    @property
    def encoding(self):
        return "utf-8"


def main(input_csv=INPUT_CSV, output_dir=OUTPUT_DIR):
    """Run the analysis and save all console output and errors to a TXT file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / LOG_FILENAME

    original_stdout = sys.stdout
    original_stderr = sys.stderr

    with open(log_path, "w", encoding="utf-8-sig", buffering=1) as log_file:
        sys.stdout = TeeStream(original_stdout, log_file)
        sys.stderr = TeeStream(original_stderr, log_file)

        try:
            print("=" * 100)
            print("DSAD-YFT CPUE EXPANDING-WINDOW HINDCAST ANALYSIS")
            print("Models: original seven schemes plus eight ENSO(t)-based schemes")
            print("ENSO(t) models are contemporaneous conditional hindcasts")
            print("Bootstrap: paired individual-year resampling (no blocks)")
            print(f"Full console log: {log_path.resolve()}")
            print(f"Figure resolution: {FIGURE_DPI} dpi")
            print("All stdout and stderr messages are mirrored to this TXT file.")
            print("=" * 100)

            result = _run_analysis(input_csv=input_csv, output_dir=output_dir)

            print("\n" + "=" * 100)
            print("FULL ANALYSIS LOG COMPLETED")
            print(f"TXT log saved to: {log_path.resolve()}")
            print("=" * 100)
            return result

        except Exception:
            print("\n[ERROR] Analysis terminated. Full traceback follows:")
            traceback.print_exc()
            print(f"\nPartial log retained at: {log_path.resolve()}")
            raise

        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    RESULTS = main()


if __name__ == '__main__':
    main()
