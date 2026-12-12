"""DSAD–YFT CPUE expanding-window conditional hindcasts (2000–2021)
================================================================

Purpose
-------
Evaluate the out-of-sample predictive information associated with DSAD,
relative to ENSO and previous-year YFT CPUE, using a fixed 2000–2021
verification period (22 consecutive target years).

Forecasting schemes
-------------------
A direct persistence benchmark is included explicitly:
    PERSISTENCE_DIRECT: CPUE_hat(t) = CPUE(t-1)

The nine original OLS schemes are retained:
    M0_CPUE_OLS:          CPUE(t) ~ CPUE(t-1)
    ENSO_t1:               CPUE(t) ~ Niño 3.4(t-1)
    ENSO_t3:               CPUE(t) ~ Niño 3.4(t-3)
    DSAD_t1:               CPUE(t) ~ DSAD(t-1)
    M1_CPUE_DSAD:          CPUE(t) ~ CPUE(t-1) + DSAD(t-1)
    A1_CPUE_ENSO_t3:       CPUE(t) ~ CPUE(t-1) + Niño 3.4(t-3)
    A2_CPUE_ENSO_t1:       CPUE(t) ~ CPUE(t-1) + Niño 3.4(t-1)
    A2_CPUE_ENSO_t1_DSAD:  CPUE(t) ~ CPUE(t-1) + Niño 3.4(t-1) + DSAD(t-1)
    A1_CPUE_ENSO_t3_DSAD:  CPUE(t) ~ CPUE(t-1) + Niño 3.4(t-3) + DSAD(t-1)

The direct persistence benchmark is not fitted. All other schemes are
re-estimated by ordinary least squares (OLS), with an intercept, at every
forecast origin. Predictor means and standard deviations are estimated from
the training data only. The same common complete-case training years are used
for all schemes at each forecast origin to make paired comparisons fair.

Input data
----------
The default input file is `index.csv` in the same directory as this script.
Expected columns (configurable below):
    year       : target year t
    YFT_CPUE   : regional-mean YFT CPUE anomaly in year t
    N34        : Niño 3.4 index already aligned to year t-1
    DSADI      : DSAD index already aligned to year t-1
    N34_1967   : Niño 3.4 index already aligned to year t-3

Important: the climate-index columns must already be aligned to their stated
lags. The script does not shift those columns. CPUE(t-1), in contrast, is
matched by calendar year from the YFT_CPUE series, not by shifting rows after
missing values have been removed.

Validation and training
-----------------------
Verification period: 2000–2021 (fixed; 22 target years).
The expanding training window includes all eligible target years before each
forecast year, beginning with the available historical record. The default
minimum training sample is 20 complete years. If the input starts in 1970 and
CPUE(t-1) is derived internally, 1970 cannot be used as a training target
without 1969 CPUE; the first complete target year will therefore generally be
1971, giving 29 training years for the 2000 hindcast. The actual sample size is
reported for every forecast origin. No missing values are silently imputed or
deleted from the verification period.

Uncertainty assessment
----------------------
Paired circular block-bootstrap intervals (5,000 replicates; 3-year blocks)
are calculated from the already-generated paired forecast errors. Models are
not refitted within bootstrap resamples; therefore, these are approximate
conditional intervals for differences in forecast loss and do not include
model-fitting uncertainty. They should not be interpreted as a formal test of
all sources of predictive-skill uncertainty.

Preprocessing and forecast interpretation
------------------------------------------
If detrending, standardization, EOF estimation, index construction, or other
preprocessing used the full record before this script was run, the results
are conditional hindcasts given those preprocessed series, not fully
leakage-free operational forecasts. For a strict real-time forecast design,
all data-dependent preprocessing must be repeated using training-period data
only at each forecast origin.

Outputs
-------
The script exports annual predictions, forecast metrics, paired comparisons,
fold-wise OLS coefficients, training-window diagnostics, settings metadata,
a full TXT log, and publication-quality PNG (500 dpi) and vector PDF figures.

Dependencies: Python 3.9+, NumPy, pandas, Matplotlib.
"""

from pathlib import Path
import json
import sys
import platform
import traceback

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# 0. USER SETTINGS
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "index.csv"
OUTPUT_DIR = BASE_DIR / "hindcast_results_2000_2021"

VALIDATION_WINDOWS = [
    (2000, 2021),
]

TRAIN_START_YEAR = None       # None = all eligible years before target year
MIN_TRAIN_ROWS = 20

YEAR_COLUMN = "year"
CPUE_COLUMN = "YFT_CPUE"
ENSO_T1_COLUMN = "N34"
DSAD_T1_COLUMN = "DSADI"
ENSO_T3_COLUMN = "N34_1967"

BOOTSTRAP_REPS = 5000
BLOCK_LENGTH = 3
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
    "given those series, not fully leakage-free operational forecasts."
)


# =============================================================================
# 1. MODEL DEFINITIONS
# =============================================================================

# The direct persistence benchmark is CPUE_hat(t) = CPUE(t-1), without fitting.
# The nine original regression schemes below are fitted by OLS with an intercept.
DIRECT_MODELS = ["PERSISTENCE_DIRECT"]

MODEL_FEATURES = {
    "M0_CPUE_OLS": ["CPUE_lag1"],
    "ENSO_t1": ["N34_lag1"],
    "ENSO_t3": ["N34_lag3"],
    "DSAD_t1": ["DSADI_lag1"],
    "M1_CPUE_DSAD": ["CPUE_lag1", "DSADI_lag1"],
    "A1_CPUE_ENSO_t3": ["CPUE_lag1", "N34_lag3"],
    "A2_CPUE_ENSO_t1": ["CPUE_lag1", "N34_lag1"],
    "A2_CPUE_ENSO_t1_DSAD": ["CPUE_lag1", "N34_lag1", "DSADI_lag1"],
    "A1_CPUE_ENSO_t3_DSAD": ["CPUE_lag1", "N34_lag3", "DSADI_lag1"],
}

MODELS = DIRECT_MODELS + list(MODEL_FEATURES.keys())

# Fixed display order for the RMSE and MAE bar charts (top to bottom).
BAR_MODEL_ORDER = [
    "DSAD_t1",
    "PERSISTENCE_DIRECT",
    "ENSO_t1",
    "ENSO_t3",
    "M0_CPUE_OLS",
    "M1_CPUE_DSAD",
    "A2_CPUE_ENSO_t1",
    "A2_CPUE_ENSO_t1_DSAD",
    "A1_CPUE_ENSO_t3",
    "A1_CPUE_ENSO_t3_DSAD",
]

BAR_LABELS = {
    "DSAD_t1": "DSAD(t−1)",
    "PERSISTENCE_DIRECT": "Persistence: CPUE(t−1)",
    "ENSO_t1": "ENSO(t−1)",
    "ENSO_t3": "ENSO(t−3)",
    "M0_CPUE_OLS": "CPUE(t−1) (OLS)",
    "M1_CPUE_DSAD": "CPUE(t−1) + DSAD(t−1)",
    "A2_CPUE_ENSO_t1": "CPUE(t−1) + ENSO(t−1)",
    "A2_CPUE_ENSO_t1_DSAD": "CPUE(t−1) + ENSO(t−1) + DSAD(t−1)",
    "A1_CPUE_ENSO_t3": "CPUE(t−1) + ENSO(t−3)",
    "A1_CPUE_ENSO_t3_DSAD": "CPUE(t−1) + ENSO(t−3) + DSAD(t−1)",
}

MODEL_LABELS = {
    "PERSISTENCE_DIRECT": "Direct persistence: CPUE(t-1)",
    "M0_CPUE_OLS": "M0: OLS-calibrated CPUE(t-1)",
    "ENSO_t1": "ENSO(t-1) alone",
    "ENSO_t3": "ENSO(t-3) alone",
    "DSAD_t1": "DSAD(t-1) alone",
    "M1_CPUE_DSAD": "M1: CPUE(t-1) + DSAD(t-1)",
    "A1_CPUE_ENSO_t3": "A1: CPUE(t-1) + ENSO(t-3)",
    "A2_CPUE_ENSO_t1": "A2: CPUE(t-1) + ENSO(t-1)",
    "A2_CPUE_ENSO_t1_DSAD": "A2 + DSAD(t-1)",
    "A1_CPUE_ENSO_t3_DSAD": "A1 + DSAD(t-1)",
}

PLOT_LABELS = {
    "PERSISTENCE_DIRECT": "Persistence: CPUE(t−1)",
    "M0_CPUE_OLS": "CPUE(t−1) (OLS)",
    "ENSO_t1": "ENSO(t−1)",
    "ENSO_t3": "ENSO(t−3)",
    "DSAD_t1": "DSAD(t−1)",
    "M1_CPUE_DSAD": "CPUE(t−1) + DSAD(t−1)",
    "A1_CPUE_ENSO_t3": "CPUE(t−1) + ENSO(t−3)",
    "A2_CPUE_ENSO_t1": "CPUE(t−1) + ENSO(t−1)",
    "A2_CPUE_ENSO_t1_DSAD": "CPUE(t−1) + ENSO(t−1) + DSAD(t−1)",
    "A1_CPUE_ENSO_t3_DSAD": "CPUE(t−1) + ENSO(t−3) + DSAD(t−1)",
}

# Consistent publication palette for all model-comparison figures.
# User-specified six colors: dark/light red, orange and blue.
# Three additional muted colors distinguish the standalone climate models.
MODEL_COLORS = {
    "PERSISTENCE_DIRECT": "#777777",        # neutral grey: direct persistence
    "DSAD_t1": "#80558C",                 # muted purple
    "ENSO_t1": "#477C72",                 # muted teal
    "ENSO_t3": "#626C78",                 # slate grey
    "M0_CPUE_OLS": "#F5867F",             # light red: M0
    "M1_CPUE_DSAD": "#C72228",            # deep red: M0 + DSAD
    "A2_CPUE_ENSO_t1": "#FFBC80",         # light orange: A2
    "A2_CPUE_ENSO_t1_DSAD": "#F98F34",    # orange: A2 + DSAD
    "A1_CPUE_ENSO_t3": "#6B98C4",         # light blue: A1
    "A1_CPUE_ENSO_t3_DSAD": "#0C4E9B",    # deep blue: A1 + DSAD
}

FEATURE_LABELS = {
    "CPUE_lag1": "CPUE(t-1)",
    "N34_lag1": "ENSO(t-1)",
    "N34_lag3": "ENSO(t-3)",
    "DSADI_lag1": "DSAD(t-1)",
}

# Common complete-case training years are used for all models at each origin.
ALL_REQUIRED_COLUMNS = [
    "YFT_CPUE", "CPUE_lag1", "N34_lag1", "N34_lag3", "DSADI_lag1"
]

# Positive Delta_RMSE means the candidate model has lower RMSE.
# First three comparisons directly test the incremental contribution of DSAD.
PAIRED_COMPARISONS = [
    (
        "PERSISTENCE_DIRECT", "M0_CPUE_OLS",
        "Direct_persistence_vs_OLS_CPUE_baseline"
    ),
    (
        "M0_CPUE_OLS", "M1_CPUE_DSAD",
        "Added_DSAD_beyond_M0_CPUE_OLS"
    ),
    (
        "A2_CPUE_ENSO_t1", "A2_CPUE_ENSO_t1_DSAD",
        "Added_DSAD_beyond_A2_ENSO_t1"
    ),
    (
        "A1_CPUE_ENSO_t3", "A1_CPUE_ENSO_t3_DSAD",
        "Added_DSAD_beyond_A1_ENSO_t3"
    ),
    (
        "M0_CPUE_OLS", "A2_CPUE_ENSO_t1",
        "Added_ENSO_t1_beyond_M0"
    ),
    (
        "M0_CPUE_OLS", "A1_CPUE_ENSO_t3",
        "Added_ENSO_t3_beyond_M0"
    ),
    (
        "M1_CPUE_DSAD", "A2_CPUE_ENSO_t1_DSAD",
        "Added_ENSO_t1_beyond_M1"
    ),
    (
        "M1_CPUE_DSAD", "A1_CPUE_ENSO_t3_DSAD",
        "Added_ENSO_t3_beyond_M1"
    ),
    (
        "A2_CPUE_ENSO_t1", "A1_CPUE_ENSO_t3",
        "A1_vs_A2_lag_comparison"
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
        ENSO_T1_COLUMN,
        DSAD_T1_COLUMN,
        ENSO_T3_COLUMN,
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
        ENSO_T1_COLUMN: "N34_lag1",
        DSAD_T1_COLUMN: "DSADI_lag1",
        ENSO_T3_COLUMN: "N34_lag3",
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
    df["ENSO_t1_year_assumed"] = df["year"] - 1
    df["DSAD_t1_year_assumed"] = df["year"] - 1
    df["ENSO_t3_year_assumed"] = df["year"] - 3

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

    print(f"\nNumber of rows: {len(data)}")
    print(f"Year range: {data['year'].min()}-{data['year'].max()}")
    print(f"Number of unique years: {data['year'].nunique()}")
    print(f"Number of common complete-case years: {int(data['eligible_common'].sum())}")

    print("\nInput variable alignment:")
    print("  YFT_CPUE  : target-year regional-mean YFT CPUE anomaly, year t")
    print("  N34       : Niño 3.4 index at t-1")
    print("  N34_1967  : Niño 3.4 index at t-3")
    print("  DSADI     : DSAD index at t-1")
    print("  CPUE_lag1 : YFT CPUE matched from the previous calendar year")

    print("\nMissing values after deriving CPUE(t-1):")
    missing = data[
        ["YFT_CPUE", "CPUE_lag1", "N34_lag1", "N34_lag3", "DSADI_lag1"]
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
    print("  PERSISTENCE_DIRECT: CPUE_hat(t) = CPUE(t-1) (no fitted parameters)")
    for model, features in MODEL_FEATURES.items():
        terms = " + ".join(FEATURE_LABELS[x] for x in features)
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
            "(CPUE, CPUE(t-1), ENSO(t-1), ENSO(t-3), or DSAD(t-1)): "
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
            "N34_lag1": float(test["N34_lag1"]),
            "N34_lag3": float(test["N34_lag3"]),
            "DSADI_lag1": float(test["DSADI_lag1"]),
            "train_start_year": int(train["year"].min()),
            "train_end_year": int(train["year"].max()),
            "N_train_common": int(len(train)),
        }

        # Strict persistence is a direct carry-forward forecast, not a fitted model.
        row["PERSISTENCE_DIRECT"] = float(test["CPUE_lag1"])

        # The nine regression schemes are refitted by OLS at each forecast origin.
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
    persistence_prediction = predictions["PERSISTENCE_DIRECT"].to_numpy(dtype=float)
    mse_persistence = float(np.mean((persistence_prediction - observed) ** 2))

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
            "MSE_skill_vs_persistence": (
                float(1 - mse / mse_persistence) if mse_persistence > 0 else np.nan
            ),
        })

    return pd.DataFrame(rows)


# =============================================================================
# 7. PAIRED COMPARISONS AND BLOCK BOOTSTRAP
# =============================================================================

def paired_comparisons(
    predictions,
    reps=5000,
    block_length=3,
    seed=20261207,
):
    if reps < 0 or (0 < reps < 200):
        raise ValueError("BOOTSTRAP_REPS must be 0 or at least 200.")

    if block_length < 1:
        raise ValueError("BLOCK_LENGTH must be a positive integer.")

    n = len(predictions)
    years = predictions["year"].to_numpy(dtype=int)

    status = "paired_circular_block_bootstrap_approximate_conditional"

    if reps == 0:
        status = "disabled"
    elif n < 8:
        status = "skipped_fewer_than_8_years"
    elif not np.all(np.diff(years) == 1):
        status = "skipped_nonconsecutive_years"
    elif block_length > n:
        status = "skipped_block_longer_than_validation"

    indices = None

    if status.startswith("paired_circular"):
        rng = np.random.default_rng(seed)
        n_blocks = int(np.ceil(n / block_length))
        starts = rng.integers(0, n, size=(reps, n_blocks))
        indices = (
            (starts[:, :, None] + np.arange(block_length)) % n
        ).reshape(reps, -1)[:, :n]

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
            "Delta_MSE_CI95_low": np.nan,
            "Delta_MSE_CI95_high": np.nan,
            "Bootstrap_prob_candidate_lower_RMSE": np.nan,
            "CI_status": status,
            "Bootstrap_reps_used": int(reps if indices is not None else 0),
            "Block_length_years": int(block_length),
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
            "MSE_skill_vs_persistence",
            "MSE_skill_vs_M0",
        ]
    ].rename(columns={
        "Forecasting_scheme": "Forecasting scheme",
        "Forecast_r": "Forecast correlation",
        "MSE_skill_vs_persistence": "MSE skill vs persistence",
        "MSE_skill_vs_M0": "MSE skill vs OLS CPUE baseline",
    })


def table_to_markdown(table):
    lines = [
        "| Forecasting scheme | Forecast correlation | RMSE | MAE | MSE skill vs persistence | MSE skill vs OLS CPUE baseline |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in table.itertuples(index=False, name=None):
        scheme, corr, rmse, mae, skill_persistence, skill_m0 = row
        vals = [
            f"{v:.4f}" if pd.notna(v) else "—"
            for v in (corr, rmse, mae, skill_persistence, skill_m0)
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
    """Return the three prespecified tests of incremental DSAD skill."""
    primary_names = [
        "Added_DSAD_beyond_M0_CPUE_OLS",
        "Added_DSAD_beyond_A2_ENSO_t1",
        "Added_DSAD_beyond_A1_ENSO_t3",
    ]
    result = comparisons[
        comparisons["Comparison"].isin(primary_names)
    ].copy()
    order = {name: i for i, name in enumerate(primary_names)}
    result["_order"] = result["Comparison"].map(order)
    return result.sort_values("_order").drop(columns="_order")


def draw_paired_error_plot(predictions, outdir, window_label, metric):
    """
    Compare each baseline directly with its DSAD-added counterpart.
    Δmetric = metric(base) - metric(base + DSAD); positive means improvement.
    """
    pairs = [
        ("M0_CPUE_OLS", "M1_CPUE_DSAD", "M0 → M1"),
        ("A2_CPUE_ENSO_t1", "A2_CPUE_ENSO_t1_DSAD", "A2 → A2 + DSAD"),
        ("A1_CPUE_ENSO_t3", "A1_CPUE_ENSO_t3_DSAD", "A1 → A1 + DSAD"),
    ]
    obs = predictions["Observed"].to_numpy(dtype=float)
    results = []

    for base, augmented, label in pairs:
        err_base = predictions[base].to_numpy(dtype=float) - obs
        err_aug = predictions[augmented].to_numpy(dtype=float) - obs

        if metric == "RMSE":
            score_base = float(np.sqrt(np.mean(err_base ** 2)))
            score_aug = float(np.sqrt(np.mean(err_aug ** 2)))
        elif metric == "MAE":
            score_base = float(np.mean(np.abs(err_base)))
            score_aug = float(np.mean(np.abs(err_aug)))
        else:
            raise ValueError("metric must be RMSE or MAE")

        delta = score_base - score_aug
        pct = 100 * delta / score_base if score_base > 0 else np.nan
        results.append((score_base, score_aug, label, delta, pct, base, augmented))

    set_plot_style()
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    y_positions = np.arange(len(results))[::-1]

    for y, (base_score, aug_score, label, delta, pct, base, augmented) in zip(y_positions, results):
        ax.plot(
            [base_score, aug_score], [y, y],
            color="#B9C2C8", linewidth=2.2, zorder=1
        )
        ax.scatter(
            base_score, y, s=78, color=MODEL_COLORS[base], marker="s",
            edgecolor="white", linewidth=0.9, zorder=3
        )
        ax.scatter(
            aug_score, y, s=90, color=MODEL_COLORS[augmented], marker="o",
            edgecolor="white", linewidth=0.9, zorder=4
        )
        ax.annotate(
            f"{base_score:.3f}", (base_score, y),
            xytext=(0, 10), textcoords="offset points",
            ha="center", fontsize=8, color="#525B61"
        )
        ax.annotate(
            f"{aug_score:.3f}", (aug_score, y),
            xytext=(0, -15), textcoords="offset points",
            ha="center", fontsize=8, color="#343A40", fontweight="bold"
        )
        pct_text = f"{pct:+.1f}%" if np.isfinite(pct) else "NA"
        ax.text(
            1.02, y,
            f"Δ{metric} = {delta:+.3f} ({pct_text})",
            transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=8.5,
            color="#0C4E9B" if delta > 0 else ("#C72228" if delta < 0 else "#525B61"),
            fontweight="bold", clip_on=False
        )

    ax.set_yticks(y_positions, [r[2] for r in results])
    ax.set_xlabel(f"{metric} (lower is better)")
    ax.set_title(
        f"Effect of adding DSAD(t−1) on {metric}: {window_label}",
        pad=13
    )
    ax.grid(axis="x", color="#E5E9EC", linewidth=0.8)
    ax.set_axisbelow(True)
    # Neutral legend markers indicate shape rather than a particular color pair.
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="s", linestyle="none", color="#777777",
               markersize=7, label="Baseline model (lighter color)"),
        Line2D([], [], marker="o", linestyle="none", color="#333333",
               markersize=7, label="Baseline + DSAD(t−1) (stronger color)"),
    ]
    ax.legend(handles=handles, loc="lower right", ncol=1, frameon=False)
    ax.margins(y=0.30)
    fig.subplots_adjust(left=0.20, right=0.72, top=0.86, bottom=0.15)

    save_figure(
        fig, outdir,
        f"{'05' if metric == 'RMSE' else '06'}_DSAD_increment_{metric}_{window_label}"
    )
    return fig


def draw_primary_delta_rmse(comparisons, outdir, window_label):
    """Plot ΔRMSE and paired block-bootstrap intervals for the three key tests."""
    comp = primary_dsad_comparisons(comparisons)
    names = {
        "Added_DSAD_beyond_M0_CPUE_OLS": "M0 → M1",
        "Added_DSAD_beyond_A2_ENSO_t1": "A2 → A2 + DSAD",
        "Added_DSAD_beyond_A1_ENSO_t3": "A1 → A1 + DSAD",
    }

    set_plot_style()
    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    y = np.arange(len(comp))[::-1]
    delta = comp["Delta_RMSE_ref_minus_candidate"].to_numpy(float)
    low = comp["Delta_RMSE_CI95_low"].to_numpy(float)
    high = comp["Delta_RMSE_CI95_high"].to_numpy(float)

    ax.axvline(0, color="#30383D", linewidth=1.0, linestyle="--", zorder=1)

    for i, yi in enumerate(y):
        if np.isfinite(low[i]) and np.isfinite(high[i]):
            ax.hlines(
                yi, low[i], high[i],
                color="#777777", linewidth=2.4, zorder=2
            )
            ax.plot(
                [low[i], high[i]], [yi, yi], "|",
                color="#777777", markersize=9, markeredgewidth=1.4
            )

        point_color = "#0C4E9B" if delta[i] > 0 else ("#C72228" if delta[i] < 0 else "#777777")
        ax.scatter(
            delta[i], yi, s=82, color=point_color,
            edgecolor="white", linewidth=0.9, zorder=3
        )
        ci_label = (
            f"95% CI [{low[i]:.3f}, {high[i]:.3f}]"
            if np.isfinite(low[i]) and np.isfinite(high[i])
            else "95% CI unavailable"
        )
        ax.annotate(
            f"ΔRMSE={delta[i]:+.3f}; {ci_label}",
            (delta[i], yi), xytext=(7, 10),
            textcoords="offset points", fontsize=7.8, color="#343A40"
        )

    ax.set_yticks(y, [names.get(x, x) for x in comp["Comparison"]])
    ax.set_xlabel("ΔRMSE = RMSE(baseline) − RMSE(baseline + DSAD)")
    ax.set_title(
        f"Incremental predictive contribution of DSAD(t−1): {window_label}",
        pad=13
    )
    ax.text(
        0.02, 0.03,
        "Positive ΔRMSE indicates lower forecast error after adding DSAD.",
        transform=ax.transAxes, fontsize=8, color="#4F565B"
    )
    ax.grid(axis="x", color="#E5E9EC", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.margins(y=0.34)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.85, bottom=0.17)
    save_figure(fig, outdir, f"07_DSAD_increment_Delta_RMSE_CI_{window_label}")
    return fig


def make_window_figures(predictions, performance, comparisons, outdir, window_label):
    set_plot_style()
    outdir = Path(outdir)
    years = predictions["year"].to_numpy()

    # Shared colors preserve model identity across line and bar charts.
    colors = MODEL_COLORS
    dsad_added_models = {
        "M1_CPUE_DSAD",
        "A2_CPUE_ENSO_t1_DSAD",
        "A1_CPUE_ENSO_t3_DSAD",
    }

    # Draw the non-DSAD-added schemes first so that the three highlighted
    # DSAD-added forecast lines remain visible above them.
    line_plot_order = [
        model for model in MODELS if model not in dsad_added_models
    ] + [
        model for model in MODELS if model in dsad_added_models
    ]

    # 1. Observed and all ten hindcast series.
    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    ax.plot(
        years, predictions["Observed"],
        color="#202428", marker="o", linewidth=2.4,
        markersize=4.8, label="Observed CPUE", zorder=20
    )
    for model in line_plot_order:
        added = model in dsad_added_models
        ax.plot(
            years, predictions[model],
            color=colors[model], marker="o",
            linewidth=2.3 if added else 1.5,
            markersize=3.2 if added else 2.7,
            linestyle="-" if added else "--",
            alpha=1.0,
            zorder=5 if added else 2,
            label=PLOT_LABELS[model]
        )
    ax.axhline(0, color="#C7CDD1", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Target year")
    ax.set_ylabel("YFT CPUE anomaly (input units)")
    ax.set_title(f"Observed and expanding-window hindcasts ({window_label})", pad=12)
    ax.set_xticks(years)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", color="#E5E9EC", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="best")
    fig.tight_layout()
    save_figure(fig, outdir, f"01_hindcast_timeseries_{window_label}")

    # 2. Annual forecast errors, using the same model-specific colors and
    #    solid-line convention for the three DSAD-added models.
    fig, ax = plt.subplots(figsize=(12.2, 5.8))
    for model in line_plot_order:
        added = model in dsad_added_models
        ax.plot(
            years, predictions[f"{model}_error"],
            marker="o",
            linewidth=2.1 if added else 1.4,
            markersize=3.1 if added else 2.6,
            linestyle="-" if added else "--",
            color=colors[model],
            alpha=1.0,
            zorder=5 if added else 2,
            label=PLOT_LABELS[model]
        )
    ax.axhline(0, color="#202428", linewidth=1.0)
    ax.set_xlabel("Target year")
    ax.set_ylabel("Forecast error (prediction − observation)")
    ax.set_title(f"Annual forecast errors ({window_label})", pad=12)
    ax.set_xticks(years)
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", color="#E5E9EC", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="best")
    fig.tight_layout()
    save_figure(fig, outdir, f"02_forecast_errors_{window_label}")

    # 3. RMSE comparison in the user-specified fixed model order.
    #    The first item in BAR_MODEL_ORDER appears at the top of the bar chart.
    rmse_order = (
        performance.set_index("Model")
        .loc[BAR_MODEL_ORDER]
        .reset_index()
    )
    rmse_colors = [
        colors[model]
        for model in rmse_order["Model"]
    ]
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    bars = ax.barh(
        [BAR_LABELS[model] for model in rmse_order["Model"]],
        rmse_order["RMSE"], color=rmse_colors, height=0.66,
        edgecolor="white", linewidth=0.6
    )
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (lower is better)")
    ax.set_title(f"RMSE across forecasting schemes ({window_label})", pad=12)
    ax.grid(axis="x", color="#E5E9EC", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.margins(x=0.16)
    fig.tight_layout()
    save_figure(fig, outdir, f"03_RMSE_ranking_{window_label}")

    # 4. MAE comparison using exactly the same fixed model order.
    mae_order = (
        performance.set_index("Model")
        .loc[BAR_MODEL_ORDER]
        .reset_index()
    )
    mae_colors = [
        colors[model]
        for model in mae_order["Model"]
    ]
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    bars = ax.barh(
        [BAR_LABELS[model] for model in mae_order["Model"]],
        mae_order["MAE"], color=mae_colors, height=0.66,
        edgecolor="white", linewidth=0.6
    )
    ax.invert_yaxis()
    ax.set_xlabel("MAE (lower is better)")
    ax.set_title(f"MAE across forecasting schemes ({window_label})", pad=12)
    ax.grid(axis="x", color="#E5E9EC", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
    ax.margins(x=0.16)
    fig.tight_layout()
    save_figure(fig, outdir, f"04_MAE_ranking_{window_label}")

    # 5-7. Primary DSAD-added comparisons: paired RMSE, MAE, and ΔRMSE CI.
    draw_paired_error_plot(predictions, outdir, window_label, "RMSE")
    draw_paired_error_plot(predictions, outdir, window_label, "MAE")
    draw_primary_delta_rmse(comparisons, outdir, window_label)


# =============================================================================
# 10. CONSOLE REPORTS
# =============================================================================

def print_model_performance(window_label, predictions, performance):
    print_section(f"FORECAST PERFORMANCE: {window_label}")

    print(f"Validation years: {predictions['year'].min()}-{predictions['year'].max()}")
    print(f"Number of verification years: {len(predictions)}")
    print("Direct persistence: CPUE_hat(t) = CPUE(t-1), without calibration.")
    print(
        "M0 is a separate OLS-calibrated CPUE(t-1) model: "
        "CPUE(t) = intercept + beta1*CPUE(t-1) + error."
    )

    display = performance[
        [
            "Model",
            "Forecast_r",
            "RMSE",
            "MAE",
            "Bias_pred_minus_obs",
            "MSE_skill_vs_persistence",
            "MSE_skill_vs_M0",
        ]
    ].copy()

    print_dataframe(
        "All ten forecasting schemes: forecast correlation, RMSE, MAE, bias, and MSE skill vs persistence and the OLS CPUE baseline",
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
        "N34_lag1",
        "N34_lag3",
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
        "Negative Delta_RMSE means the candidate model has higher RMSE."
    )

    if PRINT_ALL_PAIRED_COMPARISONS:
        print_dataframe("All paired comparisons and bootstrap intervals", comparisons)

    key = comparisons[
        comparisons["Comparison"].isin([
            "Added_DSAD_beyond_M0_CPUE_OLS",
            "Added_DSAD_beyond_A2_ENSO_t1",
            "Added_DSAD_beyond_A1_ENSO_t3",
        ])
    ]

    print_dataframe("Three primary tests of incremental DSAD prediction skill", key)


# =============================================================================
# 11. RUN THE 2000-2021 VALIDATION WINDOW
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
            block_length=BLOCK_LENGTH,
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

        # Figures are created now and shown together at the end.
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

    # Collect the results for the single retained validation window.
    combined_predictions = pd.concat(all_predictions, ignore_index=True)
    combined_performance = pd.concat(all_performance, ignore_index=True)
    combined_comparisons = pd.concat(all_comparisons, ignore_index=True)
    combined_coefficients = pd.concat(all_coefficients, ignore_index=True)
    combined_training_windows = pd.concat(all_training_windows, ignore_index=True)

    combined_predictions.to_csv(
        output_dir / "2000_2021_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_performance.to_csv(
        output_dir / "2000_2021_performance.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_comparisons.to_csv(
        output_dir / "2000_2021_paired_comparisons.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_coefficients.to_csv(
        output_dir / "2000_2021_coefficients.csv",
        index=False,
        encoding="utf-8-sig",
    )
    combined_training_windows.to_csv(
        output_dir / "2000_2021_training_windows.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Final console summary for the single validation window.
    print_section("FINAL RESULTS: VALIDATION WINDOW 2000-2021")

    print_dataframe(
        "Forecast performance for 2000-2021",
        combined_performance[
            [
                "Validation_window",
                "Model",
                "N_test",
                "Forecast_r",
                "RMSE",
                "MAE",
                "Bias_pred_minus_obs",
                "MSE_skill_vs_persistence",
                "MSE_skill_vs_M0",
            ]
        ],
    )

    print_dataframe(
        "Paired model comparisons for 2000-2021",
        combined_comparisons,
    )

    print_dataframe(
        "Fold-wise OLS coefficients for 2000-2021",
        combined_coefficients.sort_values(
            ["test_year", "Model", "Term"]
        ),
    )

    print_dataframe(
        "Training-window information for 2000-2021",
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
        "direct_persistence_definition": "CPUE_hat(t) = CPUE(t-1), no fitted parameters",
        "M0_definition": "CPUE(t) = b0 + b1*CPUE(t-1) + error",
        "M1_definition": (
            "CPUE(t) = b0 + b1*CPUE(t-1) + b2*DSAD(t-1) + error"
        ),
        "all_CPUE_lag_models_use_OLS_intercept": True,
        "direct_persistence_forecast_used": True,
        "input_alignment": {
            "YFT_CPUE": "year t",
            "N34_lag1": "Niño 3.4 at t-1",
            "N34_lag3": "Niño 3.4 at t-3",
            "DSADI_lag1": "DSAD at t-1",
            "CPUE_lag1": "YFT CPUE at previous calendar year",
        },
        "models": {
            "PERSISTENCE_DIRECT": "CPUE_hat(t) = CPUE(t-1), no fitted parameters",
            **MODEL_FEATURES,
        },
        "paired_comparisons": PAIRED_COMPARISONS,
        "bootstrap_reps": BOOTSTRAP_REPS,
        "bootstrap_block_length_years": BLOCK_LENGTH,
        "bootstrap_note": (
            "Approximate conditional paired-error percentile intervals based "
            "on already-generated forecast errors; models are not refitted "
            "within bootstrap samples. These intervals exclude model-fitting "
            "uncertainty and are not a full operational-skill uncertainty test."
        ),
        "validation_window_note": (
            "Only the fixed 2000-2021 validation window (22 target years) is evaluated."
        ),
        "forecasting_scheme_count": int(len(MODELS)),
        "OLS_scheme_count": int(len(MODEL_FEATURES)),
        "preprocessing_note": PREPROCESSING_NOTE,
        "random_seed_base": RANDOM_SEED,
    }

    with open(output_dir / "settings.json", "w", encoding="utf-8") as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)

    print_section("OUTPUT FILES")
    print(f"Output directory: {output_dir.resolve()}")
    print("Summary files for validation window 2000-2021:")
    for filename in [
        "2000_2021_predictions.csv",
        "2000_2021_performance.csv",
        "2000_2021_paired_comparisons.csv",
        "2000_2021_coefficients.csv",
        "2000_2021_training_windows.csv",
        "settings.json",
    ]:
        print(f"  {output_dir / filename}")

    print("\nDetailed files in the 2000_2021 subfolder include:")
    print("  out_of_sample_predictions.csv")
    print("  forecast_performance.csv")
    print("  paired_model_comparisons.csv")
    print("  fold_coefficients.csv")
    print("  training_windows.csv")
    print("  paper_performance_table.csv / .md")
    print("  figures in PNG and PDF formats")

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
