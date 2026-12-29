# -*- coding: utf-8 -*-
"""
@author: zgj
"""
"""Multiple linear regression models evaluating the
additional contribution of DSAD to YFT CPUE variability.

For CEE manuscript submission.

Models:
M0: DSAD(t-1)
M1: Niño 3.4(t)
M2: Niño 3.4(t) + DSAD(t-1)
M3: Niño 3.4(t-1)
M4: Niño 3.4(t-1) + DSAD(t-1)
M5: Niño 3.4(t) + Niño 3.4(t-1)
M6: Niño 3.4(t) + Niño 3.4(t-1) + DSAD(t-1)

Statistics:
R-squared and RMSE.

All models use the same complete-case sample.
"""

# ============================================================
# 1. Import packages
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


# ============================================================
# 2. Configuration
# ============================================================

INPUT_FILE = Path(
    r'D:\Data\DSAD & YFT CPUE\index.csv'
)

OUTPUT_DIR = Path(
    r'D:\Data\DSAD & YFT CPUE\multiple_regression_CEE'
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

YEAR_COL = 'year'
TARGET_COL = 'YFT_CPUE'

# Required climate indices
CLIMATE_INDICES = [
    'DSADI',
    'N34'
]


# ============================================================
# 3. Read and validate data
# ============================================================

df = pd.read_csv(INPUT_FILE)

required_cols = [
    YEAR_COL,
    TARGET_COL
] + CLIMATE_INDICES

missing_cols = [
    col for col in required_cols
    if col not in df.columns
]

if missing_cols:

    raise ValueError(
        f'Missing columns: {missing_cols}'
    )

df = df[required_cols].copy()

# Convert columns to numeric
for col in required_cols:

    df[col] = pd.to_numeric(
        df[col],
        errors='coerce'
    )

# Validate year
df = df.dropna(
    subset=[YEAR_COL]
)

df[YEAR_COL] = df[YEAR_COL].astype(int)

# Check duplicate years
if df[YEAR_COL].duplicated().any():

    raise ValueError(
        'Duplicate years detected in input data.'
    )

df = df.sort_values(
    YEAR_COL
).reset_index(drop=True)


# ============================================================
# 4. Generate lagged climate predictors
# ============================================================

"""
Calendar-year alignment:

YFT_CPUE(t) is paired with:

    DSADI(t-1)
    N34(t)
    N34(t-1)

For example:

YFT_CPUE(2000)
    DSADI(1999)
    N34(2000)
    N34(1999)

The alignment is based on actual calendar years,
rather than row-based shifting.
"""

LAG_CONFIG = {

    'DSAD_t1': ('DSADI', 1),

    'N34_t0': ('N34', 0),

    'N34_t1': ('N34', 1)

}

# Start with target CPUE
data = df[
    [YEAR_COL, TARGET_COL]
].copy()

# Merge each climate predictor by calendar year
for new_name, (source_col, lag) in LAG_CONFIG.items():

    temp = df[
        [YEAR_COL, source_col]
    ].copy()

    # Source year -> target year
    temp[YEAR_COL] = (
        temp[YEAR_COL] + lag
    )

    temp = temp.rename(
        columns={
            source_col: new_name
        }
    )

    data = pd.merge(
        data,
        temp,
        on=YEAR_COL,
        how='left',
        validate='one_to_one'
    )


# ============================================================
# 5. Construct a common analysis sample
# ============================================================

"""
All seven models use exactly the same observations.

The common sample requires complete data for:

    YFT_CPUE(t)
    DSAD(t-1)
    Niño 3.4(t)
    Niño 3.4(t-1)

This ensures that differences in R-squared and RMSE
are not caused by different sample sizes.
"""

all_predictors = list(
    LAG_CONFIG.keys()
)

analysis_cols = [
    YEAR_COL,
    TARGET_COL
] + all_predictors

df_model = (
    data[analysis_cols]
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
    .sort_values(YEAR_COL)
    .reset_index(drop=True)
)

if len(df_model) < 10:

    raise ValueError(
        'Insufficient complete observations.'
    )

print('\n' + '=' * 65)
print('ANALYSIS DATA')
print('=' * 65)

print('Sample size:', len(df_model))

print(
    'Target year range:',
    df_model[YEAR_COL].min(),
    '-',
    df_model[YEAR_COL].max()
)


# ============================================================
# 6. Define seven regression models
# ============================================================

MODEL_SPECS = {

    'M0': {

        'predictors': [
            'DSAD_t1'
        ],

        'label': 'DSAD (t-1)'

    },

    'M1': {

        'predictors': [
            'N34_t0'
        ],

        'label': 'Niño 3.4 (t)'

    },

    'M2': {

        'predictors': [
            'N34_t0',
            'DSAD_t1'
        ],

        'label': 'Niño 3.4 (t) + DSAD (t-1)'

    },

    'M3': {

        'predictors': [
            'N34_t1'
        ],

        'label': 'Niño 3.4 (t-1)'

    },

    'M4': {

        'predictors': [
            'N34_t1',
            'DSAD_t1'
        ],

        'label': 'Niño 3.4 (t-1) + DSAD (t-1)'

    },

    'M5': {

        'predictors': [
            'N34_t0',
            'N34_t1'
        ],

        'label': (
            'Niño 3.4 (t) + Niño 3.4 (t-1)'
        )

    },

    'M6': {

        'predictors': [
            'N34_t0',
            'N34_t1',
            'DSAD_t1'
        ],

        'label': (
            'Niño 3.4 (t) + Niño 3.4 (t-1) '
            '+ DSAD (t-1)'
        )

    }

}


# ============================================================
# 7. Fit OLS models and calculate R-squared and RMSE
# ============================================================

def calculate_regression(
    data,
    predictors,
    target
):
    """
    Fit an ordinary least-squares regression model.

    Parameters
    ----------
    data : pandas.DataFrame
        Predictor data.
    predictors : list
        Names of independent variables.
    target : pandas.Series
        Dependent variable.

    Returns
    -------
    model : statsmodels regression results
        Fitted OLS model.
    r2 : float
        In-sample R-squared.
    rmse : float
        In-sample root mean square error.
    """

    # Independent variables
    X = data[predictors].copy()

    # Add intercept
    X = sm.add_constant(
        X,
        has_constant='add'
    )

    # OLS regression
    model = sm.OLS(
        target,
        X
    ).fit()

    # In-sample R-squared
    r2 = model.rsquared

    # In-sample RMSE
    rmse = np.sqrt(
        np.mean(
            np.asarray(model.resid) ** 2
        )
    )

    return model, r2, rmse


# ============================================================
# 8. Run all seven models
# ============================================================

y = df_model[TARGET_COL]

results = []

fitted_models = {}

for model_name, specification in MODEL_SPECS.items():

    predictors = specification['predictors']

    model, r2, rmse = calculate_regression(
        df_model,
        predictors,
        y
    )

    fitted_models[model_name] = model

    results.append({

        'Model': model_name,

        'Predictors': specification['label'],

        'R2': r2,

        'RMSE': rmse

    })


# ============================================================
# 9. Generate final results table
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df = results_df.round(4)

print('\n' + '=' * 75)
print('TABLE S5: MULTIPLE LINEAR REGRESSION RESULTS')
print('=' * 75)

print(
    results_df.to_string(
        index=False
    )
)


# ============================================================
# 10. Export results
# ============================================================

# CSV table
csv_path = (
    OUTPUT_DIR / 'Table_S5_regression_results.csv'
)

results_df.to_csv(
    csv_path,
    index=False,
    encoding='utf-8-sig'
)

# Excel table
xlsx_path = (
    OUTPUT_DIR / 'Table_S5_regression_results.xlsx'
)

results_df.to_excel(
    xlsx_path,
    index=False
)

# Text report
txt_path = (
    OUTPUT_DIR / 'Table_S5_regression_results.txt'
)

with open(
    txt_path,
    'w',
    encoding='utf-8'
) as f:

    f.write(
        'Table S5. Multiple linear regression models '
        'evaluating the additional contribution of '
        'DSAD to YFT CPUE variability.\n\n'
    )

    f.write(
        f'Analysis period: '
        f'{df_model[YEAR_COL].min()}-'
        f'{df_model[YEAR_COL].max()}\n'
    )

    f.write(
        f'Sample size: {len(df_model)}\n\n'
    )

    f.write(
        results_df.to_string(index=False)
    )


# ============================================================
# 11. Save individual model summaries
# ============================================================

summary_path = (
    OUTPUT_DIR / 'Individual_model_summaries.txt'
)

with open(
    summary_path,
    'w',
    encoding='utf-8'
) as f:

    for model_name, model in fitted_models.items():

        f.write('\n' + '=' * 75 + '\n')

        f.write(f'{model_name}\n')

        f.write('=' * 75 + '\n')

        f.write(
            model.summary().as_text()
        )

        f.write('\n')


# ============================================================
# 12. Completion
# ============================================================

print('\n' + '=' * 75)
print('ANALYSIS COMPLETED')
print('=' * 75)

print('\nCommon sample size:', len(df_model))

print('\nOutput directory:')

print(OUTPUT_DIR)

print('\nGenerated files:')

print('1. Table_S5_regression_results.csv')

print('2. Table_S5_regression_results.xlsx')

print('3. Table_S5_regression_results.txt')

print('4. Individual_model_summaries.txt')

print(
    '5. Regression data are available in memory as df_model.'
)
