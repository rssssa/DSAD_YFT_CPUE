# DSAD_YFT_CPUE
Code for the DSAD–SWID–YFT CPUE study

The scripts associated with Fig. 2e–f are primarily used for Rossby wave-ray calculations and visualization. They are entirely based on the original framework developed by Yang & Li. The computational workflow mainly includes basic-state preprocessing, interpolation of atmospheric fields, calculation of Rossby wave characteristics, numerical integration of wave-ray trajectories, and visualization of wave propagation characteristics.
These scripts constitute part of the analysis and visualization codes in this repository. For detailed descriptions of the computational procedures, input data, parameter settings, and program implementation, please refer to the original Rossby wave-ray tracing code provided by Yang and its accompanying documentation.
Original repository: https://github.com/yinan-codes/Rossby-wave-ray-tracing

Fig. 5a–c and Supplementary Tables S1–S4
The analysis consists of two sequential steps:
Step 1. Data preprocessing (YFT CPUE_Environment_preprocessing.py)
The Python script preprocesses the original YFT CPUE and environmental datasets, performs the required data matching, and exports the processed data as CSV files for subsequent analysis.
Step 2. GAM analysis and visualization (Fig. 5a-c (GAM_analysis) & Table S1-4.R)
The R script reads the processed CSV files, performs generalized additive model (GAM) analyses, generates Fig. 5a–c, and produces Supplementary Tables S1–S4.
Execution order: Run the Python preprocessing script first, followed by the R analysis script.
