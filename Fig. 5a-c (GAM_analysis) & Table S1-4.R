# -*- coding: utf-8 -*-
"""
@author: zgj
"""
# =============================================================================
# Reproducible GAM analysis of annual gridded CPUE
#
# Purpose
#   1. Diagnose spatial and temporal autocorrelation in the original annual data.
#   2. Evaluate the sensitivity of GAM smooths to the basis dimensions (k).
#   3. Select environmental predictor combinations using ML-based AIC.
#   4. Refit the AIC-selected model using REML and report EDF and nominal p-values.
#   5. Validate model performance using five contiguous year-block folds with a
#      one-calendar-year buffer on either side of each held-out block.
#   6. Diagnose spatial and temporal autocorrelation in the selected-model residuals.
#   7. Export tables, model objects, diagnostic summaries, and the selected-model partial-effect figure.
#
# Input CSV requirements
#   The annual grid-cell dataset must contain numeric columns:
#     year, lat, lon, cpue, sst, thermocline, u
#   where:
#     cpue        = annual catch-per-unit-effort index at each grid cell;
#     sst         = annual SST anomaly;
#     thermocline = annual thermocline-depth anomaly;
#     u           = annual zonal-wind anomaly.
#   Environmental anomalies are used as supplied. This script does not detrend,
#   deseasonalize, or otherwise reprocess the input environmental variables.
#
# Statistical settings
#   Response: log(CPUE + 0.1)
#   Family/link: Gaussian with identity link
#   Environmental smooths: thin-plate regression splines, k = 10 (main model)
#   Year smooth: thin-plate regression spline, k = 20
#   Spatial smooth: bivariate thin-plate regression spline, k = 120
#   Spatial Moran's I: symmetric, unstandardized inverse Euclidean-distance
#       weights (w_ij = 1 / d_ij), with no distance cutoff by default.
#   Temporal autocorrelation: within-grid-cell Pearson correlations at lags 1-5;
#       at least 10 valid year-pairs are required for each cell and lag.
#   Model selection: minimum ML-AIC among eight environmental subsets, all with
#       common year and spatial smooth terms.
#   Final model estimation: REML.
#   Validation: five contiguous blocks of observed years; one calendar year of
#       buffering on either side of each held-out block.
#
# Dependencies
#   R >= 4.1 and package mgcv. All other functions are from base R or recommended
#   R packages.
#
# Input data
#   Import one annual gridded dataset containing CPUE and the corresponding
#   environmental covariates. Each row must represent one grid-cell-year
#   observation. Save the CSV file in the project-level "data" directory.
#   The default input filename is the generic name "input.csv"; alternatively,
#   provide the input CSV path as the first command-line argument.
#
# Usage from the project directory
#   Rscript GAM_spatiotemporal_analysis_CEE.R
#   Rscript GAM_spatiotemporal_analysis_CEE.R data/input.csv
#   Rscript GAM_spatiotemporal_analysis_CEE.R data/input.csv output/GAM_results
#
# The default input path is relative to the project directory: data/input.csv
# =============================================================================

# =============================================================================
# 0. Project paths and analysis settings
# =============================================================================

get_project_directory <- function() {
  command_arguments <- commandArgs(trailingOnly = FALSE)
  file_argument <- grep("^--file=", command_arguments, value = TRUE)
  if (length(file_argument)) {
    script_file <- sub("^--file=", "", file_argument[1L])
    return(dirname(normalizePath(script_file, winslash = "/", mustWork = FALSE)))
  }

  source_files <- vapply(sys.frames(), function(frame) {
    if (is.null(frame$ofile)) NA_character_ else as.character(frame$ofile)
  }, character(1))
  source_files <- source_files[!is.na(source_files) & nzchar(source_files)]
  if (length(source_files)) {
    return(dirname(normalizePath(tail(source_files, 1L), winslash = "/", mustWork = FALSE)))
  }
  getwd()
}

PROJECT_DIR <- get_project_directory()
DEFAULT_INPUT <- file.path(PROJECT_DIR, "data", "input.csv")
DEFAULT_OUTPUT_PARENT <- file.path(PROJECT_DIR, "output", "GAM_analysis")

# Required environmental predictors and common adjustment terms.
climate <- c("sst", "thermocline", "u")
controls <- c("year", "space")

# Main-model basis dimensions. The same values are used in all candidate models.
main_k <- list(
  environment = c(sst = 10L, thermocline = 10L, u = 10L),
  year = 20L,
  space = 120L
)

offset_cpue <- 0.1
seed <- 20261019L
n_perm <- 1999L
permutation_chunk_size <- 200L
alpha <- 0.05
n_folds <- 5L
buffer_years <- 1L

distance_power <- 1
# Inf means that every pair of distinct grid-cell centres is included.
distance_cutoff_km <- Inf
earth_radius_km <- 6371.0088
# The study domain is tropical; 0 degrees is used as the reference latitude
# for the local equirectangular projection used to calculate Euclidean distance.
distance_reference_latitude <- 0

temporal_lags <- 1:5
min_temporal_pairs <- 10L
k_check_subsample <- 5000L
k_check_replicates <- 999L
figure_dpi <- 600L

# Resolve relative command-line paths against the project directory.
resolve_project_path <- function(path) {
  if (grepl("^(~|/|[A-Za-z]:|\\\\\\\\)", path)) {
    return(path.expand(path))
  }
  file.path(PROJECT_DIR, path)
}

# =============================================================================
# 1. Input validation and response preparation
# =============================================================================

read_annual_data <- function(path) {
  if (!file.exists(path)) stop("Input CSV not found: ", path)

  raw <- read.csv(path, fileEncoding = "UTF-8-BOM", check.names = FALSE,
                  stringsAsFactors = FALSE)
  required_columns <- c("year", "lat", "lon", "cpue", climate)

  if (anyDuplicated(names(raw)) || !all(required_columns %in% names(raw))) {
    stop("The input CSV must contain distinct columns: ",
         paste(required_columns, collapse = ", "))
  }

  data <- raw[required_columns]
  if (!all(vapply(data, is.numeric, logical(1)))) {
    stop("All required input columns must be numeric.")
  }

  coordinate_valid <- Reduce(`&`, lapply(data[c("year", "lat", "lon")], is.finite))
  if (any(abs(data$lat[coordinate_valid]) > 90 |
          data$lon[coordinate_valid] < -180 | data$lon[coordinate_valid] > 360) ||
      any(data$year[coordinate_valid] != floor(data$year[coordinate_valid]))) {
    stop("Invalid year, latitude, or longitude values were found.")
  }

  # Convert longitudes to 0-360 degrees to maintain continuity across 180 degrees.
  data$lon <- data$lon %% 360

  key <- c("year", "lat", "lon")
  if (anyDuplicated(data[coordinate_valid, key])) {
    stop("Duplicate year-latitude-longitude observations were found.")
  }
  if (any(data$cpue[is.finite(data$cpue)] < 0)) {
    stop("CPUE values must be nonnegative.")
  }

  complete_rows <- Reduce(`&`, lapply(data, is.finite))
  n_excluded <- sum(!complete_rows)
  data <- data[complete_rows, , drop = FALSE]

  if (!nrow(data)) stop("No complete observations remain after input validation.")
  if (length(unique(data$cpue)) < 2L) stop("Fewer than two distinct CPUE values remain.")
  if (length(unique(data$year)) < n_folds) stop("Too few years remain for five-fold validation.")

  if (anyDuplicated(data[key])) stop("Duplicate grid-cell-year records remain after filtering.")

  data <- data[order(data$lat, data$lon, data$year), , drop = FALSE]
  rownames(data) <- NULL
  data$cpue_log <- log(data$cpue + offset_cpue)
  attr(data, "n_raw_rows") <- nrow(raw)
  attr(data, "n_excluded_rows") <- n_excluded

  message(sprintf(
    "Retained %d of %d rows; excluded %d incomplete rows; zero-CPUE rows: %d; years: %d; grid cells: %d.",
    nrow(data), nrow(raw), n_excluded, sum(data$cpue == 0),
    length(unique(data$year)), nrow(unique(data[c("lon", "lat")]))
  ))

  data
}

# =============================================================================
# 2. GAM basis configuration, model fitting, and support checks
# =============================================================================

make_k_configuration <- function(environment_k = 10L, year_k = 20L, space_k = 120L) {
  if (length(environment_k) == 1L) {
    environment_k <- setNames(rep(as.integer(environment_k), length(climate)), climate)
  }
  if (is.null(names(environment_k)) || !all(climate %in% names(environment_k))) {
    stop("environment_k must be a scalar or a named vector for sst, thermocline, and u.")
  }
  list(
    environment = as.integer(environment_k[climate]),
    year = as.integer(year_k),
    space = as.integer(space_k)
  )
}

get_smooth_k <- function(variable, k_configuration) {
  if (variable == "space") return(k_configuration$space)
  if (variable == "year") return(k_configuration$year)
  k_configuration$environment[[variable]]
}

check_basis_support <- function(data, label, k_configuration = main_k) {
  cells <- unique(data[c("lon", "lat")])
  unique_counts <- c(
    vapply(climate, function(variable) length(unique(data[[variable]])), integer(1)),
    year = length(unique(data$year)),
    space = nrow(cells)
  )
  required_counts <- c(
    k_configuration$environment[climate],
    year = k_configuration$year,
    space = k_configuration$space
  )
  insufficient <- unique_counts < required_counts

  if (any(insufficient)) {
    stop(label, " has insufficient unique values/locations for the requested k: ",
         paste(names(unique_counts)[insufficient], collapse = ", "))
  }
  if (qr(cbind(1, as.matrix(cells)))$rank < 3L) {
    stop(label, " has collinear spatial grid-cell coordinates.")
  }
  invisible(TRUE)
}

fit_gam <- function(variables, data, method = "REML", k_configuration = main_k) {
  smooth_terms <- vapply(variables, function(variable) {
    if (variable == "space") {
      sprintf("s(lon, lat, bs='tp', k=%d)", get_smooth_k(variable, k_configuration))
    } else {
      sprintf("s(%s, bs='tp', k=%d)", variable, get_smooth_k(variable, k_configuration))
    }
  }, character(1))

  right_hand_side <- if (length(smooth_terms)) paste(smooth_terms, collapse = " + ") else "1"
  model_formula <- as.formula(paste("cpue_log ~", right_hand_side), env = asNamespace("mgcv"))

  fitted_model <- mgcv::gam(
    formula = model_formula,
    data = data,
    method = method,
    family = gaussian(link = "identity"),
    na.action = na.fail
  )

  actual_k <- if (length(fitted_model$smooth)) {
    vapply(fitted_model$smooth, function(smooth) smooth$bs.dim, numeric(1))
  } else {
    numeric(0)
  }
  expected_k <- if (length(variables)) {
    vapply(variables, function(variable) get_smooth_k(variable, k_configuration), numeric(1))
  } else {
    numeric(0)
  }

  if (length(actual_k) != length(expected_k) ||
      any(as.integer(actual_k) != as.integer(expected_k))) {
    stop("The fitted basis dimensions do not match the requested k values: ", right_hand_side)
  }

  if (identical(fitted_model$converged, FALSE) ||
      (!is.null(fitted_model$outer.info$conv) &&
       fitted_model$outer.info$conv != "full convergence")) {
    stop("GAM did not converge using ", method, ": ", right_hand_side)
  }

  fitted_model
}

# =============================================================================
# 3. Spatial autocorrelation: Global Moran's I with inverse Euclidean weights
# =============================================================================

# Calculate Euclidean distances (km) after projecting longitude and latitude
# onto a local equirectangular plane at the configured reference latitude.
# This is a regional distance approximation for the tropical Pacific domain.
euclidean_distance_km <- function(longitude, latitude) {
  if (length(longitude) != length(latitude)) {
    stop("Longitude and latitude vectors must have the same length.")
  }

  reference_latitude_rad <- distance_reference_latitude * pi / 180
  longitude_difference <- abs(outer(longitude, longitude, "-"))
  longitude_difference <- pmin(longitude_difference, 360 - longitude_difference)
  latitude_difference <- abs(outer(latitude, latitude, "-"))

  x_distance <- earth_radius_km * cos(reference_latitude_rad) *
    longitude_difference * pi / 180
  y_distance <- earth_radius_km * latitude_difference * pi / 180

  sqrt(x_distance^2 + y_distance^2)
}

make_euclidean_weights <- function(longitude, latitude) {
  distance_matrix <- euclidean_distance_km(longitude, latitude)
  n <- nrow(distance_matrix)
  upper_pairs <- upper.tri(distance_matrix) &
    is.finite(distance_matrix) & distance_matrix > 0

  if (is.finite(distance_cutoff_km)) {
    upper_pairs <- upper_pairs & distance_matrix <= distance_cutoff_km
  }

  pair_indices <- which(upper_pairs, arr.ind = TRUE)
  weights <- matrix(0, nrow = n, ncol = n)

  if (nrow(pair_indices)) {
    pair_distances <- distance_matrix[pair_indices]
    pair_weights <- 1 / (pair_distances^distance_power)
    weights[pair_indices] <- pair_weights
    weights[cbind(pair_indices[, 2], pair_indices[, 1])] <- pair_weights
  }

  list(
    W = weights,
    D = distance_matrix,
    n_pairs = nrow(pair_indices),
    n_isolated = sum(rowSums(weights) == 0),
    min_distance_km = if (nrow(pair_indices)) min(distance_matrix[pair_indices]) else NA_real_,
    max_distance_km = if (nrow(pair_indices)) max(distance_matrix[pair_indices]) else NA_real_
  )
}

global_moran_euclidean <- function(values, longitude, latitude,
                                   permutation_seed = seed) {
  n <- length(values)
  empty_result <- data.frame(
    n_pairs = 0L,
    n_isolated = n,
    Moran_I = NA_real_,
    expected_I = if (n > 1L) -1 / (n - 1) else NA_real_,
    p_value = NA_real_,
    min_distance_km = NA_real_,
    max_distance_km = NA_real_
  )

  if (n < 3L || any(!is.finite(values))) return(empty_result)

  centred_values <- values - mean(values)
  sum_squares <- sum(centred_values^2)
  if (!is.finite(sum_squares) || sum_squares <= 0) return(empty_result)

  weight_object <- make_euclidean_weights(longitude, latitude)
  weights <- weight_object$W
  weight_sum <- sum(weights)
  if (!is.finite(weight_sum) || weight_sum <= 0) return(empty_result)

  # Global Moran's I for a symmetric, unstandardized weight matrix:
  # I = (n / S0) * [z' W z / sum(z^2)].
  observed_I <- as.numeric(
    (n / weight_sum) * sum(centred_values * as.numeric(weights %*% centred_values)) /
      sum_squares
  )
  expected_I <- -1 / (n - 1)

  # Use chunked permutation matrices to limit memory use while retaining the
  # configured number of random permutations.
  set.seed(permutation_seed)
  permutation_statistics <- numeric(n_perm)
  first_index <- 1L

  while (first_index <= n_perm) {
    last_index <- min(n_perm, first_index + permutation_chunk_size - 1L)
    chunk_n <- last_index - first_index + 1L
    permuted_values <- vapply(
      seq_len(chunk_n),
      function(j) sample(centred_values, size = n, replace = FALSE),
      numeric(n)
    )
    weighted_permutations <- weights %*% permuted_values
    permutation_statistics[first_index:last_index] <-
      (n / weight_sum) * colSums(permuted_values * weighted_permutations) / sum_squares
    first_index <- last_index + 1L
  }

  # Two-sided permutation p-value relative to the theoretical expectation.
  p_value <- (1 + sum(
    abs(permutation_statistics - expected_I) >=
      abs(observed_I - expected_I) - 1e-12
  )) / (n_perm + 1)

  data.frame(
    n_pairs = weight_object$n_pairs,
    n_isolated = weight_object$n_isolated,
    Moran_I = observed_I,
    expected_I = expected_I,
    p_value = p_value,
    min_distance_km = weight_object$min_distance_km,
    max_distance_km = weight_object$max_distance_km
  )
}

moran_by_year <- function(data, values, label) {
  if (length(values) != nrow(data)) {
    stop("The Moran's I input vector does not match the number of data rows.")
  }

  year_groups <- split(seq_len(nrow(data)), data$year)
  results <- lapply(year_groups, function(index) {
    year_value <- data$year[index[1L]]
    statistic <- global_moran_euclidean(
      values[index], data$lon[index], data$lat[index],
      permutation_seed = seed + as.integer(year_value)
    )
    cbind(
      data.frame(model = label, year = year_value, n_cells = length(index)),
      statistic
    )
  })

  output <- do.call(rbind, results)
  output$q_BH <- NA_real_
  valid_p <- is.finite(output$p_value)
  if (any(valid_p)) {
    output$q_BH[valid_p] <- p.adjust(output$p_value[valid_p], method = "BH")
  }
  rownames(output) <- NULL
  output
}

summarize_moran <- function(moran_table, significance_level = alpha) {
  groups <- split(moran_table, moran_table$model)
  do.call(rbind, lapply(groups, function(group) {
    valid <- is.finite(group$Moran_I)
    data.frame(
      model = group$model[1L],
      years_tested = sum(valid),
      years_p_significant = sum(group$p_value < significance_level, na.rm = TRUE),
      years_BH_significant = sum(group$q_BH < significance_level, na.rm = TRUE),
      median_I = if (any(valid)) median(group$Moran_I[valid]) else NA_real_,
      min_I = if (any(valid)) min(group$Moran_I[valid]) else NA_real_,
      max_I = if (any(valid)) max(group$Moran_I[valid]) else NA_real_,
      median_p = if (any(valid)) median(group$p_value[valid], na.rm = TRUE) else NA_real_,
      row.names = NULL
    )
  }))
}

# =============================================================================
# 4. Temporal autocorrelation within grid cells (lags 1-5 years)
# =============================================================================

temporal_autocorrelation_by_cell <- function(data, values, label,
                                              lags = temporal_lags,
                                              minimum_pairs = min_temporal_pairs) {
  if (length(values) != nrow(data)) {
    stop("The temporal-autocorrelation input vector does not match the data rows.")
  }

  cell_key <- paste(data$lon, data$lat, sep = "_")
  cell_groups <- split(seq_len(nrow(data)), cell_key)
  output <- list()

  for (index in cell_groups) {
    index <- index[order(data$year[index])]
    years <- data$year[index]
    cell_values <- values[index]

    for (lag_value in lags) {
      matched_index <- match(years + lag_value, years)
      matched <- !is.na(matched_index)
      first_values <- cell_values[matched]
      second_values <- cell_values[matched_index[matched]]
      finite_pairs <- is.finite(first_values) & is.finite(second_values)
      first_values <- first_values[finite_pairs]
      second_values <- second_values[finite_pairs]
      n_pairs <- length(first_values)

      correlation <- if (n_pairs >= minimum_pairs &&
                         sd(first_values) > 0 && sd(second_values) > 0) {
        cor(first_values, second_values, method = "pearson")
      } else {
        NA_real_
      }

      output[[length(output) + 1L]] <- data.frame(
        model = label,
        lon = data$lon[index[1L]],
        lat = data$lat[index[1L]],
        lag = lag_value,
        n_pairs = n_pairs,
        r = correlation
      )
    }
  }

  result <- do.call(rbind, output)
  rownames(result) <- NULL
  result
}

summarize_temporal_autocorrelation <- function(temporal_table) {
  keys <- unique(temporal_table[c("model", "lag")])
  do.call(rbind, lapply(seq_len(nrow(keys)), function(index) {
    group <- temporal_table[
      temporal_table$model == keys$model[index] &
        temporal_table$lag == keys$lag[index], , drop = FALSE
    ]
    valid <- group[is.finite(group$r), , drop = FALSE]

    if (!nrow(valid)) {
      return(data.frame(
        model = keys$model[index], lag = keys$lag[index], n_cells = 0L,
        median_r = NA_real_, q25 = NA_real_, q75 = NA_real_,
        positive_pct = NA_real_, median_pairs = NA_real_
      ))
    }

    data.frame(
      model = keys$model[index],
      lag = keys$lag[index],
      n_cells = nrow(valid),
      median_r = median(valid$r),
      q25 = unname(quantile(valid$r, 0.25)),
      q75 = unname(quantile(valid$r, 0.75)),
      positive_pct = 100 * mean(valid$r > 0),
      median_pairs = median(valid$n_pairs)
    )
  }))
}

run_input_autocorrelation <- function(data, output_directory) {
  spatial <- rbind(
    moran_by_year(data, data$cpue, "raw_CPUE"),
    moran_by_year(data, data$cpue_log, "log_CPUE_response")
  )
  temporal <- rbind(
    temporal_autocorrelation_by_cell(data, data$cpue, "raw_CPUE"),
    temporal_autocorrelation_by_cell(data, data$cpue_log, "log_CPUE_response")
  )

  spatial_summary <- summarize_moran(spatial)
  temporal_summary <- summarize_temporal_autocorrelation(temporal)

  write.csv(spatial, file.path(output_directory, "raw_data_moran_by_year.csv"), row.names = FALSE)
  write.csv(spatial_summary, file.path(output_directory, "raw_data_moran_summary.csv"), row.names = FALSE)
  write.csv(temporal, file.path(output_directory, "raw_data_temporal_autocorrelation_by_cell.csv"), row.names = FALSE)
  write.csv(temporal_summary, file.path(output_directory, "raw_data_temporal_autocorrelation_summary.csv"), row.names = FALSE)

  list(
    spatial = spatial,
    spatial_summary = spatial_summary,
    temporal = temporal,
    temporal_summary = temporal_summary
  )
}

# =============================================================================
# 5. Basis-dimension sensitivity analysis
# =============================================================================

get_smooth_summary <- function(model, model_label) {
  smooth_table <- summary(model)$s.table
  if (is.null(smooth_table) || !nrow(smooth_table)) {
    return(data.frame())
  }

  basis_dimensions <- vapply(model$smooth, function(smooth) smooth$bs.dim, numeric(1))
  data.frame(
    specification = model_label,
    term = rownames(smooth_table),
    basis_k = as.integer(basis_dimensions),
    edf = smooth_table[, "edf"],
    reference_df = smooth_table[, "Ref.df"],
    F = smooth_table[, "F"],
    nominal_p = smooth_table[, "p-value"],
    row.names = NULL
  )
}

effect_curve <- function(model, data, variable, n_points = 200L) {
  reference_values <- as.data.frame(lapply(data[c(climate, "year", "lon", "lat")], median))
  prediction_data <- reference_values[rep(1L, n_points), , drop = FALSE]
  prediction_data[[variable]] <- seq(
    min(data[[variable]]), max(data[[variable]]), length.out = n_points
  )

  smooth_object <- Filter(function(smooth) identical(smooth$term, variable), model$smooth)
  if (!length(smooth_object)) return(NULL)

  term_label <- smooth_object[[1L]]$label
  prediction <- predict(
    model, newdata = prediction_data, type = "terms",
    terms = term_label, se.fit = TRUE
  )
  effect <- as.numeric(prediction$fit[, term_label])
  standard_error <- as.numeric(prediction$se.fit[, term_label])

  data.frame(
    variable = variable,
    x = prediction_data[[variable]],
    effect = effect,
    se = standard_error,
    lower = effect - qnorm(0.975) * standard_error,
    upper = effect + qnorm(0.975) * standard_error
  )
}

run_k_sensitivity <- function(data, output_directory) {
  # The full environmental model is used to assess basis-dimension sensitivity.
  # Environmental k values are increased individually and jointly, after the
  # year and spatial dimensions have been increased to their final settings.
  k_specifications <- list(
    baseline_env10_year10_space60 = make_k_configuration(10L, 10L, 60L),
    year20_only = make_k_configuration(10L, 20L, 60L),
    space120_only = make_k_configuration(10L, 10L, 120L),
    year20_space120 = make_k_configuration(10L, 20L, 120L),
    sst20_only = make_k_configuration(c(sst = 20L, thermocline = 10L, u = 10L), 20L, 120L),
    thermocline20_only = make_k_configuration(c(sst = 10L, thermocline = 20L, u = 10L), 20L, 120L),
    u20_only = make_k_configuration(c(sst = 10L, thermocline = 10L, u = 20L), 20L, 120L),
    all_environment20 = make_k_configuration(20L, 20L, 120L)
  )

  full_variables <- c(climate, controls)
  fitted_models <- lapply(names(k_specifications), function(specification) {
    configuration <- k_specifications[[specification]]
    check_basis_support(data, paste("k sensitivity", specification), configuration)
    fit_gam(full_variables, data, method = "REML", k_configuration = configuration)
  })
  names(fitted_models) <- names(k_specifications)

  baseline_deviance <- 100 * summary(fitted_models[[1L]])$dev.expl
  model_summary <- do.call(rbind, lapply(names(fitted_models), function(specification) {
    model <- fitted_models[[specification]]
    model_statistics <- summary(model)
    configuration <- k_specifications[[specification]]
    data.frame(
      specification = specification,
      k_sst = configuration$environment[["sst"]],
      k_thermocline = configuration$environment[["thermocline"]],
      k_u = configuration$environment[["u"]],
      k_year = configuration$year,
      k_space = configuration$space,
      explained_deviance_pct = 100 * model_statistics$dev.expl,
      change_from_baseline_pp = 100 * model_statistics$dev.expl - baseline_deviance,
      adjusted_R2 = model_statistics$r.sq,
      row.names = NULL
    )
  }))

  smooth_summary <- do.call(rbind, lapply(names(fitted_models), function(specification) {
    get_smooth_summary(fitted_models[[specification]], specification)
  }))

  effect_curves <- do.call(rbind, lapply(names(fitted_models), function(specification) {
    do.call(rbind, lapply(climate, function(variable) {
      curve <- effect_curve(fitted_models[[specification]], data, variable)
      if (is.null(curve)) return(NULL)
      cbind(specification = specification, curve)
    }))
  }))

  set.seed(seed)
  final_full_k_check <- mgcv::k.check(
    fitted_models[["year20_space120"]],
    subsample = k_check_subsample,
    n.rep = k_check_replicates
  )
  final_full_k_check <- data.frame(
    model = "full_model_k10_year20_space120",
    term = rownames(final_full_k_check),
    as.data.frame(final_full_k_check),
    row.names = NULL,
    check.names = FALSE
  )

  write.csv(model_summary, file.path(output_directory, "basis_k_sensitivity_models.csv"), row.names = FALSE)
  write.csv(smooth_summary, file.path(output_directory, "basis_k_sensitivity_smooth_terms.csv"), row.names = FALSE)
  write.csv(effect_curves, file.path(output_directory, "basis_k_sensitivity_effect_curves.csv"), row.names = FALSE)
  write.csv(final_full_k_check, file.path(output_directory, "basis_k_check_full_model.csv"), row.names = FALSE)

  list(
    models = fitted_models,
    specifications = k_specifications,
    model_summary = model_summary,
    smooth_summary = smooth_summary,
    effect_curves = effect_curves,
    full_model_k_check = final_full_k_check
  )
}

# =============================================================================
# 6. ML-AIC model selection and REML refitting
# =============================================================================

fit_model_set <- function(data, label, k_configuration = main_k) {
  check_basis_support(data, label, k_configuration)

  environmental_subsets <- c(
    list(character()),
    unlist(lapply(seq_along(climate), function(number) {
      combn(climate, number, simplify = FALSE)
    }), recursive = FALSE)
  )

  candidate_ids <- vapply(environmental_subsets, function(variables) {
    if (!length(variables)) "adjustment_only" else paste(variables, collapse = "+")
  }, character(1))
  candidate_ids[length(candidate_ids)] <- "full"

  candidate_specifications <- setNames(
    lapply(environmental_subsets, function(variables) c(variables, controls)),
    candidate_ids
  )

  # These two reference models are reported for context but are not eligible
  # for selection among the eight models with common year and spatial controls.
  specifications <- c(
    list(null_intercept = character(), climate_only = climate),
    candidate_specifications
  )

  ml_aic <- vapply(specifications, function(variables) {
    fitted <- fit_gam(variables, data, method = "ML", k_configuration = k_configuration)
    AIC(fitted)
  }, numeric(1))

  if (any(!is.finite(ml_aic))) stop(label, " produced a non-finite ML-AIC value.")
  selected_candidate <- candidate_ids[which.min(ml_aic[candidate_ids])]

  ranking <- data.frame(
    model = names(specifications),
    climate_terms = vapply(specifications, function(variables) {
      selected_terms <- intersect(climate, variables)
      if (length(selected_terms)) paste(selected_terms, collapse = " + ") else "(none)"
    }, character(1)),
    includes_year = vapply(specifications, function(variables) "year" %in% variables, logical(1)),
    includes_space = vapply(specifications, function(variables) "space" %in% variables, logical(1)),
    eligible_for_selection = names(specifications) %in% candidate_ids,
    ML_AIC = unname(ml_aic),
    selected = names(specifications) == selected_candidate,
    row.names = NULL
  )

  ranking$delta_AIC <- NA_real_
  eligible_rows <- ranking$eligible_for_selection
  ranking$delta_AIC[eligible_rows] <-
    ranking$ML_AIC[eligible_rows] - min(ranking$ML_AIC[eligible_rows])
  ranking <- ranking[order(!ranking$eligible_for_selection, ranking$ML_AIC), ]
  rownames(ranking) <- NULL

  # Refit the reference models, full model, and AIC-selected formula using REML.
  reference_ids <- c("null_intercept", "climate_only", "adjustment_only", "full")
  required_ids <- unique(c(reference_ids, selected_candidate))
  reml_fits <- setNames(lapply(required_ids, function(model_id) {
    fit_gam(
      specifications[[model_id]], data,
      method = "REML", k_configuration = k_configuration
    )
  }), required_ids)

  models <- reml_fits[reference_ids]
  models$AIC_selected <- reml_fits[[selected_candidate]]
  specifications$AIC_selected <- specifications[[selected_candidate]]

  list(
    models = models,
    specifications = specifications,
    ranking = ranking,
    ml_aic = c(ml_aic, AIC_selected = ml_aic[[selected_candidate]]),
    selected_candidate = selected_candidate
  )
}

selected_model_smooths <- function(model) {
  get_smooth_summary(model, "AIC_selected")
}

# =============================================================================
# 7. Partial-effect curves and characteristic points
# =============================================================================

extract_curve_points <- function(models, data, output_directory,
                                 model_ids = c("AIC_selected", "full", "climate_only"),
                                 n_grid = 4001L) {
  variable_units <- c(sst = "degC", thermocline = "m", u = "m/s")
  reference_values <- as.data.frame(lapply(data[c(climate, "year", "lon", "lat")], median))
  results <- list()

  for (model_id in model_ids) {
    if (!model_id %in% names(models)) next
    model <- models[[model_id]]

    for (variable in climate) {
      smooth_object <- Filter(function(smooth) identical(smooth$term, variable), model$smooth)
      make_row <- function(type, x = NA_real_, y = NA_real_, lower = NA_real_,
                           upper = NA_real_, status = "ok") {
        data.frame(
          model = model_id, variable = variable,
          x_unit = unname(variable_units[variable]), point_type = type,
          x = x, y = y, lower_95 = lower, upper_95 = upper, status = status
        )
      }

      if (!length(smooth_object)) {
        results[[length(results) + 1L]] <- make_row("none", status = "term_omitted")
        next
      }

      term_label <- smooth_object[[1L]]$label
      evaluate_smooth <- function(x, with_standard_error = FALSE) {
        new_data <- reference_values[rep(1L, length(x)), , drop = FALSE]
        new_data[[variable]] <- x
        prediction <- predict(
          model, newdata = new_data, type = "terms",
          terms = term_label, se.fit = with_standard_error
        )
        if (!with_standard_error) return(as.numeric(prediction[, term_label]))
        estimate <- as.numeric(prediction$fit[, term_label])
        standard_error <- as.numeric(prediction$se.fit[, term_label])
        cbind(
          y = estimate,
          lower = estimate - qnorm(0.975) * standard_error,
          upper = estimate + qnorm(0.975) * standard_error
        )
      }

      predictor_range <- range(data[[variable]])
      predictor_span <- diff(predictor_range)
      if (!is.finite(predictor_span) || predictor_span <= 0) {
        stop("Invalid predictor range for ", variable)
      }

      grid <- seq(predictor_range[1L], predictor_range[2L], length.out = n_grid)
      smooth_values <- evaluate_smooth(grid)
      if (!all(is.finite(smooth_values))) {
        stop("Non-finite partial effect for model ", model_id, " and variable ", variable)
      }

      x_tolerance <- max(predictor_span * 1e-10, .Machine$double.eps^0.75)
      y_tolerance <- max(1, max(abs(smooth_values))) * 1e-10
      remove_duplicates <- function(x) {
        x <- sort(x[is.finite(x)])
        if (length(x) < 2L) return(x)
        x[c(TRUE, diff(x) > max(predictor_span * 1e-8, x_tolerance * 10))]
      }
      emit_points <- function(type, x) {
        if (!length(x)) {
          results[[length(results) + 1L]] <<- make_row(type, status = "not_found")
        } else {
          estimates <- evaluate_smooth(x, with_standard_error = TRUE)
          results[[length(results) + 1L]] <<- make_row(
            type, x, estimates[, "y"], estimates[, "lower"], estimates[, "upper"]
          )
        }
      }

      if (diff(range(smooth_values)) <= y_tolerance) {
        results[[length(results) + 1L]] <- make_row(
          "none",
          status = if (max(abs(smooth_values)) <= y_tolerance) "flat_near_zero" else "flat_curve"
        )
        next
      }

      # Identify interior extrema from changes in the slope, then refine them
      # by optimizing the fitted smooth itself within the corresponding bracket.
      slopes <- diff(smooth_values)
      nonzero_slopes <- which(slopes != 0)
      local_maxima <- local_minima <- numeric()

      if (length(nonzero_slopes) >= 2L) {
        for (j in seq_len(length(nonzero_slopes) - 1L)) {
          first <- nonzero_slopes[j]
          second <- nonzero_slopes[j + 1L]
          if (sign(slopes[first]) == sign(slopes[second])) next
          is_maximum <- slopes[first] > 0
          optimum <- optimize(
            evaluate_smooth,
            interval = c(grid[first], grid[second + 1L]),
            maximum = is_maximum,
            tol = x_tolerance
          )
          x_star <- if (is_maximum) optimum$maximum else optimum$minimum
          if (x_star <= predictor_range[1L] + x_tolerance ||
              x_star >= predictor_range[2L] - x_tolerance) next
          if (is_maximum) local_maxima <- c(local_maxima, x_star) else local_minima <- c(local_minima, x_star)
        }
      }

      local_maxima <- remove_duplicates(local_maxima)
      local_minima <- remove_duplicates(local_minima)
      extrema <- c(local_maxima, local_minima)
      extended_grid <- sort(unique(c(grid, extrema)))
      extended_values <- evaluate_smooth(extended_grid)
      zero_crossings <- extended_grid[extended_values == 0]

      if (length(extended_grid) > 1L) {
        for (j in seq_len(length(extended_grid) - 1L)) {
          if (extended_values[j] == 0 || extended_values[j + 1L] == 0) next
          if (sign(extended_values[j]) != sign(extended_values[j + 1L])) {
            zero_crossings <- c(
              zero_crossings,
              uniroot(
                evaluate_smooth,
                interval = c(extended_grid[j], extended_grid[j + 1L]),
                f.lower = extended_values[j], f.upper = extended_values[j + 1L],
                tol = x_tolerance
              )$root
            )
          }
        }
      }

      zero_crossings <- remove_duplicates(zero_crossings)
      emit_points("zero_intersection", zero_crossings)

      if (length(extrema)) {
        near_zero_extrema <- extrema[abs(evaluate_smooth(extrema)) <= y_tolerance]
        near_zero_extrema <- near_zero_extrema[
          !vapply(near_zero_extrema, function(x) {
            any(abs(zero_crossings - x) <= predictor_span * 1e-8)
          }, logical(1))
        ]
        if (length(near_zero_extrema)) {
          emit_points("possible_zero_tangency", remove_duplicates(near_zero_extrema))
        }
      }

      if (variable %in% c("sst", "u")) {
        emit_points("local_maximum", local_maxima)
        emit_points("local_minimum", local_minima)
      }
    }
  }

  result <- if (length(results)) do.call(rbind, results) else data.frame()
  rownames(result) <- NULL
  write.csv(result, file.path(output_directory, "GAM_curve_points_all_models.csv"), row.names = FALSE)
  selected <- result[result$model == "AIC_selected", , drop = FALSE]
  write.csv(selected, file.path(output_directory, "GAM_curve_points_AIC_selected.csv"), row.names = FALSE)
  result
}

# =============================================================================
# 8. Five-fold contiguous year-block cross-validation with temporal buffers
# =============================================================================

calculate_cv_scores <- function(predictions, model_ids) {
  observed <- predictions$observed
  prediction_matrix <- as.matrix(predictions[model_ids])
  errors <- sweep(prediction_matrix, 1L, observed, "-")
  total_sum_squares <- sum((observed - mean(observed))^2)

  data.frame(
    model = model_ids,
    n_test = length(observed),
    CV_RMSE_log = sqrt(colMeans(errors^2)),
    CV_MAE_log = colMeans(abs(errors)),
    CV_R2 = if (total_sum_squares > 0) {
      1 - colSums(errors^2) / total_sum_squares
    } else {
      NA_real_
    },
    row.names = NULL
  )
}

run_blocked_cross_validation <- function(data, model_ids) {
  observed_years <- sort(unique(data$year))
  if (length(observed_years) < n_folds) {
    stop("Insufficient distinct years for the requested cross-validation.")
  }

  # Divide the ordered set of observed years into five approximately equal blocks.
  # Training data can include years later than the test block; this design
  # assesses blocked generalization and is not a strict forward-hindcast design.
  fold_labels <- cut(
    seq_along(observed_years), breaks = n_folds,
    labels = FALSE, include.lowest = TRUE
  )
  test_year_blocks <- split(observed_years, fold_labels)

  fold_design <- fold_scores <- fold_predictions <- vector("list", length(test_year_blocks))

  for (fold in seq_along(test_year_blocks)) {
    test_years <- test_year_blocks[[fold]]
    first_test_year <- min(test_years)
    last_test_year <- max(test_years)

    test_rows <- data$year %in% test_years
    train_rows <- data$year < (first_test_year - buffer_years) |
      data$year > (last_test_year + buffer_years)
    train_data <- data[train_rows, , drop = FALSE]
    test_data <- data[test_rows, , drop = FALSE]

    buffered_years <- intersect(
      observed_years,
      setdiff(seq.int(first_test_year - buffer_years,
                      last_test_year + buffer_years), test_years)
    )

    fold_label <- sprintf(
      "CV fold %d (held-out years %d-%d)", fold, first_test_year, last_test_year
    )
    cat("\nFitting ", fold_label, "\n", sep = "")

    if (!nrow(train_data) || !nrow(test_data)) {
      stop(fold_label, " has an empty training or test dataset.")
    }

    # Re-run ML-AIC selection using training data only, then refit each required
    # comparison model and the fold-specific AIC-selected model using REML.
    fold_result <- fit_model_set(train_data, fold_label, k_configuration = main_k)

    prediction_table <- data.frame(
      fold = fold,
      test_data[c("year", "lon", "lat")],
      observed = test_data$cpue_log
    )

    for (model_id in model_ids) {
      prediction_table[[model_id]] <- as.numeric(
        predict(fold_result$models[[model_id]], newdata = test_data, type = "response")
      )
    }

    if (!all(is.finite(as.matrix(prediction_table[model_ids])))) {
      stop(fold_label, " produced non-finite predictions.")
    }

    fold_design[[fold]] <- data.frame(
      fold = fold,
      first_test_year = first_test_year,
      last_test_year = last_test_year,
      n_test_years = length(test_years),
      n_train_rows = nrow(train_data),
      n_test_rows = nrow(test_data),
      n_buffered_rows = sum(!(train_rows | test_rows)),
      buffered_years = paste(buffered_years, collapse = ","),
      selected_model_in_training_fold = fold_result$selected_candidate,
      selected_climate_terms_in_training_fold = paste(
        intersect(climate, fold_result$specifications[[fold_result$selected_candidate]]),
        collapse = "+"
      ),
      row.names = NULL
    )

    score_table <- calculate_cv_scores(prediction_table, model_ids)
    fold_scores[[fold]] <- cbind(
      fold_design[[fold]][rep(1L, nrow(score_table)), , drop = FALSE],
      score_table
    )
    fold_predictions[[fold]] <- prediction_table
  }

  all_predictions <- do.call(rbind, fold_predictions)
  keys <- c("year", "lat", "lon")
  if (nrow(all_predictions) != nrow(data) || anyDuplicated(all_predictions[keys])) {
    stop("Cross-validation did not produce exactly one held-out prediction per observation.")
  }

  list(
    design = do.call(rbind, fold_design),
    fold_scores = do.call(rbind, fold_scores),
    pooled_scores = calculate_cv_scores(all_predictions, model_ids),
    predictions = all_predictions
  )
}

# =============================================================================
# 9. Model diagnostics, concurvity, and predictor VIF
# =============================================================================

calculate_environmental_vif <- function(data) {
  vif_values <- vapply(climate, function(variable) {
    other_variables <- setdiff(climate, variable)
    auxiliary_model <- lm(
      reformulate(other_variables, response = variable),
      data = data
    )
    r_squared <- summary(auxiliary_model)$r.squared
    if (!is.finite(r_squared) || r_squared >= 1) Inf else 1 / (1 - r_squared)
  }, numeric(1))

  data.frame(variable = names(vif_values), VIF = as.numeric(vif_values), row.names = NULL)
}

calculate_concurvity <- function(model) {
  concurvity_matrix <- mgcv::concurvity(model, full = TRUE)
  data.frame(
    measure = rownames(concurvity_matrix),
    as.data.frame(concurvity_matrix, check.names = FALSE),
    row.names = NULL,
    check.names = FALSE
  )
}

calculate_k_check <- function(model, model_label) {
  set.seed(seed)
  check <- mgcv::k.check(
    model,
    subsample = k_check_subsample,
    n.rep = k_check_replicates
  )
  data.frame(
    model = model_label,
    term = rownames(check),
    as.data.frame(check),
    row.names = NULL,
    check.names = FALSE
  )
}

# =============================================================================
# 10. Publication figure: AIC-selected GAM partial effects
# =============================================================================

save_pdf_png <- function(file_stem, width, height, draw_function) {
  pdf(paste0(file_stem, ".pdf"), width = width, height = height, family = "Times")
  tryCatch(draw_function(), finally = grDevices::dev.off())

  png(
    paste0(file_stem, ".png"),
    width = width, height = height, units = "in", res = figure_dpi
  )
  tryCatch(draw_function(), finally = grDevices::dev.off())
}

plot_partial_effects <- function(model, data, output_directory) {
  # Plot only environmental smooth terms retained in the AIC-selected GAM.
  selected_variables <- climate[vapply(climate, function(variable) {
    any(vapply(model$smooth, function(smooth) identical(smooth$term, variable), logical(1)))
  }, logical(1))]

  if (!length(selected_variables)) {
    message("No environmental smooth terms were retained by the AIC-selected model; no partial-effect figure was generated.")
    return(invisible(NULL))
  }

  x_labels <- list(
    sst = expression(SST~anomaly~(degree*C)),
    thermocline = "Thermocline-depth anomaly (m)",
    u = expression(Zonal~wind~anomaly~(m~s^{-1}))
  )

  curve_data <- do.call(rbind, lapply(selected_variables, function(variable) {
    effect_curve(model, data, variable)
  }))
  write.csv(
    curve_data,
    file.path(output_directory, "AIC_selected_GAM_partial_effect_curves.csv"),
    row.names = FALSE
  )

  set.seed(seed)
  rug_indices <- sample.int(nrow(data), min(nrow(data), 2000L))
  file_stem <- file.path(output_directory, "Fig_AIC_selected_GAM_partial_effects")

  draw <- function() {
    old_par <- par(no.readonly = TRUE)
    on.exit(par(old_par))
    panel_count <- length(selected_variables)
    par(
      mfrow = c(1, panel_count),
      mar = c(4.2, 4.0, 2.8, 1.0),
      oma = c(0.2, 1.5, 1.0, 0.2),
      mgp = c(2.3, 0.7, 0),
      las = 1,
      family = "serif"
    )

    for (variable in selected_variables) {
      curve <- curve_data[curve_data$variable == variable, , drop = FALSE]
      x_range <- range(data[[variable]], na.rm = TRUE)
      y_range <- range(curve$lower, curve$upper, na.rm = TRUE)

      plot(
        NA, xlim = x_range, ylim = y_range,
        xlab = x_labels[[variable]], ylab = "Partial effect",
        main = variable
      )
      polygon(
        c(curve$x, rev(curve$x)),
        c(curve$lower, rev(curve$upper)),
        col = "grey85", border = NA
      )
      abline(h = 0, lty = 2, col = "grey45")
      lines(curve$x, curve$effect, col = "#214660", lwd = 2)
      rug(
        data[[variable]][rug_indices],
        ticksize = 0.025,
        col = adjustcolor("grey25", alpha.f = 0.18)
      )
    }

    mtext(
      "AIC-selected GAM: environmental partial effects",
      side = 3, outer = TRUE, line = -0.2, font = 2
    )
    mtext(
      sprintf("Partial effect on log(CPUE + %g)", offset_cpue),
      side = 2, outer = TRUE, line = 0.2, las = 0
    )
  }

  save_pdf_png(file_stem, max(4.2, 3.5 * length(selected_variables)), 4.0, draw)
  invisible(curve_data)
}


# =============================================================================
# 11. Main analysis workflow
# =============================================================================

create_run_directory <- function(parent_directory) {
  if (!dir.exists(parent_directory)) {
    dir.create(parent_directory, recursive = TRUE, showWarnings = FALSE)
  }
  if (!dir.exists(parent_directory)) stop("Cannot create output parent: ", parent_directory)

  run_name <- paste0("run_", format(Sys.time(), "%Y%m%d_%H%M%S"))
  output_directory <- file.path(parent_directory, run_name)
  suffix <- 1L
  while (dir.exists(output_directory)) {
    output_directory <- file.path(parent_directory, paste0(run_name, "_", suffix))
    suffix <- suffix + 1L
  }
  if (!dir.create(output_directory, recursive = TRUE)) {
    stop("Cannot create output directory: ", output_directory)
  }
  normalizePath(output_directory, winslash = "/", mustWork = TRUE)
}

run_analysis <- function(input_path = DEFAULT_INPUT,
                          output_parent = DEFAULT_OUTPUT_PARENT) {
  if (!requireNamespace("mgcv", quietly = TRUE)) {
    stop("Package 'mgcv' is required. Install it using install.packages('mgcv').")
  }

  input_path <- normalizePath(input_path, winslash = "/", mustWork = TRUE)
  output_directory <- create_run_directory(output_parent)
  data <- read_annual_data(input_path)

  save_csv <- function(object, filename) {
    write.csv(object, file.path(output_directory, filename), row.names = FALSE)
  }
  print_table <- function(title, object, digits = 7L) {
    cat("\n", title, "\n", sep = "")
    print(object, row.names = FALSE, digits = digits)
  }

  # Record the input data characteristics and analysis configuration.
  data_summary <- data.frame(
    n_observations = nrow(data),
    n_years = length(unique(data$year)),
    first_year = min(data$year),
    last_year = max(data$year),
    n_grid_cells = nrow(unique(data[c("lon", "lat")])),
    zero_cpue_observations = sum(data$cpue == 0),
    original_input_rows = attr(data, "n_raw_rows"),
    excluded_incomplete_rows = attr(data, "n_excluded_rows"),
    row.names = NULL
  )
  save_csv(data_summary, "input_data_summary.csv")

  cat("Input file: ", input_path, "\n", sep = "")
  cat("Output directory: ", output_directory, "\n", sep = "")
  cat(sprintf("Response: log(CPUE + %.2f); Gaussian family with identity link.\n", offset_cpue))
  cat("Main basis dimensions: environmental k = 10; year k = 20; spatial k = 120.\n")
  cat("Spatial weights: inverse Euclidean distance (1/d), no distance cutoff.\n")
  cat("Validation: five contiguous year blocks with a one-year buffer.\n")

  # ---------------------------------------------------------------------------
  # Step 1. Diagnose spatiotemporal autocorrelation in the original data.
  # ---------------------------------------------------------------------------
  cat("\n[Step 1/7] Diagnosing autocorrelation in the original annual data.\n")
  input_diagnostics <- run_input_autocorrelation(data, output_directory)
  print_table("Original-data spatial Moran's I summary", input_diagnostics$spatial_summary)
  print_table("Original-data temporal autocorrelation summary", input_diagnostics$temporal_summary)


  # ---------------------------------------------------------------------------
  # Step 2. Evaluate the basis-dimension sensitivity of the full GAM.
  # ---------------------------------------------------------------------------
  cat("\n[Step 2/7] Evaluating basis-dimension sensitivity.\n")
  k_results <- run_k_sensitivity(data, output_directory)
  print_table("Basis-dimension sensitivity: model-level statistics", k_results$model_summary)
  print_table("Basis-dimension sensitivity: smooth-term statistics", k_results$smooth_summary)
  print_table("k-index check for the full model (environmental k=10, year k=20, space k=120)",
              k_results$full_model_k_check)

  # ---------------------------------------------------------------------------
  # Step 3. Select the environmental predictor combination using ML-AIC.
  # ---------------------------------------------------------------------------
  cat("\n[Step 3/7] Selecting environmental predictors using ML-AIC.\n")
  model_set <- fit_model_set(data, "Full dataset", k_configuration = main_k)
  selected_model <- model_set$models$AIC_selected
  selected_formula <- paste(deparse(formula(selected_model)), collapse = " ")

  save_csv(model_set$ranking, "model_selection_ML_AIC.csv")
  print_table("ML-AIC model ranking", model_set$ranking)
  cat("Selected candidate: ", model_set$selected_candidate, "\n", sep = "")
  cat("Selected REML formula: ", selected_formula, "\n", sep = "")


  # ---------------------------------------------------------------------------
  # Step 4. Summarize the selected REML model, EDF, nominal p-values, and k-check.
  # ---------------------------------------------------------------------------
  cat("\n[Step 4/7] Summarizing the AIC-selected REML model.\n")
  model_metrics <- do.call(rbind, lapply(names(model_set$models), function(model_id) {
    model <- model_set$models[[model_id]]
    statistics <- summary(model)
    data.frame(
      model = model_id,
      n = nrow(data),
      explained_deviance_pct = 100 * statistics$dev.expl,
      adjusted_R2 = statistics$r.sq,
      ML_AIC = model_set$ml_aic[[model_id]],
      training_RMSE_log = sqrt(mean(residuals(model, type = "response")^2)),
      row.names = NULL
    )
  }))
  save_csv(model_metrics, "model_fit_summary_REML.csv")
  print_table("Full-data REML model-fit summary", model_metrics)

  selected_smooth_table <- selected_model_smooths(selected_model)
  save_csv(selected_smooth_table, "AIC_selected_model_EDF_F_p_values.csv")
  print_table("AIC-selected model smooth terms (nominal p-values)", selected_smooth_table)

  selected_k_check <- calculate_k_check(selected_model, "AIC_selected_model")
  save_csv(selected_k_check, "k_check_AIC_selected_model.csv")
  print_table("k-index check for the AIC-selected model", selected_k_check)

  environmental_vif <- calculate_environmental_vif(data)
  save_csv(environmental_vif, "environmental_predictor_VIF.csv")
  print_table("Linear auxiliary VIF for environmental predictors", environmental_vif)

  selected_concurvity <- calculate_concurvity(selected_model)
  save_csv(selected_concurvity, "AIC_selected_model_concurvity.csv")
  print_table("AIC-selected model concurvity", selected_concurvity)

  curve_points <- extract_curve_points(model_set$models, data, output_directory)
  print_table(
    "Zero crossings and turning points of the fitted smooths",
    curve_points[curve_points$model == "AIC_selected", , drop = FALSE]
  )
  plot_partial_effects(selected_model, data, output_directory)

  # ---------------------------------------------------------------------------
  # Step 5. Validate the model using five contiguous year blocks and buffers.
  # ---------------------------------------------------------------------------
  cat("\n[Step 5/7] Running five-fold blocked cross-validation.\n")
  model_ids <- names(model_set$models)
  cv_results <- run_blocked_cross_validation(data, model_ids)

  save_csv(cv_results$design, "CV_fold_design.csv")
  save_csv(cv_results$fold_scores, "CV_fold_scores.csv")
  save_csv(cv_results$pooled_scores, "CV_pooled_scores.csv")
  save_csv(cv_results$predictions, "CV_predictions.csv")

  fold_rmse_summary <- do.call(rbind, lapply(
    split(cv_results$fold_scores, cv_results$fold_scores$model),
    function(group) {
      data.frame(
        model = group$model[1L],
        mean_fold_RMSE_log = mean(group$CV_RMSE_log),
        sd_fold_RMSE_log = sd(group$CV_RMSE_log),
        n_folds = nrow(group),
        row.names = NULL
      )
    }
  ))
  rownames(fold_rmse_summary) <- NULL
  save_csv(fold_rmse_summary, "CV_mean_fold_RMSE.csv")

  print_table("Cross-validation fold design", cv_results$design)
  print_table("Cross-validation scores by fold", cv_results$fold_scores)
  print_table("Pooled cross-validation scores", cv_results$pooled_scores)
  print_table("Mean and standard deviation of fold-specific RMSE", fold_rmse_summary)

  cv_columns <- c("CV_RMSE_log", "CV_MAE_log", "CV_R2")
  model_metrics <- cbind(
    model_metrics,
    cv_results$pooled_scores[
      match(model_metrics$model, cv_results$pooled_scores$model), cv_columns, drop = FALSE
    ],
    fold_rmse_summary[
      match(model_metrics$model, fold_rmse_summary$model),
      c("mean_fold_RMSE_log", "sd_fold_RMSE_log"), drop = FALSE
    ]
  )
  save_csv(model_metrics, "model_fit_and_validation_summary.csv")

  baseline_comparisons <- data.frame(
    reference = c(rep("null_intercept", 4L), rep("adjustment_only", 2L)),
    target = c("climate_only", "adjustment_only", "full", "AIC_selected", "full", "AIC_selected")
  )
  reference_rows <- model_metrics[match(baseline_comparisons$reference, model_metrics$model), ]
  target_rows <- model_metrics[match(baseline_comparisons$target, model_metrics$model), ]
  predictor_gain <- data.frame(
    baseline_comparisons,
    explained_deviance_gain_pp = target_rows$explained_deviance_pct - reference_rows$explained_deviance_pct,
    ML_AIC_reduction = reference_rows$ML_AIC - target_rows$ML_AIC,
    pooled_CV_RMSE_reduction_log = reference_rows$CV_RMSE_log - target_rows$CV_RMSE_log,
    mean_fold_RMSE_reduction_log = reference_rows$mean_fold_RMSE_log - target_rows$mean_fold_RMSE_log,
    pooled_CV_R2_gain = target_rows$CV_R2 - reference_rows$CV_R2,
    row.names = NULL
  )
  save_csv(predictor_gain, "predictor_gain_relative_to_baselines.csv")
  print_table("Model gains relative to reference models", predictor_gain)

  # ---------------------------------------------------------------------------
  # Step 6. Diagnose spatial and temporal autocorrelation in selected-model
  # residuals and compare them with the original CPUE and transformed response.
  # ---------------------------------------------------------------------------
  cat("\n[Step 6/7] Diagnosing spatiotemporal autocorrelation in selected-model residuals.\n")
  selected_residuals <- as.numeric(residuals(selected_model, type = "response"))

  residual_spatial <- moran_by_year(
    data, selected_residuals, "AIC_selected_residual"
  )
  residual_temporal <- temporal_autocorrelation_by_cell(
    data, selected_residuals, "AIC_selected_residual"
  )

  spatial_comparison <- rbind(input_diagnostics$spatial, residual_spatial)
  temporal_comparison <- rbind(input_diagnostics$temporal, residual_temporal)
  spatial_comparison_summary <- summarize_moran(spatial_comparison)
  temporal_comparison_summary <- summarize_temporal_autocorrelation(temporal_comparison)

  save_csv(residual_spatial, "AIC_selected_residual_moran_by_year.csv")
  save_csv(summarize_moran(residual_spatial), "AIC_selected_residual_moran_summary.csv")
  save_csv(residual_temporal, "AIC_selected_residual_temporal_autocorrelation_by_cell.csv")
  save_csv(summarize_temporal_autocorrelation(residual_temporal),
           "AIC_selected_residual_temporal_autocorrelation_summary.csv")
  save_csv(spatial_comparison, "spatial_autocorrelation_raw_vs_residuals_by_year.csv")
  save_csv(spatial_comparison_summary, "spatial_autocorrelation_raw_vs_residuals_summary.csv")
  save_csv(temporal_comparison, "temporal_autocorrelation_raw_vs_residuals_by_cell.csv")
  save_csv(temporal_comparison_summary, "temporal_autocorrelation_raw_vs_residuals_summary.csv")

  print_table("Spatial autocorrelation: raw data versus selected-model residuals",
              spatial_comparison_summary)
  print_table("Temporal autocorrelation: raw data versus selected-model residuals",
              temporal_comparison_summary)


  # ---------------------------------------------------------------------------
  # Step 7. Save model objects, summaries, metadata, and session information.
  # ---------------------------------------------------------------------------
  cat("\n[Step 7/7] Saving reproducibility metadata and model objects.\n")
  saveRDS(
    list(
      models = model_set$models,
      selected_candidate = model_set$selected_candidate,
      model_specifications = model_set$specifications,
      main_k = main_k,
      k_sensitivity_models = k_results$models,
      cross_validation = cv_results
    ),
    file.path(output_directory, "GAM_analysis_objects.rds")
  )

  model_summary_lines <- c(
    paste("Input file:", input_path),
    paste("Input MD5:", unname(tools::md5sum(input_path))),
    sprintf("Analysis period: %d-%d", min(data$year), max(data$year)),
    sprintf("Observations: %d", nrow(data)),
    sprintf("Grid cells: %d", nrow(unique(data[c("lon", "lat")]))),
    sprintf("Zero-CPUE observations: %d", sum(data$cpue == 0)),
    paste("R version:", getRversion()),
    paste("mgcv version:", packageVersion("mgcv")),
    sprintf("Response: log(CPUE + %.2f)", offset_cpue),
    "Family/link: Gaussian / identity",
    "Spatial weights: symmetric unstandardized inverse Euclidean distance (w = 1/d)",
    sprintf("Distance cutoff (km): %s", as.character(distance_cutoff_km)),
    sprintf("Spatial permutations: %d", n_perm),
    "Temporal lags: 1-5 years; minimum 10 valid pairs per cell and lag",
    "Main basis dimensions: environmental k = 10; year k = 20; space k = 120",
    paste("AIC-selected candidate:", model_set$selected_candidate),
    paste("AIC-selected REML formula:", selected_formula),
    "Model selection: minimum ML-AIC among eight environmental subsets with common year and spatial controls",
    "Final model estimation: REML",
    "Validation: five contiguous year blocks with one calendar year buffered on each side",
    "This blocked cross-validation design may train on years later than a held-out block; it is not strict forward forecasting.",
    "The AIC-selected model is reselected independently within each training fold",
    "Raw-data diagnostics and all candidate models use the same complete-case observations.",
    "Spatial Moran permutation p-values are two-sided; BH q-values are calculated across years within each diagnostic series",
    "Temporal autocorrelation is descriptive and summarized across grid cells using the median and interquartile range",
    "Smooth-term p-values are nominal and should be interpreted cautiously if residual dependence remains",
    "",
    "Selected-model summary:",
    capture.output(print(summary(selected_model))),
    "",
    "Session information:",
    capture.output(sessionInfo())
  )
  writeLines(model_summary_lines, file.path(output_directory, "analysis_metadata_and_model_summary.txt"))
  writeLines(capture.output(sessionInfo()), file.path(output_directory, "sessionInfo.txt"))

  message("Analysis completed. Results saved to: ", output_directory)
  invisible(output_directory)
}

# =============================================================================
# 12. Command-line entry point
# =============================================================================

command_line_arguments <- if (sys.nframe() == 0L) {
  commandArgs(trailingOnly = TRUE)
} else {
  character()
}

if (length(command_line_arguments) > 2L) {
  stop("Usage: Rscript GAM_spatiotemporal_analysis_CEE.R [input_csv] [output_parent]")
}

input_file <- if (length(command_line_arguments) >= 1L) {
  resolve_project_path(command_line_arguments[[1L]])
} else {
  DEFAULT_INPUT
}

output_parent <- if (length(command_line_arguments) >= 2L) {
  resolve_project_path(command_line_arguments[[2L]])
} else {
  DEFAULT_OUTPUT_PARENT
}

results_directory <- run_analysis(input_file, output_parent)
