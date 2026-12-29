#@author: zgj
# =============================================================================
library(ggplot2)
library(cowplot)
library(dplyr)
# =============================================================================
# 1. User settings
# =============================================================================
# Input CSV file containing DSAD indices and corresponding YFT CPUE event data.
# Replace the generic filename with the name of the actual input file.
INPUT_CSV    <- "./data/input_data.csv"

# Output file paths
OUTPUT_PDF   <- "./output/figure.pdf"
OUTPUT_STATS <- "./output/statistics.csv"

LEGEND_ORDER <- c("DSASD+", "DSASD-")

COLOR_PALETTE <- c(
  "DSASD+" = "#D95F02",
  "DSASD-" = "#1B9E77"
)

FIGURE_WIDTH  <- 7
FIGURE_HEIGHT <- 5
FIGURE_DPI    <- 300

GROUP_COL <- "altas"
VALUE_COL <- "cpue"
DSAD_COL  <- "dsasd"

STRONG_SD <- 1.0          # strong-event threshold: 1 standard deviation

YLAB_TEXT <- "YFT CPUE anomaly (fish per 1,000 hooks)"
XLAB_TEXT <- "DSAD phase"


# =============================================================================
# 2. Theme (Nature / GRL style)
# =============================================================================
main_theme <- theme_minimal(base_size = 12) +
  theme(
    axis.title.x     = element_text(size = 12),
    axis.title.y     = element_text(size = 12),
    axis.text        = element_text(size = 11),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    panel.background = element_blank(),
    axis.line        = element_line(color = "black", linewidth = 0.8),
    axis.ticks       = element_line(color = "black"),
    legend.position  = "none"
  )


# =============================================================================
# 3. Read data
# =============================================================================
if (!file.exists(INPUT_CSV)) {
  stop(sprintf("Input CSV not found: %s", INPUT_CSV))
}

df <- read.csv(INPUT_CSV, stringsAsFactors = FALSE)

if (!all(c(VALUE_COL, DSAD_COL) %in% names(df))) {
  stop(sprintf("CSV must contain columns '%s' and '%s'.", VALUE_COL, DSAD_COL))
}

df[[VALUE_COL]] <- as.numeric(df[[VALUE_COL]])
df[[DSAD_COL]]  <- as.numeric(df[[DSAD_COL]])


# =============================================================================
# 4. Identify strong DSAD events (1 standard deviation)
# =============================================================================
dsad_index <- df[[DSAD_COL]]
dsad_sd <- sd(dsad_index, na.rm = TRUE)

strong_pos <- dsad_index >=  STRONG_SD * dsad_sd
strong_neg <- dsad_index <= -STRONG_SD * dsad_sd

df_strong <- df[strong_pos | strong_neg, , drop = FALSE]

# Re-label groups as strong positive / strong negative.
df_strong[[GROUP_COL]] <- ifelse(
  df_strong[[DSAD_COL]] > 0, "DSASD+", "DSASD-"
)
df_strong[[GROUP_COL]] <- factor(
  df_strong[[GROUP_COL]], levels = LEGEND_ORDER
)

# Convert CPUE to anomalies relative to the full-record mean.
clim_mean <- mean(df[[VALUE_COL]], na.rm = TRUE)
df_strong$cpue_anom <- df_strong[[VALUE_COL]] - clim_mean

cat(sprintf("Climatological mean CPUE: %.3f\n", clim_mean))
cat(sprintf("Strong DSAD events: %d of %d\n", nrow(df_strong), nrow(df)))


# =============================================================================
# 5. Plot: violin + boxplot + jitter
# =============================================================================
p <- ggplot(
  df_strong,
  aes(x = .data[[GROUP_COL]], y = cpue_anom, fill = .data[[GROUP_COL]])
) +
  main_theme +

  geom_violin(trim = TRUE, alpha = 0.8, color = NA) +

  geom_boxplot(
    width = 0.12, fill = "white",
    linewidth = 0.6, outlier.shape = NA
  ) +

  geom_jitter(
    width = 0.15, size = 2.8, alpha = 1,
    color = "dimgrey", stroke = 0
  ) +

  geom_hline(
    yintercept = 0, linetype = "dashed",
    linewidth = 0.6, color = "black"
  ) +

  scale_fill_manual(values = COLOR_PALETTE) +

  xlab(XLAB_TEXT) +
  ylab(YLAB_TEXT)

print(p)


# =============================================================================
# 6. Save figure
# =============================================================================
output_dir <- dirname(OUTPUT_PDF)
if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)

ggsave(
  filename = OUTPUT_PDF,
  plot     = p,
  dpi      = FIGURE_DPI,
  width    = FIGURE_WIDTH,
  height   = FIGURE_HEIGHT,
  units    = "in"
)
message(sprintf("Figure saved to: %s", OUTPUT_PDF))
