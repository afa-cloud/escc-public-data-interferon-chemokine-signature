#!/usr/bin/env Rscript

# Discovery tumor vs normal differential expression.
# Input matrix is gene-level and ComBat-adjusted by script 04.
# This step reports data-driven DEG tables only; it does not propose mechanisms.

suppressPackageStartupMessages(library(limma))

command_args <- commandArgs(trailingOnly = FALSE)
file_arg <- command_args[grepl("^--file=", command_args)]
if (length(file_arg) > 0) {
  script_path <- sub("^--file=", "", file_arg[1])
  project_root <- normalizePath(file.path(dirname(script_path), ".."), mustWork = TRUE)
} else {
  project_root <- normalizePath(getwd(), mustWork = TRUE)
}
results_dir <- file.path(project_root, "results")
figures_dir <- file.path(project_root, "figures")

expr_path <- file.path(results_dir, "discovery_gene_expression_batch_adjusted.csv")
meta_path <- file.path(results_dir, "discovery_sample_metadata.csv")

expr <- read.csv(expr_path, row.names = 1, check.names = FALSE)
meta <- read.csv(meta_path, stringsAsFactors = FALSE, check.names = FALSE)

stopifnot(all(meta$sample_accession %in% colnames(expr)))
expr <- expr[, meta$sample_accession, drop = FALSE]

normal_samples <- meta$sample_accession[meta$group == "normal"]
tumor_samples <- meta$sample_accession[meta$group == "tumor"]
stopifnot(length(normal_samples) > 1, length(tumor_samples) > 1)

normal <- as.matrix(expr[, normal_samples, drop = FALSE])
tumor <- as.matrix(expr[, tumor_samples, drop = FALSE])
n_normal <- ncol(normal)
n_tumor <- ncol(tumor)
mean_normal <- rowMeans(normal)
mean_tumor <- rowMeans(tumor)
median_normal <- apply(normal, 1, median)
median_tumor <- apply(tumor, 1, median)
sd_normal <- apply(normal, 1, sd)
sd_tumor <- apply(tumor, 1, sd)

log2_fc <- mean_tumor - mean_normal

group <- factor(meta$group, levels = c("normal", "tumor"))
design <- model.matrix(~ 0 + group)
colnames(design) <- c("normal", "tumor")
contrast <- makeContrasts(tumor_vs_normal = tumor - normal, levels = design)
fit <- lmFit(as.matrix(expr), design)
fit <- contrasts.fit(fit, contrast)
fit <- eBayes(fit)
limma_table <- topTable(fit, coef = "tumor_vs_normal", number = Inf, sort.by = "none", adjust.method = "BH")
limma_table <- limma_table[rownames(expr), , drop = FALSE]

pooled_sd <- sqrt(((n_tumor - 1) * sd_tumor^2 + (n_normal - 1) * sd_normal^2) / (n_tumor + n_normal - 2))
cohens_d <- log2_fc / pooled_sd

deg <- data.frame(
  gene_symbol = rownames(expr),
  mean_tumor = mean_tumor,
  mean_normal = mean_normal,
  median_tumor = median_tumor,
  median_normal = median_normal,
  sd_tumor = sd_tumor,
  sd_normal = sd_normal,
  log2_fc_tumor_vs_normal = log2_fc,
  t_statistic = limma_table$t,
  p_value = limma_table$P.Value,
  fdr_bh = limma_table$adj.P.Val,
  limma_b_statistic = limma_table$B,
  average_expression = limma_table$AveExpr,
  cohens_d = cohens_d,
  direction = ifelse(log2_fc > 0, "up_in_tumor", "down_in_tumor"),
  stringsAsFactors = FALSE,
  check.names = FALSE
)

deg <- deg[order(deg$fdr_bh, -abs(deg$log2_fc_tumor_vs_normal), deg$p_value), ]
rownames(deg) <- NULL

log2fc_threshold <- log2(1.3)
sig <- deg[deg$fdr_bh < 0.05 & abs(deg$log2_fc_tumor_vs_normal) >= log2fc_threshold, ]

write.csv(deg, file.path(results_dir, "discovery_deg_tumor_vs_normal.csv"), row.names = FALSE)
write.csv(sig, file.path(results_dir, "discovery_deg_tumor_vs_normal_significant.csv"), row.names = FALSE)

summary_rows <- data.frame(
  metric = c(
    "input_genes",
    "normal_samples",
    "tumor_samples",
    "test_method",
    "multiple_testing",
    "log2fc_threshold",
    "significant_rule",
    "fdr_lt_0.05_genes",
    "fdr_lt_0.05_abs_foldchange_gt_1.3_genes",
    "up_in_tumor_fdr_lt_0.05_abs_foldchange_gt_1.3",
    "down_in_tumor_fdr_lt_0.05_abs_foldchange_gt_1.3"
  ),
  value = c(
    nrow(deg),
    n_normal,
    n_tumor,
    "limma empirical Bayes moderated model on ComBat-adjusted log2 expression",
    "Benjamini-Hochberg FDR",
    sprintf("absolute log2FC >= log2(1.3) = %.6f", log2fc_threshold),
    "FDR < 0.05 and absolute fold-change > 1.3",
    sum(deg$fdr_bh < 0.05, na.rm = TRUE),
    nrow(sig),
    sum(sig$direction == "up_in_tumor"),
    sum(sig$direction == "down_in_tumor")
  ),
  stringsAsFactors = FALSE
)
write.csv(summary_rows, file.path(results_dir, "discovery_deg_summary.csv"), row.names = FALSE)

svg_escape <- function(x) {
  x <- gsub("&", "&amp;", x, fixed = TRUE)
  x <- gsub("<", "&lt;", x, fixed = TRUE)
  x <- gsub(">", "&gt;", x, fixed = TRUE)
  x <- gsub('"', "&quot;", x, fixed = TRUE)
  x
}

svg_text <- function(x, y, text, size = 12, anchor = "start", weight = "normal", rotate = NULL) {
  transform <- if (is.null(rotate)) "" else sprintf(' transform="rotate(%s %.2f %.2f)"', rotate, x, y)
  sprintf(
    '<text x="%.2f" y="%.2f" font-family="Arial" font-size="%d" text-anchor="%s" font-weight="%s"%s>%s</text>',
    x, y, size, anchor, weight, transform, svg_escape(text)
  )
}

write_volcano_svg <- function(path, deg_table) {
  width <- 900
  height <- 650
  left <- 85
  right <- 175
  top <- 70
  bottom <- 75
  plot_w <- width - left - right
  plot_h <- height - top - bottom

  x <- deg_table$log2_fc_tumor_vs_normal
  y <- -log10(pmax(deg_table$fdr_bh, .Machine$double.xmin))
  y <- pmin(y, 50)
  x_abs <- max(abs(x), 1.2, na.rm = TRUE)
  x_min <- -x_abs * 1.08
  x_max <- x_abs * 1.08
  y_max <- max(y, -log10(0.05), 2, na.rm = TRUE) * 1.08

  sx <- function(value) left + (value - x_min) / (x_max - x_min) * plot_w
  sy <- function(value) top + plot_h - value / y_max * plot_h

  point_col <- ifelse(
    deg_table$fdr_bh < 0.05 & deg_table$log2_fc_tumor_vs_normal >= log2fc_threshold,
    "#B2182B",
    ifelse(deg_table$fdr_bh < 0.05 & deg_table$log2_fc_tumor_vs_normal <= -log2fc_threshold, "#2166AC", "#BDBDBD")
  )

  parts <- c(
    sprintf('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">', width, height, width, height),
    '<rect width="100%" height="100%" fill="white"/>',
    svg_text(width / 2, 36, "Discovery DEG volcano", 19, "middle", "bold"),
    sprintf('<rect x="%d" y="%d" width="%d" height="%d" fill="#FAFAFA" stroke="#333333"/>', left, top, plot_w, plot_h)
  )
  for (i in 0:5) {
    gx <- left + plot_w * i / 5
    gy <- top + plot_h * i / 5
    x_value <- x_min + (x_max - x_min) * i / 5
    y_value <- y_max * (5 - i) / 5
    parts <- c(
      parts,
      sprintf('<line x1="%.2f" y1="%d" x2="%.2f" y2="%d" stroke="#E6E6E6"/>', gx, top, gx, top + plot_h),
      sprintf('<line x1="%d" y1="%.2f" x2="%d" y2="%.2f" stroke="#E6E6E6"/>', left, gy, left + plot_w, gy),
      svg_text(gx, top + plot_h + 20, sprintf("%.1f", x_value), 10, "middle"),
      svg_text(left - 8, gy + 4, sprintf("%.1f", y_value), 10, "end")
    )
  }
  for (v in c(-log2fc_threshold, log2fc_threshold)) {
    parts <- c(parts, sprintf('<line x1="%.2f" y1="%d" x2="%.2f" y2="%d" stroke="#666666" stroke-dasharray="5,5"/>', sx(v), top, sx(v), top + plot_h))
  }
  fdr_line <- sy(-log10(0.05))
  parts <- c(parts, sprintf('<line x1="%d" y1="%.2f" x2="%d" y2="%.2f" stroke="#666666" stroke-dasharray="5,5"/>', left, fdr_line, left + plot_w, fdr_line))

  points <- sprintf(
    '<circle cx="%.2f" cy="%.2f" r="2.2" fill="%s" fill-opacity="0.72"/>',
    sx(x), sy(y), point_col
  )
  legend_x <- left + plot_w + 28
  legend_y <- top + 22
  parts <- c(
    parts,
    points,
    svg_text(left + plot_w / 2, height - 25, "log2FC (tumor vs normal)", 14, "middle"),
    svg_text(24, top + plot_h / 2, "-log10(FDR)", 14, "middle", "normal", -90),
    svg_text(legend_x, legend_y, "Significance", 13, "start", "bold"),
    sprintf('<circle cx="%.2f" cy="%.2f" r="5.5" fill="#B2182B"/>', legend_x + 8, legend_y + 25),
    svg_text(legend_x + 22, legend_y + 30, "Up in tumor", 12),
    sprintf('<circle cx="%.2f" cy="%.2f" r="5.5" fill="#2166AC"/>', legend_x + 8, legend_y + 50),
    svg_text(legend_x + 22, legend_y + 55, "Down in tumor", 12),
    sprintf('<circle cx="%.2f" cy="%.2f" r="5.5" fill="#BDBDBD"/>', legend_x + 8, legend_y + 75),
    svg_text(legend_x + 22, legend_y + 80, "Not significant", 12),
    svg_text(legend_x, legend_y + 120, "Threshold", 13, "start", "bold"),
    svg_text(legend_x, legend_y + 143, "FDR < 0.05", 12),
    svg_text(legend_x, legend_y + 164, "fold-change > 1.3", 12),
    svg_text(legend_x, legend_y + 205, "Y capped at 50", 11),
    "</svg>"
  )
  writeLines(parts, con = path, useBytes = TRUE)
}

volcano_path <- file.path(figures_dir, "discovery_deg_volcano.svg")
write_volcano_svg(volcano_path, deg)

heatmap_genes <- head(deg$gene_symbol, 50)
z <- as.matrix(expr[heatmap_genes, c(normal_samples, tumor_samples), drop = FALSE])
z <- t(scale(t(z)))
z[is.na(z)] <- 0
z[z > 2.5] <- 2.5
z[z < -2.5] <- -2.5
sample_group <- meta$group[match(colnames(z), meta$sample_accession)]

write_heatmap_svg <- function(path, z_matrix, sample_group, normal_n) {
  width <- 1120
  height <- 960
  left <- 165
  right <- 35
  top <- 92
  bottom <- 78
  strip_h <- 18
  gap <- 16
  plot_w <- width - left - right
  plot_h <- height - top - bottom - strip_h - gap
  n_rows <- nrow(z_matrix)
  n_cols <- ncol(z_matrix)
  cell_w <- plot_w / n_cols
  cell_h <- plot_h / n_rows
  ramp <- colorRamp(c("#2166AC", "#F7F7F7", "#B2182B"))
  heat_color <- function(value) {
    scaled <- pmin(pmax((value + 2.5) / 5, 0), 1)
    rgb_values <- ramp(scaled)
    rgb(rgb_values[, 1], rgb_values[, 2], rgb_values[, 3], maxColorValue = 255)
  }

  parts <- c(
    sprintf('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">', width, height, width, height),
    '<rect width="100%" height="100%" fill="white"/>',
    svg_text(width / 2, 35, "Top 50 discovery DEGs by FDR", 19, "middle", "bold"),
    svg_text(left, top - 16, "Sample group", 12, "start", "bold")
  )
  for (j in seq_len(n_cols)) {
    fill <- if (sample_group[j] == "tumor") "#C44E52" else "#4C72B0"
    x <- left + (j - 1) * cell_w
    parts <- c(parts, sprintf('<rect x="%.2f" y="%d" width="%.2f" height="%d" fill="%s"/>', x, top, cell_w + 0.2, strip_h, fill))
  }
  heat_top <- top + strip_h + gap
  z_plot <- z_matrix[nrow(z_matrix):1, , drop = FALSE]
  fills <- heat_color(as.vector(t(z_plot)))
  k <- 1
  for (i in seq_len(nrow(z_plot))) {
    y <- heat_top + (i - 1) * cell_h
    parts <- c(parts, svg_text(left - 8, y + cell_h * 0.68, rownames(z_plot)[i], 9, "end"))
    for (j in seq_len(ncol(z_plot))) {
      x <- left + (j - 1) * cell_w
      parts <- c(parts, sprintf('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s"/>', x, y, cell_w + 0.2, cell_h + 0.2, fills[k]))
      k <- k + 1
    }
  }
  divider_x <- left + normal_n * cell_w
  parts <- c(
    parts,
    sprintf('<rect x="%d" y="%.2f" width="%d" height="%.2f" fill="none" stroke="#333333"/>', left, heat_top, plot_w, plot_h),
    sprintf('<line x1="%.2f" y1="%d" x2="%.2f" y2="%.2f" stroke="#333333" stroke-width="1.2"/>', divider_x, top, divider_x, heat_top + plot_h),
    svg_text(left + normal_n * cell_w / 2, height - 35, "normal", 13, "middle"),
    svg_text(left + normal_n * cell_w + (n_cols - normal_n) * cell_w / 2, height - 35, "tumor", 13, "middle"),
    sprintf('<rect x="%d" y="%d" width="14" height="14" fill="#4C72B0"/>', width - 185, 64),
    svg_text(width - 166, 76, "normal", 12),
    sprintf('<rect x="%d" y="%d" width="14" height="14" fill="#C44E52"/>', width - 108, 64),
    svg_text(width - 89, 76, "tumor", 12),
    svg_text(width - 185, height - 35, "Row z-score capped at +/-2.5", 11),
    "</svg>"
  )
  writeLines(parts, con = path, useBytes = TRUE)
}

heatmap_path <- file.path(figures_dir, "discovery_deg_top50_heatmap.svg")
write_heatmap_svg(heatmap_path, z, sample_group, length(normal_samples))

cat("genes=", nrow(deg), "\n", sep = "")
cat("significant_genes=", nrow(sig), "\n", sep = "")
cat("up_in_tumor=", sum(sig$direction == "up_in_tumor"), "\n", sep = "")
cat("down_in_tumor=", sum(sig$direction == "down_in_tumor"), "\n", sep = "")
cat("deg_table=", file.path(results_dir, "discovery_deg_tumor_vs_normal.csv"), "\n", sep = "")
