#!/usr/bin/env Rscript

# Validate discovery DEGs in external ESCC tumor/normal cohorts.
# This step evaluates expression-direction consistency and validation
# significance only. It does not infer pathways, cell types, or mechanisms.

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

validation_entries <- data.frame(
  matrix_id = c("GSE23400-GPL96", "GSE75241", "GSE23400-GPL97"),
  role = c("primary_validation", "primary_validation", "supplementary_validation"),
  expression_path = file.path(
    results_dir,
    c(
      "validation_gene_expression_GSE23400_GPL96.csv",
      "validation_gene_expression_GSE75241.csv",
      "validation_gene_expression_GSE23400_GPL97.csv"
    )
  ),
  stringsAsFactors = FALSE
)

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

validate_one_matrix <- function(entry, discovery_sig, sample_meta) {
  expr <- read.csv(entry$expression_path, row.names = 1, check.names = FALSE)
  sub_meta <- sample_meta[sample_meta$matrix_id == entry$matrix_id, , drop = FALSE]
  stopifnot(all(sub_meta$sample_accession %in% colnames(expr)))
  expr <- expr[, sub_meta$sample_accession, drop = FALSE]

  common_genes <- discovery_sig$gene_symbol[discovery_sig$gene_symbol %in% rownames(expr)]
  expr <- expr[common_genes, , drop = FALSE]
  sub_discovery <- discovery_sig[match(common_genes, discovery_sig$gene_symbol), , drop = FALSE]

  normal_samples <- sub_meta$sample_accession[sub_meta$group == "normal"]
  tumor_samples <- sub_meta$sample_accession[sub_meta$group == "tumor"]
  normal <- as.matrix(expr[, normal_samples, drop = FALSE])
  tumor <- as.matrix(expr[, tumor_samples, drop = FALSE])

  n_normal <- ncol(normal)
  n_tumor <- ncol(tumor)
  mean_normal <- rowMeans(normal)
  mean_tumor <- rowMeans(tumor)
  log2_fc <- mean_tumor - mean_normal

  group <- factor(sub_meta$group, levels = c("normal", "tumor"))
  design <- model.matrix(~ 0 + group)
  colnames(design) <- c("normal", "tumor")
  contrast <- makeContrasts(tumor_vs_normal = tumor - normal, levels = design)
  fit <- lmFit(as.matrix(expr), design)
  fit <- contrasts.fit(fit, contrast)
  fit <- eBayes(fit)
  limma_table <- topTable(fit, coef = "tumor_vs_normal", number = Inf, sort.by = "none", adjust.method = "BH")
  limma_table <- limma_table[common_genes, , drop = FALSE]
  p_value <- limma_table$P.Value
  fdr <- limma_table$adj.P.Val

  validation_direction <- ifelse(log2_fc > 0, "up_in_tumor", "down_in_tumor")
  direction_consistent <- validation_direction == sub_discovery$direction

  data.frame(
    matrix_id = entry$matrix_id,
    validation_role = entry$role,
    gene_symbol = common_genes,
    discovery_direction = sub_discovery$direction,
    discovery_log2_fc = sub_discovery$log2_fc_tumor_vs_normal,
    discovery_fdr_bh = sub_discovery$fdr_bh,
    validation_direction = validation_direction,
    validation_log2_fc = log2_fc,
    validation_t_statistic = limma_table$t,
    validation_p_value = p_value,
    validation_fdr_bh = fdr,
    validation_limma_b_statistic = limma_table$B,
    validation_average_expression = limma_table$AveExpr,
    direction_consistent = direction_consistent,
    validation_fdr_lt_0.05 = fdr < 0.05,
    consistent_and_fdr_lt_0.05 = direction_consistent & fdr < 0.05,
    normal_samples = n_normal,
    tumor_samples = n_tumor,
    stringsAsFactors = FALSE,
    check.names = FALSE
  )
}

summarize_validation <- function(stats) {
  rows <- lapply(split(stats, stats$matrix_id), function(df) {
    data.frame(
      matrix_id = df$matrix_id[1],
      validation_role = df$validation_role[1],
      tested_discovery_deg = nrow(df),
      direction_consistent = sum(df$direction_consistent, na.rm = TRUE),
      direction_consistency_rate = sum(df$direction_consistent, na.rm = TRUE) / nrow(df),
      validation_fdr_lt_0.05 = sum(df$validation_fdr_lt_0.05, na.rm = TRUE),
      consistent_and_fdr_lt_0.05 = sum(df$consistent_and_fdr_lt_0.05, na.rm = TRUE),
      consistent_and_fdr_rate = sum(df$consistent_and_fdr_lt_0.05, na.rm = TRUE) / nrow(df),
      opposite_direction_and_fdr_lt_0.05 = sum(!df$direction_consistent & df$validation_fdr_lt_0.05, na.rm = TRUE),
      stringsAsFactors = FALSE
    )
  })
  do.call(rbind, rows)
}

build_stable_candidates <- function(stats, discovery_sig) {
  primary_ids <- c("GSE23400-GPL96", "GSE75241")
  supplementary_id <- "GSE23400-GPL97"
  genes <- discovery_sig$gene_symbol
  rows <- lapply(genes, function(gene) {
    gene_rows <- stats[stats$gene_symbol == gene, , drop = FALSE]
    primary_rows <- gene_rows[gene_rows$matrix_id %in% primary_ids, , drop = FALSE]
    supp_rows <- gene_rows[gene_rows$matrix_id == supplementary_id, , drop = FALSE]
    primary_available <- length(unique(primary_rows$matrix_id))
    primary_consistent <- sum(primary_rows$direction_consistent, na.rm = TRUE)
    primary_consistent_fdr <- sum(primary_rows$consistent_and_fdr_lt_0.05, na.rm = TRUE)
    supplementary_available <- nrow(supp_rows) == 1
    supplementary_consistent_fdr <- if (supplementary_available) supp_rows$consistent_and_fdr_lt_0.05[1] else NA
    tier <- if (primary_available == 2 && primary_consistent_fdr == 2) {
      "primary_core_validated"
    } else if (primary_available == 2 && primary_consistent == 2) {
      "primary_direction_consistent_not_all_fdr"
    } else if (primary_consistent_fdr >= 1) {
      "single_primary_consistent_fdr"
    } else {
      "not_stable"
    }

    get_value <- function(matrix_id, field) {
      hit <- gene_rows[gene_rows$matrix_id == matrix_id, field]
      if (length(hit) == 0) NA else hit[1]
    }

    discovery_row <- discovery_sig[discovery_sig$gene_symbol == gene, , drop = FALSE]
    data.frame(
      gene_symbol = gene,
      validation_tier = tier,
      discovery_direction = discovery_row$direction[1],
      discovery_log2_fc = discovery_row$log2_fc_tumor_vs_normal[1],
      discovery_fdr_bh = discovery_row$fdr_bh[1],
      primary_available = primary_available,
      primary_consistent = primary_consistent,
      primary_consistent_fdr = primary_consistent_fdr,
      gse23400_gpl96_log2_fc = get_value("GSE23400-GPL96", "validation_log2_fc"),
      gse23400_gpl96_fdr_bh = get_value("GSE23400-GPL96", "validation_fdr_bh"),
      gse75241_log2_fc = get_value("GSE75241", "validation_log2_fc"),
      gse75241_fdr_bh = get_value("GSE75241", "validation_fdr_bh"),
      gse23400_gpl97_available = supplementary_available,
      gse23400_gpl97_consistent_fdr = supplementary_consistent_fdr,
      gse23400_gpl97_log2_fc = get_value("GSE23400-GPL97", "validation_log2_fc"),
      gse23400_gpl97_fdr_bh = get_value("GSE23400-GPL97", "validation_fdr_bh"),
      stringsAsFactors = FALSE,
      check.names = FALSE
    )
  })
  candidates <- do.call(rbind, rows)
  candidates <- candidates[candidates$validation_tier != "not_stable", , drop = FALSE]
  candidates <- candidates[order(
    candidates$validation_tier != "primary_core_validated",
    candidates$discovery_fdr_bh,
    -abs(candidates$discovery_log2_fc)
  ), , drop = FALSE]
  rownames(candidates) <- NULL
  candidates
}

write_summary_svg <- function(path, summary_df) {
  summary_df <- summary_df[match(c("GSE23400-GPL96", "GSE75241", "GSE23400-GPL97"), summary_df$matrix_id), ]
  width <- 920
  height <- 560
  left <- 90
  right <- 40
  top <- 70
  bottom <- 105
  plot_w <- width - left - right
  plot_h <- height - top - bottom
  max_y <- max(summary_df$tested_discovery_deg)
  sy <- function(value) top + plot_h - value / max_y * plot_h
  colors <- c("#A6A6A6", "#4C72B0", "#C44E52")
  labels <- c("Tested", "Consistent", "Consistent + FDR<0.05")
  fields <- c("tested_discovery_deg", "direction_consistent", "consistent_and_fdr_lt_0.05")
  group_w <- plot_w / nrow(summary_df)
  bar_w <- group_w / 6
  parts <- c(
    sprintf('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">', width, height, width, height),
    '<rect width="100%" height="100%" fill="white"/>',
    svg_text(width / 2, 36, "External validation of discovery DEGs", 19, "middle", "bold"),
    sprintf('<rect x="%d" y="%d" width="%d" height="%d" fill="#FAFAFA" stroke="#333333"/>', left, top, plot_w, plot_h)
  )
  for (i in 0:5) {
    y_value <- max_y * i / 5
    y <- sy(y_value)
    parts <- c(
      parts,
      sprintf('<line x1="%d" y1="%.2f" x2="%d" y2="%.2f" stroke="#E6E6E6"/>', left, y, left + plot_w, y),
      svg_text(left - 8, y + 4, sprintf("%d", round(y_value)), 10, "end")
    )
  }
  for (i in seq_len(nrow(summary_df))) {
    center <- left + group_w * (i - 0.5)
    values <- as.numeric(summary_df[i, fields])
    for (j in seq_along(values)) {
      x <- center + (j - 2) * bar_w * 1.25 - bar_w / 2
      y <- sy(values[j])
      parts <- c(parts, sprintf('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s"/>', x, y, bar_w, top + plot_h - y, colors[j]))
      parts <- c(parts, svg_text(x + bar_w / 2, y - 6, sprintf("%d", values[j]), 10, "middle"))
    }
    parts <- c(parts, svg_text(center, height - 55, summary_df$matrix_id[i], 12, "middle"))
  }
  legend_x <- left + 15
  legend_y <- top + 18
  for (j in seq_along(labels)) {
    parts <- c(
      parts,
      sprintf('<rect x="%.2f" y="%.2f" width="13" height="13" fill="%s"/>', legend_x + (j - 1) * 210, legend_y, colors[j]),
      svg_text(legend_x + 18 + (j - 1) * 210, legend_y + 12, labels[j], 12)
    )
  }
  parts <- c(
    parts,
    svg_text(24, top + plot_h / 2, "Discovery significant DEG count", 13, "middle", "normal", -90),
    svg_text(width / 2, height - 18, "Validation matrix", 13, "middle"),
    "</svg>"
  )
  writeLines(parts, con = path, useBytes = TRUE)
}

write_top_candidates_svg <- function(path, candidates) {
  core <- candidates[candidates$validation_tier == "primary_core_validated", , drop = FALSE]
  core <- head(core, 30)
  width <- 1020
  height <- max(360, 110 + nrow(core) * 20)
  left <- 155
  right <- 240
  top <- 62
  row_h <- 20
  col_w <- 115
  matrices <- c("Discovery", "GSE23400-GPL96", "GSE75241", "GSE23400-GPL97")
  value_cols <- c("discovery_log2_fc", "gse23400_gpl96_log2_fc", "gse75241_log2_fc", "gse23400_gpl97_log2_fc")
  values <- as.matrix(core[, value_cols])
  max_abs <- max(abs(values), na.rm = TRUE)
  max_abs <- max(max_abs, 1)
  color_value <- function(v) {
    if (is.na(v)) return("#D9D9D9")
    scaled <- min(abs(v) / max_abs, 1)
    if (v >= 0) {
      r <- round(247 + (178 - 247) * scaled)
      g <- round(247 + (24 - 247) * scaled)
      b <- round(247 + (43 - 247) * scaled)
    } else {
      r <- round(247 + (33 - 247) * scaled)
      g <- round(247 + (102 - 247) * scaled)
      b <- round(247 + (172 - 247) * scaled)
    }
    sprintf("#%02X%02X%02X", r, g, b)
  }
  parts <- c(
    sprintf('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">', width, height, width, height),
    '<rect width="100%" height="100%" fill="white"/>',
    svg_text(width / 2, 34, "Top primary-core validated genes", 18, "middle", "bold")
  )
  for (j in seq_along(matrices)) {
    x <- left + (j - 1) * col_w
    parts <- c(parts, svg_text(x + col_w / 2, top - 14, matrices[j], 11, "middle"))
  }
  for (i in seq_len(nrow(core))) {
    y <- top + (i - 1) * row_h
    parts <- c(parts, svg_text(left - 8, y + 14, core$gene_symbol[i], 10, "end"))
    for (j in seq_along(value_cols)) {
      x <- left + (j - 1) * col_w
      v <- core[i, value_cols[j]]
      fill <- color_value(v)
      parts <- c(parts, sprintf('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s" stroke="white"/>', x, y, col_w, row_h, fill))
      label <- ifelse(is.na(v), "NA", sprintf("%.2f", v))
      parts <- c(parts, svg_text(x + col_w / 2, y + 14, label, 9, "middle"))
    }
  }
  legend_x <- left + length(matrices) * col_w + 38
  parts <- c(
    parts,
    svg_text(legend_x, top, "Color scale", 12, "start", "bold"),
    sprintf('<rect x="%.2f" y="%.2f" width="18" height="18" fill="#2166AC"/>', legend_x, top + 20),
    svg_text(legend_x + 25, top + 34, "lower in tumor", 11),
    sprintf('<rect x="%.2f" y="%.2f" width="18" height="18" fill="#F7F7F7" stroke="#CCCCCC"/>', legend_x, top + 48),
    svg_text(legend_x + 25, top + 62, "near zero", 11),
    sprintf('<rect x="%.2f" y="%.2f" width="18" height="18" fill="#B2182B"/>', legend_x, top + 76),
    svg_text(legend_x + 25, top + 90, "higher in tumor", 11),
    svg_text(legend_x, top + 130, "Values are log2FC", 11),
    svg_text(legend_x, top + 150, "tumor vs normal", 11),
    "</svg>"
  )
  writeLines(parts, con = path, useBytes = TRUE)
}

discovery_sig <- read.csv(file.path(results_dir, "discovery_deg_tumor_vs_normal_significant.csv"), stringsAsFactors = FALSE, check.names = FALSE)
sample_meta <- read.csv(file.path(results_dir, "validation_sample_metadata.csv"), stringsAsFactors = FALSE, check.names = FALSE)

stats_list <- lapply(seq_len(nrow(validation_entries)), function(i) {
  validate_one_matrix(validation_entries[i, ], discovery_sig, sample_meta)
})
validation_stats <- do.call(rbind, stats_list)
validation_stats <- validation_stats[order(validation_stats$matrix_id, validation_stats$validation_fdr_bh, validation_stats$gene_symbol), ]
rownames(validation_stats) <- NULL

validation_summary <- summarize_validation(validation_stats)
validation_summary <- validation_summary[match(validation_entries$matrix_id, validation_summary$matrix_id), ]
rownames(validation_summary) <- NULL

stable_candidates <- build_stable_candidates(validation_stats, discovery_sig)

write.csv(validation_stats, file.path(results_dir, "validation_deg_direction_stats.csv"), row.names = FALSE)
write.csv(validation_summary, file.path(results_dir, "validation_direction_summary.csv"), row.names = FALSE)
write.csv(stable_candidates, file.path(results_dir, "stable_candidate_gene_evidence.csv"), row.names = FALSE)

write_summary_svg(file.path(figures_dir, "validation_direction_concordance.svg"), validation_summary)
write_top_candidates_svg(file.path(figures_dir, "stable_candidate_top30_log2fc.svg"), stable_candidates)

cat("validated_rows=", nrow(validation_stats), "\n", sep = "")
cat("core_stable_candidates=", sum(stable_candidates$validation_tier == "primary_core_validated"), "\n", sep = "")
cat("all_stable_candidate_rows=", nrow(stable_candidates), "\n", sep = "")
cat("summary=", file.path(results_dir, "validation_direction_summary.csv"), "\n", sep = "")
cat("candidate_table=", file.path(results_dir, "stable_candidate_gene_evidence.csv"), "\n", sep = "")
