#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(WGCNA))

options(stringsAsFactors = FALSE)
allowWGCNAThreads(nThreads = 2)

cmd_args <- commandArgs(FALSE)
file_arg <- cmd_args[grepl("^--file=", cmd_args)]
script_path <- if (length(file_arg) > 0) sub("^--file=", "", file_arg[1]) else "scripts/12_wgcna_module_screen.R"
root <- normalizePath(file.path(dirname(script_path), ".."), mustWork = TRUE)
results_dir <- file.path(root, "results")
figures_dir <- file.path(root, "figures")

read_csv <- function(path) {
  read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
}

write_csv <- function(x, path) {
  write.csv(x, path, row.names = FALSE, quote = TRUE)
}

safe_cor_test <- function(x, y) {
  if (sd(x) == 0 || sd(y) == 0) {
    return(c(cor = NA_real_, p = NA_real_))
  }
  test <- suppressWarnings(cor.test(x, y, method = "pearson"))
  c(cor = unname(test$estimate), p = test$p.value)
}

text_width <- function(value, size = 12) {
  chars <- strsplit(as.character(value), "", fixed = TRUE)[[1]]
  sum(ifelse(charToRaw(paste(chars, collapse = "")) > as.raw(127), size, size * 0.55))
}

html_escape <- function(x) {
  x <- gsub("&", "&amp;", x, fixed = TRUE)
  x <- gsub("<", "&lt;", x, fixed = TRUE)
  x <- gsub(">", "&gt;", x, fixed = TRUE)
  x <- gsub('"', "&quot;", x, fixed = TRUE)
  x
}

draw_module_heatmap <- function(module_summary, power_table, path) {
  modules <- module_summary[order(module_summary$tumor_correlation, decreasing = TRUE), ]
  modules <- modules[is.finite(modules$tumor_correlation), ]
  width <- 1120
  row_h <- 34
  top <- 124
  height <- top + max(1, nrow(modules)) * row_h + 132
  con <- file(path, open = "w", encoding = "UTF-8")
  on.exit(close(con), add = TRUE)
  writeLines(sprintf('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">', width, height, width, height), con)
  writeLines('<style>text{font-family:"Songti SC","SimSun","Times New Roman",serif;}</style>', con)
  writeLines('<rect width="100%" height="100%" fill="#ffffff"/>', con)
  writeLines('<text x="38" y="42" font-size="24" font-weight="700" fill="#1f2933">ESCC WGCNA 疾病模块筛选</text>', con)
  writeLines(sprintf('<text x="38" y="72" font-size="13" fill="#52606d">WGCNA::blockwiseModules；选定 soft power = %s；模块数 = %s；显著模块以 tumor status 相关 FDR &lt; 0.05 标记。</text>',
                     module_summary$selected_soft_power[1], nrow(module_summary)), con)
  writeLines(sprintf('<text x="38" y="94" font-size="12" fill="#52606d">参数：TOMType=unsigned, minModuleSize=30, deepSplit=2, mergeCutHeight=0.25；输入为 MAD 最高的 %s 个基因。</text>',
                     module_summary$input_gene_count[1]), con)
  writeLines('<text x="38" y="108" font-size="13" font-weight="700" fill="#1f2933">模块</text>', con)
  writeLines('<text x="210" y="108" font-size="13" font-weight="700" fill="#1f2933">基因数</text>', con)
  writeLines('<text x="310" y="108" font-size="13" font-weight="700" fill="#1f2933">tumor 相关</text>', con)
  writeLines('<text x="460" y="108" font-size="13" font-weight="700" fill="#1f2933">FDR</text>', con)
  writeLines('<text x="560" y="108" font-size="13" font-weight="700" fill="#1f2933">模块内 DEG overlap top genes</text>', con)

  color_for_cor <- function(r) {
    r <- max(-1, min(1, r))
    if (r >= 0) {
      low <- c(239, 244, 247)
      high <- c(160, 54, 54)
      rgb <- round(low + (high - low) * r)
    } else {
      low <- c(239, 244, 247)
      high <- c(48, 94, 145)
      rgb <- round(low + (high - low) * abs(r))
    }
    sprintf("rgb(%d,%d,%d)", rgb[1], rgb[2], rgb[3])
  }

  for (i in seq_len(nrow(modules))) {
    row <- modules[i, ]
    y <- top + (i - 1) * row_h
    fill <- ifelse(i %% 2 == 0, "#fbfcfd", "#ffffff")
    writeLines(sprintf('<rect x="30" y="%d" width="%d" height="%d" rx="3" fill="%s" stroke="#e1e7ef"/>',
                       y - 22, width - 60, row_h - 3, fill), con)
    writeLines(sprintf('<text x="38" y="%d" font-size="12" font-weight="700" fill="#1f2933">%s</text>', y, row$module_id), con)
    writeLines(sprintf('<text x="210" y="%d" font-size="12" fill="#1f2933">%s</text>', y, row$module_gene_count), con)
    writeLines(sprintf('<rect x="300" y="%d" width="90" height="22" rx="3" fill="%s" stroke="#d8dee8"/>',
                       y - 16, color_for_cor(row$tumor_correlation)), con)
    writeLines(sprintf('<text x="345" y="%d" font-size="12" font-weight="700" text-anchor="middle" fill="#1f2933">%.3f</text>',
                       y, row$tumor_correlation), con)
    fdr_text <- ifelse(row$tumor_fdr < 0.001, sprintf("%.1e", row$tumor_fdr), sprintf("%.3f", row$tumor_fdr))
    fdr_fill <- ifelse(row$tumor_fdr < 0.05, "#2f6f4e", "#6b7280")
    writeLines(sprintf('<text x="460" y="%d" font-size="12" font-weight="700" fill="%s">%s</text>', y, fdr_fill, fdr_text), con)
    writeLines(sprintf('<text x="560" y="%d" font-size="12" fill="#344054">%s</text>', y, html_escape(row$top_primary_core_genes)), con)
  }
  best_power <- power_table[which.max(ifelse(is.finite(power_table$scale_free_r2), power_table$scale_free_r2, -Inf)), ]
  note <- sprintf("说明：已使用正式 WGCNA；最佳候选 scale-free R2 = %.3f，平均连接度 = %.3f。",
                  best_power$scale_free_r2, best_power$mean_connectivity)
  writeLines(sprintf('<text x="38" y="%d" font-size="12" font-weight="700" fill="#2f6f4e">%s</text>',
                     height - 42, html_escape(note)), con)
  writeLines('</svg>', con)
}

expr <- read_csv(file.path(results_dir, "discovery_gene_expression_batch_adjusted.csv"))
meta <- read_csv(file.path(results_dir, "discovery_sample_metadata.csv"))
stable <- read_csv(file.path(results_dir, "stable_candidate_gene_evidence.csv"))

sample_cols <- intersect(colnames(expr), meta$sample_accession)
if (length(sample_cols) < 20) {
  stop("Too few matched samples between expression matrix and metadata.")
}
meta <- meta[match(sample_cols, meta$sample_accession), ]
tumor_status <- ifelse(meta$group == "tumor", 1, 0)

gene_symbols <- expr$gene_symbol
matrix_values <- as.matrix(expr[, sample_cols])
storage.mode(matrix_values) <- "double"
rownames(matrix_values) <- gene_symbols

keep <- is.finite(rowMeans(matrix_values)) & !duplicated(rownames(matrix_values))
matrix_values <- matrix_values[keep, , drop = FALSE]
gene_mean <- rowMeans(matrix_values, na.rm = TRUE)
mean_cutoff <- as.numeric(quantile(gene_mean, probs = 0.05, na.rm = TRUE))
matrix_values <- matrix_values[gene_mean > mean_cutoff, , drop = FALSE]
gene_mad <- apply(matrix_values, 1, mad, na.rm = TRUE)
keep_variable <- is.finite(gene_mad) & gene_mad > 0
matrix_values <- matrix_values[keep_variable, , drop = FALSE]
gene_mad <- gene_mad[keep_variable]

top_n <- min(5000, nrow(matrix_values))
top_genes <- names(sort(gene_mad, decreasing = TRUE))[seq_len(top_n)]
matrix_top <- matrix_values[top_genes, , drop = FALSE]
dat_expr <- as.data.frame(t(matrix_top))
gsg <- goodSamplesGenes(dat_expr, verbose = 0)
if (!gsg$allOK) {
  dat_expr <- dat_expr[gsg$goodSamples, gsg$goodGenes, drop = FALSE]
  meta <- meta[gsg$goodSamples, , drop = FALSE]
  tumor_status <- tumor_status[gsg$goodSamples]
}

sample_tree <- hclust(dist(dat_expr), method = "average")
sample_heights <- sample_tree$height
sample_outlier_cut <- NA_real_
removed_samples <- character()
if (length(sample_heights) > 0) {
  sample_outlier_cut <- mean(sample_heights) + 4 * sd(sample_heights)
  if (is.finite(sample_outlier_cut) && max(sample_heights) > sample_outlier_cut) {
    clust <- cutreeStatic(sample_tree, cutHeight = sample_outlier_cut, minSize = 10)
    keep_samples <- clust == which.max(tabulate(clust))
    removed_samples <- rownames(dat_expr)[!keep_samples]
    dat_expr <- dat_expr[keep_samples, , drop = FALSE]
    meta <- meta[keep_samples, , drop = FALSE]
    tumor_status <- tumor_status[keep_samples]
  }
}

powers <- c(1:20)
sft <- pickSoftThreshold(
  dat_expr,
  powerVector = powers,
  networkType = "unsigned",
  corFnc = "cor",
  verbose = 0
)
fit_indices <- as.data.frame(sft$fitIndices)
power_table <- data.frame(
  soft_power = fit_indices$Power,
  scale_free_r2 = fit_indices$SFT.R.sq,
  signed_r2 = fit_indices$SFT.R.sq * ifelse(fit_indices$slope < 0, 1, -1),
  slope = fit_indices$slope,
  truncated_r2 = fit_indices$truncated.R.sq,
  mean_connectivity = fit_indices$mean.k.,
  median_connectivity = fit_indices$median.k.,
  max_connectivity = fit_indices$max.k.,
  sample_count = nrow(dat_expr),
  input_gene_count = ncol(dat_expr),
  removed_samples = paste(removed_samples, collapse = ";"),
  stringsAsFactors = FALSE
)
eligible <- power_table[is.finite(power_table$scale_free_r2) & power_table$scale_free_r2 >= 0.80 & power_table$slope < 0, ]
if (nrow(eligible) > 0) {
  selected_power <- min(eligible$soft_power)
} else if (any(is.finite(power_table$scale_free_r2))) {
  selected_power <- power_table$soft_power[which.max(ifelse(is.finite(power_table$scale_free_r2), power_table$scale_free_r2, -Inf))]
} else {
  selected_power <- 6
}
write_csv(power_table, file.path(results_dir, "wgcna_soft_power_review.csv"))

net <- blockwiseModules(
  dat_expr,
  power = selected_power,
  maxBlockSize = ncol(dat_expr) + 1,
  TOMType = "unsigned",
  networkType = "unsigned",
  minModuleSize = 30,
  deepSplit = 2,
  reassignThreshold = 0,
  mergeCutHeight = 0.25,
  numericLabels = TRUE,
  pamRespectsDendro = FALSE,
  saveTOMs = FALSE,
  verbose = 0,
  randomSeed = 20260626
)

labels <- net$colors
label_levels <- sort(unique(labels[labels != 0]))
label_to_module <- setNames(paste0("M", sprintf("%02d", seq_along(label_levels))), label_levels)
module_ids <- ifelse(labels == 0, "grey", label_to_module[as.character(labels)])
gene_ids <- colnames(dat_expr)

membership <- data.frame(
  gene_symbol = gene_ids,
  module_id = module_ids,
  wgcna_numeric_label = labels,
  stringsAsFactors = FALSE
)

module_colors_for_me <- module_ids
mes <- moduleEigengenes(dat_expr, colors = module_colors_for_me)$eigengenes
summary_rows <- list()

for (module_id in sort(unique(module_ids[module_ids != "grey"]))) {
  genes <- membership$gene_symbol[membership$module_id == module_id]
  module_matrix <- t(dat_expr[, genes, drop = FALSE])
  eig <- mes[[paste0("ME", module_id)]]
  trait <- safe_cor_test(eig, tumor_status)
  gene_cor <- apply(module_matrix, 1, function(x) safe_cor_test(as.numeric(x), eig)["cor"])
  gene_cor <- as.numeric(gene_cor)
  names(gene_cor) <- genes
  membership[membership$module_id == module_id, "module_membership_cor"] <- gene_cor[membership$gene_symbol[membership$module_id == module_id]]
  membership[membership$module_id == module_id, "abs_module_membership_cor"] <- abs(gene_cor[membership$gene_symbol[membership$module_id == module_id]])

  primary <- stable[stable$validation_tier == "primary_core_validated" & stable$gene_symbol %in% genes, ]
  primary <- primary[order(primary$discovery_fdr_bh), ]
  top_primary <- head(primary$gene_symbol, 16)
  summary_rows[[module_id]] <- data.frame(
    module_id = module_id,
    module_gene_count = length(genes),
    primary_core_overlap_count = nrow(primary),
    primary_core_overlap_fraction = nrow(primary) / length(genes),
    tumor_correlation = unname(trait["cor"]),
    tumor_p_value = unname(trait["p"]),
    selected_soft_power = selected_power,
    module_method = "WGCNA::blockwiseModules",
    input_gene_count = ncol(dat_expr),
    sample_count = nrow(dat_expr),
    removed_samples = paste(removed_samples, collapse = ";"),
    top_primary_core_genes = paste(top_primary, collapse = ";"),
    stringsAsFactors = FALSE
  )
}

module_summary <- do.call(rbind, summary_rows)
module_summary$tumor_fdr <- p.adjust(module_summary$tumor_p_value, method = "BH")
module_summary$module_direction <- ifelse(module_summary$tumor_correlation >= 0, "tumor_high", "normal_high")
module_summary <- module_summary[order(module_summary$tumor_fdr, -abs(module_summary$tumor_correlation)), ]

membership <- merge(
  membership,
  stable[, c("gene_symbol", "validation_tier", "discovery_direction", "discovery_log2_fc", "discovery_fdr_bh")],
  by = "gene_symbol",
  all.x = TRUE
)
membership <- membership[order(membership$module_id, -membership$abs_module_membership_cor), ]

trait_modules <- module_summary[module_summary$tumor_fdr < 0.05, ]
trait_modules <- trait_modules[order(-abs(trait_modules$tumor_correlation)), ]

write_csv(module_summary, file.path(results_dir, "wgcna_module_summary.csv"))
write_csv(membership, file.path(results_dir, "wgcna_gene_membership.csv"))
write_csv(trait_modules, file.path(results_dir, "wgcna_trait_modules.csv"))
draw_module_heatmap(module_summary, power_table, file.path(figures_dir, "wgcna_module_trait_heatmap.svg"))

cat(
  "wgcna_module_screen",
  paste0("genes=", ncol(dat_expr)),
  paste0("samples=", nrow(dat_expr)),
  paste0("soft_power=", selected_power),
  paste0("modules=", nrow(module_summary)),
  paste0("trait_modules_fdr_lt_0.05=", nrow(trait_modules)),
  "\n"
)
