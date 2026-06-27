#!/usr/bin/env python3
"""
Prepare gene-level discovery matrices for GSE20347 + GSE38129.

This step performs probe annotation, probe-to-gene collapse, cohort merge,
ComBat batch adjustment preserving tumor/normal group, and QC visualizations.
It does not perform differential expression or propose mechanisms.
"""

from __future__ import annotations

import csv
import gzip
import math
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

DISCOVERY_ACCESSIONS = ["GSE20347", "GSE38129"]
ANNOTATION_FILE = DATA_DIR / "GPL571.annot.gz"


def read_gpl571_annotation() -> pd.DataFrame:
    rows = []
    with gzip.open(ANNOTATION_FILE, "rt", encoding="utf-8", errors="replace") as handle:
        reader = None
        for line in handle:
            if line.startswith(("#", "!", "^")) or not line.strip():
                continue
            if reader is None:
                header = next(csv.reader([line.rstrip("\n")], delimiter="\t"))
                reader = csv.DictReader(handle, fieldnames=header, delimiter="\t")
                break
        if reader is None:
            raise RuntimeError("GPL571 annotation table was not found")
        for row in reader:
            probe = (row.get("ID") or "").strip()
            raw_symbol = (row.get("Gene symbol") or "").strip()
            if not probe:
                continue
            symbols = []
            for symbol in raw_symbol.replace(" /// ", "///").split("///"):
                symbol = symbol.strip()
                if symbol and symbol != "---":
                    symbols.append(symbol)
            if not symbols:
                rows.append({"probe_id": probe, "gene_symbol": ""})
            else:
                for symbol in symbols:
                    rows.append({"probe_id": probe, "gene_symbol": symbol})
    return pd.DataFrame(rows)


def read_series_matrix(accession: str) -> pd.DataFrame:
    path = DATA_DIR / f"{accession}_series_matrix.txt.gz"
    in_table = False
    header = None
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line == "!series_matrix_table_begin":
                in_table = True
                continue
            if line == "!series_matrix_table_end":
                break
            if not in_table:
                continue
            parsed = next(csv.reader([line], delimiter="\t"))
            parsed = [value.strip().strip('"') for value in parsed]
            if header is None:
                header = parsed
                continue
            rows.append(parsed)
    if header is None:
        raise RuntimeError(f"Series matrix table was not found for {accession}")
    df = pd.DataFrame(rows, columns=header)
    df = df.rename(columns={"ID_REF": "probe_id"})
    for col in df.columns:
        if col != "probe_id":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def read_sample_metadata() -> pd.DataFrame:
    path = RESULTS_DIR / "bulk_sample_group_review.csv"
    sample_meta = pd.read_csv(path)
    sample_meta = sample_meta[sample_meta["accession"].isin(DISCOVERY_ACCESSIONS)].copy()
    sample_meta["group"] = sample_meta["assigned_group"].map(
        {
            "tumor": "tumor",
            "normal_or_nonmalignant": "normal",
        }
    )
    sample_meta = sample_meta.dropna(subset=["group"])
    sample_meta["batch"] = sample_meta["accession"]
    keep_cols = [
        "accession",
        "matrix_id",
        "sample_accession",
        "sample_title",
        "sample_platform",
        "source_name",
        "characteristics",
        "assigned_group",
        "group",
        "batch",
    ]
    return sample_meta[keep_cols].reset_index(drop=True)


def collapse_to_gene(matrix: pd.DataFrame, annotation: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    merged = annotation.merge(matrix, on="probe_id", how="inner")
    annotated = merged[merged["gene_symbol"].astype(str).str.len() > 0].copy()
    sample_cols = [col for col in matrix.columns if col != "probe_id"]
    gene_matrix = annotated.groupby("gene_symbol", sort=True)[sample_cols].median()
    summary = {
        "input_probes": int(matrix.shape[0]),
        "annotation_rows_after_expansion": int(annotation.shape[0]),
        "annotated_probe_symbol_rows": int(annotated.shape[0]),
        "gene_symbols": int(gene_matrix.shape[0]),
    }
    return gene_matrix, summary


def merge_discovery_matrices(annotation: pd.DataFrame, sample_meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    gene_mats = []
    summaries = []
    for accession in DISCOVERY_ACCESSIONS:
        probe_df = read_series_matrix(accession)
        gene_df, summary = collapse_to_gene(probe_df, annotation)
        summary["accession"] = accession
        summaries.append(summary)
        gene_mats.append(gene_df)

    common_genes = sorted(set(gene_mats[0].index).intersection(gene_mats[1].index))
    gene_mats = [mat.loc[common_genes] for mat in gene_mats]
    combined = pd.concat(gene_mats, axis=1)
    wanted_samples = sample_meta["sample_accession"].tolist()
    combined = combined[wanted_samples]
    summaries_df = pd.DataFrame(summaries)
    summaries_df["common_genes_used"] = len(common_genes)
    return combined, summaries_df


def combat_batch_adjust_preserve_group(raw_path: Path, metadata_path: Path, adjusted_path: Path) -> pd.DataFrame:
    r_code = r'''
suppressPackageStartupMessages(library(sva))
args <- commandArgs(trailingOnly = TRUE)
expr_path <- args[[1]]
meta_path <- args[[2]]
out_path <- args[[3]]
expr <- read.csv(expr_path, row.names = 1, check.names = FALSE)
meta <- read.csv(meta_path, stringsAsFactors = FALSE, check.names = FALSE)
stopifnot(all(meta$sample_accession %in% colnames(expr)))
expr <- expr[, meta$sample_accession, drop = FALSE]
batch <- factor(meta$batch)
mod <- model.matrix(~ group, data = meta)
adjusted <- ComBat(
  dat = as.matrix(expr),
  batch = batch,
  mod = mod,
  par.prior = TRUE,
  prior.plots = FALSE
)
write.csv(adjusted, out_path, row.names = TRUE, quote = TRUE)
'''
    completed = subprocess.run(
        ["Rscript", "-e", r_code, str(raw_path), str(metadata_path), str(adjusted_path)],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "sva::ComBat batch adjustment failed:\n"
            + completed.stdout
            + "\n"
            + completed.stderr
        )
    adjusted = pd.read_csv(adjusted_path, index_col=0)
    adjusted.index.name = "gene_symbol"
    adjusted = adjusted.loc[:, pd.read_csv(metadata_path)["sample_accession"].tolist()]
    return adjusted


def pca_scores(expr: pd.DataFrame) -> tuple[pd.DataFrame, tuple[float, float]]:
    values = expr.T.to_numpy(dtype=float)
    values = values - values.mean(axis=0, keepdims=True)
    gene_sd = values.std(axis=0, ddof=1)
    keep = gene_sd > 1e-8
    values = values[:, keep]
    values = values / values.std(axis=0, ddof=1, keepdims=True)
    u, s, _ = np.linalg.svd(values, full_matrices=False)
    scores = u[:, :2] * s[:2]
    variance = (s**2) / np.sum(s**2)
    df = pd.DataFrame(scores, index=expr.columns, columns=["PC1", "PC2"])
    return df, (float(variance[0]), float(variance[1]))


def safe_minmax(values: np.ndarray) -> tuple[float, float]:
    lo = float(np.nanmin(values))
    hi = float(np.nanmax(values))
    if math.isclose(lo, hi):
        lo -= 1
        hi += 1
    pad = (hi - lo) * 0.08
    return lo - pad, hi + pad


def svg_text(x: float, y: float, text: str, size: int = 12, anchor: str = "start", weight: str = "normal") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}">{text}</text>'


def write_pca_svg(path: Path, scores: pd.DataFrame, variance: tuple[float, float], sample_meta: pd.DataFrame, title: str) -> None:
    meta = sample_meta.set_index("sample_accession").loc[scores.index]
    width, height = 860, 620
    left, right, top, bottom = 95, 210, 70, 90
    plot_w = width - left - right
    plot_h = height - top - bottom
    xlo, xhi = safe_minmax(scores["PC1"].to_numpy())
    ylo, yhi = safe_minmax(scores["PC2"].to_numpy())

    def sx(x: float) -> float:
        return left + (x - xlo) / (xhi - xlo) * plot_w

    def sy(y: float) -> float:
        return top + plot_h - (y - ylo) / (yhi - ylo) * plot_h

    color_by_group = {"tumor": "#C44E52", "normal": "#4C72B0"}
    shape_by_batch = {DISCOVERY_ACCESSIONS[0]: "circle", DISCOVERY_ACCESSIONS[1]: "square"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(width / 2, 36, title, 18, "middle", "bold"),
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#FAFAFA" stroke="#333"/>',
    ]
    for i in range(6):
        x = left + plot_w * i / 5
        y = top + plot_h * i / 5
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+plot_h}" stroke="#E6E6E6"/>')
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#E6E6E6"/>')
    for sample, row in scores.iterrows():
        group = meta.loc[sample, "group"]
        batch = meta.loc[sample, "batch"]
        x, y = sx(row["PC1"]), sy(row["PC2"])
        color = color_by_group[group]
        if shape_by_batch[batch] == "circle":
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{color}" opacity="0.82" stroke="#222" stroke-width="0.5"/>')
        else:
            parts.append(f'<rect x="{x-5.0:.1f}" y="{y-5.0:.1f}" width="10" height="10" fill="{color}" opacity="0.82" stroke="#222" stroke-width="0.5"/>')
    parts.append(svg_text(left + plot_w / 2, height - 32, f"PC1 ({variance[0]*100:.1f}%)", 14, "middle"))
    parts.append(svg_text(26, top + plot_h / 2, f"PC2 ({variance[1]*100:.1f}%)", 14, "middle"))
    parts.append(f'<g transform="translate(18,{top + plot_h / 2}) rotate(-90)"></g>')
    legend_x = left + plot_w + 35
    parts.append(svg_text(legend_x, top + 20, "Group", 13, "start", "bold"))
    for i, (group, color) in enumerate(color_by_group.items()):
        y = top + 45 + i * 25
        parts.append(f'<circle cx="{legend_x+7}" cy="{y-4}" r="6" fill="{color}"/>')
        parts.append(svg_text(legend_x + 22, y, group, 12))
    parts.append(svg_text(legend_x, top + 120, "Batch", 13, "start", "bold"))
    parts.append(f'<circle cx="{legend_x+7}" cy="{top+145-4}" r="6" fill="#777"/>')
    parts.append(svg_text(legend_x + 22, top + 145, DISCOVERY_ACCESSIONS[0], 12))
    parts.append(f'<rect x="{legend_x+1}" y="{top+165-10}" width="12" height="12" fill="#777"/>')
    parts.append(svg_text(legend_x + 22, top + 165, DISCOVERY_ACCESSIONS[1], 12))
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def boxplot_stats(values: np.ndarray) -> tuple[float, float, float, float, float]:
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    low = np.min(values[values >= q1 - 1.5 * iqr])
    high = np.max(values[values <= q3 + 1.5 * iqr])
    return float(low), float(q1), float(med), float(q3), float(high)


def write_boxplot_svg(path: Path, expr: pd.DataFrame, sample_meta: pd.DataFrame, title: str) -> None:
    meta = sample_meta.set_index("sample_accession").loc[expr.columns]
    samples = list(expr.columns)
    width = max(980, 14 * len(samples) + 190)
    height = 620
    left, right, top, bottom = 75, 40, 70, 145
    plot_w = width - left - right
    plot_h = height - top - bottom
    values = expr.to_numpy(dtype=float)
    ylo, yhi = safe_minmax(values)

    def sy(y: float) -> float:
        return top + plot_h - (y - ylo) / (yhi - ylo) * plot_h

    step = plot_w / len(samples)
    color_by_group = {"tumor": "#C44E52", "normal": "#4C72B0"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(width / 2, 36, title, 18, "middle", "bold"),
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#FAFAFA" stroke="#333"/>',
    ]
    for i in range(6):
        y_value = ylo + (yhi - ylo) * i / 5
        y = sy(y_value)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#E6E6E6"/>')
        parts.append(svg_text(left - 8, y + 4, f"{y_value:.1f}", 10, "end"))
    for i, sample in enumerate(samples):
        x = left + step * i + step / 2
        vals = expr[sample].to_numpy(dtype=float)
        low, q1, med, q3, high = boxplot_stats(vals)
        group = meta.loc[sample, "group"]
        batch = meta.loc[sample, "batch"]
        color = color_by_group[group]
        bw = min(8, step * 0.62)
        parts.append(f'<line x1="{x:.1f}" y1="{sy(low):.1f}" x2="{x:.1f}" y2="{sy(high):.1f}" stroke="#444" stroke-width="1"/>')
        parts.append(f'<rect x="{x-bw/2:.1f}" y="{sy(q3):.1f}" width="{bw:.1f}" height="{max(1, sy(q1)-sy(q3)):.1f}" fill="{color}" opacity="0.55" stroke="#333" stroke-width="0.8"/>')
        parts.append(f'<line x1="{x-bw/2:.1f}" y1="{sy(med):.1f}" x2="{x+bw/2:.1f}" y2="{sy(med):.1f}" stroke="#111" stroke-width="1.2"/>')
        if i % 3 == 0:
            label = sample.replace("GSM", "")
            parts.append(f'<text x="{x:.1f}" y="{top+plot_h+16}" font-family="Arial" font-size="8" text-anchor="end" transform="rotate(-65 {x:.1f},{top+plot_h+16})">{label}</text>')
        if i == 0 or batch != meta.iloc[i - 1]["batch"]:
            parts.append(f'<line x1="{left + step*i:.1f}" y1="{top}" x2="{left + step*i:.1f}" y2="{top+plot_h}" stroke="#777" stroke-dasharray="3,3"/>')
            parts.append(svg_text(left + step * i + 4, top - 10, batch, 11))
    parts.append(svg_text(24, top + plot_h / 2, "Expression", 13, "middle"))
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_qc_summary(path: Path, raw: pd.DataFrame, adjusted: pd.DataFrame, sample_meta: pd.DataFrame, summaries: pd.DataFrame, var_raw: tuple[float, float], var_adj: tuple[float, float]) -> None:
    meta = sample_meta.copy()
    rows = [
        {"metric": "discovery_samples", "value": str(meta.shape[0])},
        {"metric": "discovery_genes_common", "value": str(raw.shape[0])},
        {"metric": "normal_samples", "value": str((meta["group"] == "normal").sum())},
        {"metric": "tumor_samples", "value": str((meta["group"] == "tumor").sum())},
        {"metric": "batches", "value": ";".join(sorted(meta["batch"].unique()))},
        {"metric": "raw_pca_pc1_pc2_variance", "value": f"{var_raw[0]:.4f};{var_raw[1]:.4f}"},
        {"metric": "batch_adjusted_pca_pc1_pc2_variance", "value": f"{var_adj[0]:.4f};{var_adj[1]:.4f}"},
        {"metric": "batch_adjustment_method", "value": "sva::ComBat(dat, batch=dataset, mod=~ group); preserves tumor/normal group"},
    ]
    for _, row in summaries.iterrows():
        rows.append({"metric": f"{row['accession']}_input_probes", "value": str(row["input_probes"])})
        rows.append({"metric": f"{row['accession']}_gene_symbols", "value": str(row["gene_symbols"])})
    pd.DataFrame(rows).to_csv(path, index=False)


def pca_factor_summary(scores: pd.DataFrame, sample_meta: pd.DataFrame, label: str) -> list[dict[str, str | float]]:
    meta = sample_meta.set_index("sample_accession").loc[scores.index]
    df = scores.join(meta[["group", "batch"]])
    rows = []
    for factor in ["group", "batch"]:
        for pc in ["PC1", "PC2"]:
            grand = df[pc].mean()
            ss_total = float(((df[pc] - grand) ** 2).sum())
            ss_between = float(
                sum(len(group_df) * (group_df[pc].mean() - grand) ** 2 for _, group_df in df.groupby(factor))
            )
            means = ";".join(f"{name}:{value:.6g}" for name, value in df.groupby(factor)[pc].mean().items())
            rows.append(
                {
                    "matrix": label,
                    "factor": factor,
                    "pc": pc,
                    "eta_squared": ss_between / ss_total if ss_total else 0.0,
                    "group_means": means,
                }
            )
    return rows


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    annotation = read_gpl571_annotation()
    sample_meta = read_sample_metadata()
    raw_gene, annotation_summary = merge_discovery_matrices(annotation, sample_meta)

    sample_meta.to_csv(RESULTS_DIR / "discovery_sample_metadata.csv", index=False)
    annotation_summary.to_csv(RESULTS_DIR / "discovery_probe_annotation_summary.csv", index=False)
    raw_path = RESULTS_DIR / "discovery_gene_expression_raw.csv"
    meta_path = RESULTS_DIR / "discovery_sample_metadata.csv"
    adjusted_path = RESULTS_DIR / "discovery_gene_expression_batch_adjusted.csv"
    raw_gene.to_csv(raw_path)
    adjusted_gene = combat_batch_adjust_preserve_group(raw_path, meta_path, adjusted_path)
    adjusted_gene.to_csv(RESULTS_DIR / "discovery_gene_expression_batch_adjusted.csv")

    raw_scores, raw_var = pca_scores(raw_gene)
    adj_scores, adj_var = pca_scores(adjusted_gene)
    raw_scores.to_csv(RESULTS_DIR / "discovery_pca_raw_scores.csv")
    adj_scores.to_csv(RESULTS_DIR / "discovery_pca_batch_adjusted_scores.csv")
    pd.DataFrame(
        pca_factor_summary(raw_scores, sample_meta, "raw")
        + pca_factor_summary(adj_scores, sample_meta, "batch_adjusted")
    ).to_csv(RESULTS_DIR / "discovery_pca_factor_summary.csv", index=False)

    write_pca_svg(FIGURES_DIR / "discovery_pca_raw.svg", raw_scores, raw_var, sample_meta, "Discovery PCA before batch adjustment")
    write_pca_svg(FIGURES_DIR / "discovery_pca_batch_adjusted.svg", adj_scores, adj_var, sample_meta, "Discovery PCA after batch adjustment")
    write_boxplot_svg(FIGURES_DIR / "discovery_boxplot_raw.svg", raw_gene, sample_meta, "Discovery sample distributions before batch adjustment")
    write_boxplot_svg(FIGURES_DIR / "discovery_boxplot_batch_adjusted.svg", adjusted_gene, sample_meta, "Discovery sample distributions after batch adjustment")
    write_qc_summary(RESULTS_DIR / "discovery_qc_summary.csv", raw_gene, adjusted_gene, sample_meta, annotation_summary, raw_var, adj_var)

    print(f"samples={sample_meta.shape[0]}")
    print(f"genes={raw_gene.shape[0]}")
    print(f"raw_matrix={RESULTS_DIR / 'discovery_gene_expression_raw.csv'}")
    print(f"adjusted_matrix={RESULTS_DIR / 'discovery_gene_expression_batch_adjusted.csv'}")
    print(f"qc_summary={RESULTS_DIR / 'discovery_qc_summary.csv'}")
    print(f"figures={FIGURES_DIR}")


if __name__ == "__main__":
    main()
