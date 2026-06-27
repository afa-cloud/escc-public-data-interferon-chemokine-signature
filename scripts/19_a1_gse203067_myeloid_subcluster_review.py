#!/usr/bin/env python3
from __future__ import annotations

import gzip
import html
import subprocess
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.io import mmread


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

BASE_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE203nnn/GSE203067/suppl"
FILES = {
    "matrix": "GSE203067_matrix.mtx.gz",
    "barcodes": "GSE203067_barcodes.tsv.gz",
    "features": "GSE203067_features.tsv.gz",
    "readme": "GSE203067_README_barcode-descriptions.txt",
}

SAMPLE_MAP = {
    "1": ("ESCC_L1", "P1", "lymph_node_metastasis"),
    "2": ("ESCC_L2", "P2", "lymph_node_metastasis"),
    "3": ("ESCC_L3", "P3", "lymph_node_metastasis"),
    "4": ("ESCC_L4", "P4", "lymph_node_metastasis"),
    "5": ("ESCC_N1", "P1", "normal_or_non_tumor"),
    "6": ("ESCC_N2", "P2", "normal_or_non_tumor"),
    "7": ("ESCC_N3", "P3", "normal_or_non_tumor"),
    "8": ("ESCC_N4", "P4", "normal_or_non_tumor"),
    "9": ("ESCC_T1", "P1", "primary_tumor"),
    "10": ("ESCC_T2", "P2", "primary_tumor"),
    "11": ("ESCC_T3", "P3", "primary_tumor"),
    "12": ("ESCC_T4", "P4", "primary_tumor"),
}

BROAD_MARKERS = {
    "Myeloid": ["LYZ", "LST1", "AIF1", "TYROBP", "FCER1G", "CST3", "CD68", "CD14", "FCGR3A"],
    "T_NK": ["CD3D", "CD3E", "TRAC", "NKG7", "GNLY", "GZMB"],
    "B_Plasma": ["MS4A1", "CD79A", "CD79B", "MZB1", "JCHAIN", "IGHG1"],
    "Epithelial": ["EPCAM", "KRT5", "KRT14", "KRT8", "KRT18", "KRT19"],
    "Stromal": ["COL1A1", "COL1A2", "DCN", "LUM", "THY1", "ACTA2"],
    "Endothelial": ["PECAM1", "VWF", "KDR", "RAMP2", "ENG"],
}

MYELOID_MARKERS = {
    "APOE_C1Q_macrophage": ["APOE", "C1QA", "C1QB", "C1QC", "MSR1", "MRC1", "CD163", "VSIG4"],
    "SPP1_TREM2_macrophage": ["SPP1", "TREM2", "GPNMB", "LGALS3", "FABP5", "MMP9"],
    "FCN1_IL1B_monocyte": ["FCN1", "IL1B", "VCAN", "S100A8", "S100A9", "S100A12", "LYZ", "LST1"],
    "FCGR3A_monocyte": ["FCGR3A", "MS4A7", "LST1", "CST3", "LILRB2"],
    "LAMP3_migratory_DC": ["LAMP3", "CCR7", "CCL19", "CCL22", "FSCN1", "BIRC3"],
    "cDC2_CD1C": ["CD1C", "FCER1A", "CLEC10A", "CD1E", "CD1A"],
    "cDC1_CLEC9A": ["CLEC9A", "XCR1", "BATF3", "CADM1"],
    "pDC_LILRA4": ["LILRA4", "CLEC4C", "IL3RA", "IRF7", "GZMB"],
    "Mast_TPSAB1": ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2"],
    "Neutrophil_S100A": ["S100A8", "S100A9", "FCGR3B", "CSF3R", "CXCR2"],
    "Tolerogenic_IDO1_DC": ["IDO1", "IL4I1", "CD274", "PDCD1LG2", "CCL17"],
}


def ensure_data_files() -> dict[str, Path]:
    paths = {key: DATA / filename for key, filename in FILES.items()}
    for key, path in paths.items():
        if path.exists() and path.stat().st_size > 0:
            continue
        url = f"{BASE_URL}/{FILES[key]}"
        print(f"download={FILES[key]}", flush=True)
        urlretrieve(url, path)
    return paths


def read_lines_gzip(path: Path) -> list[str]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [line.rstrip("\n") for line in handle]


def read_features(path: Path) -> pd.DataFrame:
    features = pd.read_csv(path, sep="\t", header=None, names=["gene_id", "gene_symbol", "feature_type"])
    features["gene_symbol"] = features["gene_symbol"].astype(str)
    features["gene_symbol_upper"] = features["gene_symbol"].str.upper()
    return features


def sample_metadata_from_barcodes(barcodes: list[str]) -> pd.DataFrame:
    rows = []
    for barcode in barcodes:
        suffix = barcode.rsplit("-", 1)[-1]
        sample_id, patient_id, sample_site = SAMPLE_MAP.get(suffix, (f"unknown_{suffix}", "unknown", "unknown"))
        rows.append(
            {
                "barcode": barcode,
                "barcode_suffix": suffix,
                "sample_id": sample_id,
                "patient_id": patient_id,
                "sample_site": sample_site,
            }
        )
    return pd.DataFrame(rows)


def unique_names(values: pd.Series) -> list[str]:
    seen: dict[str, int] = {}
    names = []
    for value in values.astype(str):
        count = seen.get(value, 0)
        names.append(value if count == 0 else f"{value}_{count + 1}")
        seen[value] = count + 1
    return names


def run_scdblfinder(paths: dict[str, Path], output_path: Path) -> None:
    if output_path.exists() and output_path.stat().st_size > 0:
        return
    r_code = f"""
suppressPackageStartupMessages({{
  library(Matrix)
  library(SingleCellExperiment)
  library(scDblFinder)
  library(BiocParallel)
}})
matrix_path <- {str(paths["matrix"])!r}
features_path <- {str(paths["features"])!r}
barcodes_path <- {str(paths["barcodes"])!r}
output_path <- {str(output_path)!r}
counts <- Matrix::readMM(gzfile(matrix_path))
features <- read.delim(gzfile(features_path), header=FALSE, stringsAsFactors=FALSE)
barcodes <- read.delim(gzfile(barcodes_path), header=FALSE, stringsAsFactors=FALSE)[,1]
rownames(counts) <- make.unique(features[,2])
colnames(counts) <- barcodes
suffix <- sub("^.*-", "", barcodes)
sample_id <- paste0("ESCC_", c("L1","L2","L3","L4","N1","N2","N3","N4","T1","T2","T3","T4")[as.integer(suffix)])
sce <- SingleCellExperiment(list(counts=counts), colData=DataFrame(barcode=barcodes, sample_id=sample_id))
set.seed(20260626)
sce <- scDblFinder(sce, samples=sce$sample_id, BPPARAM=SerialParam())
out <- data.frame(
  barcode=barcodes,
  sample_id=sample_id,
  scDblFinder_score=sce$scDblFinder.score,
  scDblFinder_class=sce$scDblFinder.class,
  stringsAsFactors=FALSE
)
write.csv(out, output_path, row.names=FALSE, quote=TRUE)
"""
    subprocess.run(["Rscript", "-e", r_code], check=True, cwd=ROOT)


def robust_qc_thresholds(obs: pd.DataFrame) -> dict[str, float]:
    def mad(values: pd.Series) -> float:
        arr = values.to_numpy(dtype=float)
        med = float(np.median(arr))
        return float(np.median(np.abs(arr - med)))

    genes_median = float(obs["n_genes_by_counts"].median())
    counts_median = float(obs["total_counts"].median())
    mito_median = float(obs["pct_counts_mt"].median())
    genes_mad = mad(obs["n_genes_by_counts"])
    counts_mad = mad(obs["total_counts"])
    mito_mad = mad(obs["pct_counts_mt"])
    min_genes = max(200.0, np.floor(genes_median - 3.0 * genes_mad))
    min_counts = max(500.0, np.floor(counts_median - 3.0 * counts_mad))
    max_mito = min(50.0, max(25.0, mito_median + 3.0 * mito_mad))
    high_counts = obs["total_counts"].quantile(0.999)
    high_genes = obs["n_genes_by_counts"].quantile(0.999)
    return {
        "min_genes": float(min_genes),
        "min_counts": float(min_counts),
        "max_mito_pct": float(max_mito),
        "high_counts_review_p999": float(high_counts),
        "high_genes_review_p999": float(high_genes),
        "genes_median": genes_median,
        "counts_median": counts_median,
        "mito_median": mito_median,
    }


def score_marker_sets(adata: sc.AnnData, marker_sets: dict[str, list[str]], prefix: str) -> None:
    var_upper = pd.Index(adata.var["gene_symbol_upper"])
    for label, genes in marker_sets.items():
        present = [gene for gene in genes if gene in var_upper]
        col = f"{prefix}{label}"
        if len(present) >= 2:
            sc.tl.score_genes(adata, present, score_name=col, use_raw=False)
        else:
            adata.obs[col] = 0.0


def assign_from_scores(row: pd.Series, labels: list[str], prefix: str) -> tuple[str, float, float]:
    values = [(label, float(row.get(f"{prefix}{label}", 0.0))) for label in labels]
    values.sort(key=lambda item: item[1], reverse=True)
    top = values[0]
    second = values[1] if len(values) > 1 else ("none", 0.0)
    return top[0], top[1], top[1] - second[1]


def load_a1_gene_sets() -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "a1_ml_gene_sets.csv")
    df["gene_symbols_list"] = df["gene_symbols"].fillna("").map(lambda x: [g.strip().upper() for g in x.split(";") if g.strip()])
    return df


def gene_set_scores(adata: sc.AnnData, gene_sets: pd.DataFrame) -> pd.DataFrame:
    var_upper = pd.Index(adata.var["gene_symbol_upper"])
    rows = []
    for _, row in gene_sets.iterrows():
        genes = [gene for gene in row["gene_symbols_list"] if gene in var_upper]
        score_name = f"score_{row['gene_set_id']}"
        if len(genes) >= 2:
            sc.tl.score_genes(adata, genes, score_name=score_name, use_raw=False)
        else:
            adata.obs[score_name] = 0.0
        rows.append(
            {
                "dataset": "GSE203067",
                "gene_set_id": row["gene_set_id"],
                "gene_set_label_cn": row["gene_set_label_cn"],
                "requested_gene_count": len(row["gene_symbols_list"]),
                "detected_genes": ";".join(genes),
                "detected_gene_count": len(genes),
            }
        )
    return pd.DataFrame(rows)


def cpm10k_layer(adata: sc.AnnData) -> sparse.csr_matrix:
    return adata.layers["cpm10k"].tocsr() if sparse.issparse(adata.layers["cpm10k"]) else sparse.csr_matrix(adata.layers["cpm10k"])


def summarize_gene_sets(adata: sc.AnnData, gene_sets: pd.DataFrame) -> pd.DataFrame:
    x = cpm10k_layer(adata)
    var_index = pd.Series(np.arange(adata.n_vars), index=adata.var["gene_symbol_upper"]).groupby(level=0).first()
    group_cols = ["myeloid_cluster", "myeloid_subtype", "sample_site"]
    obs = adata.obs[group_cols + ["sample_id", "patient_id"]].copy()
    rows = []
    for _, gs in gene_sets.iterrows():
        genes = [gene for gene in gs["gene_symbols_list"] if gene in var_index.index]
        if not genes:
            continue
        idx = [int(var_index[gene]) for gene in genes]
        vals = x[:, idx]
        per_cell = np.asarray(vals.mean(axis=1)).ravel()
        detected = np.asarray((vals > 0).mean(axis=1)).ravel()
        tmp = obs.copy()
        tmp["set_mean_cpm10k_per_gene"] = per_cell
        tmp["set_detected_fraction"] = detected
        for keys, sub in tmp.groupby(group_cols, dropna=False):
            rows.append(
                {
                    "dataset": "GSE203067",
                    "gene_set_id": gs["gene_set_id"],
                    "gene_set_label_cn": gs["gene_set_label_cn"],
                    "myeloid_cluster": keys[0],
                    "myeloid_subtype": keys[1],
                    "sample_site": keys[2],
                    "cells": int(len(sub)),
                    "samples": int(sub["sample_id"].nunique()),
                    "patients": int(sub["patient_id"].nunique()),
                    "mean_cpm10k_per_gene": float(sub["set_mean_cpm10k_per_gene"].mean()),
                    "median_cpm10k_per_gene": float(sub["set_mean_cpm10k_per_gene"].median()),
                    "mean_detected_gene_fraction": float(sub["set_detected_fraction"].mean()),
                    "detected_genes": ";".join(genes),
                }
            )
    return pd.DataFrame(rows)


def summarize_genes(adata: sc.AnnData, gene_sets: pd.DataFrame) -> pd.DataFrame:
    x = cpm10k_layer(adata)
    var_index = pd.Series(np.arange(adata.n_vars), index=adata.var["gene_symbol_upper"]).groupby(level=0).first()
    target_genes = sorted({gene for genes in gene_sets["gene_symbols_list"] for gene in genes if gene in var_index.index})
    obs = adata.obs[["myeloid_cluster", "myeloid_subtype", "sample_site", "sample_id", "patient_id"]].copy()
    rows = []
    for gene in target_genes:
        idx = int(var_index[gene])
        vals = np.asarray(x[:, idx].todense()).ravel() if sparse.issparse(x[:, idx]) else np.asarray(x[:, idx]).ravel()
        tmp = obs.copy()
        tmp["cpm10k"] = vals
        tmp["detected"] = vals > 0
        for keys, sub in tmp.groupby(["myeloid_cluster", "myeloid_subtype", "sample_site"], dropna=False):
            rows.append(
                {
                    "dataset": "GSE203067",
                    "gene_symbol": gene,
                    "myeloid_cluster": keys[0],
                    "myeloid_subtype": keys[1],
                    "sample_site": keys[2],
                    "cells": int(len(sub)),
                    "samples": int(sub["sample_id"].nunique()),
                    "patients": int(sub["patient_id"].nunique()),
                    "mean_cpm10k": float(sub["cpm10k"].mean()),
                    "median_cpm10k": float(sub["cpm10k"].median()),
                    "detected_fraction": float(sub["detected"].mean()),
                }
            )
    return pd.DataFrame(rows)


def summarize_qc(raw_obs: pd.DataFrame, qc_obs: pd.DataFrame, myeloid_obs: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    rows = []
    for sample_id, sub in raw_obs.groupby("sample_id"):
        retained = qc_obs[qc_obs["sample_id"] == sample_id]
        myeloid = myeloid_obs[myeloid_obs["sample_id"] == sample_id]
        rows.append(
            {
                "dataset": "GSE203067",
                "sample_id": sample_id,
                "patient_id": sub["patient_id"].iloc[0],
                "sample_site": sub["sample_site"].iloc[0],
                "raw_cells": int(len(sub)),
                "qc_singlet_retained_cells": int(len(retained)),
                "qc_singlet_retained_fraction": float(len(retained) / len(sub)) if len(sub) else 0.0,
                "myeloid_candidate_cells": int(len(myeloid)),
                "myeloid_fraction_of_qc_singlets": float(len(myeloid) / len(retained)) if len(retained) else 0.0,
                "doublet_calls": int((sub["scDblFinder_class"] == "doublet").sum()),
                "median_counts_all_cells": float(sub["total_counts"].median()),
                "median_features_all_cells": float(sub["n_genes_by_counts"].median()),
                "median_mito_pct_all_cells": float(sub["pct_counts_mt"].median()),
                "qc_min_counts": thresholds["min_counts"],
                "qc_min_features": thresholds["min_genes"],
                "qc_max_mito_pct": thresholds["max_mito_pct"],
                "high_counts_review_p999": thresholds["high_counts_review_p999"],
                "high_genes_review_p999": thresholds["high_genes_review_p999"],
            }
        )
    return pd.DataFrame(rows)


def cluster_summary(adata: sc.AnnData) -> pd.DataFrame:
    rows = []
    subtype_labels = list(MYELOID_MARKERS)
    for cluster, sub_idx in adata.obs.groupby("myeloid_cluster").indices.items():
        sub = adata.obs.iloc[list(sub_idx)]
        subtype_means = {label: float(sub[f"score_myeloid_{label}"].mean()) for label in subtype_labels}
        subtype, score, margin = assign_from_scores(pd.Series(subtype_means).rename(lambda x: f"score_myeloid_{x}"), subtype_labels, "score_myeloid_")
        rows.append(
            {
                "dataset": "GSE203067",
                "myeloid_cluster": str(cluster),
                "cells": int(len(sub)),
                "samples": int(sub["sample_id"].nunique()),
                "patients": int(sub["patient_id"].nunique()),
                "lymph_node_metastasis_fraction": float((sub["sample_site"] == "lymph_node_metastasis").mean()),
                "primary_tumor_fraction": float((sub["sample_site"] == "primary_tumor").mean()),
                "normal_or_non_tumor_fraction": float((sub["sample_site"] == "normal_or_non_tumor").mean()),
                "myeloid_subtype": subtype,
                "myeloid_subtype_score": score,
                "myeloid_subtype_margin": margin,
                **subtype_means,
            }
        )
    return pd.DataFrame(rows).sort_values(["myeloid_subtype", "cells"], ascending=[True, False])


def interpretation_table(gene_set_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gene_set_id, sub in gene_set_summary.groupby("gene_set_id"):
        label = sub["gene_set_label_cn"].iloc[0]
        all_site = (
            sub.groupby("myeloid_subtype", as_index=False)
            .agg(cells=("cells", "sum"), mean_cpm10k_per_gene=("mean_cpm10k_per_gene", "mean"), mean_detected_gene_fraction=("mean_detected_gene_fraction", "mean"))
            .sort_values("mean_cpm10k_per_gene", ascending=False)
        )
        top_rows = all_site.head(3)
        top = top_rows.iloc[0]
        site_pivot = sub.pivot_table(index="sample_site", values="mean_cpm10k_per_gene", aggfunc="mean")
        site_order = ";".join(f"{idx}:{row['mean_cpm10k_per_gene']:.3f}" for idx, row in site_pivot.sort_values("mean_cpm10k_per_gene", ascending=False).iterrows())
        rows.append(
            {
                "dataset": "GSE203067",
                "gene_set_id": gene_set_id,
                "gene_set_label_cn": label,
                "top_myeloid_subtypes": ";".join(f"{r.myeloid_subtype}:{r.mean_cpm10k_per_gene:.3f}:cells={int(r.cells)}" for r in top_rows.itertuples()),
                "top_myeloid_subtype": top["myeloid_subtype"],
                "top_mean_cpm10k_per_gene": float(top["mean_cpm10k_per_gene"]),
                "top_detected_gene_fraction": float(top["mean_detected_gene_fraction"]),
                "sample_site_signal_order": site_order,
                "source_call": "髓系亚群支持" if top["mean_detected_gene_fraction"] > 0.05 else "表达较弱，需谨慎解释",
                "interpretation_boundary": "GSE203067 contains primary, lymph-node, and normal/non-tumor site labels; this is myeloid-subcluster source evidence, not a tumor-normal discovery result, CellChat inference, or spatial colocalization.",
            }
        )
    return pd.DataFrame(rows).sort_values("top_mean_cpm10k_per_gene", ascending=False)


def svg_text(parts: list[str], x: float, y: float, text: str, size: int = 12, weight: str = "400", fill: str = "#1f2933") -> None:
    parts.append(
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Times New Roman, SimSun, serif" '
        f'font-size="{size}" font-weight="{weight}" fill="{fill}">{html.escape(str(text))}</text>'
    )


def write_heatmap_svg(summary: pd.DataFrame, path: Path) -> None:
    focus = summary.groupby(["gene_set_label_cn", "myeloid_subtype"], as_index=False).agg(
        mean_cpm10k_per_gene=("mean_cpm10k_per_gene", "mean"),
        cells=("cells", "sum"),
    )
    gene_sets = list(focus["gene_set_label_cn"].drop_duplicates())
    top_subtypes = (
        focus.groupby("myeloid_subtype", as_index=False)["mean_cpm10k_per_gene"]
        .max()
        .sort_values("mean_cpm10k_per_gene", ascending=False)
        .head(12)["myeloid_subtype"]
        .tolist()
    )
    focus = focus[focus["myeloid_subtype"].isin(top_subtypes)]
    width = 1200
    left = 270
    top = 112
    cell_w = 132
    cell_h = 34
    height = top + len(top_subtypes) * cell_h + 130
    max_value = max(float(focus["mean_cpm10k_per_gene"].max()), 1.0)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    parts.append("<rect width='100%' height='100%' fill='white'/>")
    svg_text(parts, 42, 42, "GSE203067 髓系亚群内 A1 信号复核", 25, "700")
    svg_text(parts, 42, 72, "热图为每基因 CPM10k 均值；只用于来源定位，不代表 CellChat 或空间共定位。", 14, "400", "#52606d")
    for j, label in enumerate(gene_sets):
        svg_text(parts, left + j * cell_w + 6, top - 16, label, 11, "700")
    for i, subtype in enumerate(top_subtypes):
        y = top + i * cell_h
        svg_text(parts, 42, y + 22, subtype, 12, "700")
        for j, label in enumerate(gene_sets):
            value = focus[(focus["myeloid_subtype"] == subtype) & (focus["gene_set_label_cn"] == label)]["mean_cpm10k_per_gene"]
            val = float(value.iloc[0]) if len(value) else 0.0
            scaled = min(val / max_value, 1.0)
            r = round(245 + (30 - 245) * scaled)
            g = round(248 + (104 - 248) * scaled)
            b = round(250 + (168 - 250) * scaled)
            fill = f"rgb({r},{g},{b})"
            x = left + j * cell_w
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_w - 3:.1f}" height="{cell_h - 3:.1f}" fill="{fill}" stroke="#d8dee8"/>')
            svg_text(parts, x + 8, y + 21, f"{val:.2f}", 11, "700", "#111827")
    svg_text(parts, 42, height - 38, "边界：GSE203067 含 primary/lymph node/normal-like site，适合髓系状态验证，不替代 discovery tumor-normal 主证据。", 13, "700", "#334e68")
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def write_umap_svg(adata: sc.AnnData, path: Path) -> None:
    obs = adata.obs.copy()
    if obs.shape[0] > 12000:
        obs = obs.sample(12000, random_state=20260626)
    x = obs["umap_1"].to_numpy(float)
    y = obs["umap_2"].to_numpy(float)
    x_min, x_max = float(x.min()), float(x.max())
    y_min, y_max = float(y.min()), float(y.max())
    width = 980
    height = 760
    left = 70
    top = 80
    plot_w = 700
    plot_h = 590
    colors = {
        "APOE_C1Q_macrophage": "#6A4C93",
        "SPP1_TREM2_macrophage": "#B56576",
        "FCN1_IL1B_monocyte": "#E56B6F",
        "FCGR3A_monocyte": "#EAAC8B",
        "LAMP3_migratory_DC": "#577590",
        "cDC2_CD1C": "#43AA8B",
        "cDC1_CLEC9A": "#90BE6D",
        "pDC_LILRA4": "#4D908E",
        "Mast_TPSAB1": "#F9C74F",
        "Neutrophil_S100A": "#F3722C",
        "Tolerogenic_IDO1_DC": "#277DA1",
    }
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
    parts.append("<rect width='100%' height='100%' fill='white'/>")
    svg_text(parts, 42, 44, "GSE203067 髓系细胞 UMAP", 24, "700")
    svg_text(parts, 42, 70, "颜色为 marker-based 髓系亚群标签；抽样绘制以保证可读性。", 13, "400", "#52606d")
    parts.append(f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fbfcfd" stroke="#d8dee8"/>')
    sx = left + (x - x_min) / max(x_max - x_min, 1e-6) * plot_w
    sy = top + plot_h - (y - y_min) / max(y_max - y_min, 1e-6) * plot_h
    for px, py, subtype in zip(sx, sy, obs["myeloid_subtype"].astype(str)):
        parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="1.9" fill="{colors.get(subtype, "#9aa5b1")}" fill-opacity="0.72"/>')
    legend_x = 795
    legend_y = 100
    for i, subtype in enumerate(obs["myeloid_subtype"].astype(str).value_counts().index[:15]):
        y0 = legend_y + i * 28
        parts.append(f'<rect x="{legend_x}" y="{y0}" width="14" height="14" fill="{colors.get(subtype, "#9aa5b1")}"/>')
        svg_text(parts, legend_x + 22, y0 + 12, subtype, 11, "400", "#344054")
    svg_text(parts, 42, height - 36, "UMAP 是结构复核图；亚群标签来自 canonical marker score，需结合样本来源和 QC 边界解释。", 13, "700", "#334e68")
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    sc.settings.verbosity = 1
    paths = ensure_data_files()
    doublet_path = RESULTS / "a1_gse203067_scdblfinder_calls.csv"
    run_scdblfinder(paths, doublet_path)

    features = read_features(paths["features"])
    barcodes = read_lines_gzip(paths["barcodes"])
    obs = sample_metadata_from_barcodes(barcodes)
    doublets = pd.read_csv(doublet_path)
    obs = obs.merge(doublets[["barcode", "scDblFinder_score", "scDblFinder_class"]], on="barcode", how="left")

    with gzip.open(paths["matrix"], "rb") as handle:
        matrix = mmread(handle).tocsr()
    adata = sc.AnnData(X=matrix.T.tocsr())
    adata.obs = obs.set_index("barcode")
    adata.var = features.set_index(pd.Index(unique_names(features["gene_symbol"])))
    adata.var_names = adata.var.index.astype(str)
    adata.var["mt"] = adata.var["gene_symbol_upper"].str.startswith("MT-").to_numpy()
    print(f"loaded=GSE203067 cells={adata.n_obs} genes={adata.n_vars} nnz={adata.X.nnz}", flush=True)

    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    thresholds = robust_qc_thresholds(adata.obs)
    raw_obs = adata.obs.copy()
    keep = (
        (adata.obs["n_genes_by_counts"] >= thresholds["min_genes"])
        & (adata.obs["total_counts"] >= thresholds["min_counts"])
        & (adata.obs["pct_counts_mt"] <= thresholds["max_mito_pct"])
        & (adata.obs["scDblFinder_class"].fillna("unknown") != "doublet")
    )
    adata = adata[keep].copy()
    print(f"qc_singlets_retained={adata.n_obs}/{raw_obs.shape[0]}", flush=True)

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=10000)
    adata.layers["cpm10k"] = adata.X.copy()
    sc.pp.log1p(adata)
    adata.layers["log1p_cpm10k"] = adata.X.copy()

    score_marker_sets(adata, BROAD_MARKERS, "score_broad_")
    broad_labels = list(BROAD_MARKERS)
    broad_assignments = [assign_from_scores(row, broad_labels, "score_broad_") for _, row in adata.obs.iterrows()]
    adata.obs["broad_cell_type"] = [x[0] for x in broad_assignments]
    adata.obs["broad_cell_type_score"] = [x[1] for x in broad_assignments]
    adata.obs["broad_cell_type_margin"] = [x[2] for x in broad_assignments]

    score_marker_sets(adata, MYELOID_MARKERS, "score_myeloid_")
    max_myeloid_subtype_score = adata.obs[[f"score_myeloid_{label}" for label in MYELOID_MARKERS]].max(axis=1)
    myeloid_keep = (adata.obs["broad_cell_type"] == "Myeloid") | (max_myeloid_subtype_score >= max_myeloid_subtype_score.quantile(0.92))
    myeloid = adata[myeloid_keep].copy()
    print(f"myeloid_candidate_cells={myeloid.n_obs}", flush=True)

    sc.pp.highly_variable_genes(myeloid, n_top_genes=min(2000, myeloid.n_vars), flavor="seurat")
    hvg = myeloid[:, myeloid.var["highly_variable"]].copy()
    sc.tl.pca(hvg, n_comps=30, svd_solver="arpack", random_state=20260626)
    sc.pp.neighbors(hvg, n_neighbors=15, n_pcs=30, random_state=20260626)
    sc.tl.leiden(hvg, resolution=0.9, key_added="myeloid_cluster", random_state=20260626, flavor="igraph", n_iterations=2, directed=False)
    sc.tl.umap(hvg, min_dist=0.35, random_state=20260626)
    myeloid.obs["myeloid_cluster"] = hvg.obs["myeloid_cluster"].astype(str).to_numpy()
    myeloid.obsm["X_umap"] = hvg.obsm["X_umap"]
    myeloid.obs["umap_1"] = myeloid.obsm["X_umap"][:, 0]
    myeloid.obs["umap_2"] = myeloid.obsm["X_umap"][:, 1]

    subtype_labels = list(MYELOID_MARKERS)
    subtype_assignments = [assign_from_scores(row, subtype_labels, "score_myeloid_") for _, row in myeloid.obs.iterrows()]
    myeloid.obs["myeloid_subtype_cell"] = [x[0] for x in subtype_assignments]
    clusters = cluster_summary(myeloid)
    cluster_map = clusters.set_index("myeloid_cluster")["myeloid_subtype"].to_dict()
    myeloid.obs["myeloid_subtype"] = myeloid.obs["myeloid_cluster"].map(cluster_map).fillna(myeloid.obs["myeloid_subtype_cell"])
    print(f"myeloid_clusters={myeloid.obs['myeloid_cluster'].nunique()} myeloid_cells={myeloid.n_obs}", flush=True)

    gene_sets = load_a1_gene_sets()
    detected = gene_set_scores(myeloid, gene_sets)
    gs_summary = summarize_gene_sets(myeloid, gene_sets)
    gene_summary = summarize_genes(myeloid, gene_sets)
    interp = interpretation_table(gs_summary)
    qc = summarize_qc(raw_obs, adata.obs.copy(), myeloid.obs.copy(), thresholds)

    qc.to_csv(RESULTS / "a1_gse203067_myeloid_sample_qc.csv", index=False)
    detected.to_csv(RESULTS / "a1_gse203067_detected_a1_genes.csv", index=False)
    clusters.to_csv(RESULTS / "a1_gse203067_myeloid_cluster_annotation.csv", index=False)
    gs_summary.to_csv(RESULTS / "a1_gse203067_myeloid_gene_set_by_subcluster.csv", index=False)
    gene_summary.to_csv(RESULTS / "a1_gse203067_myeloid_gene_by_subcluster.csv", index=False)
    interp.to_csv(RESULTS / "a1_gse203067_myeloid_interpretation.csv", index=False)
    write_heatmap_svg(gs_summary, FIGURES / "a1_gse203067_myeloid_subcluster_review.svg")
    write_umap_svg(myeloid, FIGURES / "a1_gse203067_myeloid_umap.svg")

    top_calls = ";".join(f"{row.gene_set_id}:{row.top_myeloid_subtype}" for row in interp.itertuples())
    print(f"a1_gse203067_myeloid_review cells={myeloid.n_obs} clusters={myeloid.obs['myeloid_cluster'].nunique()} top_calls={top_calls}", flush=True)


if __name__ == "__main__":
    main()
