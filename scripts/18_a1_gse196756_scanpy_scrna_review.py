#!/usr/bin/env python3
from __future__ import annotations

import gzip
import html
import io
import math
import re
import tarfile
from collections import OrderedDict
from pathlib import Path
from urllib.request import Request, urlopen

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.io import mmread


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

DATASET = "GSE196756"
RAW_TAR_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE196nnn/GSE196756/suppl/GSE196756_RAW.tar"

QC_MIN_COUNTS = 500
QC_MIN_FEATURES = 200
QC_MAX_MITO_PCT = 25.0

A1_GENE_SET_IDS = [
    "A1_balanced_16",
    "A1_chemokine_inflammation_top",
    "A1_interferon_antiviral_top",
    "A1_matrix_remodeling_top",
    "A1_growth_stress_response_top",
]

BROAD_MARKERS = OrderedDict(
    [
        ("Epithelial", ["EPCAM", "KRT5", "KRT14", "KRT17", "KRT19", "KRT13", "KRT4", "TP63", "SFN"]),
        ("Myeloid", ["PTPRC", "LYZ", "LST1", "TYROBP", "CD68", "CD14", "FCGR3A", "APOE", "C1QA"]),
        ("T_NK", ["PTPRC", "CD3D", "CD3E", "TRAC", "CD2", "NKG7", "GNLY", "IL7R"]),
        ("B_Plasma", ["PTPRC", "MS4A1", "CD79A", "CD79B", "MZB1", "JCHAIN", "IGHG1"]),
        ("Stromal_fibroblast", ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "THY1", "PDGFRA"]),
        ("Pericyte_smooth_muscle", ["RGS5", "PDGFRB", "CSPG4", "MCAM", "ACTA2", "TAGLN", "MYH11"]),
        ("Endothelial", ["PECAM1", "VWF", "KDR", "ENG", "RAMP2", "PLVAP"]),
    ]
)

STROMAL_SUBTYPE_MARKERS = OrderedDict(
    [
        ("Collagen_stromal", ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM"]),
        ("Activated_stromal_FAP_THY1", ["FAP", "THY1", "POSTN", "MMP2", "PDGFRA"]),
        ("Contractile_pericyte_like", ["ACTA2", "TAGLN", "MYL9", "RGS5", "PDGFRB", "MCAM", "MYH11"]),
        ("Inflammatory_stromal_marker", ["CXCL12", "CXCL14", "IL6", "CCL2", "C3"]),
    ]
)

MYELOID_SUBTYPE_MARKERS = OrderedDict(
    [
        ("APOE_C1Q_macrophage", ["APOE", "C1QA", "C1QB", "C1QC", "TREM2", "MSR1"]),
        ("LYZ_LST1_monocyte", ["LYZ", "LST1", "FCN1", "S100A8", "S100A9", "VCAN"]),
        ("DC_LAMP3_CD1C_marker", ["LAMP3", "CCR7", "CD1C", "FCER1A", "CLEC10A"]),
        ("Neutrophil_S100A_marker", ["S100A8", "S100A9", "FCGR3B", "CSF3R", "CXCR2"]),
    ]
)

CELLTYPE_ORDER = [
    "Epithelial",
    "Myeloid",
    "T_NK",
    "B_Plasma",
    "Stromal_fibroblast",
    "Pericyte_smooth_muscle",
    "Endothelial",
    "Mixed_marker",
    "Unassigned_low_marker",
]


def load_a1_gene_sets() -> pd.DataFrame:
    gene_sets = pd.read_csv(RESULTS / "a1_ml_gene_sets.csv")
    gene_sets = gene_sets[gene_sets["gene_set_id"].isin(A1_GENE_SET_IDS)].copy()
    gene_sets["gene_list"] = gene_sets["gene_symbols"].astype(str).str.upper().str.split(";")
    return gene_sets


def parse_sample_name(name: str) -> tuple[str, str, str, str]:
    match = re.search(r"(GSM\d+)_(\d+)([TN])_", name)
    if not match:
        raise ValueError(f"Cannot parse sample name: {name}")
    gsm, patient_id, status_code = match.groups()
    sample_id = f"{patient_id}{status_code}"
    status = "tumor" if status_code == "T" else "normal"
    return gsm, sample_id, patient_id, status


def read_gzip_lines(fileobj: io.BufferedReader) -> list[str]:
    with gzip.GzipFile(fileobj=fileobj) as gz:
        return gz.read().decode("utf-8", errors="replace").splitlines()


def make_unique(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for name in names:
        if name not in seen:
            seen[name] = 0
            out.append(name)
        else:
            seen[name] += 1
            out.append(f"{name}-{seen[name]}")
    return out


def read_features(fileobj: io.BufferedReader) -> pd.DataFrame:
    rows = []
    for line in read_gzip_lines(fileobj):
        fields = line.split("\t")
        gene_id = fields[0] if fields else ""
        symbol = fields[1] if len(fields) > 1 else gene_id
        feature_type = fields[2] if len(fields) > 2 else ""
        rows.append((gene_id, symbol.upper(), feature_type))
    var = pd.DataFrame(rows, columns=["gene_id", "gene_symbol", "feature_type"])
    var.index = make_unique(var["gene_symbol"].tolist())
    return var


def read_barcodes(fileobj: io.BufferedReader) -> list[str]:
    return [line.strip() for line in read_gzip_lines(fileobj) if line.strip()]


def read_matrix(fileobj: io.BufferedReader) -> sparse.csr_matrix:
    with gzip.GzipFile(fileobj=fileobj) as gz:
        matrix = mmread(gz)
    return matrix.tocsr()


def read_gse196756_from_tar() -> ad.AnnData:
    samples: dict[str, dict[str, object]] = {}
    adatas: list[ad.AnnData] = []
    request = Request(RAW_TAR_URL, headers={"User-Agent": "ESCCPublicDataSignature/1.0"})
    with urlopen(request, timeout=240) as response:
        with tarfile.open(fileobj=response, mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = Path(member.name).name
                if not name.endswith((".tsv.gz", ".mtx.gz")):
                    continue
                gsm, sample_id, patient_id, sample_status = parse_sample_name(name)
                sample = samples.setdefault(
                    sample_id,
                    {
                        "gsm": gsm,
                        "sample_id": sample_id,
                        "patient_id": patient_id,
                        "sample_status": sample_status,
                    },
                )
                fileobj = tar.extractfile(member)
                if fileobj is None:
                    continue
                if name.endswith("_features.tsv.gz"):
                    sample["var"] = read_features(fileobj)
                    sample["features_file"] = name
                elif name.endswith("_barcodes.tsv.gz"):
                    sample["barcodes"] = read_barcodes(fileobj)
                    sample["barcodes_file"] = name
                elif name.endswith("_matrix.mtx.gz"):
                    if "var" not in sample or "barcodes" not in sample:
                        raise RuntimeError(f"Matrix arrived before features/barcodes for {sample_id}")
                    matrix = read_matrix(fileobj).transpose().tocsr()
                    obs = pd.DataFrame(
                        {
                            "dataset": DATASET,
                            "gsm": gsm,
                            "sample_id": sample_id,
                            "patient_id": patient_id,
                            "sample_status": sample_status,
                            "source_matrix_file": name,
                            "source_features_file": sample.get("features_file", ""),
                            "source_barcodes_file": sample.get("barcodes_file", ""),
                        },
                        index=[f"{sample_id}_{barcode}" for barcode in sample["barcodes"]],
                    )
                    one = ad.AnnData(X=matrix, obs=obs, var=sample["var"].copy())
                    adatas.append(one)
                    print(f"loaded={sample_id} status={sample_status} cells={one.n_obs} genes={one.n_vars} nnz={one.X.nnz}", flush=True)
    if not adatas:
        raise RuntimeError("No GSE196756 matrix was loaded.")
    X = sparse.vstack([item.X for item in adatas], format="csr")
    obs = pd.concat([item.obs for item in adatas], axis=0)
    var = adatas[0].var.copy()
    combined = ad.AnnData(X=X, obs=obs, var=var)
    combined.var_names_make_unique()
    return combined


def sample_qc_table(raw_obs: pd.DataFrame, kept_obs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample_id, sub in raw_obs.groupby("sample_id", sort=True):
        kept = kept_obs[kept_obs["sample_id"] == sample_id]
        row = {
            "dataset": DATASET,
            "sample_id": sample_id,
            "gsm": sub["gsm"].iloc[0],
            "patient_id": sub["patient_id"].iloc[0],
            "sample_status": sub["sample_status"].iloc[0],
            "raw_cells": int(sub.shape[0]),
            "retained_cells": int(kept.shape[0]),
            "retained_fraction": float(kept.shape[0] / sub.shape[0]) if sub.shape[0] else math.nan,
            "median_counts_all_cells": float(sub["total_counts"].median()),
            "median_features_all_cells": float(sub["n_genes_by_counts"].median()),
            "median_mito_pct_all_cells": float(sub["pct_counts_mt"].median()),
            "median_counts_retained": float(kept["total_counts"].median()) if not kept.empty else math.nan,
            "median_features_retained": float(kept["n_genes_by_counts"].median()) if not kept.empty else math.nan,
            "median_mito_pct_retained": float(kept["pct_counts_mt"].median()) if not kept.empty else math.nan,
            "qc_min_counts": QC_MIN_COUNTS,
            "qc_min_features": QC_MIN_FEATURES,
            "qc_max_mito_pct": QC_MAX_MITO_PCT,
            "source_tar_url": RAW_TAR_URL,
            "source_matrix_file": sub["source_matrix_file"].iloc[0],
        }
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["patient_id", "sample_status"])


def gene_indices(adata: ad.AnnData, genes: list[str]) -> tuple[list[int], list[str]]:
    symbols = adata.var["gene_symbol"].astype(str).str.upper().to_numpy()
    indices: list[int] = []
    detected: list[str] = []
    for gene in genes:
        hits = np.where(symbols == gene.upper())[0]
        if hits.size:
            indices.extend(hits.tolist())
            detected.append(gene.upper())
    return indices, detected


def mean_layer_expression(adata: ad.AnnData, genes: list[str], layer: str) -> tuple[np.ndarray, list[str]]:
    indices, detected = gene_indices(adata, genes)
    if not indices:
        return np.zeros(adata.n_obs, dtype=float), []
    X = adata.layers[layer][:, indices]
    values = np.asarray(X.mean(axis=1)).ravel() if sparse.issparse(X) else X.mean(axis=1)
    return values.astype(float), detected


def add_scores(adata: ad.AnnData, gene_sets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    marker_rows = []
    for marker_group, marker_sets in [
        ("broad", BROAD_MARKERS),
        ("stromal_subtype", STROMAL_SUBTYPE_MARKERS),
        ("myeloid_subtype", MYELOID_SUBTYPE_MARKERS),
    ]:
        for label, genes in marker_sets.items():
            score, detected = mean_layer_expression(adata, genes, "log1p_cpm10k")
            adata.obs[f"score_{label}"] = score
            marker_rows.append(
                {
                    "dataset": DATASET,
                    "marker_group": marker_group,
                    "marker_label": label,
                    "requested_marker_genes": ";".join(genes),
                    "detected_marker_genes": ";".join(detected),
                    "detected_marker_count": len(detected),
                }
            )
    gene_rows = []
    for gene_set in gene_sets.itertuples(index=False):
        cpm_score, detected = mean_layer_expression(adata, list(gene_set.gene_list), "cpm10k")
        log_score, _ = mean_layer_expression(adata, list(gene_set.gene_list), "log1p_cpm10k")
        adata.obs[f"{gene_set.gene_set_id}_cpm10k"] = cpm_score
        adata.obs[f"{gene_set.gene_set_id}_log1p"] = log_score
        gene_rows.append(
            {
                "dataset": DATASET,
                "gene_set_id": gene_set.gene_set_id,
                "gene_set_label_cn": gene_set.gene_set_label_cn,
                "requested_gene_count": len(gene_set.gene_list),
                "detected_genes": ";".join(detected),
                "detected_gene_count": len(detected),
            }
        )
    key_genes = sorted(set().union(*[set(row.gene_list) for row in gene_sets.itertuples(index=False)]))
    for gene in key_genes:
        cpm, detected = mean_layer_expression(adata, [gene], "cpm10k")
        log_score, _ = mean_layer_expression(adata, [gene], "log1p_cpm10k")
        adata.obs[f"gene_{gene}_cpm10k"] = cpm
        adata.obs[f"gene_{gene}_log1p"] = log_score
    return pd.DataFrame(marker_rows), pd.DataFrame(gene_rows)


def assign_from_mean_scores(row: pd.Series, labels: list[str], prefix: str, threshold: float, margin: float) -> tuple[str, float, float]:
    scores = np.array([float(row.get(f"{prefix}{label}", 0.0)) for label in labels])
    if scores.size == 0:
        return "Unassigned_low_marker", 0.0, 0.0
    order = np.argsort(scores)
    top_idx = int(order[-1])
    top = float(scores[top_idx])
    second = float(scores[order[-2]]) if scores.size > 1 else 0.0
    diff = top - second
    label = labels[top_idx]
    if top < threshold:
        label = "Unassigned_low_marker"
    elif diff < margin:
        label = "Mixed_marker"
    return label, top, diff


def annotate_clusters(adata: ad.AnnData) -> pd.DataFrame:
    cluster_key = "leiden_0_6"
    broad_labels = list(BROAD_MARKERS.keys())
    stromal_labels = list(STROMAL_SUBTYPE_MARKERS.keys())
    myeloid_labels = list(MYELOID_SUBTYPE_MARKERS.keys())
    score_cols = [f"score_{label}" for label in broad_labels + stromal_labels + myeloid_labels]
    rows = []
    for cluster, sub in adata.obs.groupby(cluster_key, sort=True):
        row = {
            "dataset": DATASET,
            "cluster": str(cluster),
            "cells": int(sub.shape[0]),
            "samples": int(sub["sample_id"].nunique()),
            "patients": int(sub["patient_id"].nunique()),
            "tumor_cell_fraction": float((sub["sample_status"] == "tumor").mean()),
            "mean_total_counts": float(sub["total_counts"].mean()),
            "mean_n_genes_by_counts": float(sub["n_genes_by_counts"].mean()),
            "mean_pct_counts_mt": float(sub["pct_counts_mt"].mean()),
            "umap_1_mean": float(sub["umap_1"].mean()),
            "umap_2_mean": float(sub["umap_2"].mean()),
        }
        for col in score_cols:
            row[col] = float(sub[col].mean())
        broad, broad_score, broad_margin = assign_from_mean_scores(pd.Series(row), broad_labels, "score_", 0.20, 0.03)
        row["cluster_cell_type"] = broad
        row["cluster_cell_type_score"] = broad_score
        row["cluster_cell_type_margin"] = broad_margin
        subtype = broad
        subtype_score = math.nan
        subtype_margin = math.nan
        if broad in {"Stromal_fibroblast", "Pericyte_smooth_muscle"}:
            subtype, subtype_score, subtype_margin = assign_from_mean_scores(pd.Series(row), stromal_labels, "score_", 0.10, 0.02)
        elif broad == "Myeloid":
            subtype, subtype_score, subtype_margin = assign_from_mean_scores(pd.Series(row), myeloid_labels, "score_", 0.10, 0.02)
        row["cluster_subtype"] = subtype
        row["cluster_subtype_score"] = subtype_score
        row["cluster_subtype_margin"] = subtype_margin
        rows.append(row)
    cluster_table = pd.DataFrame(rows)
    type_map = cluster_table.set_index("cluster")["cluster_cell_type"].to_dict()
    subtype_map = cluster_table.set_index("cluster")["cluster_subtype"].to_dict()
    adata.obs["cluster_cell_type"] = adata.obs[cluster_key].astype(str).map(type_map).astype(str)
    adata.obs["cluster_subtype"] = adata.obs[cluster_key].astype(str).map(subtype_map).astype(str)
    return cluster_table.sort_values("cluster")


def summary_stats(values: pd.Series) -> dict[str, float]:
    arr = values.to_numpy(dtype=float)
    if arr.size == 0:
        return {"mean": math.nan, "median": math.nan, "pct_gt0": math.nan, "pct_gt1": math.nan}
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "pct_gt0": float(np.mean(arr > 0)),
        "pct_gt1": float(np.mean(arr > 1)),
    }


def celltype_summary(adata: ad.AnnData) -> pd.DataFrame:
    obs = adata.obs
    rows = []
    for group_cols, level in [
        (["sample_status", "cluster_cell_type"], "status_celltype"),
        (["sample_id", "patient_id", "sample_status", "cluster_cell_type"], "sample_celltype"),
    ]:
        totals = obs.groupby(group_cols[:-1], observed=False).size()
        for values, sub in obs.groupby(group_cols, observed=False):
            if not isinstance(values, tuple):
                values = (values,)
            total_key = tuple(values[:-1]) if len(values[:-1]) > 1 else values[0]
            total = int(totals.loc[total_key])
            info = dict(zip(group_cols, values))
            rows.append(
                {
                    "dataset": DATASET,
                    "grouping_level": level,
                    **info,
                    "cells": int(sub.shape[0]),
                    "cell_fraction": float(sub.shape[0] / total) if total else math.nan,
                    "clusters": int(sub["leiden_0_6"].nunique()),
                    "mean_total_counts": float(sub["total_counts"].mean()),
                    "mean_n_genes_by_counts": float(sub["n_genes_by_counts"].mean()),
                    "mean_pct_counts_mt": float(sub["pct_counts_mt"].mean()),
                }
            )
    return pd.DataFrame(rows)


def gene_set_summary(adata: ad.AnnData, gene_sets: pd.DataFrame) -> pd.DataFrame:
    obs = adata.obs
    rows = []
    grouping_defs = [
        (["cluster_cell_type"], "all_celltype"),
        (["sample_status", "cluster_cell_type"], "status_celltype"),
        (["leiden_0_6", "cluster_cell_type", "cluster_subtype"], "cluster"),
        (["sample_status", "cluster_subtype"], "status_subtype"),
    ]
    for group_cols, level in grouping_defs:
        for values, sub in obs.groupby(group_cols, observed=False):
            if not isinstance(values, tuple):
                values = (values,)
            info = dict(zip(group_cols, values))
            for gene_set in gene_sets.itertuples(index=False):
                cpm_stats = summary_stats(sub[f"{gene_set.gene_set_id}_cpm10k"])
                log_stats = summary_stats(sub[f"{gene_set.gene_set_id}_log1p"])
                rows.append(
                    {
                        "dataset": DATASET,
                        "grouping_level": level,
                        **info,
                        "gene_set_id": gene_set.gene_set_id,
                        "gene_set_label_cn": gene_set.gene_set_label_cn,
                        "cells": int(sub.shape[0]),
                        "samples": int(sub["sample_id"].nunique()),
                        "patients": int(sub["patient_id"].nunique()),
                        "per_gene_mean_cpm10k": cpm_stats["mean"],
                        "per_gene_median_cpm10k": cpm_stats["median"],
                        "per_gene_pct_cells_gt0": cpm_stats["pct_gt0"],
                        "per_gene_pct_cells_gt1_cpm10k": cpm_stats["pct_gt1"],
                        "mean_log1p_cpm10k": log_stats["mean"],
                        "median_log1p_cpm10k": log_stats["median"],
                    }
                )
    return pd.DataFrame(rows)


def gene_summary(adata: ad.AnnData, gene_sets: pd.DataFrame) -> pd.DataFrame:
    obs = adata.obs
    key_genes = sorted(set().union(*[set(row.gene_list) for row in gene_sets.itertuples(index=False)]))
    rows = []
    for (status, cell_type), sub in obs.groupby(["sample_status", "cluster_cell_type"], observed=False):
        for gene in key_genes:
            cpm_stats = summary_stats(sub[f"gene_{gene}_cpm10k"])
            log_stats = summary_stats(sub[f"gene_{gene}_log1p"])
            rows.append(
                {
                    "dataset": DATASET,
                    "sample_status": status,
                    "cluster_cell_type": cell_type,
                    "gene_symbol": gene,
                    "cells": int(sub.shape[0]),
                    "samples": int(sub["sample_id"].nunique()),
                    "patients": int(sub["patient_id"].nunique()),
                    "mean_cpm10k": cpm_stats["mean"],
                    "median_cpm10k": cpm_stats["median"],
                    "pct_cells_gt0": cpm_stats["pct_gt0"],
                    "pct_cells_gt1_cpm10k": cpm_stats["pct_gt1"],
                    "mean_log1p_cpm10k": log_stats["mean"],
                }
            )
    out = pd.DataFrame(rows)
    ranked = []
    for gene, sub in out.groupby("gene_symbol"):
        sub = sub.copy()
        max_value = sub["mean_cpm10k"].max()
        sub["relative_to_gene_max"] = sub["mean_cpm10k"] / max_value if max_value > 0 else 0.0
        ranked.append(sub.sort_values(["sample_status", "mean_cpm10k"], ascending=[True, False]))
    return pd.concat(ranked, ignore_index=True)


def interpretation_table(gs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    all_celltype = gs[gs["grouping_level"] == "all_celltype"].copy()
    status_celltype = gs[gs["grouping_level"] == "status_celltype"].copy()
    status_subtype = gs[gs["grouping_level"] == "status_subtype"].copy()
    for gene_set_id, sub in all_celltype.groupby("gene_set_id"):
        sub = sub.sort_values("per_gene_mean_cpm10k", ascending=False)
        raw_top = sub.head(3)
        supported = sub[
            (sub["cells"] >= 100)
            & (sub["patients"] >= 2)
            & (~sub["cluster_cell_type"].isin(["Mixed_marker", "Unassigned_low_marker"]))
        ].copy()
        top = supported.head(3) if not supported.empty else raw_top
        top_cell_type = str(top.iloc[0]["cluster_cell_type"])
        top_value = float(top.iloc[0]["per_gene_mean_cpm10k"])
        second_ratio = float(top.iloc[1]["per_gene_mean_cpm10k"] / top_value) if len(top) > 1 and top_value > 0 else 0.0
        status_top = status_celltype[
            (status_celltype["gene_set_id"] == gene_set_id)
            & (status_celltype["cluster_cell_type"] == top_cell_type)
        ]
        pivot = status_top.pivot_table(index="gene_set_id", columns="sample_status", values="per_gene_mean_cpm10k", aggfunc="first")
        normal = float(pivot["normal"].iloc[0]) if "normal" in pivot.columns and not pivot.empty else math.nan
        tumor = float(pivot["tumor"].iloc[0]) if "tumor" in pivot.columns and not pivot.empty else math.nan
        source_call = "混合/不确定"
        if top_cell_type in {"Stromal_fibroblast", "Pericyte_smooth_muscle"}:
            source_call = "基质/间质 cluster 优先"
        elif top_cell_type == "Myeloid":
            source_call = "髓系 cluster 优先"
        elif top_cell_type == "Epithelial":
            source_call = "上皮 cluster 优先"
        elif top_cell_type in {"T_NK", "B_Plasma"}:
            source_call = "淋巴细胞 cluster 优先"
        elif top_cell_type == "Endothelial":
            source_call = "内皮 cluster 优先"
        if second_ratio >= 0.75:
            source_call += "；前两类接近"
        subtype_top = status_subtype[status_subtype["gene_set_id"] == gene_set_id].sort_values("per_gene_mean_cpm10k", ascending=False).head(4)
        rare_high_signal = raw_top[
            (raw_top["cells"] < 100)
            | (raw_top["patients"] < 2)
            | (raw_top["cluster_cell_type"].isin(["Mixed_marker", "Unassigned_low_marker"]))
        ]
        rows.append(
            {
                "gene_set_id": gene_set_id,
                "gene_set_label_cn": sub.iloc[0]["gene_set_label_cn"],
                "top_cluster_cell_types": ";".join(f"{row.cluster_cell_type}:{row.per_gene_mean_cpm10k:.3f}" for row in top.itertuples(index=False)),
                "top_cluster_cell_type": top_cell_type,
                "source_call": source_call,
                "top_cell_type_tumor_minus_normal_per_gene_cpm10k": tumor - normal if not math.isnan(tumor) and not math.isnan(normal) else math.nan,
                "top_cluster_subtypes": ";".join(
                    f"{row.cluster_subtype}:{row.per_gene_mean_cpm10k:.3f}:{row.sample_status}" for row in subtype_top.itertuples(index=False)
                ),
                "rare_high_signal_note": ";".join(
                    f"{row.cluster_cell_type}:{row.per_gene_mean_cpm10k:.3f}:cells={row.cells}:patients={row.patients}"
                    for row in rare_high_signal.itertuples(index=False)
                ),
                "interpretation_boundary": "GSE196756 review uses scanpy QC, HVG/PCA/neighbors/Leiden/UMAP and marker-based cluster annotation; it is still cell-source evidence, not CellChat, spatial colocalization, or causal mechanism.",
            }
        )
    return pd.DataFrame(rows)


def score_color(value: float) -> str:
    value = max(0.0, min(1.0, float(value)))
    low = (247, 249, 250)
    high = (31, 103, 117)
    rgb = [round(low[i] + (high[i] - low[i]) * value) for i in range(3)]
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"


def svg_text(svg: list[str], x: float, y: float, text: object, size: int = 12, weight: str = "400", fill: str = "#1f2933", anchor: str = "start") -> None:
    svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{html.escape(str(text))}</text>')


def draw_heatmap_figure(cell_counts: pd.DataFrame, gs: pd.DataFrame, gene_sets: pd.DataFrame, path: Path) -> None:
    width, height = 1680, 880
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:"Songti SC","SimSun","Times New Roman",serif;}</style>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    svg_text(svg, 42, 48, "GSE196756 A1 scRNA cluster 来源复核", 26, "700")
    svg_text(svg, 42, 78, "scanpy: QC -> normalize -> HVG -> PCA -> neighbors -> Leiden -> UMAP；cluster 用 marker score 注释。", 14, "400", "#52606d")

    colors = {
        "Epithelial": "#4C78A8",
        "Myeloid": "#F58518",
        "T_NK": "#54A24B",
        "B_Plasma": "#B279A2",
        "Stromal_fibroblast": "#8C613C",
        "Pericyte_smooth_muscle": "#E45756",
        "Endothelial": "#72B7B2",
        "Mixed_marker": "#BAB0AC",
        "Unassigned_low_marker": "#D6D6D6",
    }
    svg_text(svg, 42, 128, "A. cluster cell type 构成", 17, "700")
    panel = cell_counts[cell_counts["grouping_level"] == "status_celltype"]
    bar_x, bar_y, bar_w, bar_h = 120, 160, 520, 46
    for i, status in enumerate(["normal", "tumor"]):
        sub = panel[panel["sample_status"] == status]
        x = bar_x
        y = bar_y + i * 78
        svg_text(svg, 42, y + 30, status, 14, "700")
        for cell_type in CELLTYPE_ORDER:
            frac = float(sub.loc[sub["cluster_cell_type"] == cell_type, "cell_fraction"].iloc[0]) if (sub["cluster_cell_type"] == cell_type).any() else 0.0
            w = frac * bar_w
            svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{bar_h}" fill="{colors.get(cell_type, "#CCCCCC")}" stroke="#ffffff"/>')
            if w > 34:
                svg_text(svg, x + w / 2, y + 29, f"{frac:.0%}", 11, "700", "#ffffff", "middle")
            x += w
    legend_x, legend_y = 710, 144
    for i, cell_type in enumerate(CELLTYPE_ORDER):
        x = legend_x + (i % 3) * 250
        y = legend_y + (i // 3) * 28
        svg.append(f'<rect x="{x}" y="{y}" width="14" height="14" fill="{colors.get(cell_type, "#CCCCCC")}"/>')
        svg_text(svg, x + 20, y + 12, cell_type, 11, "400", "#344054")

    svg_text(svg, 42, 340, "B. A1 gene set per-gene CPM10k", 17, "700")
    heat = gs[gs["grouping_level"] == "status_celltype"]
    labels = gene_sets.set_index("gene_set_id")["gene_set_label_cn"].to_dict()
    cols = [(status, cell_type) for cell_type in CELLTYPE_ORDER[:7] for status in ["normal", "tumor"]]
    left, top, cell_w, cell_h = 300, 382, 78, 54
    for j, (status, cell_type) in enumerate(cols):
        x = left + j * cell_w + cell_w / 2
        svg_text(svg, x, top - 34, cell_type.replace("_", " ")[:18], 9, "700", "#344054", "middle")
        svg_text(svg, x, top - 17, "N" if status == "normal" else "T", 10, "700", "#52606d", "middle")
    for i, gene_set_id in enumerate(A1_GENE_SET_IDS):
        row = heat[heat["gene_set_id"] == gene_set_id]
        row_max = row["per_gene_mean_cpm10k"].max()
        y = top + i * cell_h
        svg_text(svg, left - 14, y + 32, labels.get(gene_set_id, gene_set_id), 12, "700", "#1f2933", "end")
        for j, (status, cell_type) in enumerate(cols):
            hit = row[(row["sample_status"] == status) & (row["cluster_cell_type"] == cell_type)]
            value = float(hit["per_gene_mean_cpm10k"].iloc[0]) if not hit.empty else 0.0
            rel = value / row_max if row_max and row_max > 0 else 0.0
            x = left + j * cell_w
            svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" fill="{score_color(rel)}" stroke="#ffffff"/>')
            svg_text(svg, x + cell_w / 2, y + 32, f"{value:.2f}", 9, "700", "#ffffff" if rel > 0.62 else "#1f2933", "middle")

    svg_text(svg, 42, height - 38, "边界：这是 ESCC scRNA 来源/亚群复核；在进入 CellChat 前仍需确认 cluster 注释和样本级稳定性。", 13, "700", "#334e68")
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def draw_umap_figure(adata: ad.AnnData, path: Path, max_cells: int = 7000) -> None:
    obs = adata.obs.copy()
    coords = adata.obsm["X_umap"]
    rng = np.random.default_rng(20260626)
    if obs.shape[0] > max_cells:
        idx = np.sort(rng.choice(obs.shape[0], size=max_cells, replace=False))
    else:
        idx = np.arange(obs.shape[0])
    sub = obs.iloc[idx].copy()
    xy = coords[idx]
    x = xy[:, 0]
    y = xy[:, 1]
    x_scaled = (x - x.min()) / (x.max() - x.min() if x.max() > x.min() else 1) * 680 + 70
    y_scaled = (y - y.min()) / (y.max() - y.min() if y.max() > y.min() else 1) * 560 + 110
    y_scaled = 720 - y_scaled
    colors = {
        "Epithelial": "#4C78A8",
        "Myeloid": "#F58518",
        "T_NK": "#54A24B",
        "B_Plasma": "#B279A2",
        "Stromal_fibroblast": "#8C613C",
        "Pericyte_smooth_muscle": "#E45756",
        "Endothelial": "#72B7B2",
        "Mixed_marker": "#BAB0AC",
        "Unassigned_low_marker": "#D6D6D6",
    }
    width, height = 980, 800
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:"Songti SC","SimSun","Times New Roman",serif;}</style>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    svg_text(svg, 42, 48, "GSE196756 scRNA UMAP cluster 注释", 24, "700")
    svg_text(svg, 42, 76, f"显示 {len(idx)} / {adata.n_obs} 个 QC 后细胞；颜色为 cluster marker 注释。", 13, "400", "#52606d")
    for xi, yi, cell_type in zip(x_scaled, y_scaled, sub["cluster_cell_type"]):
        svg.append(f'<circle cx="{xi:.2f}" cy="{yi:.2f}" r="1.65" fill="{colors.get(cell_type, "#999999")}" opacity="0.72"/>')
    legend_x, legend_y = 760, 130
    for i, cell_type in enumerate(CELLTYPE_ORDER):
        y0 = legend_y + i * 26
        svg.append(f'<rect x="{legend_x}" y="{y0}" width="14" height="14" fill="{colors.get(cell_type, "#999999")}"/>')
        svg_text(svg, legend_x + 20, y0 + 12, cell_type, 11, "400", "#344054")
    svg_text(svg, 42, height - 30, "UMAP 仅用于结构复核，不作为机制证据。", 13, "700", "#334e68")
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    sc.settings.verbosity = 1
    gene_sets = load_a1_gene_sets()
    adata = read_gse196756_from_tar()
    adata.var["mt"] = adata.var["gene_symbol"].astype(str).str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    raw_obs = adata.obs.copy()
    keep = (
        (adata.obs["total_counts"] >= QC_MIN_COUNTS)
        & (adata.obs["n_genes_by_counts"] >= QC_MIN_FEATURES)
        & (adata.obs["pct_counts_mt"] <= QC_MAX_MITO_PCT)
    )
    adata = adata[keep].copy()
    qc = sample_qc_table(raw_obs, adata.obs.copy())
    print(f"qc_retained={adata.n_obs}/{raw_obs.shape[0]}", flush=True)

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=10000)
    adata.layers["cpm10k"] = adata.X.copy()
    sc.pp.log1p(adata)
    adata.layers["log1p_cpm10k"] = adata.X.copy()

    markers, detected_gene_sets = add_scores(adata, gene_sets)
    sc.pp.highly_variable_genes(adata, n_top_genes=min(2000, adata.n_vars), flavor="seurat")
    hvg = adata[:, adata.var["highly_variable"]].copy()
    sc.tl.pca(hvg, n_comps=30, svd_solver="arpack", random_state=20260626)
    sc.pp.neighbors(hvg, n_neighbors=15, n_pcs=30, random_state=20260626)
    sc.tl.leiden(
        hvg,
        resolution=0.6,
        key_added="leiden_0_6",
        random_state=20260626,
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )
    sc.tl.umap(hvg, min_dist=0.35, random_state=20260626)
    adata.obs["leiden_0_6"] = hvg.obs["leiden_0_6"].astype(str).to_numpy()
    adata.obsm["X_umap"] = hvg.obsm["X_umap"]
    adata.obs["umap_1"] = adata.obsm["X_umap"][:, 0]
    adata.obs["umap_2"] = adata.obsm["X_umap"][:, 1]
    print(f"clusters={adata.obs['leiden_0_6'].nunique()} hvg={int(adata.var['highly_variable'].sum())}", flush=True)

    clusters = annotate_clusters(adata)
    cell_counts = celltype_summary(adata)
    gs = gene_set_summary(adata, gene_sets)
    genes = gene_summary(adata, gene_sets)
    interp = interpretation_table(gs)

    qc.to_csv(RESULTS / "a1_gse196756_scrna_sample_qc.csv", index=False)
    markers.to_csv(RESULTS / "a1_gse196756_detected_marker_genes.csv", index=False)
    detected_gene_sets.to_csv(RESULTS / "a1_gse196756_detected_a1_genes.csv", index=False)
    clusters.to_csv(RESULTS / "a1_gse196756_scrna_cluster_annotation.csv", index=False)
    cell_counts.to_csv(RESULTS / "a1_gse196756_scrna_celltype_summary.csv", index=False)
    gs.to_csv(RESULTS / "a1_gse196756_a1_gene_set_by_cluster_celltype.csv", index=False)
    genes.to_csv(RESULTS / "a1_gse196756_a1_gene_by_cluster_celltype.csv", index=False)
    interp.to_csv(RESULTS / "a1_gse196756_scrna_interpretation.csv", index=False)
    draw_heatmap_figure(cell_counts, gs, gene_sets, FIGURES / "a1_gse196756_scrna_cluster_celltype_review.svg")
    draw_umap_figure(adata, FIGURES / "a1_gse196756_scrna_umap_overview.svg")

    print(
        "a1_gse196756_scanpy_review",
        f"cells={adata.n_obs}",
        "top_calls=" + ";".join(f"{row.gene_set_id}:{row.top_cluster_cell_type}" for row in interp.itertuples(index=False)),
    )


if __name__ == "__main__":
    main()
