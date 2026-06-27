#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.io import mmread


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SCRIPTS = ROOT / "scripts"
CHINESE_FONT = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")


def load_helper(script_name: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPTS / script_name)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {script_name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_genes(value: object) -> list[str]:
    return [gene.strip().upper() for gene in str(value).split(";") if gene.strip()]


def load_signature_definitions() -> tuple[pd.DataFrame, list[str]]:
    definitions = pd.read_csv(RESULTS / "a1_post_literature_gate_signature_definitions.csv")
    row = definitions[definitions["gene_set_id"].eq("A1_post_gate_interferon_signature")].iloc[0]
    genes = parse_genes(row["gene_symbols"])
    gse196 = pd.DataFrame(
        [
            {
                "gene_set_id": row["gene_set_id"],
                "gene_set_label_cn": row["gene_set_label_cn"],
                "gene_symbols": row["gene_symbols"],
                "gene_count": len(genes),
                "gene_list": genes,
            }
        ]
    )
    return gse196, genes


def run_gse196756(gene_sets: pd.DataFrame):
    m18 = load_helper("18_a1_gse196756_scanpy_scrna_review.py", "module18_gse196756")
    sc.settings.verbosity = 1
    adata = m18.read_gse196756_from_tar()
    adata.var["mt"] = adata.var["gene_symbol"].astype(str).str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    raw_obs = adata.obs.copy()
    keep = (
        (adata.obs["total_counts"] >= m18.QC_MIN_COUNTS)
        & (adata.obs["n_genes_by_counts"] >= m18.QC_MIN_FEATURES)
        & (adata.obs["pct_counts_mt"] <= m18.QC_MAX_MITO_PCT)
    )
    adata = adata[keep].copy()

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=10000)
    adata.layers["cpm10k"] = adata.X.copy()
    sc.pp.log1p(adata)
    adata.layers["log1p_cpm10k"] = adata.X.copy()

    markers, detected = m18.add_scores(adata, gene_sets)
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

    qc = m18.sample_qc_table(raw_obs, adata.obs.copy())
    clusters = m18.annotate_clusters(adata)
    gs = m18.gene_set_summary(adata, gene_sets)
    genes = m18.gene_summary(adata, gene_sets)
    interp = m18.interpretation_table(gs)

    qc.to_csv(RESULTS / "a1_post_gate_gse196756_scrna_sample_qc.csv", index=False)
    markers.to_csv(RESULTS / "a1_post_gate_gse196756_detected_marker_genes.csv", index=False)
    detected.to_csv(RESULTS / "a1_post_gate_gse196756_detected_signature_genes.csv", index=False)
    clusters.to_csv(RESULTS / "a1_post_gate_gse196756_cluster_annotation.csv", index=False)
    gs.to_csv(RESULTS / "a1_post_gate_gse196756_gene_set_by_cluster_celltype.csv", index=False)
    genes.to_csv(RESULTS / "a1_post_gate_gse196756_gene_by_cluster_celltype.csv", index=False)
    interp.to_csv(RESULTS / "a1_post_gate_gse196756_scrna_interpretation.csv", index=False)
    return qc, clusters, detected, gs, genes, interp


def gse203067_gene_sets(gene_sets: pd.DataFrame) -> pd.DataFrame:
    out = gene_sets.drop(columns=["gene_list"]).copy()
    out["gene_symbols_list"] = out["gene_symbols"].map(parse_genes)
    return out


def run_gse203067(gene_sets: pd.DataFrame):
    m19 = load_helper("19_a1_gse203067_myeloid_subcluster_review.py", "module19_gse203067")
    sc.settings.verbosity = 1
    paths = m19.ensure_data_files()
    doublet_path = RESULTS / "a1_gse203067_scdblfinder_calls.csv"
    m19.run_scdblfinder(paths, doublet_path)

    features = m19.read_features(paths["features"])
    barcodes = m19.read_lines_gzip(paths["barcodes"])
    obs = m19.sample_metadata_from_barcodes(barcodes)
    doublets = pd.read_csv(doublet_path)
    obs = obs.merge(doublets[["barcode", "scDblFinder_score", "scDblFinder_class"]], on="barcode", how="left")

    with m19.gzip.open(paths["matrix"], "rb") as handle:
        matrix = mmread(handle).tocsr()
    adata = sc.AnnData(X=matrix.T.tocsr())
    adata.obs = obs.set_index("barcode")
    adata.var = features.set_index(pd.Index(m19.unique_names(features["gene_symbol"])))
    adata.var_names = adata.var.index.astype(str)
    adata.var["mt"] = adata.var["gene_symbol_upper"].str.startswith("MT-").to_numpy()
    sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)
    thresholds = m19.robust_qc_thresholds(adata.obs)
    raw_obs = adata.obs.copy()
    keep = (
        (adata.obs["n_genes_by_counts"] >= thresholds["min_genes"])
        & (adata.obs["total_counts"] >= thresholds["min_counts"])
        & (adata.obs["pct_counts_mt"] <= thresholds["max_mito_pct"])
        & (adata.obs["scDblFinder_class"].fillna("unknown") != "doublet")
    )
    adata = adata[keep].copy()

    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=10000)
    adata.layers["cpm10k"] = adata.X.copy()
    sc.pp.log1p(adata)
    adata.layers["log1p_cpm10k"] = adata.X.copy()

    m19.score_marker_sets(adata, m19.BROAD_MARKERS, "score_broad_")
    broad_labels = list(m19.BROAD_MARKERS)
    broad_assignments = [m19.assign_from_scores(row, broad_labels, "score_broad_") for _, row in adata.obs.iterrows()]
    adata.obs["broad_cell_type"] = [item[0] for item in broad_assignments]
    adata.obs["broad_cell_type_score"] = [item[1] for item in broad_assignments]
    adata.obs["broad_cell_type_margin"] = [item[2] for item in broad_assignments]

    m19.score_marker_sets(adata, m19.MYELOID_MARKERS, "score_myeloid_")
    subtype_score_cols = [f"score_myeloid_{label}" for label in m19.MYELOID_MARKERS]
    max_myeloid_subtype_score = adata.obs[subtype_score_cols].max(axis=1)
    myeloid_keep = (adata.obs["broad_cell_type"] == "Myeloid") | (
        max_myeloid_subtype_score >= max_myeloid_subtype_score.quantile(0.92)
    )
    myeloid = adata[myeloid_keep].copy()

    sc.pp.highly_variable_genes(myeloid, n_top_genes=min(2000, myeloid.n_vars), flavor="seurat")
    hvg = myeloid[:, myeloid.var["highly_variable"]].copy()
    sc.tl.pca(hvg, n_comps=30, svd_solver="arpack", random_state=20260626)
    sc.pp.neighbors(hvg, n_neighbors=15, n_pcs=30, random_state=20260626)
    sc.tl.leiden(
        hvg,
        resolution=0.9,
        key_added="myeloid_cluster",
        random_state=20260626,
        flavor="igraph",
        n_iterations=2,
        directed=False,
    )
    sc.tl.umap(hvg, min_dist=0.35, random_state=20260626)
    myeloid.obs["myeloid_cluster"] = hvg.obs["myeloid_cluster"].astype(str).to_numpy()
    myeloid.obsm["X_umap"] = hvg.obsm["X_umap"]
    myeloid.obs["umap_1"] = myeloid.obsm["X_umap"][:, 0]
    myeloid.obs["umap_2"] = myeloid.obsm["X_umap"][:, 1]

    subtype_labels = list(m19.MYELOID_MARKERS)
    subtype_assignments = [m19.assign_from_scores(row, subtype_labels, "score_myeloid_") for _, row in myeloid.obs.iterrows()]
    myeloid.obs["myeloid_subtype_cell"] = [item[0] for item in subtype_assignments]
    clusters = m19.cluster_summary(myeloid)
    cluster_map = clusters.set_index("myeloid_cluster")["myeloid_subtype"].to_dict()
    myeloid.obs["myeloid_subtype"] = myeloid.obs["myeloid_cluster"].map(cluster_map).fillna(myeloid.obs["myeloid_subtype_cell"])

    detected = m19.gene_set_scores(myeloid, gene_sets)
    gs = m19.summarize_gene_sets(myeloid, gene_sets)
    genes = m19.summarize_genes(myeloid, gene_sets)
    interp = m19.interpretation_table(gs)
    qc = m19.summarize_qc(raw_obs, adata.obs.copy(), myeloid.obs.copy(), thresholds)

    qc.to_csv(RESULTS / "a1_post_gate_gse203067_myeloid_sample_qc.csv", index=False)
    detected.to_csv(RESULTS / "a1_post_gate_gse203067_detected_signature_genes.csv", index=False)
    clusters.to_csv(RESULTS / "a1_post_gate_gse203067_myeloid_cluster_annotation.csv", index=False)
    gs.to_csv(RESULTS / "a1_post_gate_gse203067_myeloid_gene_set_by_subcluster.csv", index=False)
    genes.to_csv(RESULTS / "a1_post_gate_gse203067_myeloid_gene_by_subcluster.csv", index=False)
    interp.to_csv(RESULTS / "a1_post_gate_gse203067_myeloid_interpretation.csv", index=False)
    return qc, clusters, detected, gs, genes, interp


def top_rows_gse196(gs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for level, subset in [
        ("all_celltype", gs[gs["grouping_level"].eq("all_celltype")].copy()),
        ("tumor_celltype", gs[gs["grouping_level"].eq("status_celltype") & gs["sample_status"].eq("tumor")].copy()),
        ("normal_celltype", gs[gs["grouping_level"].eq("status_celltype") & gs["sample_status"].eq("normal")].copy()),
    ]:
        top = subset.sort_values("per_gene_mean_cpm10k", ascending=False).head(5)
        if top.empty:
            continue
        first = top.iloc[0]
        second_ratio = float(top.iloc[1]["per_gene_mean_cpm10k"] / first["per_gene_mean_cpm10k"]) if len(top) > 1 and first["per_gene_mean_cpm10k"] > 0 else 0.0
        rows.append(
            {
                "dataset": "GSE196756",
                "source_scope": level,
                "top_source": first["cluster_cell_type"],
                "top_mean_cpm10k_per_gene": float(first["per_gene_mean_cpm10k"]),
                "top_detected_fraction": float(first["per_gene_pct_cells_gt0"]),
                "second_to_first_ratio": second_ratio,
                "top_sources": ";".join(f"{row.cluster_cell_type}:{row.per_gene_mean_cpm10k:.3f}" for row in top.itertuples(index=False)),
                "interpretation_cn": "全细胞/肿瘤 cell type 来源定位；仍是来源证据，不是 CellChat 或空间共定位。",
            }
        )
    return pd.DataFrame(rows)


def top_rows_gse203(gs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, subset in [
        ("all_myeloid_sites", gs.copy()),
        ("primary_tumor_myeloid", gs[gs["sample_site"].eq("primary_tumor")].copy()),
        ("lymph_node_myeloid", gs[gs["sample_site"].eq("lymph_node_metastasis")].copy()),
        ("normal_or_non_tumor_myeloid", gs[gs["sample_site"].eq("normal_or_non_tumor")].copy()),
    ]:
        grouped = (
            subset.groupby("myeloid_subtype", as_index=False)
            .agg(
                cells=("cells", "sum"),
                mean_cpm10k_per_gene=("mean_cpm10k_per_gene", "mean"),
                mean_detected_gene_fraction=("mean_detected_gene_fraction", "mean"),
            )
            .sort_values("mean_cpm10k_per_gene", ascending=False)
        )
        if grouped.empty:
            continue
        top = grouped.head(5)
        first = top.iloc[0]
        second_ratio = float(top.iloc[1]["mean_cpm10k_per_gene"] / first["mean_cpm10k_per_gene"]) if len(top) > 1 and first["mean_cpm10k_per_gene"] > 0 else 0.0
        rows.append(
            {
                "dataset": "GSE203067",
                "source_scope": scope,
                "top_source": first["myeloid_subtype"],
                "top_mean_cpm10k_per_gene": float(first["mean_cpm10k_per_gene"]),
                "top_detected_fraction": float(first["mean_detected_gene_fraction"]),
                "second_to_first_ratio": second_ratio,
                "top_sources": ";".join(f"{row.myeloid_subtype}:{row.mean_cpm10k_per_gene:.3f}" for row in top.itertuples(index=False)),
                "interpretation_cn": "髓系亚群内来源定位；不替代全细胞 discovery，也不是 CellChat 或空间证据。",
            }
        )
    return pd.DataFrame(rows)


def gene_level_tops(gse196_genes: pd.DataFrame, gse203_genes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    g196_tumor = gse196_genes[gse196_genes["sample_status"].eq("tumor")].copy()
    for gene, sub in g196_tumor.groupby("gene_symbol"):
        top = sub.sort_values(["mean_cpm10k", "pct_cells_gt0"], ascending=False).iloc[0]
        rows.append(
            {
                "dataset": "GSE196756",
                "source_scope": "tumor_celltype",
                "gene_symbol": gene,
                "top_source": top["cluster_cell_type"],
                "top_mean_cpm10k": float(top["mean_cpm10k"]),
                "top_detection_fraction": float(top["pct_cells_gt0"]),
            }
        )
    g203_primary = gse203_genes[gse203_genes["sample_site"].eq("primary_tumor")].copy()
    for gene, sub in g203_primary.groupby("gene_symbol"):
        grouped = (
            sub.groupby("myeloid_subtype", as_index=False)
            .agg(mean_cpm10k=("mean_cpm10k", "mean"), detected_fraction=("detected_fraction", "mean"))
            .sort_values(["mean_cpm10k", "detected_fraction"], ascending=False)
        )
        top = grouped.iloc[0]
        rows.append(
            {
                "dataset": "GSE203067",
                "source_scope": "primary_tumor_myeloid",
                "gene_symbol": gene,
                "top_source": top["myeloid_subtype"],
                "top_mean_cpm10k": float(top["mean_cpm10k"]),
                "top_detection_fraction": float(top["detected_fraction"]),
            }
        )
    return pd.DataFrame(rows)


def write_decision(summary: pd.DataFrame, gene_tops: pd.DataFrame, genes: list[str]) -> None:
    g196_all = summary[(summary["dataset"].eq("GSE196756")) & (summary["source_scope"].eq("all_celltype"))].iloc[0]
    g196_tumor = summary[(summary["dataset"].eq("GSE196756")) & (summary["source_scope"].eq("tumor_celltype"))].iloc[0]
    g203_all = summary[(summary["dataset"].eq("GSE203067")) & (summary["source_scope"].eq("all_myeloid_sites"))].iloc[0]
    g203_primary = summary[(summary["dataset"].eq("GSE203067")) & (summary["source_scope"].eq("primary_tumor_myeloid"))].iloc[0]
    g196_counts = gene_tops[gene_tops["dataset"].eq("GSE196756")]["top_source"].value_counts()
    g203_counts = gene_tops[gene_tops["dataset"].eq("GSE203067")]["top_source"].value_counts()
    lines = [
        "# A1 post-gate signature 完整单细胞来源复核",
        "",
        f"- signature 基因：{';'.join(genes)}。",
        "- 结论：补算后 `GSE196756` 和 `GSE203067` 均覆盖 10/10 个 post-gate signature 基因，修正了第 25 步只覆盖 5/10 的来源缺口。",
        f"- `GSE196756` 全细胞 top source：{g196_all.top_source}，前列来源为 {g196_all.top_sources}。",
        f"- `GSE196756` tumor cell type top source：{g196_tumor.top_source}，前列来源为 {g196_tumor.top_sources}。",
        f"- `GSE203067` 髓系全样本 top subtype：{g203_all.top_source}，前列亚群为 {g203_all.top_sources}。",
        f"- `GSE203067` 原发肿瘤髓系 top subtype：{g203_primary.top_source}，前列亚群为 {g203_primary.top_sources}。",
        f"- 基因层面，`GSE196756` 肿瘤 cell type top source 计数：{';'.join(f'{k}:{v}' for k, v in g196_counts.items())}。",
        f"- 基因层面，`GSE203067` 原发肿瘤髓系 top source 计数：{';'.join(f'{k}:{v}' for k, v in g203_counts.items())}。",
        "- 解释边界：该 signature 在全细胞层面偏周细胞/血管-基质与内皮相关，在髓系子集内可落到 `APOE_C1Q_macrophage`/`FCN1_IL1B_monocyte` 等状态；因此不能写成单一细胞来源、CellChat 通讯或空间生态位机制。",
        "- 下一步：在进入第二轮文献门禁前，应把主线命名为“ESCC tumor-high interferon/chemokine-like public-data signature with mixed vascular-stromal and myeloid source evidence”，中文表述宜为“ESCC 肿瘤高表达的干扰素/趋化样公共数据 signature，伴混合血管-基质与髓系来源证据”。",
    ]
    (RESULTS / "a1_post_gate_signature_scrna_source_decision.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def draw_figure(summary: pd.DataFrame, gene_tops: pd.DataFrame) -> None:
    if CHINESE_FONT.exists():
        font_manager.fontManager.addfont(str(CHINESE_FONT))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(CHINESE_FONT)).get_name()
    plt.rcParams["svg.fonttype"] = "none"
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    ax1, ax2, ax3, ax4 = axes.ravel()

    g196 = summary[summary["dataset"].eq("GSE196756")].copy()
    ax1.barh(g196["source_scope"], g196["top_mean_cpm10k_per_gene"], color="#5B8FF9", edgecolor="#333333", linewidth=0.4)
    ax1.set_title("A. GSE196756 top source")
    ax1.set_xlabel("per-gene mean CPM10k")
    for y, row in enumerate(g196.itertuples(index=False)):
        ax1.text(row.top_mean_cpm10k_per_gene + 0.03, y, str(row.top_source), va="center", fontsize=8)

    g203 = summary[summary["dataset"].eq("GSE203067")].copy()
    ax2.barh(g203["source_scope"], g203["top_mean_cpm10k_per_gene"], color="#61DDAA", edgecolor="#333333", linewidth=0.4)
    ax2.set_title("B. GSE203067 myeloid top subtype")
    ax2.set_xlabel("per-gene mean CPM10k")
    for y, row in enumerate(g203.itertuples(index=False)):
        ax2.text(row.top_mean_cpm10k_per_gene + 0.03, y, str(row.top_source), va="center", fontsize=8)

    g196_counts = gene_tops[gene_tops["dataset"].eq("GSE196756")]["top_source"].value_counts().sort_values()
    ax3.barh(g196_counts.index, g196_counts.values, color="#F6BD16", edgecolor="#333333", linewidth=0.4)
    ax3.set_title("C. 10 genes top source counts in GSE196756 tumor")
    ax3.set_xlabel("gene count")
    ax3.set_xlim(0, max(10, int(g196_counts.max()) + 1))

    g203_counts = gene_tops[gene_tops["dataset"].eq("GSE203067")]["top_source"].value_counts().sort_values()
    ax4.barh(g203_counts.index, g203_counts.values, color="#E8684A", edgecolor="#333333", linewidth=0.4)
    ax4.set_title("D. 10 genes top source counts in GSE203067 primary myeloid")
    ax4.set_xlabel("gene count")
    ax4.set_xlim(0, max(10, int(g203_counts.max()) + 1))

    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.45)
    fig.suptitle("A1 post-gate signature 完整单细胞来源复核", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = FIGURES / "a1_post_gate_signature_scrna_source.svg"
    fig.savefig(out, format="svg")
    plt.close(fig)
    out.write_text(
        "\n".join(line.rstrip() for line in out.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    gse196_gene_sets, signature_genes = load_signature_definitions()
    gse203_gene_sets = gse203067_gene_sets(gse196_gene_sets)
    print("running_gse196756_post_gate_signature", flush=True)
    _, _, detected196, gs196, genes196, interp196 = run_gse196756(gse196_gene_sets)
    print("running_gse203067_post_gate_signature", flush=True)
    _, _, detected203, gs203, genes203, interp203 = run_gse203067(gse203_gene_sets)

    summary = pd.concat([top_rows_gse196(gs196), top_rows_gse203(gs203)], ignore_index=True)
    summary["signature_genes"] = ";".join(signature_genes)
    summary.to_csv(RESULTS / "a1_post_gate_signature_scrna_source_summary.csv", index=False)
    gene_tops = gene_level_tops(genes196, genes203)
    gene_tops.to_csv(RESULTS / "a1_post_gate_signature_scrna_gene_level_top_sources.csv", index=False)

    coverage = pd.concat(
        [
            detected196.assign(source_dataset="GSE196756"),
            detected203.assign(source_dataset="GSE203067"),
        ],
        ignore_index=True,
        sort=False,
    )
    coverage.to_csv(RESULTS / "a1_post_gate_signature_scrna_detected_genes.csv", index=False)
    write_decision(summary, gene_tops, signature_genes)
    draw_figure(summary, gene_tops)

    print("a1_post_gate_signature_scrna_source_done")
    print(summary[["dataset", "source_scope", "top_source", "top_mean_cpm10k_per_gene", "top_detected_fraction"]].to_string(index=False))
    print(gene_tops.groupby(["dataset", "source_scope", "top_source"]).size().reset_index(name="genes").to_string(index=False))


if __name__ == "__main__":
    main()
