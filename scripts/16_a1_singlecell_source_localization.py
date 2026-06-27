#!/usr/bin/env python3
from __future__ import annotations

import gzip
import html
import io
import math
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
GSE160269_SUPPL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE160nnn/GSE160269/suppl"
MATRIX_FILES = [
    ("FRC", "GSE160269_UMI_matrix_FRC.txt.gz"),
    ("Pericytes", "GSE160269_UMI_matrix_Pericytes.txt.gz"),
    ("Endothelial", "GSE160269_UMI_matrix_Endothelial.txt.gz"),
    ("Bcell", "GSE160269_UMI_matrix_Bcell.txt.gz"),
    ("Myeloid", "GSE160269_UMI_matrix_Myeloid.txt.gz"),
    ("Fibroblast", "GSE160269_UMI_matrix_Fibroblast.txt.gz"),
    ("Tcell", "GSE160269_UMI_matrix_Tcell.txt.gz"),
    ("Epithelia", "GSE160269_UMI_matrix_Epithelia.txt.gz"),
]
CELL_TYPE_ORDER = ["Epithelia", "Myeloid", "Tcell", "Bcell", "Fibroblast", "FRC", "Pericytes", "Endothelial"]


def parse_sample_status(cell_id: str) -> tuple[str, str]:
    sample = cell_id.split("-")[0]
    if sample.endswith("T"):
        return sample, "tumor"
    if sample.endswith("N"):
        return sample, "normal"
    return sample, "unknown"


def load_gene_sets() -> pd.DataFrame:
    gene_sets = pd.read_csv(RESULTS / "a1_ml_gene_sets.csv")
    keep = [
        "A1_balanced_16",
        "A1_chemokine_inflammation_top",
        "A1_interferon_antiviral_top",
        "A1_matrix_remodeling_top",
        "A1_growth_stress_response_top",
    ]
    gene_sets = gene_sets[gene_sets["gene_set_id"].isin(keep)].copy()
    gene_sets["gene_list"] = gene_sets["gene_symbols"].astype(str).str.upper().str.split(";")
    return gene_sets


def summarize(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            "mean_cpm10k": math.nan,
            "median_cpm10k": math.nan,
            "pct_cells_gt0": math.nan,
            "pct_cells_gt1_cpm10k": math.nan,
        }
    return {
        "mean_cpm10k": float(np.mean(values)),
        "median_cpm10k": float(np.median(values)),
        "pct_cells_gt0": float(np.mean(values > 0)),
        "pct_cells_gt1_cpm10k": float(np.mean(values > 1)),
    }


def stream_cell_type(cell_type: str, filename: str, gene_sets: pd.DataFrame) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], dict[str, object]]:
    url = f"{GSE160269_SUPPL}/{filename}"
    gene_set_members = {row.gene_set_id: set(row.gene_list) for row in gene_sets.itertuples(index=False)}
    all_target_genes = sorted(set().union(*gene_set_members.values()))
    gene_to_sets: dict[str, list[str]] = defaultdict(list)
    for gene_set_id, genes in gene_set_members.items():
        for gene in genes:
            gene_to_sets[gene].append(gene_set_id)

    with urllib.request.urlopen(url, timeout=180) as response:
        with gzip.GzipFile(fileobj=response) as gz:
            text_stream = io.TextIOWrapper(gz, encoding="utf-8", errors="replace")
            header = text_stream.readline().strip().split()
            cells = header
            sample_status = [parse_sample_status(cell) for cell in cells]
            samples = [item[0] for item in sample_status]
            statuses = [item[1] for item in sample_status]
            n_cells = len(cells)
            total_counts = np.zeros(n_cells, dtype=np.float64)
            gene_set_counts = {gene_set_id: np.zeros(n_cells, dtype=np.float64) for gene_set_id in gene_set_members}
            gene_counts = {gene: np.zeros(n_cells, dtype=np.float64) for gene in all_target_genes}
            present_genes: set[str] = set()
            genes_seen = 0

            for line in text_stream:
                line = line.strip()
                if not line:
                    continue
                genes_seen += 1
                gene, _, rest = line.partition(" ")
                gene = gene.upper()
                values = np.fromstring(rest, sep=" ", dtype=np.float64)
                if values.size != n_cells:
                    continue
                total_counts += values
                if gene not in gene_to_sets:
                    continue
                present_genes.add(gene)
                gene_counts[gene] = values
                for gene_set_id in gene_to_sets[gene]:
                    gene_set_counts[gene_set_id] += values

    total_counts = np.where(total_counts > 0, total_counts, np.nan)
    cell_meta = pd.DataFrame({"cell": cells, "sample": samples, "sample_status": statuses})
    gene_set_rows: list[dict[str, object]] = []
    status_rows: list[dict[str, object]] = []
    gene_rows: list[dict[str, object]] = []

    for row in gene_sets.itertuples(index=False):
        genes = list(row.gene_list)
        detected = sorted(set(genes) & present_genes)
        score = np.nan_to_num(gene_set_counts[row.gene_set_id] / total_counts * 10000.0)
        per_gene_score = score / max(1, len(detected))
        base = {
            "dataset": "GSE160269",
            "cell_type": cell_type,
            "gene_set_id": row.gene_set_id,
            "gene_set_label_cn": row.gene_set_label_cn,
            "requested_gene_count": len(genes),
            "detected_gene_count": len(detected),
            "detected_genes": ";".join(detected),
            "missing_genes": ";".join([gene for gene in genes if gene not in present_genes]),
            "cells": n_cells,
            "samples": len(set(samples)),
            "tumor_cells": int(sum(status == "tumor" for status in statuses)),
            "normal_cells": int(sum(status == "normal" for status in statuses)),
            "source_url": url,
        }
        base.update({f"set_{key}": value for key, value in summarize(score).items()})
        base.update({f"per_gene_{key}": value for key, value in summarize(per_gene_score).items()})
        gene_set_rows.append(base)

        scored_meta = cell_meta.copy()
        scored_meta["score"] = score
        scored_meta["per_gene_score"] = per_gene_score
        for status, sub in scored_meta.groupby("sample_status"):
            status_base = {
                "dataset": "GSE160269",
                "cell_type": cell_type,
                "gene_set_id": row.gene_set_id,
                "sample_status": status,
                "cells": int(sub.shape[0]),
                "samples": int(sub["sample"].nunique()),
            }
            status_base.update({f"set_{key}": value for key, value in summarize(sub["score"].to_numpy()).items()})
            status_base.update({f"per_gene_{key}": value for key, value in summarize(sub["per_gene_score"].to_numpy()).items()})
            status_rows.append(status_base)

    for gene in all_target_genes:
        score = np.nan_to_num(gene_counts[gene] / total_counts * 10000.0)
        gene_base = {
            "dataset": "GSE160269",
            "cell_type": cell_type,
            "gene_symbol": gene,
            "gene_detected": gene in present_genes,
            "cells": n_cells,
            "samples": len(set(samples)),
        }
        gene_base.update(summarize(score))
        gene_rows.append(gene_base)

    inventory = {
        "dataset": "GSE160269",
        "cell_type": cell_type,
        "matrix_file": filename,
        "source_url": url,
        "cells": n_cells,
        "samples": len(set(samples)),
        "tumor_cells": int(sum(status == "tumor" for status in statuses)),
        "normal_cells": int(sum(status == "normal" for status in statuses)),
        "genes_seen": genes_seen,
        "target_genes_detected": len(present_genes),
        "target_genes_total": len(all_target_genes),
    }
    return gene_set_rows, status_rows, gene_rows, inventory


def add_relative_ranks(summary: pd.DataFrame) -> pd.DataFrame:
    out = []
    for gene_set_id, sub in summary.groupby("gene_set_id"):
        sub = sub.copy()
        max_score = sub["per_gene_mean_cpm10k"].max()
        sub["relative_to_gene_set_max"] = sub["per_gene_mean_cpm10k"] / max_score if max_score > 0 else 0.0
        sub = sub.sort_values("per_gene_mean_cpm10k", ascending=False)
        sub["rank_within_gene_set"] = range(1, sub.shape[0] + 1)
        out.append(sub)
    return pd.concat(out, ignore_index=True)


def add_gene_relative_ranks(gene_summary: pd.DataFrame) -> pd.DataFrame:
    out = []
    for gene, sub in gene_summary.groupby("gene_symbol"):
        sub = sub.copy()
        max_score = sub["mean_cpm10k"].max()
        sub["relative_to_gene_max"] = sub["mean_cpm10k"] / max_score if max_score > 0 else 0.0
        sub = sub.sort_values("mean_cpm10k", ascending=False)
        sub["rank_within_gene"] = range(1, sub.shape[0] + 1)
        out.append(sub)
    return pd.concat(out, ignore_index=True)


def summarize_interpretation(ranked: pd.DataFrame, status_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for gene_set_id, sub in ranked.groupby("gene_set_id"):
        sub = sub.sort_values("rank_within_gene_set")
        top = sub.head(3)
        top_cell_type = str(top.iloc[0]["cell_type"])
        top_status = status_summary[
            (status_summary["gene_set_id"] == gene_set_id)
            & (status_summary["cell_type"] == top_cell_type)
            & (status_summary["sample_status"].isin(["normal", "tumor"]))
        ].pivot_table(index="gene_set_id", columns="sample_status", values="per_gene_mean_cpm10k", aggfunc="first")
        normal = float(top_status["normal"].iloc[0]) if "normal" in top_status.columns and not top_status.empty else math.nan
        tumor = float(top_status["tumor"].iloc[0]) if "tumor" in top_status.columns and not top_status.empty else math.nan
        if top_cell_type in {"Myeloid", "Tcell", "Bcell"}:
            source_call = "免疫细胞优先"
        elif top_cell_type in {"Fibroblast", "FRC", "Pericytes"}:
            source_call = "基质/间质细胞优先"
        elif top_cell_type == "Epithelia":
            source_call = "上皮细胞优先"
        elif top_cell_type == "Endothelial":
            source_call = "内皮细胞优先"
        else:
            source_call = "混合/不确定"
        if len(top) > 1 and float(top.iloc[1]["relative_to_gene_set_max"]) >= 0.75:
            source_call = source_call + "；前两类接近，需按混合来源解释"
        rows.append(
            {
                "gene_set_id": gene_set_id,
                "gene_set_label_cn": sub.iloc[0]["gene_set_label_cn"],
                "top_cell_types": ";".join(
                    f"{row.cell_type}:{row.per_gene_mean_cpm10k:.4f}:{row.relative_to_gene_set_max:.3f}"
                    for row in top.itertuples(index=False)
                ),
                "top_cell_type": top_cell_type,
                "top_cell_type_source_call": source_call,
                "top_cell_type_tumor_minus_normal_per_gene_cpm10k": tumor - normal if not math.isnan(tumor) and not math.isnan(normal) else math.nan,
                "interpretation_boundary": "GSE160269 broad cell-type matrices support source localization, not full scRNA reclustering, ligand-receptor inference, or causal mechanism.",
            }
        )
    return pd.DataFrame(rows)


def svg_text(svg: list[str], x: float, y: float, value: object, size: int = 12, weight: str = "400", fill: str = "#1f2933", anchor: str = "start") -> None:
    svg.append(
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{html.escape(str(value))}</text>'
    )


def score_color(value: float) -> str:
    value = max(0.0, min(1.0, float(value)))
    low = (246, 248, 250)
    high = (42, 111, 117)
    rgb = [round(low[i] + (high[i] - low[i]) * value) for i in range(3)]
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"


def draw_gene_set_heatmap(ranked: pd.DataFrame, path: Path) -> None:
    gene_sets = [
        "A1_balanced_16",
        "A1_chemokine_inflammation_top",
        "A1_interferon_antiviral_top",
        "A1_matrix_remodeling_top",
        "A1_growth_stress_response_top",
    ]
    labels = ranked.drop_duplicates("gene_set_id").set_index("gene_set_id")["gene_set_label_cn"].to_dict()
    width, height = 1320, 620
    left, top = 236, 112
    cell_w, cell_h = 126, 58
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:"Songti SC","SimSun","Times New Roman",serif;}</style>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    svg_text(svg, 42, 44, "A1 单细胞 broad cell type 来源定位", 24, "700")
    svg_text(svg, 42, 74, "颜色为每基因平均 CPM10k 在同一基因集内的相对强度；数值为 per-gene mean CPM10k。", 13, "400", "#52606d")
    for j, cell_type in enumerate(CELL_TYPE_ORDER):
        x = left + j * cell_w + cell_w / 2
        svg_text(svg, x, top - 18, cell_type, 12, "700", "#344054", "middle")
    for i, gene_set_id in enumerate(gene_sets):
        y = top + i * cell_h
        svg_text(svg, left - 12, y + 34, labels.get(gene_set_id, gene_set_id), 12, "700", "#1f2933", "end")
        for j, cell_type in enumerate(CELL_TYPE_ORDER):
            hit = ranked[(ranked["gene_set_id"] == gene_set_id) & (ranked["cell_type"] == cell_type)]
            rel = float(hit["relative_to_gene_set_max"].iloc[0]) if not hit.empty else 0.0
            value = float(hit["per_gene_mean_cpm10k"].iloc[0]) if not hit.empty else 0.0
            x = left + j * cell_w
            svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" fill="{score_color(rel)}" stroke="#ffffff"/>')
            svg_text(svg, x + cell_w / 2, y + 35, f"{value:.2f}", 11, "700", "#ffffff" if rel > 0.65 else "#1f2933", "middle")
    svg_text(svg, 42, height - 52, "边界：本图使用已发布 broad cell-type UMI 矩阵，不做重新聚类或亚群命名。", 13, "700", "#334e68")
    svg_text(svg, 42, height - 28, "下一步需在来源清晰且数据承载充分后，再进入通讯或空间解释层。", 13, "400", "#52606d")
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def draw_key_gene_heatmap(gene_summary: pd.DataFrame, path: Path) -> None:
    key_genes = ["CXCL1", "TNFAIP6", "PLA2G7", "APOE", "MFHAS1", "IFI6", "ISG15", "IFIT1", "MMP9", "FN1", "COL1A2", "INHBA"]
    width, height = 1320, 780
    left, top = 148, 112
    cell_w, cell_h = 126, 42
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:"Songti SC","SimSun","Times New Roman",serif;}</style>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    svg_text(svg, 42, 44, "A1 关键基因单细胞来源定位", 24, "700")
    svg_text(svg, 42, 74, "颜色为每个基因在各 broad cell type 中的相对 CPM10k；数值为 mean CPM10k。", 13, "400", "#52606d")
    for j, cell_type in enumerate(CELL_TYPE_ORDER):
        x = left + j * cell_w + cell_w / 2
        svg_text(svg, x, top - 18, cell_type, 12, "700", "#344054", "middle")
    for i, gene in enumerate(key_genes):
        y = top + i * cell_h
        svg_text(svg, left - 12, y + 26, gene, 12, "700", "#1f2933", "end")
        for j, cell_type in enumerate(CELL_TYPE_ORDER):
            hit = gene_summary[(gene_summary["gene_symbol"] == gene) & (gene_summary["cell_type"] == cell_type)]
            rel = float(hit["relative_to_gene_max"].iloc[0]) if not hit.empty else 0.0
            value = float(hit["mean_cpm10k"].iloc[0]) if not hit.empty else 0.0
            x = left + j * cell_w
            svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_w:.1f}" height="{cell_h:.1f}" fill="{score_color(rel)}" stroke="#ffffff"/>')
            svg_text(svg, x + cell_w / 2, y + 26, f"{value:.2f}", 10, "700", "#ffffff" if rel > 0.65 else "#1f2933", "middle")
    svg_text(svg, 42, height - 40, "注意：APOE/PLA2G7/MFHAS1 等趋化炎症相关信号若富集于髓系，应优先解释为来源线索而非肿瘤细胞内在机制。", 13, "700", "#334e68")
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    gene_sets = load_gene_sets()
    gene_set_rows: list[dict[str, object]] = []
    status_rows: list[dict[str, object]] = []
    gene_rows: list[dict[str, object]] = []
    inventory_rows: list[dict[str, object]] = []
    for cell_type, filename in MATRIX_FILES:
        rows, status, genes, inventory = stream_cell_type(cell_type, filename, gene_sets)
        gene_set_rows.extend(rows)
        status_rows.extend(status)
        gene_rows.extend(genes)
        inventory_rows.append(inventory)
        print(f"processed={cell_type} cells={inventory['cells']} target_genes_detected={inventory['target_genes_detected']}", flush=True)

    summary = add_relative_ranks(pd.DataFrame(gene_set_rows))
    status_summary = pd.DataFrame(status_rows)
    gene_summary = add_gene_relative_ranks(pd.DataFrame(gene_rows))
    interpretation = summarize_interpretation(summary, status_summary)
    inventory = pd.DataFrame(inventory_rows)

    inventory.to_csv(RESULTS / "a1_singlecell_gse160269_inventory.csv", index=False)
    summary.to_csv(RESULTS / "a1_singlecell_gene_set_localization_summary.csv", index=False)
    status_summary.to_csv(RESULTS / "a1_singlecell_gene_set_by_sample_status.csv", index=False)
    gene_summary.to_csv(RESULTS / "a1_singlecell_gene_localization_summary.csv", index=False)
    interpretation.to_csv(RESULTS / "a1_singlecell_source_interpretation.csv", index=False)
    draw_gene_set_heatmap(summary, FIGURES / "a1_singlecell_gene_set_localization.svg")
    draw_key_gene_heatmap(gene_summary, FIGURES / "a1_singlecell_key_gene_localization.svg")

    print(
        "a1_singlecell_source_localization",
        "top_calls=" + ";".join(f"{row.gene_set_id}:{row.top_cell_type}" for row in interpretation.itertuples(index=False)),
    )


if __name__ == "__main__":
    main()
