#!/usr/bin/env python3
from __future__ import annotations

import html
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


@dataclass(frozen=True)
class Cohort:
    cohort_id: str
    cohort_label_cn: str
    expression_file: str
    metadata_file: str
    metadata_filter: str | None = None
    role: str = "primary"


COHORTS = [
    Cohort("discovery", "发现集", "discovery_gene_expression_batch_adjusted.csv", "discovery_sample_metadata.csv"),
    Cohort(
        "GSE23400_GPL96",
        "验证集 GSE23400-GPL96",
        "validation_gene_expression_GSE23400_GPL96.csv",
        "validation_sample_metadata.csv",
        "matrix_id == 'GSE23400-GPL96'",
    ),
    Cohort(
        "GSE75241",
        "验证集 GSE75241",
        "validation_gene_expression_GSE75241.csv",
        "validation_sample_metadata.csv",
        "matrix_id == 'GSE75241'",
    ),
    Cohort(
        "GSE23400_GPL97",
        "补充验证 GSE23400-GPL97",
        "validation_gene_expression_GSE23400_GPL97.csv",
        "validation_sample_metadata.csv",
        "matrix_id == 'GSE23400-GPL97'",
        "supplement",
    ),
]

PRIMARY_COHORTS = {"discovery", "GSE23400_GPL96", "GSE75241"}


IMMUNE_SIGNATURES = [
    (
        "APOE_C1Q_macrophage",
        "APOE/C1Q 巨噬细胞",
        "myeloid_macrophage",
        ["APOE", "C1QA", "C1QB", "C1QC", "MSR1", "MRC1", "CD163", "VSIG4"],
    ),
    (
        "SPP1_TREM2_macrophage",
        "SPP1/TREM2 巨噬细胞",
        "myeloid_macrophage",
        ["SPP1", "TREM2", "GPNMB", "LGALS3", "FABP5", "MMP9"],
    ),
    (
        "FCN1_IL1B_monocyte",
        "FCN1/IL1B 单核细胞",
        "myeloid_monocyte",
        ["FCN1", "IL1B", "VCAN", "S100A8", "S100A9", "S100A12", "LYZ", "LST1"],
    ),
    (
        "FCGR3A_monocyte",
        "FCGR3A 单核细胞",
        "myeloid_monocyte",
        ["FCGR3A", "MS4A7", "LST1", "CST3", "LILRB2"],
    ),
    (
        "LAMP3_migratory_DC",
        "LAMP3 迁移型 DC",
        "myeloid_dc",
        ["LAMP3", "CCR7", "CCL19", "CCL22", "FSCN1", "BIRC3"],
    ),
    (
        "cDC2_CD1C",
        "CD1C cDC2",
        "myeloid_dc",
        ["CD1C", "FCER1A", "CLEC10A", "CD1E", "CD1A"],
    ),
    (
        "cDC1_CLEC9A",
        "CLEC9A cDC1",
        "myeloid_dc",
        ["CLEC9A", "XCR1", "BATF3", "CADM1"],
    ),
    (
        "pDC_LILRA4",
        "LILRA4 pDC",
        "myeloid_dc",
        ["LILRA4", "CLEC4C", "IL3RA", "IRF7", "GZMB"],
    ),
    ("Mast_TPSAB1", "TPSAB1 肥大细胞", "granulocyte", ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2"]),
    ("Neutrophil_S100A", "S100A 中性粒细胞", "granulocyte", ["S100A8", "S100A9", "FCGR3B", "CSF3R", "CXCR2"]),
    ("T_NK", "T/NK 细胞", "lymphoid", ["CD3D", "CD3E", "TRAC", "NKG7", "GNLY", "GZMB"]),
    ("B_Plasma", "B/浆细胞", "lymphoid", ["MS4A1", "CD79A", "CD79B", "MZB1", "JCHAIN", "IGHG1"]),
    ("Stromal_fibroblast", "基质/成纤维细胞", "nonimmune_context", ["COL1A1", "COL1A2", "DCN", "LUM", "THY1", "ACTA2"]),
    ("Endothelial", "内皮细胞", "nonimmune_context", ["PECAM1", "VWF", "KDR", "RAMP2", "ENG"]),
]


def bh_fdr(p_values: list[float]) -> list[float]:
    p = np.asarray([1.0 if pd.isna(value) else float(value) for value in p_values], dtype=float)
    n = len(p)
    if n == 0:
        return []
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.empty(n, dtype=float)
    running = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        running = min(running, ranked[i] * n / rank)
        adjusted[order[i]] = min(running, 1.0)
    return adjusted.tolist()


def read_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "gene_symbol" not in df.columns:
        raise ValueError(f"gene_symbol column not found in {path}")
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.upper()
    value_cols = [col for col in df.columns if col != "gene_symbol"]
    df[value_cols] = df[value_cols].apply(pd.to_numeric, errors="coerce")
    matrix = df.groupby("gene_symbol", sort=False)[value_cols].mean()
    return matrix.dropna(how="all")


def read_metadata(cohort: Cohort, expression_columns: list[str]) -> pd.DataFrame:
    metadata = pd.read_csv(RESULTS / cohort.metadata_file)
    if cohort.metadata_filter:
        metadata = metadata.query(cohort.metadata_filter).copy()
    metadata = metadata[metadata["group"].isin(["normal", "tumor"])].copy()
    metadata = metadata[metadata["sample_accession"].isin(expression_columns)].copy()
    metadata = metadata.drop_duplicates("sample_accession", keep="first")
    order = [sample for sample in expression_columns if sample in set(metadata["sample_accession"])]
    metadata = metadata.set_index("sample_accession").loc[order].reset_index()
    metadata["binary_group"] = metadata["group"].map({"normal": 0, "tumor": 1}).astype(int)
    metadata["cohort_id"] = cohort.cohort_id
    metadata["cohort_label_cn"] = cohort.cohort_label_cn
    metadata["cohort_role"] = cohort.role
    return metadata


def zscore_rows(matrix: pd.DataFrame) -> pd.DataFrame:
    means = matrix.mean(axis=1)
    sds = matrix.std(axis=1, ddof=0).replace(0, np.nan)
    return matrix.sub(means, axis=0).div(sds, axis=0).fillna(0.0)


def parse_genes(value: str) -> list[str]:
    return [gene.strip().upper() for gene in str(value).split(";") if gene.strip()]


def load_a1_gene_sets() -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "a1_ml_gene_sets.csv")
    df["signature_class"] = "A1_gene_set"
    df["signature_source"] = "A1 PPI/机器学习候选基因集"
    df = df.rename(columns={"gene_set_id": "signature_id", "gene_set_label_cn": "signature_label_cn"})
    return df[["signature_id", "signature_label_cn", "signature_class", "signature_source", "gene_symbols", "gene_count", "set_role"]]


def build_signature_definitions() -> pd.DataFrame:
    a1 = load_a1_gene_sets()
    immune_rows = []
    for signature_id, label_cn, signature_class, genes in IMMUNE_SIGNATURES:
        immune_rows.append(
            {
                "signature_id": signature_id,
                "signature_label_cn": label_cn,
                "signature_class": signature_class,
                "signature_source": "GSE203067 髓系复核与常用 marker signature",
                "gene_symbols": ";".join(genes),
                "gene_count": len(genes),
                "set_role": "bulk 组成层桥接；不是 CIBERSORT 绝对比例",
            }
        )
    immune = pd.DataFrame(immune_rows)
    return pd.concat([a1, immune], ignore_index=True)


def score_signatures(
    z_matrix: pd.DataFrame,
    metadata: pd.DataFrame,
    definitions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    score_rows: list[dict[str, object]] = []
    coverage_rows: list[dict[str, object]] = []
    sample_ids = metadata["sample_accession"].tolist()

    for sig in definitions.itertuples(index=False):
        requested = parse_genes(sig.gene_symbols)
        available = [gene for gene in requested if gene in z_matrix.index]
        missing = [gene for gene in requested if gene not in z_matrix.index]
        coverage_rows.append(
            {
                "cohort_id": metadata["cohort_id"].iat[0],
                "cohort_label_cn": metadata["cohort_label_cn"].iat[0],
                "signature_id": sig.signature_id,
                "signature_label_cn": sig.signature_label_cn,
                "signature_class": sig.signature_class,
                "requested_gene_count": len(requested),
                "detected_gene_count": len(available),
                "detected_genes": ";".join(available),
                "missing_genes": ";".join(missing),
            }
        )
        if available:
            scores = z_matrix.loc[available, sample_ids].mean(axis=0)
        else:
            scores = pd.Series(np.nan, index=sample_ids)
        for sample in sample_ids:
            meta_row = metadata.loc[metadata["sample_accession"].eq(sample)].iloc[0]
            score_rows.append(
                {
                    "cohort_id": meta_row["cohort_id"],
                    "cohort_label_cn": meta_row["cohort_label_cn"],
                    "cohort_role": meta_row["cohort_role"],
                    "sample_accession": sample,
                    "group": meta_row["group"],
                    "signature_id": sig.signature_id,
                    "signature_label_cn": sig.signature_label_cn,
                    "signature_class": sig.signature_class,
                    "score_z_mean": float(scores.loc[sample]) if pd.notna(scores.loc[sample]) else np.nan,
                    "detected_gene_count": len(available),
                }
            )
    return pd.DataFrame(score_rows), pd.DataFrame(coverage_rows)


def group_statistics(sample_scores: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (cohort_id, signature_id), sub in sample_scores.groupby(["cohort_id", "signature_id"], sort=False):
        normal = sub.loc[sub["group"].eq("normal"), "score_z_mean"].dropna().to_numpy(dtype=float)
        tumor = sub.loc[sub["group"].eq("tumor"), "score_z_mean"].dropna().to_numpy(dtype=float)
        if len(normal) >= 2 and len(tumor) >= 2:
            t_p = float(stats.ttest_ind(tumor, normal, equal_var=False).pvalue)
            w_p = float(stats.mannwhitneyu(tumor, normal, alternative="two-sided").pvalue)
        else:
            t_p = np.nan
            w_p = np.nan
        rows.append(
            {
                "cohort_id": cohort_id,
                "cohort_label_cn": sub["cohort_label_cn"].iat[0],
                "cohort_role": sub["cohort_role"].iat[0],
                "signature_id": signature_id,
                "signature_label_cn": sub["signature_label_cn"].iat[0],
                "signature_class": sub["signature_class"].iat[0],
                "normal_n": int(len(normal)),
                "tumor_n": int(len(tumor)),
                "normal_mean": float(np.mean(normal)) if len(normal) else np.nan,
                "tumor_mean": float(np.mean(tumor)) if len(tumor) else np.nan,
                "delta_tumor_minus_normal": float(np.mean(tumor) - np.mean(normal)) if len(normal) and len(tumor) else np.nan,
                "welch_p": t_p,
                "mannwhitney_p": w_p,
            }
        )
    out = pd.DataFrame(rows)
    out["welch_fdr"] = np.nan
    out["mannwhitney_fdr"] = np.nan
    for cohort_id, idx in out.groupby("cohort_id").groups.items():
        out.loc[idx, "welch_fdr"] = bh_fdr(out.loc[idx, "welch_p"].tolist())
        out.loc[idx, "mannwhitney_fdr"] = bh_fdr(out.loc[idx, "mannwhitney_p"].tolist())
    return out


def mean_score(z_matrix: pd.DataFrame, sample_ids: list[str], genes: list[str]) -> tuple[pd.Series, list[str]]:
    available = [gene for gene in genes if gene in z_matrix.index]
    if len(available) >= 2:
        return z_matrix.loc[available, sample_ids].mean(axis=0), available
    return pd.Series(np.nan, index=sample_ids), available


def correlation_statistics(z_matrix: pd.DataFrame, metadata: pd.DataFrame, definitions: pd.DataFrame) -> pd.DataFrame:
    a1_defs = definitions[definitions["signature_class"].eq("A1_gene_set")].copy()
    immune_defs = definitions[~definitions["signature_class"].eq("A1_gene_set")].copy()
    sample_ids = metadata["sample_accession"].tolist()
    rows: list[dict[str, object]] = []
    for a1 in a1_defs.itertuples(index=False):
        a1_requested = parse_genes(a1.gene_symbols)
        for immune in immune_defs.itertuples(index=False):
            immune_requested = parse_genes(immune.gene_symbols)
            shared_genes = sorted(set(a1_requested) & set(immune_requested))
            a1_for_corr = [gene for gene in a1_requested if gene not in shared_genes]
            immune_for_corr = [gene for gene in immune_requested if gene not in shared_genes]
            a1_score, a1_available = mean_score(z_matrix, sample_ids, a1_for_corr)
            immune_score, immune_available = mean_score(z_matrix, sample_ids, immune_for_corr)
            pair = pd.DataFrame({"a1_score": a1_score, "immune_score": immune_score}).dropna()
            if pair.shape[0] >= 5 and pair["a1_score"].nunique() > 1 and pair["immune_score"].nunique() > 1:
                rho, p_value = stats.spearmanr(pair["a1_score"], pair["immune_score"])
                rho = float(rho)
                p_value = float(p_value)
            else:
                rho = np.nan
                p_value = np.nan
            rows.append(
                {
                    "cohort_id": metadata["cohort_id"].iat[0],
                    "cohort_label_cn": metadata["cohort_label_cn"].iat[0],
                    "cohort_role": metadata["cohort_role"].iat[0],
                    "a1_signature_id": a1.signature_id,
                    "a1_signature_label_cn": a1.signature_label_cn,
                    "immune_signature_id": immune.signature_id,
                    "immune_signature_label_cn": immune.signature_label_cn,
                    "sample_n": int(pair.shape[0]),
                    "spearman_rho": rho,
                    "spearman_p": p_value,
                    "shared_genes_removed": ";".join(shared_genes),
                    "shared_gene_count": len(shared_genes),
                    "a1_corr_gene_count": len(a1_available),
                    "a1_corr_genes": ";".join(a1_available),
                    "immune_corr_gene_count": len(immune_available),
                    "immune_corr_genes": ";".join(immune_available),
                    "correlation_note": "相关性计算已移除 A1 与免疫 signature 共享基因，避免共享 marker 自相关。",
                }
            )
    out = pd.DataFrame(rows)
    out["spearman_fdr"] = np.nan
    for cohort_id, idx in out.groupby("cohort_id").groups.items():
        out.loc[idx, "spearman_fdr"] = bh_fdr(out.loc[idx, "spearman_p"].tolist())
    return out


def summarize_bridge(correlations: pd.DataFrame, group_stats: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    a1_ids = correlations["a1_signature_id"].drop_duplicates().tolist()
    for a1_id in a1_ids:
        sub = correlations[
            correlations["a1_signature_id"].eq(a1_id)
            & correlations["immune_signature_id"].eq("APOE_C1Q_macrophage")
            & correlations["cohort_id"].isin(PRIMARY_COHORTS)
        ].copy()
        discovery = sub[sub["cohort_id"].eq("discovery")]
        validation = sub[sub["cohort_id"].isin(PRIMARY_COHORTS - {"discovery"})]
        discovery_positive_fdr = bool(
            discovery.shape[0]
            and float(discovery["spearman_rho"].iat[0]) > 0
            and float(discovery["spearman_fdr"].iat[0]) < 0.05
        )
        validation_positive_fdr_count = int(((validation["spearman_rho"] > 0) & (validation["spearman_fdr"] < 0.05)).sum())
        positive_nominal_count = int(((sub["spearman_rho"] > 0) & (sub["spearman_p"] < 0.05)).sum())
        if discovery_positive_fdr and validation_positive_fdr_count >= 1:
            support_level = "supported"
            interpretation_cn = "A1 与 APOE/C1Q 巨噬细胞 signature 在发现集和至少一个主验证集同步，支持组成层桥接。"
        elif discovery_positive_fdr and positive_nominal_count >= 2:
            support_level = "partial"
            interpretation_cn = "A1 与 APOE/C1Q 巨噬细胞 signature 有部分同步，但验证强度不足，应保守表述。"
        else:
            support_level = "weak_or_unstable"
            interpretation_cn = "A1 与 APOE/C1Q 巨噬细胞 signature 未形成稳定跨队列同步，不应上升为主机制。"

        top_rows = (
            correlations[correlations["a1_signature_id"].eq(a1_id) & correlations["cohort_id"].isin(PRIMARY_COHORTS)]
            .groupby(["immune_signature_id", "immune_signature_label_cn"], as_index=False)
            .agg(primary_mean_rho=("spearman_rho", "mean"), primary_min_fdr=("spearman_fdr", "min"))
            .sort_values(["primary_mean_rho", "primary_min_fdr"], ascending=[False, True])
        )
        top = top_rows.iloc[0]
        apoe_group = group_stats[
            group_stats["signature_id"].eq("APOE_C1Q_macrophage") & group_stats["cohort_id"].isin(PRIMARY_COHORTS)
        ]
        rows.append(
            {
                "a1_signature_id": a1_id,
                "a1_signature_label_cn": sub["a1_signature_label_cn"].iat[0] if sub.shape[0] else a1_id,
                "target_bridge_signature": "APOE_C1Q_macrophage",
                "target_bridge_label_cn": "APOE/C1Q 巨噬细胞",
                "primary_positive_fdr_count": int(((sub["spearman_rho"] > 0) & (sub["spearman_fdr"] < 0.05)).sum()),
                "primary_positive_nominal_count": positive_nominal_count,
                "discovery_rho": float(discovery["spearman_rho"].iat[0]) if discovery.shape[0] else np.nan,
                "discovery_fdr": float(discovery["spearman_fdr"].iat[0]) if discovery.shape[0] else np.nan,
                "validation_positive_fdr_count": validation_positive_fdr_count,
                "mean_primary_rho": float(sub["spearman_rho"].mean()) if sub.shape[0] else np.nan,
                "apoe_c1q_tumor_delta_mean_primary": float(apoe_group["delta_tumor_minus_normal"].mean()) if apoe_group.shape[0] else np.nan,
                "top_bulk_bridge_signature": top["immune_signature_id"],
                "top_bulk_bridge_label_cn": top["immune_signature_label_cn"],
                "top_bulk_bridge_mean_rho": float(top["primary_mean_rho"]),
                "support_level": support_level,
                "interpretation_cn": interpretation_cn,
            }
        )
    return pd.DataFrame(rows)


def color_for_value(value: float) -> str:
    if pd.isna(value):
        return "#eeeeee"
    value = max(-1.0, min(1.0, float(value)))
    if value >= 0:
        t = value
        r = int(247 - (247 - 178) * t)
        g = int(247 - (247 - 24) * t)
        b = int(247 - (247 - 43) * t)
    else:
        t = -value
        r = int(247 - (247 - 33) * t)
        g = int(247 - (247 - 113) * t)
        b = int(247 - (247 - 181) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def draw_correlation_heatmap(correlations: pd.DataFrame, definitions: pd.DataFrame, output_path: Path) -> None:
    primary = correlations[correlations["cohort_id"].isin(PRIMARY_COHORTS)].copy()
    matrix = (
        primary.groupby(["a1_signature_id", "immune_signature_id"], as_index=False)
        .agg(mean_primary_rho=("spearman_rho", "mean"), min_primary_fdr=("spearman_fdr", "min"))
    )
    a1_order = definitions.loc[definitions["signature_class"].eq("A1_gene_set"), "signature_id"].tolist()
    immune_order = [item[0] for item in IMMUNE_SIGNATURES]
    a1_labels = definitions.set_index("signature_id").loc[a1_order, "signature_label_cn"].to_dict()
    immune_labels = definitions.set_index("signature_id").loc[immune_order, "signature_label_cn"].to_dict()
    figure_labels = {
        "APOE_C1Q_macrophage": "APOE/C1Q Mac",
        "SPP1_TREM2_macrophage": "SPP1/TREM2 Mac",
        "FCN1_IL1B_monocyte": "FCN1/IL1B Mono",
        "FCGR3A_monocyte": "FCGR3A Mono",
        "LAMP3_migratory_DC": "LAMP3 DC",
        "cDC2_CD1C": "CD1C cDC2",
        "cDC1_CLEC9A": "CLEC9A cDC1",
        "pDC_LILRA4": "LILRA4 pDC",
        "Mast_TPSAB1": "Mast",
        "Neutrophil_S100A": "Neutrophil",
        "T_NK": "T/NK",
        "B_Plasma": "B/Plasma",
        "Stromal_fibroblast": "Stroma",
        "Endothelial": "Endo",
    }
    lookup = matrix.set_index(["a1_signature_id", "immune_signature_id"])

    left = 285
    top = 172
    cell = 42
    gap = 4
    width = left + len(immune_order) * (cell + gap) + 340
    height = top + len(a1_order) * (cell + gap) + 120
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font-family:SimSun,'Songti SC','Times New Roman',serif;fill:#1f2933}",
        ".title{font-size:22px;font-weight:700}",
        ".subtitle{font-size:13px;fill:#52616b}",
        ".axis{font-size:12px}",
        ".small{font-size:11px;fill:#52616b}",
        ".celltext{font-size:11px;text-anchor:middle;dominant-baseline:middle;font-family:'Times New Roman',SimSun,serif}",
        "</style>",
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        '<text x="28" y="36" class="title">A1 bulk 免疫 signature 桥接</text>',
        '<text x="28" y="60" class="subtitle">颜色为发现集 + 主验证集的平均 Spearman 相关；相关性已移除共享 marker；黑点表示至少一个主队列 FDR &lt; 0.05</text>',
    ]
    for j, immune_id in enumerate(immune_order):
        x = left + j * (cell + gap) + cell / 2
        y = top - 20
        parts.append(f'<text x="{x:.1f}" y="{y:.1f}" class="axis" transform="rotate(-45 {x:.1f} {y:.1f})">{esc(figure_labels.get(immune_id, immune_labels[immune_id]))}</text>')
    for i, a1_id in enumerate(a1_order):
        y = top + i * (cell + gap)
        parts.append(f'<text x="{left - 14}" y="{y + cell / 2:.1f}" class="axis" text-anchor="end" dominant-baseline="middle">{esc(a1_labels[a1_id])}</text>')
        for j, immune_id in enumerate(immune_order):
            x = left + j * (cell + gap)
            key = (a1_id, immune_id)
            if key in lookup.index:
                row = lookup.loc[key]
                rho = float(row["mean_primary_rho"])
                fdr = float(row["min_primary_fdr"])
            else:
                rho = np.nan
                fdr = np.nan
            parts.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" rx="4" fill="{color_for_value(rho)}" stroke="#ffffff"/>')
            label = "" if pd.isna(rho) else f"{rho:.2f}"
            parts.append(f'<text x="{x + cell / 2:.1f}" y="{y + cell / 2:.1f}" class="celltext">{esc(label)}</text>')
            if pd.notna(fdr) and fdr < 0.05:
                parts.append(f'<circle cx="{x + cell - 7}" cy="{y + 7}" r="3.2" fill="#111827"/>')

    legend_x = left
    legend_y = height - 72
    for k, value in enumerate(np.linspace(-1, 1, 9)):
        parts.append(f'<rect x="{legend_x + k * 26}" y="{legend_y}" width="26" height="12" fill="{color_for_value(float(value))}"/>')
    parts.extend(
        [
            f'<text x="{legend_x}" y="{legend_y + 30}" class="small" text-anchor="start">-1</text>',
            f'<text x="{legend_x + 104}" y="{legend_y + 30}" class="small" text-anchor="middle">0</text>',
            f'<text x="{legend_x + 208}" y="{legend_y + 30}" class="small" text-anchor="end">+1</text>',
            f'<text x="{legend_x + 238}" y="{legend_y + 12}" class="small">平均相关系数</text>',
            '<text x="28" y="{:.1f}" class="small">注：该图是 marker score 桥接，不等同于 CIBERSORT 绝对免疫细胞比例；相关性计算已移除两侧共享基因。</text>'.format(height - 24),
            "</svg>",
        ]
    )
    output_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    definitions = build_signature_definitions()
    definitions.to_csv(RESULTS / "a1_bulk_immune_signature_definitions.csv", index=False)

    all_scores = []
    all_coverage = []
    all_correlations = []
    for cohort in COHORTS:
        matrix = read_matrix(RESULTS / cohort.expression_file)
        metadata = read_metadata(cohort, matrix.columns.tolist())
        matrix = matrix[metadata["sample_accession"].tolist()]
        z_matrix = zscore_rows(matrix)
        scores, coverage = score_signatures(z_matrix, metadata, definitions)
        all_scores.append(scores)
        all_coverage.append(coverage)
        all_correlations.append(correlation_statistics(z_matrix, metadata, definitions))

    sample_scores = pd.concat(all_scores, ignore_index=True)
    coverage = pd.concat(all_coverage, ignore_index=True)
    group_stats = group_statistics(sample_scores)
    correlations = pd.concat(all_correlations, ignore_index=True)
    bridge_summary = summarize_bridge(correlations, group_stats)

    sample_scores.to_csv(RESULTS / "a1_bulk_immune_signature_sample_scores.csv", index=False)
    coverage.to_csv(RESULTS / "a1_bulk_immune_signature_coverage.csv", index=False)
    group_stats.to_csv(RESULTS / "a1_bulk_immune_signature_group_stats.csv", index=False)
    correlations.to_csv(RESULTS / "a1_bulk_immune_signature_correlations.csv", index=False)
    bridge_summary.to_csv(RESULTS / "a1_bulk_immune_bridge_summary.csv", index=False)
    draw_correlation_heatmap(correlations, definitions, FIGURES / "a1_bulk_immune_signature_bridge.svg")

    apoe = bridge_summary[bridge_summary["a1_signature_id"].isin(["A1_balanced_16", "A1_chemokine_inflammation_top"])]
    print("bulk_immune_bridge_done")
    print(apoe[["a1_signature_id", "support_level", "discovery_rho", "validation_positive_fdr_count", "top_bulk_bridge_signature"]].to_string(index=False))


if __name__ == "__main__":
    main()
