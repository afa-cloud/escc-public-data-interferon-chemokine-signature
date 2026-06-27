#!/usr/bin/env python3
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CHINESE_FONT = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
RANDOM_STATE = 20260626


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
        running = min(running, ranked[i] * n / (i + 1))
        adjusted[order[i]] = min(running, 1.0)
    return adjusted.tolist()


def parse_genes(value: object) -> list[str]:
    return [item.strip().upper() for item in str(value).split(";") if item.strip()]


def load_post_gate_signature() -> tuple[str, str, list[str]]:
    definitions = pd.read_csv(RESULTS / "a1_post_literature_gate_signature_definitions.csv")
    row = definitions[definitions["gene_set_id"].eq("A1_post_gate_interferon_signature")].iloc[0]
    return str(row["gene_set_id"]), str(row["gene_set_label_cn"]), parse_genes(row["gene_symbols"])


def read_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "gene_symbol" not in df.columns:
        raise ValueError(f"gene_symbol column not found in {path}")
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.upper()
    value_cols = [col for col in df.columns if col != "gene_symbol"]
    df[value_cols] = df[value_cols].apply(pd.to_numeric, errors="coerce")
    return df.groupby("gene_symbol", sort=False)[value_cols].mean().dropna(how="all")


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


def auc_ci(y: np.ndarray, values: np.ndarray, n_bootstrap: int = 2000) -> tuple[float, float, float]:
    if len(np.unique(y)) < 2 or len(np.unique(values)) < 2:
        return math.nan, math.nan, math.nan
    auc = float(roc_auc_score(y, values))
    rng = np.random.default_rng(RANDOM_STATE)
    boot = []
    n = len(y)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2 or len(np.unique(values[idx])) < 2:
            continue
        boot.append(float(roc_auc_score(y[idx], values[idx])))
    if not boot:
        return auc, math.nan, math.nan
    return auc, float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def cliff_delta(tumor: np.ndarray, normal: np.ndarray) -> float:
    if len(tumor) == 0 or len(normal) == 0:
        return math.nan
    u_stat = stats.mannwhitneyu(tumor, normal, alternative="two-sided").statistic
    return float(2 * u_stat / (len(tumor) * len(normal)) - 1)


def score_bulk_signature(signature_id: str, label_cn: str, genes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    score_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for cohort in COHORTS:
        matrix = read_matrix(RESULTS / cohort.expression_file)
        metadata = read_metadata(cohort, matrix.columns.tolist())
        sample_ids = metadata["sample_accession"].tolist()
        matrix = matrix[sample_ids]
        z_matrix = zscore_rows(matrix)
        available = [gene for gene in genes if gene in z_matrix.index]
        missing = [gene for gene in genes if gene not in z_matrix.index]
        if available:
            scores = z_matrix.loc[available, sample_ids].mean(axis=0)
        else:
            scores = pd.Series(np.nan, index=sample_ids)

        for sample in sample_ids:
            meta = metadata.loc[metadata["sample_accession"].eq(sample)].iloc[0]
            score_rows.append(
                {
                    "cohort_id": cohort.cohort_id,
                    "cohort_label_cn": cohort.cohort_label_cn,
                    "cohort_role": cohort.role,
                    "sample_accession": sample,
                    "group": meta["group"],
                    "signature_id": signature_id,
                    "signature_label_cn": label_cn,
                    "score_z_mean": float(scores.loc[sample]) if pd.notna(scores.loc[sample]) else np.nan,
                    "requested_gene_count": len(genes),
                    "detected_gene_count": len(available),
                    "detected_genes": ";".join(available),
                    "missing_genes": ";".join(missing),
                }
            )

        y = metadata["binary_group"].to_numpy(dtype=int)
        values = scores.loc[sample_ids].to_numpy(dtype=float)
        normal = values[y == 0]
        tumor = values[y == 1]
        if len(normal) >= 2 and len(tumor) >= 2:
            welch_p = float(stats.ttest_ind(tumor, normal, equal_var=False).pvalue)
            mannwhitney_p = float(stats.mannwhitneyu(tumor, normal, alternative="two-sided").pvalue)
            auc, auc_low, auc_high = auc_ci(y, values)
        else:
            welch_p = mannwhitney_p = auc = auc_low = auc_high = math.nan
        delta = float(np.mean(tumor) - np.mean(normal)) if len(normal) and len(tumor) else math.nan
        summary_rows.append(
            {
                "cohort_id": cohort.cohort_id,
                "cohort_label_cn": cohort.cohort_label_cn,
                "cohort_role": cohort.role,
                "sample_n": int(len(values)),
                "normal_n": int(len(normal)),
                "tumor_n": int(len(tumor)),
                "requested_gene_count": len(genes),
                "detected_gene_count": len(available),
                "gene_coverage": len(available) / len(genes) if genes else 0.0,
                "detected_genes": ";".join(available),
                "missing_genes": ";".join(missing),
                "normal_mean_score": float(np.mean(normal)) if len(normal) else math.nan,
                "tumor_mean_score": float(np.mean(tumor)) if len(tumor) else math.nan,
                "delta_tumor_minus_normal": delta,
                "cliff_delta": cliff_delta(tumor, normal),
                "welch_p": welch_p,
                "mannwhitney_p": mannwhitney_p,
                "auc_tumor_high": auc,
                "auc_ci_low": auc_low,
                "auc_ci_high": auc_high,
                "direction_cn": "tumor 高" if pd.notna(delta) and delta > 0 else "tumor 低或不稳定",
            }
        )
    scores = pd.DataFrame(score_rows)
    summary = pd.DataFrame(summary_rows)
    summary["mannwhitney_fdr"] = bh_fdr(summary["mannwhitney_p"].tolist())
    summary["welch_fdr"] = bh_fdr(summary["welch_p"].tolist())
    return scores, summary


def top_sources(
    df: pd.DataFrame,
    source_col: str,
    genes: list[str],
    expression_col: str,
    detection_col: str | None,
    relative_col: str | None,
    dataset: str,
    source_level: str,
) -> pd.DataFrame:
    work = df.copy()
    work["gene_symbol"] = work["gene_symbol"].astype(str).str.upper()
    work = work[work["gene_symbol"].isin(genes)].copy()
    available = sorted(work["gene_symbol"].drop_duplicates().tolist())
    missing = [gene for gene in genes if gene not in available]
    rows: list[dict[str, object]] = []
    if work.empty:
        return pd.DataFrame(
            [
                {
                    "dataset": dataset,
                    "source_level": source_level,
                    "source_label": "not_available",
                    "source_rank": 1,
                    "requested_gene_count": len(genes),
                    "available_gene_count": 0,
                    "coverage_fraction": 0.0,
                    "available_genes": "",
                    "missing_genes": ";".join(missing),
                    "mean_relative_score": math.nan,
                    "mean_expression": math.nan,
                    "mean_detection_fraction": math.nan,
                    "coverage_boundary_cn": "既有单细胞汇总未覆盖该 signature 的任何基因，需回到原始 scRNA 重新计算。",
                }
            ]
        )
    if relative_col is None:
        work["_relative"] = work.groupby("gene_symbol")[expression_col].transform(lambda x: x / x.max() if x.max() else 0)
        relative_col = "_relative"
    if detection_col is None:
        work["_detection"] = np.nan
        detection_col = "_detection"

    grouped = (
        work.groupby(source_col, as_index=False)
        .agg(
            mean_relative_score=(relative_col, "mean"),
            mean_expression=(expression_col, "mean"),
            mean_detection_fraction=(detection_col, "mean"),
            represented_gene_count=("gene_symbol", "nunique"),
        )
        .sort_values(["mean_relative_score", "mean_expression"], ascending=[False, False])
        .reset_index(drop=True)
    )
    boundary = (
        "单细胞证据覆盖不足，只能解释已覆盖基因的来源倾向。"
        if len(available) < len(genes)
        else "单细胞证据覆盖完整，可作为来源倾向支持层。"
    )
    for rank, row in enumerate(grouped.itertuples(index=False), start=1):
        rows.append(
            {
                "dataset": dataset,
                "source_level": source_level,
                "source_label": str(getattr(row, source_col)),
                "source_rank": rank,
                "requested_gene_count": len(genes),
                "available_gene_count": len(available),
                "coverage_fraction": len(available) / len(genes) if genes else 0.0,
                "available_genes": ";".join(available),
                "missing_genes": ";".join(missing),
                "mean_relative_score": float(row.mean_relative_score),
                "mean_expression": float(row.mean_expression),
                "mean_detection_fraction": float(row.mean_detection_fraction) if pd.notna(row.mean_detection_fraction) else math.nan,
                "represented_gene_count": int(row.represented_gene_count),
                "coverage_boundary_cn": boundary,
            }
        )
    return pd.DataFrame(rows)


def summarize_singlecell_sources(genes: list[str]) -> pd.DataFrame:
    outputs = []
    broad = pd.read_csv(RESULTS / "a1_singlecell_gene_localization_summary.csv")
    broad = broad[broad["gene_detected"].astype(bool)].copy()
    outputs.append(
        top_sources(
            broad,
            "cell_type",
            genes,
            "mean_cpm10k",
            "pct_cells_gt0",
            "relative_to_gene_max",
            "GSE160269",
            "broad_cell_type",
        )
    )

    gse196756 = pd.read_csv(RESULTS / "a1_gse196756_a1_gene_by_cluster_celltype.csv")
    tumor = gse196756[gse196756["sample_status"].eq("tumor")].copy()
    outputs.append(
        top_sources(
            tumor if not tumor.empty else gse196756,
            "cluster_cell_type",
            genes,
            "mean_cpm10k",
            "pct_cells_gt0",
            "relative_to_gene_max",
            "GSE196756",
            "tumor_cluster_cell_type",
        )
    )

    myeloid = pd.read_csv(RESULTS / "a1_gse203067_myeloid_gene_by_subcluster.csv")
    outputs.append(
        top_sources(
            myeloid,
            "myeloid_subtype",
            genes,
            "mean_cpm10k",
            "detected_fraction",
            None,
            "GSE203067",
            "myeloid_subtype_all_sites",
        )
    )
    primary = myeloid[myeloid["sample_site"].eq("primary_tumor")].copy()
    outputs.append(
        top_sources(
            primary if not primary.empty else myeloid,
            "myeloid_subtype",
            genes,
            "mean_cpm10k",
            "detected_fraction",
            None,
            "GSE203067",
            "myeloid_subtype_primary_tumor",
        )
    )
    return pd.concat(outputs, ignore_index=True)


def load_existing_immune_scores() -> pd.DataFrame:
    scores = pd.read_csv(RESULTS / "a1_bulk_immune_signature_sample_scores.csv")
    return scores[~scores["signature_class"].eq("A1_gene_set")].copy()


def immune_bridge(post_gate_scores: pd.DataFrame) -> pd.DataFrame:
    immune_scores = load_existing_immune_scores()
    pg = post_gate_scores[
        ["cohort_id", "sample_accession", "group", "score_z_mean"]
    ].rename(columns={"score_z_mean": "post_gate_score"})
    merged = immune_scores.merge(pg, on=["cohort_id", "sample_accession", "group"], how="inner")
    rows: list[dict[str, object]] = []
    for (cohort_id, signature_id), sub in merged.groupby(["cohort_id", "signature_id"], sort=False):
        pair = sub[["post_gate_score", "score_z_mean"]].dropna()
        if pair.shape[0] >= 5 and pair["post_gate_score"].nunique() > 1 and pair["score_z_mean"].nunique() > 1:
            rho, p_value = stats.spearmanr(pair["post_gate_score"], pair["score_z_mean"])
            rho = float(rho)
            p_value = float(p_value)
        else:
            rho = p_value = math.nan
        rows.append(
            {
                "cohort_id": cohort_id,
                "cohort_label_cn": sub["cohort_label_cn"].iat[0],
                "cohort_role": sub["cohort_role"].iat[0],
                "immune_signature_id": signature_id,
                "immune_signature_label_cn": sub["signature_label_cn"].iat[0],
                "immune_signature_class": sub["signature_class"].iat[0],
                "sample_n": int(pair.shape[0]),
                "spearman_rho": rho,
                "spearman_p": p_value,
            }
        )
    out = pd.DataFrame(rows)
    out["spearman_fdr"] = math.nan
    for cohort_id, idx in out.groupby("cohort_id").groups.items():
        out.loc[idx, "spearman_fdr"] = bh_fdr(out.loc[idx, "spearman_p"].tolist())
    return out.sort_values(["cohort_id", "spearman_rho"], ascending=[True, False])


def write_decision(
    genes: list[str],
    bulk_summary: pd.DataFrame,
    sc_sources: pd.DataFrame,
    bridge: pd.DataFrame,
) -> None:
    primary = bulk_summary[bulk_summary["cohort_id"].isin(PRIMARY_COHORTS)].copy()
    primary_supported = primary[
        (primary["direction_cn"].eq("tumor 高"))
        & (primary["mannwhitney_fdr"] < 0.05)
        & (primary["auc_tumor_high"] >= 0.80)
    ]
    top_sc = (
        sc_sources[sc_sources["source_rank"].eq(1)]
        .sort_values(["dataset", "source_level"])
        .copy()
    )
    coverage_values = sorted(set(top_sc["coverage_fraction"].round(3).tolist()))
    bridge_primary = bridge[bridge["cohort_id"].isin(PRIMARY_COHORTS)].copy()
    bridge_top = (
        bridge_primary.groupby(["immune_signature_id", "immune_signature_label_cn"], as_index=False)
        .agg(mean_primary_rho=("spearman_rho", "mean"), min_primary_fdr=("spearman_fdr", "min"))
        .sort_values(["mean_primary_rho", "min_primary_fdr"], ascending=[False, True])
        .head(5)
    )
    if len(primary_supported) == len(primary):
        bulk_sentence = "发现集和两个主验证集均为 tumor 高、FDR < 0.05，AUC 呈中等到强区分度。"
    else:
        bulk_sentence = "bulk 验证存在不一致或强度不足，不能升为稳定 signature。"
    lines = [
        "# A1 post-gate signature 验证结论",
        "",
        f"- signature 基因：{';'.join(genes)}。",
        f"- bulk 结论：{bulk_sentence}",
        "- 解释边界：该结果是公共转录组中的 tumor-vs-normal signature 验证，不是临床诊断工具，也不是湿实验验证。",
        f"- 单细胞覆盖：既有单细胞汇总覆盖比例为 {', '.join(f'{v:.1%}' for v in coverage_values)}；覆盖不足时只能说明已覆盖基因的来源倾向。",
        "- 单细胞结论：post-gate signature 在既有 scRNA 汇总中只覆盖一半基因，已覆盖基因呈周细胞/血管-基质与髓系混合倾向，不足以写成单一细胞来源机制。",
        "- 免疫桥接：post-gate signature 与 bulk marker signature 的相关性用于组成层解释，不等同于 CIBERSORT 绝对细胞比例。",
        "- 下一步：优先回到原始 GSE196756/GSE203067 重新计算 10 个 signature 基因的完整单细胞来源，再决定是否进入第二轮文献门禁或机制命名。",
        "",
        "## 主验证队列",
    ]
    for row in primary.itertuples(index=False):
        lines.append(
            f"- {row.cohort_id}: AUC={row.auc_tumor_high:.3f} "
            f"({row.auc_ci_low:.3f}-{row.auc_ci_high:.3f}), "
            f"delta={row.delta_tumor_minus_normal:.3f}, FDR={row.mannwhitney_fdr:.2e}, {row.direction_cn}"
        )
    lines.append("")
    lines.append("## 单细胞 top source")
    for row in top_sc.itertuples(index=False):
        lines.append(
            f"- {row.dataset}/{row.source_level}: {row.source_label}; "
            f"覆盖 {row.available_gene_count}/{row.requested_gene_count}; {row.coverage_boundary_cn}"
        )
    lines.append("")
    lines.append("## bulk 组成桥接 top 相关")
    for row in bridge_top.itertuples(index=False):
        lines.append(
            f"- {row.immune_signature_label_cn}: 主队列平均 rho={row.mean_primary_rho:.3f}, "
            f"最小 FDR={row.min_primary_fdr:.2e}"
        )
    (RESULTS / "a1_post_gate_signature_validation_decision.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def plot_validation(bulk_summary: pd.DataFrame, sc_sources: pd.DataFrame, bridge: pd.DataFrame) -> None:
    if CHINESE_FONT.exists():
        font_manager.fontManager.addfont(str(CHINESE_FONT))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(CHINESE_FONT)).get_name()
    plt.rcParams["svg.fonttype"] = "none"

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    ax_auc, ax_delta, ax_sc, ax_bridge = axes.ravel()
    cohort_order = {cohort.cohort_id: i for i, cohort in enumerate(COHORTS)}
    plot_data = bulk_summary.copy()
    plot_data["_cohort_order"] = plot_data["cohort_id"].map(cohort_order)
    plot_data = plot_data.sort_values("_cohort_order").copy()
    colors = ["#2c7fb8" if role == "primary" else "#9e9e9e" for role in plot_data["cohort_role"]]
    x = np.arange(plot_data.shape[0])
    yerr = np.vstack(
        [
            plot_data["auc_tumor_high"] - plot_data["auc_ci_low"],
            plot_data["auc_ci_high"] - plot_data["auc_tumor_high"],
        ]
    )
    ax_auc.bar(x, plot_data["auc_tumor_high"], color=colors, edgecolor="#333333", linewidth=0.5)
    ax_auc.errorbar(x, plot_data["auc_tumor_high"], yerr=yerr, fmt="none", ecolor="#333333", elinewidth=0.8, capsize=3)
    ax_auc.axhline(0.5, color="#777777", linestyle=":", linewidth=0.8)
    ax_auc.set_ylim(0.45, 1.02)
    ax_auc.set_xticks(x, plot_data["cohort_id"], rotation=25, ha="right")
    ax_auc.set_ylabel("AUC")
    ax_auc.set_title("A. bulk tumor-normal 区分度")

    delta_colors = ["#b2182b" if value > 0 else "#2166ac" for value in plot_data["delta_tumor_minus_normal"]]
    ax_delta.bar(x, plot_data["delta_tumor_minus_normal"], color=delta_colors, edgecolor="#333333", linewidth=0.5)
    ax_delta.axhline(0, color="#777777", linestyle=":", linewidth=0.8)
    ax_delta.set_xticks(x, plot_data["cohort_id"], rotation=25, ha="right")
    ax_delta.set_ylabel("tumor-normal z-score")
    ax_delta.set_title("B. signature 表达方向")
    for i, row in enumerate(plot_data.itertuples(index=False)):
        ax_delta.text(i, row.delta_tumor_minus_normal, f"FDR={row.mannwhitney_fdr:.1e}", ha="center", va="bottom", fontsize=7)

    top_sc = sc_sources[sc_sources["source_rank"] <= 3].copy()
    top_sc = top_sc[
        top_sc["source_level"].isin(["broad_cell_type", "tumor_cluster_cell_type", "myeloid_subtype_primary_tumor"])
    ].copy()
    top_sc["label"] = top_sc["dataset"] + "\n" + top_sc["source_label"].str.replace("_", " ", regex=False)
    top_sc = top_sc.sort_values(["dataset", "source_level", "source_rank"]).head(9)
    y_pos = np.arange(top_sc.shape[0])
    ax_sc.barh(y_pos, top_sc["mean_relative_score"], color="#41ab5d", edgecolor="#333333", linewidth=0.4)
    ax_sc.set_yticks(y_pos, top_sc["label"])
    ax_sc.invert_yaxis()
    ax_sc.set_xlim(0, max(1.0, float(top_sc["mean_relative_score"].max()) + 0.05))
    ax_sc.set_xlabel("相对表达均值")
    ax_sc.set_title("C. 已覆盖基因的单细胞来源")
    for y_i, row in enumerate(top_sc.itertuples(index=False)):
        ax_sc.text(row.mean_relative_score + 0.02, y_i, f"{row.available_gene_count}/{row.requested_gene_count}", va="center", fontsize=7)

    bridge_primary = bridge[bridge["cohort_id"].isin(PRIMARY_COHORTS)].copy()
    bridge_plot = (
        bridge_primary.groupby(["immune_signature_id", "immune_signature_label_cn"], as_index=False)
        .agg(mean_primary_rho=("spearman_rho", "mean"), min_primary_fdr=("spearman_fdr", "min"))
        .sort_values("mean_primary_rho", ascending=False)
        .head(8)
    )
    bridge_plot["short_label"] = bridge_plot["immune_signature_label_cn"].str.replace(" 巨噬细胞", " Mac", regex=False)
    y_bridge = np.arange(bridge_plot.shape[0])
    ax_bridge.barh(y_bridge, bridge_plot["mean_primary_rho"], color="#fdae61", edgecolor="#333333", linewidth=0.4)
    ax_bridge.set_yticks(y_bridge, bridge_plot["short_label"])
    ax_bridge.invert_yaxis()
    ax_bridge.axvline(0, color="#777777", linestyle=":", linewidth=0.8)
    ax_bridge.set_xlabel("主队列平均 Spearman rho")
    ax_bridge.set_title("D. bulk 组成 signature 桥接")
    for y_i, row in enumerate(bridge_plot.itertuples(index=False)):
        mark = "*" if row.min_primary_fdr < 0.05 else ""
        ax_bridge.text(row.mean_primary_rho + 0.02, y_i, mark, va="center", fontsize=10)

    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.45)
    fig.suptitle("A1 文献门禁后 signature 的验证复核", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    svg_path = FIGURES / "a1_post_gate_signature_validation.svg"
    fig.savefig(svg_path, format="svg")
    plt.close(fig)
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    signature_id, label_cn, genes = load_post_gate_signature()
    scores, bulk_summary = score_bulk_signature(signature_id, label_cn, genes)
    sc_sources = summarize_singlecell_sources(genes)
    bridge = immune_bridge(scores)

    scores.to_csv(RESULTS / "a1_post_gate_signature_bulk_scores.csv", index=False)
    bulk_summary.to_csv(RESULTS / "a1_post_gate_signature_bulk_validation_summary.csv", index=False)
    sc_sources.to_csv(RESULTS / "a1_post_gate_signature_singlecell_source.csv", index=False)
    bridge.to_csv(RESULTS / "a1_post_gate_signature_immune_bridge.csv", index=False)
    write_decision(genes, bulk_summary, sc_sources, bridge)
    plot_validation(bulk_summary, sc_sources, bridge)

    print("a1_post_gate_signature_validation_done")
    print(bulk_summary[["cohort_id", "detected_gene_count", "delta_tumor_minus_normal", "mannwhitney_fdr", "auc_tumor_high"]].to_string(index=False))
    print(sc_sources[sc_sources["source_rank"].eq(1)][["dataset", "source_level", "source_label", "available_gene_count", "requested_gene_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
