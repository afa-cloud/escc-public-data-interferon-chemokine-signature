#!/usr/bin/env python3
from __future__ import annotations

import html
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


@dataclass(frozen=True)
class Cohort:
    cohort_id: str
    expression_file: str
    metadata_file: str
    metadata_filter: str | None = None
    role: str = "primary"


COHORTS = [
    Cohort("discovery", "discovery_gene_expression_batch_adjusted.csv", "discovery_sample_metadata.csv"),
    Cohort("GSE23400_GPL96", "validation_gene_expression_GSE23400_GPL96.csv", "validation_sample_metadata.csv", "matrix_id == 'GSE23400-GPL96'"),
    Cohort("GSE75241", "validation_gene_expression_GSE75241.csv", "validation_sample_metadata.csv", "matrix_id == 'GSE75241'"),
    Cohort("GSE23400_GPL97", "validation_gene_expression_GSE23400_GPL97.csv", "validation_sample_metadata.csv", "matrix_id == 'GSE23400-GPL97'", "supplement"),
]
PRIMARY_COHORTS = {"discovery", "GSE23400_GPL96", "GSE75241"}
BRIDGE_SIGNATURES = ["APOE_C1Q_macrophage", "SPP1_TREM2_macrophage", "Stromal_fibroblast", "T_NK", "LAMP3_migratory_DC"]
MATRIX_GRAVITY_LABELS = {"matrix_remodeling", "growth_stress_response"}
INTERFERON_HUB_GENES = {"STAT1", "CXCL10", "ISG15", "IFI6", "IFI35", "IFI44L", "IFI44", "RSAD2", "IFIT3", "PARP12", "HERC5", "DDX60", "IFIT1"}
APOE_C1Q_INFLAMMATION_GENES = {"APOE", "PLA2G7", "TNFAIP6", "CXCL1", "CXCL6", "MFHAS1", "PANX1", "CHST2", "PROCR"}


def bh_fdr(p_values: list[float]) -> list[float]:
    values = np.asarray([1.0 if pd.isna(value) else float(value) for value in p_values], dtype=float)
    n = len(values)
    if n == 0:
        return []
    order = np.argsort(values)
    ranked = values[order]
    out = np.empty(n, dtype=float)
    running = 1.0
    for i in range(n - 1, -1, -1):
        running = min(running, ranked[i] * n / (i + 1))
        out[order[i]] = min(running, 1.0)
    return out.tolist()


def read_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.upper()
    value_cols = [col for col in df.columns if col != "gene_symbol"]
    df[value_cols] = df[value_cols].apply(pd.to_numeric, errors="coerce")
    return df.groupby("gene_symbol", sort=False)[value_cols].mean().dropna(how="all")


def read_metadata(cohort: Cohort, expression_columns: list[str]) -> pd.DataFrame:
    meta = pd.read_csv(RESULTS / cohort.metadata_file)
    if cohort.metadata_filter:
        meta = meta.query(cohort.metadata_filter).copy()
    meta = meta[meta["group"].isin(["normal", "tumor"]) & meta["sample_accession"].isin(expression_columns)].copy()
    order = [sample for sample in expression_columns if sample in set(meta["sample_accession"])]
    meta = meta.drop_duplicates("sample_accession", keep="first").set_index("sample_accession").loc[order].reset_index()
    meta["binary_group"] = meta["group"].map({"normal": 0, "tumor": 1}).astype(int)
    meta["cohort_id"] = cohort.cohort_id
    meta["cohort_role"] = cohort.role
    return meta


def zscore_rows(matrix: pd.DataFrame) -> pd.DataFrame:
    means = matrix.mean(axis=1)
    sds = matrix.std(axis=1, ddof=0).replace(0, np.nan)
    return matrix.sub(means, axis=0).div(sds, axis=0).fillna(0.0)


def parse_genes(value: object) -> list[str]:
    return [gene.strip().upper() for gene in str(value).split(";") if gene.strip()]


def load_signature_definitions() -> pd.DataFrame:
    definitions = pd.read_csv(RESULTS / "a1_bulk_immune_signature_definitions.csv")
    definitions["gene_list"] = definitions["gene_symbols"].map(parse_genes)
    return definitions


def load_cohort_data() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    out: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for cohort in COHORTS:
        matrix = read_matrix(RESULTS / cohort.expression_file)
        meta = read_metadata(cohort, matrix.columns.tolist())
        matrix = matrix[meta["sample_accession"].tolist()]
        out[cohort.cohort_id] = (zscore_rows(matrix), meta)
    return out


def auc_oriented(y: np.ndarray, values: np.ndarray) -> tuple[float, float]:
    if len(np.unique(y)) < 2 or len(np.unique(values)) < 2:
        return math.nan, math.nan
    auc = float(roc_auc_score(y, values))
    return auc, max(auc, 1.0 - auc)


def single_gene_auc(genes: list[str], cohort_data: dict[str, tuple[pd.DataFrame, pd.DataFrame]]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for cohort_id, (z_matrix, meta) in cohort_data.items():
        sample_ids = meta["sample_accession"].tolist()
        y = meta["binary_group"].to_numpy(dtype=int)
        for gene in genes:
            if gene in z_matrix.index:
                values = z_matrix.loc[gene, sample_ids].to_numpy(dtype=float)
                raw_auc, oriented_auc = auc_oriented(y, values)
                tumor_mean = float(values[y == 1].mean())
                normal_mean = float(values[y == 0].mean())
            else:
                raw_auc = oriented_auc = tumor_mean = normal_mean = math.nan
            rows.append(
                {
                    "cohort_id": cohort_id,
                    "cohort_role": meta["cohort_role"].iat[0],
                    "gene_symbol": gene,
                    "raw_auc_tumor_high": raw_auc,
                    "oriented_auc": oriented_auc,
                    "tumor_mean_z": tumor_mean,
                    "normal_mean_z": normal_mean,
                    "delta_tumor_minus_normal_z": tumor_mean - normal_mean if pd.notna(tumor_mean) and pd.notna(normal_mean) else math.nan,
                }
            )
    return pd.DataFrame(rows)


def signature_score(z_matrix: pd.DataFrame, sample_ids: list[str], genes: list[str]) -> tuple[pd.Series, list[str]]:
    present = [gene for gene in genes if gene in z_matrix.index]
    if len(present) >= 2:
        return z_matrix.loc[present, sample_ids].mean(axis=0), present
    return pd.Series(np.nan, index=sample_ids), present


def gene_signature_correlations(
    genes: list[str],
    cohort_data: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    definitions: pd.DataFrame,
) -> pd.DataFrame:
    signature_lookup = definitions.set_index("signature_id").to_dict("index")
    rows: list[dict[str, object]] = []
    for cohort_id, (z_matrix, meta) in cohort_data.items():
        sample_ids = meta["sample_accession"].tolist()
        for gene in genes:
            gene_values = z_matrix.loc[gene, sample_ids] if gene in z_matrix.index else pd.Series(np.nan, index=sample_ids)
            for signature_id in BRIDGE_SIGNATURES:
                sig = signature_lookup[signature_id]
                requested = list(sig["gene_list"])
                score_genes = [item for item in requested if item != gene]
                sig_score, present = signature_score(z_matrix, sample_ids, score_genes)
                pair = pd.DataFrame({"gene": gene_values, "signature": sig_score}).dropna()
                if pair.shape[0] >= 5 and pair["gene"].nunique() > 1 and pair["signature"].nunique() > 1:
                    rho, p_value = stats.spearmanr(pair["gene"], pair["signature"])
                    rho = float(rho)
                    p_value = float(p_value)
                else:
                    rho = math.nan
                    p_value = math.nan
                rows.append(
                    {
                        "cohort_id": cohort_id,
                        "cohort_role": meta["cohort_role"].iat[0],
                        "gene_symbol": gene,
                        "signature_id": signature_id,
                        "signature_label_cn": sig["signature_label_cn"],
                        "sample_n": int(pair.shape[0]),
                        "spearman_rho": rho,
                        "spearman_p": p_value,
                        "self_removed_from_signature": gene in requested,
                        "signature_gene_count_after_self_removal": len(present),
                        "signature_genes_after_self_removal": ";".join(present),
                    }
                )
    out = pd.DataFrame(rows)
    out["spearman_fdr"] = math.nan
    for (cohort_id, signature_id), idx in out.groupby(["cohort_id", "signature_id"]).groups.items():
        out.loc[idx, "spearman_fdr"] = bh_fdr(out.loc[idx, "spearman_p"].tolist())
    return out


def graph_metrics(genes: list[str]) -> pd.DataFrame:
    edges = pd.read_csv(RESULTS / "a1_string_ppi_edges.csv")
    adjacency = {gene: set() for gene in genes}
    weighted = {gene: 0.0 for gene in genes}
    for row in edges.itertuples(index=False):
        a = str(row.gene_a).upper()
        b = str(row.gene_b).upper()
        if a not in adjacency or b not in adjacency:
            continue
        adjacency[a].add(b)
        adjacency[b].add(a)
        score = float(row.combined_score)
        weighted[a] += score
        weighted[b] += score

    rows: list[dict[str, object]] = []
    for gene in genes:
        neighbors = adjacency[gene]
        mnc = 0
        unvisited = set(neighbors)
        while unvisited:
            start = unvisited.pop()
            component = {start}
            queue: deque[str] = deque([start])
            while queue:
                node = queue.popleft()
                for nbr in adjacency[node] & neighbors:
                    if nbr in unvisited:
                        unvisited.remove(nbr)
                        component.add(nbr)
                        queue.append(nbr)
            mnc = max(mnc, len(component))

        distances = []
        visited = {gene: 0}
        queue = deque([gene])
        while queue:
            node = queue.popleft()
            for nbr in adjacency[node]:
                if nbr not in visited:
                    visited[nbr] = visited[node] + 1
                    queue.append(nbr)
        for other in genes:
            if other != gene and other in visited:
                distances.append(visited[other])
        closeness = (len(distances) / sum(distances)) if distances and sum(distances) else 0.0
        rows.append(
            {
                "gene_symbol": gene,
                "ppi_degree_recomputed": len(neighbors),
                "ppi_weighted_degree_recomputed": weighted[gene],
                "ppi_mnc_recomputed": mnc,
                "ppi_closeness_recomputed": closeness,
            }
        )
    out = pd.DataFrame(rows)
    for metric in ["ppi_degree_recomputed", "ppi_weighted_degree_recomputed", "ppi_mnc_recomputed", "ppi_closeness_recomputed"]:
        rank_col = metric.replace("_recomputed", "_rank")
        out[rank_col] = out[metric].rank(ascending=False, method="min").astype(int)
    rank_cols = [col for col in out.columns if col.endswith("_rank")]
    out["ppi_top10_metric_count"] = (out[rank_cols] <= 10).sum(axis=1)
    return out


def top_broad_cell(gene_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gene, sub in gene_summary.groupby("gene_symbol"):
        sub = sub[sub["gene_detected"].astype(bool)].copy()
        if sub.empty:
            rows.append({"gene_symbol": gene, "gse160269_top_cell_type": "not_detected", "gse160269_top_relative": 0.0})
            continue
        top = sub.sort_values(["mean_cpm10k", "pct_cells_gt0"], ascending=False).iloc[0]
        rows.append(
            {
                "gene_symbol": gene,
                "gse160269_top_cell_type": top["cell_type"],
                "gse160269_top_mean_cpm10k": float(top["mean_cpm10k"]),
                "gse160269_top_relative": float(top["relative_to_gene_max"]),
            }
        )
    return pd.DataFrame(rows)


def top_gse196756(gene_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gene, sub in gene_table.groupby("gene_symbol"):
        tumor = sub[sub["sample_status"].eq("tumor")].copy()
        use = tumor if not tumor.empty else sub.copy()
        top = use.sort_values(["mean_cpm10k", "pct_cells_gt0"], ascending=False).iloc[0]
        rows.append(
            {
                "gene_symbol": gene,
                "gse196756_top_tumor_cell_type": top["cluster_cell_type"],
                "gse196756_top_tumor_mean_cpm10k": float(top["mean_cpm10k"]),
                "gse196756_top_tumor_relative": float(top["relative_to_gene_max"]),
            }
        )
    return pd.DataFrame(rows)


def top_gse203067(gene_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = (
        gene_table.groupby(["gene_symbol", "myeloid_subtype"], as_index=False)
        .agg(mean_cpm10k=("mean_cpm10k", "mean"), detected_fraction=("detected_fraction", "mean"), cells=("cells", "sum"))
    )
    for gene, sub in grouped.groupby("gene_symbol"):
        top = sub.sort_values(["mean_cpm10k", "detected_fraction"], ascending=False).iloc[0]
        rows.append(
            {
                "gene_symbol": gene,
                "gse203067_top_myeloid_subtype": top["myeloid_subtype"],
                "gse203067_top_myeloid_mean_cpm10k": float(top["mean_cpm10k"]),
                "gse203067_top_myeloid_detected_fraction": float(top["detected_fraction"]),
            }
        )
    return pd.DataFrame(rows)


def assemble_evidence() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    a1 = pd.read_csv(RESULTS / "prior_axis_candidate_genes.csv")
    a1 = a1[a1["axis_id"].eq("A1")].drop_duplicates("gene_symbol", keep="first").copy()
    a1["gene_symbol"] = a1["gene_symbol"].str.upper()
    genes = sorted(a1["gene_symbol"].tolist())

    ranking = pd.read_csv(RESULTS / "a1_string_ppi_hub_ranking.csv")
    ranking["gene_symbol"] = ranking["gene_symbol"].str.upper()
    stable = pd.read_csv(RESULTS / "stable_candidate_gene_evidence.csv")
    stable["gene_symbol"] = stable["gene_symbol"].str.upper()
    shortlist = set(pd.read_csv(RESULTS / "a1_string_ppi_review_shortlist.csv")["gene_symbol"].str.upper())
    gene_sets = pd.read_csv(RESULTS / "a1_ml_gene_sets.csv")
    gene_to_sets: dict[str, list[str]] = {gene: [] for gene in genes}
    for row in gene_sets.itertuples(index=False):
        for gene in parse_genes(row.gene_symbols):
            if gene in gene_to_sets:
                gene_to_sets[gene].append(row.gene_set_id)

    cohort_data = load_cohort_data()
    auc = single_gene_auc(genes, cohort_data)
    corr = gene_signature_correlations(genes, cohort_data, load_signature_definitions())
    ppi = graph_metrics(genes)

    auc_primary = (
        auc[auc["cohort_id"].isin(PRIMARY_COHORTS)]
        .groupby("gene_symbol", as_index=False)
        .agg(
            single_gene_auc_mean_primary=("oriented_auc", "mean"),
            single_gene_auc_min_primary=("oriented_auc", "min"),
            single_gene_auc_discovery=("oriented_auc", lambda s: s[auc.loc[s.index, "cohort_id"].eq("discovery")].iloc[0] if any(auc.loc[s.index, "cohort_id"].eq("discovery")) else math.nan),
        )
    )
    apoe_corr = summarize_corr(corr, "APOE_C1Q_macrophage", "apoe_c1q")
    spp1_corr = summarize_corr(corr, "SPP1_TREM2_macrophage", "spp1_trem2")
    stroma_corr = summarize_corr(corr, "Stromal_fibroblast", "stroma")

    broad = top_broad_cell(pd.read_csv(RESULTS / "a1_singlecell_gene_localization_summary.csv"))
    gse196756 = top_gse196756(pd.read_csv(RESULTS / "a1_gse196756_a1_gene_by_cluster_celltype.csv"))
    gse203067 = top_gse203067(pd.read_csv(RESULTS / "a1_gse203067_myeloid_gene_by_subcluster.csv"))

    evidence = a1.merge(ranking, on="gene_symbol", how="left", suffixes=("", "_ppi"))
    evidence = evidence.merge(
        stable[["gene_symbol", "primary_available", "primary_consistent", "primary_consistent_fdr"]],
        on="gene_symbol",
        how="left",
    )
    evidence = evidence.merge(ppi, on="gene_symbol", how="left")
    evidence = evidence.merge(auc_primary, on="gene_symbol", how="left")
    evidence = evidence.merge(apoe_corr, on="gene_symbol", how="left")
    evidence = evidence.merge(spp1_corr, on="gene_symbol", how="left")
    evidence = evidence.merge(stroma_corr, on="gene_symbol", how="left")
    evidence = evidence.merge(broad, on="gene_symbol", how="left")
    evidence = evidence.merge(gse196756, on="gene_symbol", how="left")
    evidence = evidence.merge(gse203067, on="gene_symbol", how="left")
    evidence["in_balanced_16"] = evidence["gene_symbol"].isin(shortlist)
    evidence["a1_gene_sets"] = evidence["gene_symbol"].map(lambda gene: ";".join(gene_to_sets.get(gene, [])))

    evidence = score_evidence(evidence)
    summary = build_summary(evidence)
    return evidence, corr, summary


def summarize_corr(corr: pd.DataFrame, signature_id: str, prefix: str) -> pd.DataFrame:
    sub = corr[corr["signature_id"].eq(signature_id) & corr["cohort_id"].isin(PRIMARY_COHORTS)].copy()
    rows = []
    for gene, part in sub.groupby("gene_symbol"):
        discovery = part[part["cohort_id"].eq("discovery")]
        rows.append(
            {
                "gene_symbol": gene,
                f"{prefix}_rho_mean_primary": float(part["spearman_rho"].mean()),
                f"{prefix}_rho_discovery": float(discovery["spearman_rho"].iat[0]) if not discovery.empty else math.nan,
                f"{prefix}_positive_fdr_count": int(((part["spearman_rho"] > 0) & (part["spearman_fdr"] < 0.05)).sum()),
                f"{prefix}_self_removed_any": bool(part["self_removed_from_signature"].any()),
            }
        )
    return pd.DataFrame(rows)


def scaled(value: object, low: float, high: float) -> float:
    if pd.isna(value):
        return 0.0
    return max(0.0, min(1.0, (float(value) - low) / (high - low)))


def score_evidence(evidence: pd.DataFrame) -> pd.DataFrame:
    out = evidence.copy()
    out["program_class_cn"] = out.apply(infer_program_class, axis=1)
    out["bulk_validation_score"] = out["primary_consistent_fdr"].fillna(0).astype(float) / 2.0
    out["single_gene_auc_score"] = out["single_gene_auc_mean_primary"].map(lambda v: scaled(v, 0.5, 1.0))
    out["ppi_metric_score"] = out["ppi_top10_metric_count"].fillna(0).astype(float) / 4.0
    out["ppi_priority_score"] = out["ppi_hub_score"].fillna(0).astype(float)
    out["apoe_c1q_corr_score"] = out["apoe_c1q_positive_fdr_count"].fillna(0).astype(float) / 3.0
    out["myeloid_source_score"] = 0.0
    out.loc[out["gse160269_top_cell_type"].eq("Myeloid"), "myeloid_source_score"] += 0.4
    out.loc[out["gse203067_top_myeloid_subtype"].eq("APOE_C1Q_macrophage"), "myeloid_source_score"] += 0.6
    out["myeloid_source_score"] = out["myeloid_source_score"].clip(upper=1.0)
    out["stromal_gravity_score"] = 0.0
    out.loc[out["signal_label"].isin(MATRIX_GRAVITY_LABELS), "stromal_gravity_score"] += 0.35
    out.loc[out["gse160269_top_cell_type"].isin(["Fibroblast", "Pericytes", "FRC"]), "stromal_gravity_score"] += 0.25
    out.loc[out["gse196756_top_tumor_cell_type"].isin(["Stromal_fibroblast", "Pericyte_smooth_muscle"]), "stromal_gravity_score"] += 0.25
    out.loc[out["stroma_rho_mean_primary"].fillna(0) > out["apoe_c1q_rho_mean_primary"].fillna(-1) + 0.1, "stromal_gravity_score"] += 0.25
    out["stromal_gravity_score"] = out["stromal_gravity_score"].clip(upper=1.0)

    out["convergence_score"] = (
        0.18 * out["bulk_validation_score"]
        + 0.17 * out["single_gene_auc_score"]
        + 0.18 * ((out["ppi_metric_score"] + out["ppi_priority_score"]) / 2.0)
        + 0.24 * out["apoe_c1q_corr_score"]
        + 0.18 * out["myeloid_source_score"]
        + 0.05 * out["in_balanced_16"].astype(float)
        - 0.08 * out["stromal_gravity_score"]
    )
    out["convergence_rank"] = out["convergence_score"].rank(ascending=False, method="first").astype(int)

    def role(row: pd.Series) -> str:
        if row["program_class_cn"] == "基质/生长应激" or row["stromal_gravity_score"] >= 0.6:
            return "基质/生长应激引力项"
        if (
            row["program_class_cn"] == "APOE/C1Q 髓系炎症"
            and row["apoe_c1q_positive_fdr_count"] >= 2
            and row["myeloid_source_score"] >= 0.6
            and row["single_gene_auc_mean_primary"] >= 0.8
        ):
            return "APOE/C1Q 髓系核心候选"
        if row["program_class_cn"] == "干扰素/趋化" and (row["ppi_top10_metric_count"] >= 2 or row["apoe_c1q_positive_fdr_count"] >= 2):
            return "干扰素/趋化 hub 候选"
        if row["apoe_c1q_positive_fdr_count"] >= 2 and row["myeloid_source_score"] >= 0.6:
            return "髓系相关支持候选"
        return "背景支持候选"

    out["convergence_role_cn"] = out.apply(role, axis=1)
    out = out.sort_values(["convergence_rank", "gene_symbol"]).reset_index(drop=True)
    return out


def infer_program_class(row: pd.Series) -> str:
    gene = str(row["gene_symbol"])
    signal = str(row.get("signal_label", ""))
    source = str(row.get("source_term", ""))
    if signal in MATRIX_GRAVITY_LABELS:
        return "基质/生长应激"
    if gene in APOE_C1Q_INFLAMMATION_GENES or signal == "chemokine_inflammation":
        return "APOE/C1Q 髓系炎症"
    if gene in INTERFERON_HUB_GENES or signal == "interferon_antiviral" or "Interferon" in source or "interferon" in source:
        return "干扰素/趋化"
    return "其他 A1"


def build_summary(evidence: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for role, sub in evidence.groupby("convergence_role_cn"):
        top = sub.sort_values("convergence_rank").head(8)
        rows.append(
            {
                "convergence_role_cn": role,
                "gene_count": int(sub.shape[0]),
                "top_genes_by_convergence": ";".join(top["gene_symbol"]),
                "mean_convergence_score": float(sub["convergence_score"].mean()),
                "mean_apoe_c1q_rho": float(sub["apoe_c1q_rho_mean_primary"].mean()),
                "mean_stromal_gravity_score": float(sub["stromal_gravity_score"].mean()),
                "interpretation_cn": interpretation_for_role(role),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_convergence_score", ascending=False)


def interpretation_for_role(role: str) -> str:
    mapping = {
        "APOE/C1Q 髓系核心候选": "bulk、PPI/模型、免疫相关和单细胞髓系定位共同支持，可作为下一轮核心候选入口。",
        "干扰素/趋化 hub 候选": "网络和分类能力强，可能代表炎症/干扰素反应核心，但需继续区分肿瘤上皮反应和免疫细胞来源。",
        "髓系相关支持候选": "与 APOE/C1Q 组成信号同步，但综合强度或来源证据低于核心候选，适合作为支持层。",
        "基质/生长应激引力项": "信号强但更容易被基质、成纤维细胞或生长应激成分牵引，应作为校正或背景解释层，不宜直接升为主机制。",
        "背景支持候选": "属于 A1 候选池，但当前多证据收敛不足，不进入核心叙事。",
    }
    return mapping.get(role, "待复核。")


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def draw_matrix(evidence: pd.DataFrame, output_path: Path) -> None:
    top = evidence.sort_values("convergence_rank").head(24).copy()
    columns = [
        ("bulk_validation_score", "bulk"),
        ("single_gene_auc_score", "AUC"),
        ("ppi_metric_score", "PPI"),
        ("apoe_c1q_corr_score", "APOE/C1Q"),
        ("myeloid_source_score", "myeloid"),
        ("stromal_gravity_score", "stroma"),
    ]
    left = 180
    top_y = 88
    cell_w = 66
    cell_h = 24
    row_h = 28
    width = left + len(columns) * cell_w + 260
    height = top_y + top.shape[0] * row_h + 78

    def color(value: float, invert: bool = False) -> str:
        if pd.isna(value):
            return "#f2f2f2"
        value = max(0.0, min(1.0, float(value)))
        if invert:
            r = int(238 - 78 * value)
            g = int(246 - 143 * value)
            b = int(255 - 171 * value)
        else:
            r = int(245 - 180 * value)
            g = int(247 - 90 * value)
            b = int(250 - 75 * value)
        return f"#{r:02x}{g:02x}{b:02x}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text{font-family:SimSun,'Songti SC','Times New Roman',serif;fill:#1f2933}",
        ".title{font-size:22px;font-weight:700}",
        ".sub{font-size:13px;fill:#52616b}",
        ".axis{font-size:12px}",
        ".gene{font-size:13px;font-family:'Times New Roman',SimSun,serif}",
        ".num{font-size:11px;text-anchor:middle;dominant-baseline:middle;font-family:'Times New Roman',SimSun,serif}",
        ".role{font-size:12px;fill:#52616b}",
        "</style>",
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        '<text x="28" y="34" class="title">A1 核心候选基因收敛复核</text>',
        '<text x="28" y="58" class="sub">整合 bulk、PPI、AUC、免疫相关和单细胞来源；stroma 为基质引力风险而非加分项</text>',
    ]
    for j, (_, label) in enumerate(columns):
        x = left + j * cell_w + cell_w / 2
        parts.append(f'<text x="{x:.1f}" y="{top_y - 12}" class="axis" text-anchor="middle">{esc(label)}</text>')
    for i, row in enumerate(top.itertuples(index=False)):
        y = top_y + i * row_h
        parts.append(f'<text x="{left - 14}" y="{y + cell_h / 2:.1f}" class="gene" text-anchor="end" dominant-baseline="middle">{esc(row.gene_symbol)}</text>')
        for j, (field, _) in enumerate(columns):
            value = float(getattr(row, field)) if pd.notna(getattr(row, field)) else math.nan
            x = left + j * cell_w
            parts.append(f'<rect x="{x}" y="{y}" width="{cell_w - 4}" height="{cell_h}" rx="3" fill="{color(value, field == "stromal_gravity_score")}" stroke="#ffffff"/>')
            parts.append(f'<text x="{x + (cell_w - 4) / 2:.1f}" y="{y + cell_h / 2:.1f}" class="num">{value:.2f}</text>')
        parts.append(f'<text x="{left + len(columns) * cell_w + 16}" y="{y + cell_h / 2:.1f}" class="role" dominant-baseline="middle">{esc(row.convergence_role_cn)}</text>')
    parts.append(f'<text x="28" y="{height - 26}" class="sub">输出表保留完整 87 个 A1 候选；本图只展示收敛分最高的前 24 个。</text>')
    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    evidence, correlations, summary = assemble_evidence()
    selected_cols = [
        "gene_symbol",
        "convergence_rank",
        "convergence_score",
        "convergence_role_cn",
        "program_class_cn",
        "bulk_validation_score",
        "single_gene_auc_score",
        "ppi_metric_score",
        "apoe_c1q_corr_score",
        "myeloid_source_score",
        "stromal_gravity_score",
        "signal_label",
        "a1_gene_sets",
        "in_balanced_16",
        "discovery_log2_fc",
        "discovery_fdr_bh",
        "primary_consistent_fdr",
        "single_gene_auc_mean_primary",
        "single_gene_auc_min_primary",
        "single_gene_auc_discovery",
        "ppi_top10_metric_count",
        "ppi_hub_score",
        "integrated_rank",
        "apoe_c1q_rho_mean_primary",
        "apoe_c1q_rho_discovery",
        "apoe_c1q_positive_fdr_count",
        "spp1_trem2_rho_mean_primary",
        "stroma_rho_mean_primary",
        "gse160269_top_cell_type",
        "gse196756_top_tumor_cell_type",
        "gse203067_top_myeloid_subtype",
        "gse203067_top_myeloid_mean_cpm10k",
    ]
    evidence[selected_cols].to_csv(RESULTS / "a1_core_gene_convergence_evidence.csv", index=False)
    correlations.to_csv(RESULTS / "a1_core_gene_immune_signature_correlations.csv", index=False)
    summary.to_csv(RESULTS / "a1_core_gene_convergence_summary.csv", index=False)
    draw_matrix(evidence[selected_cols], FIGURES / "a1_core_gene_convergence_matrix.svg")

    print("a1_core_gene_convergence_done")
    print(evidence[selected_cols].head(12).to_string(index=False))


if __name__ == "__main__":
    main()
