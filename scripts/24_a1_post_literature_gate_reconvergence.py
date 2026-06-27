#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
NCBI_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
DATE = "2026-06-26"
ENABLE_LIVE_PUBMED_QUERY = os.environ.get("ENABLE_LIVE_PUBMED_QUERY", "0") == "1"
CHINESE_FONT = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")

ESCC_TERMS = '("esophageal squamous cell carcinoma"[Title/Abstract] OR ESCC[Title/Abstract])'
RISK_TERMS = "(prognos*[Title/Abstract] OR survival[Title/Abstract] OR immune[Title/Abstract] OR infiltration[Title/Abstract] OR microenvironment[Title/Abstract] OR biomarker[Title/Abstract] OR diagnostic[Title/Abstract] OR multi-omics[Title/Abstract] OR bioinformatics[Title/Abstract] OR single-cell[Title/Abstract] OR spatial[Title/Abstract])"


def urlopen_json(url: str, timeout: int = 12) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "escc-post-gate-reconvergence/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8", errors="replace"))


def pubmed_count(term: str) -> int:
    url = f"{NCBI_EUTILS}/esearch.fcgi?" + urllib.parse.urlencode(
        {"db": "pubmed", "retmode": "json", "retmax": 0, "term": term}
    )
    try:
        data = urlopen_json(url)
        time.sleep(0.18)
        return int(data.get("esearchresult", {}).get("count", 0))
    except Exception:
        return -1


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    evidence = pd.read_csv(RESULTS / "a1_core_gene_convergence_evidence.csv")
    literature = pd.read_csv(RESULTS / "high_risk_literature_duplication_decision.csv")
    return evidence, literature


def literature_gate_for_all_genes(evidence: pd.DataFrame) -> pd.DataFrame:
    gap_counts = {}
    gap_path = RESULTS / "literature_gap_table.csv"
    if gap_path.exists():
        gap = pd.read_csv(gap_path)
        for row in gap.itertuples(index=False):
            gap_counts[str(row.gene_symbol)] = (
                int(row.pubmed_exact_escc_count),
                int(row.pubmed_exact_escc_risk_count),
            )
    preflagged = set(gap_counts)
    decision_path = RESULTS / "high_risk_literature_duplication_decision.csv"
    if decision_path.exists():
        preflagged |= set(pd.read_csv(decision_path)["gene_symbol"].astype(str))
    priority_genes = set(
        evidence.sort_values("convergence_rank").head(45)["gene_symbol"].astype(str)
    ) | preflagged
    rows = []
    for gene in evidence["gene_symbol"].astype(str):
        if gene in gap_counts:
            exact_count, exact_risk_count = gap_counts[gene]
            status = "reused_previous_gate"
        elif ENABLE_LIVE_PUBMED_QUERY and gene in priority_genes:
            exact_query = f"{gene}[Title/Abstract] AND {ESCC_TERMS}"
            exact_risk_query = f"{gene}[Title/Abstract] AND {ESCC_TERMS} AND {RISK_TERMS}"
            exact_count = pubmed_count(exact_query)
            exact_risk_count = pubmed_count(exact_risk_query)
            status = "queried_priority"
        else:
            exact_count = -1
            exact_risk_count = -1
            status = "not_queried_current_run"
        rows.append(
            {
                "gene_symbol": gene,
                "pubmed_exact_escc_count": exact_count,
                "pubmed_exact_escc_risk_count": exact_risk_count,
                "literature_query_scope": status,
                "query_date": DATE,
                "query_source": "NCBI PubMed E-utilities",
            }
        )
    return pd.DataFrame(rows)


def normalize_auc_to_score(x: pd.Series) -> pd.Series:
    values = pd.to_numeric(x, errors="coerce").fillna(0.5)
    return ((values - 0.5) / 0.5).clip(0, 1)


def literature_penalty(row: pd.Series) -> float:
    risk = int(row.get("pubmed_exact_escc_risk_count", 0) if row.get("pubmed_exact_escc_risk_count", 0) >= 0 else 0)
    exact = int(row.get("pubmed_exact_escc_count", 0) if row.get("pubmed_exact_escc_count", 0) >= 0 else 0)
    if risk >= 10:
        return 0.22
    if risk >= 3:
        return 0.16
    if risk >= 1:
        return 0.10
    if exact >= 1:
        return 0.05
    return 0.0


def reconverge() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    evidence, literature = load_inputs()
    pubmed = literature_gate_for_all_genes(evidence)

    known = literature.rename(
        columns={"gene_level_decision_after_abstract_review": "known_literature_decision"}
    )[["gene_symbol", "known_literature_decision", "recommended_project_action_cn"]]
    df = evidence.merge(known, on="gene_symbol", how="left").merge(pubmed, on="gene_symbol", how="left")
    df["known_literature_decision"] = df["known_literature_decision"].fillna("not_preflagged")
    df["known_high_risk_entry"] = df["known_literature_decision"].isin(
        ["NO-GO_as_named_core_gene", "NO-GO_as_single_gene_marker", "background_only"]
    )

    df["auc_score_recomputed"] = normalize_auc_to_score(df["single_gene_auc_mean_primary"])
    for col in [
        "bulk_validation_score",
        "ppi_metric_score",
        "apoe_c1q_corr_score",
        "myeloid_source_score",
        "stromal_gravity_score",
        "convergence_score",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["literature_penalty"] = df.apply(literature_penalty, axis=1)
    df["singlecell_evidence_present"] = (
        df["gse160269_top_cell_type"].notna()
        | df["gse196756_top_tumor_cell_type"].notna()
        | df["gse203067_top_myeloid_subtype"].notna()
    )

    df["post_gate_score"] = (
        0.28 * df["convergence_score"]
        + 0.15 * df["bulk_validation_score"]
        + 0.15 * df["auc_score_recomputed"]
        + 0.15 * df["ppi_metric_score"]
        + 0.10 * df["apoe_c1q_corr_score"]
        + 0.10 * df["myeloid_source_score"]
        - 0.15 * df["stromal_gravity_score"]
        - df["literature_penalty"]
    ).clip(lower=0)
    df.loc[df["known_high_risk_entry"], "post_gate_score"] = 0

    def tier(row: pd.Series) -> str:
        if row["known_high_risk_entry"]:
            return "excluded_by_literature_gate"
        if row.get("literature_query_scope", "") != "queried_priority" and row["post_gate_score"] >= 0.50:
            return "candidate_requires_literature_extension"
        if row["stromal_gravity_score"] >= 0.55:
            return "background_or_stromal_gravity"
        if row["pubmed_exact_escc_risk_count"] >= 3:
            return "literature_watchlist_not_core"
        if row["post_gate_score"] >= 0.56 and bool(row["singlecell_evidence_present"]):
            return "post_gate_shortlist"
        if row["post_gate_score"] >= 0.56:
            return "candidate_requires_scRNA_extension"
        if row["post_gate_score"] >= 0.45:
            return "signature_support_member"
        return "low_priority_after_gate"

    df["post_gate_tier"] = df.apply(tier, axis=1)
    df = df.sort_values(["post_gate_score", "convergence_score"], ascending=[False, False]).reset_index(drop=True)
    df["post_gate_rank"] = np.arange(1, len(df) + 1)

    keep_cols = [
        "gene_symbol",
        "post_gate_rank",
        "post_gate_score",
        "post_gate_tier",
        "known_literature_decision",
        "literature_query_scope",
        "pubmed_exact_escc_count",
        "pubmed_exact_escc_risk_count",
        "literature_penalty",
        "convergence_rank",
        "convergence_score",
        "convergence_role_cn",
        "program_class_cn",
        "bulk_validation_score",
        "auc_score_recomputed",
        "single_gene_auc_mean_primary",
        "ppi_metric_score",
        "apoe_c1q_corr_score",
        "myeloid_source_score",
        "stromal_gravity_score",
        "singlecell_evidence_present",
        "gse160269_top_cell_type",
        "gse196756_top_tumor_cell_type",
        "gse203067_top_myeloid_subtype",
        "a1_gene_sets",
    ]
    ranked = df[keep_cols].copy()

    shortlist = ranked[ranked["post_gate_tier"].isin(["post_gate_shortlist", "candidate_requires_literature_extension"])].copy()
    signature_genes = (
        ranked[
            (ranked["post_gate_tier"].isin(["post_gate_shortlist", "candidate_requires_literature_extension", "signature_support_member"]))
            & ranked["program_class_cn"].eq("干扰素/趋化")
        ]
        .head(10)["gene_symbol"]
        .tolist()
    )
    definitions = pd.DataFrame(
        [
            {
                "gene_set_id": "A1_post_gate_interferon_signature",
                "gene_set_label_cn": "A1 文献门禁后干扰素/趋化 signature",
                "gene_symbols": ";".join(signature_genes),
                "gene_count": len(signature_genes),
                "interpretation_cn": "剔除高重复风险入口后，A1 剩余收敛主要落在 IFI/ISG/IFIT/RSAD2 等干扰素/趋化反应；适合作为 signature 公共数据分析层，不宜直接包装为单基因机制。",
            },
            {
                "gene_set_id": "A1_excluded_literature_gate",
                "gene_set_label_cn": "A1 文献门禁剔除入口",
                "gene_symbols": ";".join(ranked.loc[ranked["post_gate_tier"].eq("excluded_by_literature_gate"), "gene_symbol"]),
                "gene_count": int(ranked["post_gate_tier"].eq("excluded_by_literature_gate").sum()),
                "interpretation_cn": "这些基因因 ESCC 同题文献或支持/边界层重叠风险，不再作为主创新入口。",
            },
        ]
    )

    summary = (
        ranked.groupby("post_gate_tier", dropna=False)
        .agg(
            gene_count=("gene_symbol", "size"),
            top_genes=("gene_symbol", lambda s: ";".join(s.head(10))),
            mean_post_gate_score=("post_gate_score", "mean"),
            mean_pubmed_exact_escc_risk_count=("pubmed_exact_escc_risk_count", "mean"),
        )
        .reset_index()
    )
    return ranked, definitions, summary


def plot_reconvergence(ranked: pd.DataFrame) -> None:
    if CHINESE_FONT.exists():
        font_manager.fontManager.addfont(str(CHINESE_FONT))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(CHINESE_FONT)).get_name()
    plt.rcParams["svg.fonttype"] = "none"
    top = ranked.head(20).iloc[::-1].copy()
    color_map = {
        "post_gate_shortlist": "#2c7fb8",
        "candidate_requires_scRNA_extension": "#7fcdbb",
        "signature_support_member": "#41ab5d",
        "literature_watchlist_not_core": "#fdae61",
        "background_or_stromal_gravity": "#bdbdbd",
        "excluded_by_literature_gate": "#d73027",
        "low_priority_after_gate": "#969696",
    }
    colors = [color_map.get(t, "#969696") for t in top["post_gate_tier"]]
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.barh(top["gene_symbol"], top["post_gate_score"], color=colors, edgecolor="#333333", linewidth=0.4)
    ax.set_xlabel("文献门禁后收敛分数")
    ax.set_ylabel("")
    ax.set_title("A1 剔除高重复风险入口后的候选重排")
    ax.set_xlim(0, max(0.7, float(top["post_gate_score"].max()) + 0.06))
    for y, row in enumerate(top.itertuples(index=False)):
        label = row.post_gate_tier.replace("_", " ")
        ax.text(row.post_gate_score + 0.01, y, label, va="center", ha="left", fontsize=7)
    ax.grid(axis="x", linestyle=":", linewidth=0.6, alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    svg_path = FIGURES / "a1_post_literature_gate_reconvergence.svg"
    fig.savefig(svg_path, format="svg")
    plt.close(fig)
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines()) + "\n",
        encoding="utf-8",
    )


def write_text_outputs(ranked: pd.DataFrame, definitions: pd.DataFrame, summary: pd.DataFrame) -> None:
    shortlist = ranked[ranked["post_gate_tier"].isin(["post_gate_shortlist", "candidate_requires_literature_extension"])]
    extension = ranked[ranked["post_gate_tier"].eq("candidate_requires_scRNA_extension")]
    signature = definitions.loc[definitions["gene_set_id"].eq("A1_post_gate_interferon_signature"), "gene_symbols"].iloc[0]
    lines = [
        "# A1 文献门禁后重新收敛结论",
        "",
        "- 结论：剔除 `APOE`、`PLA2G7`、`CXCL10`、`STAT1`、`MMP9` 后，A1 没有立刻出现一个可直接替代的干净单基因核心。",
        f"- 当前最稳妥的保留层是 A1 干扰素/趋化 signature：{signature}。",
        "- 解释边界：该 signature 可以作为公共数据验证与来源定位结果；不能写成已证明的治疗靶点、细胞通讯机制或湿实验验证结论。",
        f"- post-gate 前排候选但仍需第二轮文献门禁：{';'.join(shortlist['gene_symbol'].head(10)) if not shortlist.empty else '无'}。",
        f"- 需要补单细胞来源定位的候选：{';'.join(extension['gene_symbol'].head(10)) if not extension.empty else '无'}。",
        "- 下一步：用新的 post-gate signature 重跑/复核 bulk 评分、外部验证、单细胞定位，并对 shortlist 做第二轮文献门禁。",
        "",
        "## tier 汇总",
    ]
    for row in summary.itertuples(index=False):
        lines.append(f"- {row.post_gate_tier}: {row.gene_count} 个；Top: {row.top_genes}")
    (RESULTS / "a1_post_literature_gate_decision.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ranked, definitions, summary = reconverge()
    ranked.to_csv(RESULTS / "a1_post_literature_gate_reconvergence.csv", index=False)
    definitions.to_csv(RESULTS / "a1_post_literature_gate_signature_definitions.csv", index=False)
    summary.to_csv(RESULTS / "a1_post_literature_gate_summary.csv", index=False)
    plot_reconvergence(ranked)
    write_text_outputs(ranked, definitions, summary)
    print("a1_post_literature_gate_reconvergence_done")
    print(ranked.head(15)[["gene_symbol", "post_gate_rank", "post_gate_score", "post_gate_tier", "pubmed_exact_escc_risk_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
