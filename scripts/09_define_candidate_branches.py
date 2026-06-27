#!/usr/bin/env python3
"""
Define data-derived candidate branches from validated genes and theme screen.

The branches produced here are reviewable analysis directions, not final
mechanistic claims. Each branch is backed by validated expression evidence,
theme enrichment evidence, and an explicit boundary for next-step validation.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

FUNCTION_LIBRARIES = {
    "GO_Biological_Process_2026",
    "Reactome_Pathways_2024",
    "KEGG_2026",
    "MSigDB_Hallmark_2020",
    "WikiPathway_2023_Human",
}
NETWORK_LIBRARIES = {
    "PPI_Hub_Proteins",
    "ChEA_2022",
    "ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X",
}

BRANCHES = [
    {
        "branch_id": "B1",
        "branch_name_cn": "上调增殖-细胞周期/E2F-FOXM1候选分支",
        "gene_set": "core_up_in_tumor",
        "direction": "up_in_tumor",
        "theme_keywords": [
            "E2F",
            "G2-M",
            "Cell Cycle",
            "DNA Replication",
            "Mitotic",
            "Retinoblastoma",
            "FOXM1",
            "CDK1",
        ],
        "theme_interpretation_cn": "稳定上调候选集中反复出现细胞周期、E2F/G2-M、DNA复制、FOXM1/CDK1相关提示。",
        "boundary_cn": "该分支可提示肿瘤增殖状态，但增殖是泛癌常见信号；不能单独作为ESCC特异机制。",
        "next_validation_cn": "先做单细胞肿瘤上皮定位和增殖评分；再检查该分支是否只是MKI67/细胞周期驱动，必要时与非增殖分支分层。",
    },
    {
        "branch_id": "B2",
        "branch_name_cn": "上调基质重塑/EMT样候选分支",
        "gene_set": "core_up_in_tumor",
        "direction": "up_in_tumor",
        "theme_keywords": [
            "Epithelial Mesenchymal",
            "Extracellular Matrix",
            "ECM",
            "Collagen",
            "Degradation of the Extracellular Matrix",
            "Proteoglycans",
            "Matrix",
        ],
        "theme_interpretation_cn": "稳定上调候选集中出现EMT、ECM组织、胶原形成/降解等主题。",
        "boundary_cn": "bulk表达无法区分肿瘤上皮细胞、成纤维细胞或其他基质来源；不能直接写成CAF/微环境机制。",
        "next_validation_cn": "优先做单细胞定位：判断该分支基因主要位于肿瘤上皮、成纤维细胞、内皮或免疫细胞；必要时再考虑空间或基质评分。",
    },
    {
        "branch_id": "B3",
        "branch_name_cn": "下调鳞状分化/角化-代谢候选分支",
        "gene_set": "core_down_in_tumor",
        "direction": "down_in_tumor",
        "theme_keywords": [
            "Keratinocyte",
            "Epidermal",
            "Cornified",
            "Keratinization",
            "Skin Development",
            "Peptide Cross-Linking",
            "Xenobiotic",
            "Fatty Acid",
            "Metabolism",
        ],
        "theme_interpretation_cn": "稳定下调候选集中出现角化细胞/表皮分化、角化包膜、脂肪酸或异物代谢等主题。",
        "boundary_cn": "该分支可能反映正常鳞状上皮分化特征在肿瘤中丢失，也可能受样本组成影响；不能直接解释为单一抑癌机制。",
        "next_validation_cn": "用单细胞区分正常鳞状上皮、肿瘤细胞和分化状态；同时检查下调基因是否在正常组织高表达导致差异。",
    },
]


def split_overlap_genes(value: str) -> set[str]:
    if not isinstance(value, str) or not value.strip():
        return set()
    return {gene.strip() for gene in value.split(";") if gene.strip()}


def term_matches(term: str, keywords: list[str]) -> bool:
    lower = str(term).lower()
    return any(keyword.lower() in lower for keyword in keywords)


def svg_text(x: float, y: float, text: str, size: int = 12, anchor: str = "start", weight: str = "normal") -> str:
    text = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial" font-size="{size}" '
        f'text-anchor="{anchor}" font-weight="{weight}">{text}</text>'
    )


def build_branch_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidates = pd.read_csv(RESULTS_DIR / "stable_candidate_gene_evidence.csv")
    terms = pd.read_csv(RESULTS_DIR / "functional_theme_top_terms.csv")
    validation_stats = pd.read_csv(RESULTS_DIR / "validation_deg_direction_stats.csv")

    core = candidates[candidates["validation_tier"] == "primary_core_validated"].copy()
    terms["adjusted_p_value"] = pd.to_numeric(terms["adjusted_p_value"], errors="coerce")
    terms["overlap_count"] = pd.to_numeric(terms["overlap_count"], errors="coerce")

    summary_rows = []
    membership_rows = []
    next_rows = []
    for branch in BRANCHES:
        branch_terms = terms[
            (terms["gene_set"] == branch["gene_set"])
            & (terms["adjusted_p_value"] < 0.05)
            & terms["term_name"].map(lambda term: term_matches(term, branch["theme_keywords"]))
        ].copy()
        branch_terms = branch_terms.sort_values(["adjusted_p_value", "rank"])
        function_terms = branch_terms[branch_terms["library"].isin(FUNCTION_LIBRARIES)]
        network_terms = branch_terms[branch_terms["library"].isin(NETWORK_LIBRARIES)]

        genes_from_terms: set[str] = set()
        for value in branch_terms["overlap_genes"]:
            genes_from_terms.update(split_overlap_genes(value))
        branch_candidates = core[
            (core["discovery_direction"] == branch["direction"]) & (core["gene_symbol"].isin(genes_from_terms))
        ].copy()
        branch_candidates = branch_candidates.sort_values(["discovery_fdr_bh", "gene_symbol"])

        tested_rows = validation_stats[validation_stats["gene_symbol"].isin(branch_candidates["gene_symbol"])]
        primary_rows = tested_rows[tested_rows["validation_role"] == "primary_validation"]
        primary_consistent_fdr = int(primary_rows["consistent_and_fdr_lt_0.05"].sum())
        primary_tests = int(primary_rows.shape[0])
        validation_support_rate = primary_consistent_fdr / primary_tests if primary_tests else 0

        top_genes = branch_candidates["gene_symbol"].head(20).tolist()
        top_function_terms = function_terms["term_name"].head(8).tolist()
        top_network_terms = network_terms["term_name"].head(6).tolist()
        min_fdr = float(branch_terms["adjusted_p_value"].min()) if not branch_terms.empty else math.nan

        summary_rows.append(
            {
                "branch_id": branch["branch_id"],
                "branch_name_cn": branch["branch_name_cn"],
                "source_gene_set": branch["gene_set"],
                "direction": branch["direction"],
                "branch_gene_count": int(branch_candidates.shape[0]),
                "matched_significant_terms": int(branch_terms.shape[0]),
                "min_theme_fdr": min_fdr,
                "primary_validation_consistent_fdr_tests": primary_consistent_fdr,
                "primary_validation_total_tests": primary_tests,
                "primary_validation_support_rate": validation_support_rate,
                "top_function_terms": " | ".join(top_function_terms),
                "top_network_or_tf_terms": " | ".join(top_network_terms),
                "top_branch_genes": ";".join(top_genes),
                "theme_interpretation_cn": branch["theme_interpretation_cn"],
                "boundary_cn": branch["boundary_cn"],
                "status": "候选分支；不是主线机制",
            }
        )

        for _, row in branch_candidates.iterrows():
            matched_terms = []
            for _, term_row in branch_terms.iterrows():
                if row["gene_symbol"] in split_overlap_genes(term_row["overlap_genes"]):
                    matched_terms.append(str(term_row["term_name"]))
            membership_rows.append(
                {
                    "branch_id": branch["branch_id"],
                    "branch_name_cn": branch["branch_name_cn"],
                    "gene_symbol": row["gene_symbol"],
                    "direction": row["discovery_direction"],
                    "discovery_log2_fc": row["discovery_log2_fc"],
                    "discovery_fdr_bh": row["discovery_fdr_bh"],
                    "gse23400_gpl96_log2_fc": row["gse23400_gpl96_log2_fc"],
                    "gse23400_gpl96_fdr_bh": row["gse23400_gpl96_fdr_bh"],
                    "gse75241_log2_fc": row["gse75241_log2_fc"],
                    "gse75241_fdr_bh": row["gse75241_fdr_bh"],
                    "matched_branch_terms": " | ".join(matched_terms[:12]),
                }
            )

        next_rows.append(
            {
                "branch_id": branch["branch_id"],
                "branch_name_cn": branch["branch_name_cn"],
                "next_validation_priority": "high" if branch["branch_id"] in {"B1", "B2"} else "medium_high",
                "next_validation_cn": branch["next_validation_cn"],
                "required_next_data": "single_cell_localization; optional_treatment_or_clinical_calibration",
                "do_not_overclaim": branch["boundary_cn"],
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(membership_rows), pd.DataFrame(next_rows)


def write_branch_svg(path: Path, summary: pd.DataFrame) -> None:
    width, height = 1160, 560
    margin_x = 55
    top = 70
    card_w = (width - 2 * margin_x - 40) / 3
    card_h = 405
    colors = {"B1": "#4C72B0", "B2": "#55A868", "B3": "#C44E52"}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(width / 2, 36, "Data-derived candidate branches", 20, "middle", "bold"),
        svg_text(width / 2, 56, "Branches are screening directions, not final mechanisms", 12, "middle"),
    ]
    for idx, (_, row) in enumerate(summary.iterrows()):
        x = margin_x + idx * (card_w + 20)
        y = top
        color = colors.get(row["branch_id"], "#777777")
        parts.extend(
            [
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{card_w:.2f}" height="{card_h:.2f}" fill="#FAFAFA" stroke="{color}" stroke-width="2"/>',
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{card_w:.2f}" height="38" fill="{color}" opacity="0.95"/>',
                svg_text(x + 14, y + 25, f'{row["branch_id"]} {row["branch_name_cn"]}', 13, "start", "bold"),
                svg_text(x + 16, y + 70, f'genes: {int(row["branch_gene_count"])}', 13, "start", "bold"),
                svg_text(x + 16, y + 94, f'terms: {int(row["matched_significant_terms"])}', 13),
                svg_text(x + 16, y + 118, f'support: {row["primary_validation_support_rate"]:.2f}', 13),
                svg_text(x + 16, y + 152, "Top terms:", 12, "start", "bold"),
            ]
        )
        terms = str(row["top_function_terms"]).split(" | ")[:5]
        yy = y + 174
        for term in terms:
            label = term if len(term) <= 42 else term[:39] + "..."
            parts.append(svg_text(x + 18, yy, f"- {label}", 10))
            yy += 20
        parts.append(svg_text(x + 16, yy + 10, "Top genes:", 12, "start", "bold"))
        genes = str(row["top_branch_genes"]).split(";")[:10]
        gene_lines = ["; ".join(genes[:5]), "; ".join(genes[5:10])]
        parts.append(svg_text(x + 18, yy + 32, gene_lines[0], 10))
        parts.append(svg_text(x + 18, yy + 52, gene_lines[1], 10))
        parts.append(svg_text(x + 16, y + card_h - 42, "Boundary:", 11, "start", "bold"))
        boundary = str(row["boundary_cn"])
        if len(boundary) > 58:
            boundary = boundary[:55] + "..."
        parts.append(svg_text(x + 18, y + card_h - 20, boundary, 10))
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    summary, membership, next_steps = build_branch_tables()
    summary.to_csv(RESULTS_DIR / "candidate_branch_summary.csv", index=False)
    membership.to_csv(RESULTS_DIR / "candidate_branch_gene_membership.csv", index=False)
    next_steps.to_csv(RESULTS_DIR / "candidate_branch_next_validation.csv", index=False)
    write_branch_svg(FIGURES_DIR / "candidate_branch_evidence_overview.svg", summary)
    print(f"branches={summary.shape[0]}")
    print(f"branch_gene_memberships={membership.shape[0]}")
    print(f"summary={RESULTS_DIR / 'candidate_branch_summary.csv'}")


if __name__ == "__main__":
    main()
