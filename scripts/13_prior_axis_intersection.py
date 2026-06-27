#!/usr/bin/env python3
from __future__ import annotations

import html
import math
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
ENRICHR_LIBRARY_URL = "https://maayanlab.cloud/Enrichr/geneSetLibrary"

AXIS_DEFINITIONS = [
    {
        "axis_id": "A1",
        "axis_name_cn": "免疫/炎症-趋化因子候选轴",
        "axis_role": "候选主轴优先复核",
        "composition_risk": "中",
        "terms": {
            "MSigDB_Hallmark_2020": [
                "Inflammatory Response",
                "Interferon Alpha Response",
                "Interferon Gamma Response",
                "TNF-alpha Signaling via NF-kB",
                "IL-6/JAK/STAT3 Signaling",
                "Complement",
                "Allograft Rejection",
            ],
            "GO_Biological_Process_2026": [
                "Immune Response (GO:",
                "Cytokine-mediated Signaling Pathway (GO:",
                "Chemokine-mediated Signaling Pathway (GO:",
                "Leukocyte Migration (GO:",
                "Regulation of Inflammatory Response (GO:",
            ],
            "Reactome_Pathways_2024": [
                "Interferon Signaling",
                "Cytokine Signaling in Immune system",
                "Chemokine Receptors Bind Chemokines",
                "Neutrophil Degranulation",
            ],
        },
        "interpretation_boundary": "优先看是否由明确免疫模块和肿瘤相关模块共同支撑；后续需单细胞区分髓系、T/B 细胞和肿瘤上皮反应。",
    },
    {
        "axis_id": "A2",
        "axis_name_cn": "ECM/TGF-beta-基质重塑候选轴",
        "axis_role": "高引力背景/校正轴",
        "composition_risk": "高",
        "terms": {
            "MSigDB_Hallmark_2020": [
                "Epithelial Mesenchymal Transition",
                "TGF-beta Signaling",
                "Angiogenesis",
            ],
            "GO_Biological_Process_2026": [
                "Extracellular Matrix Organization (GO:",
                "Collagen Fibril Organization (GO:",
                "Wound Healing (GO:",
                "Regulation of Cell Migration (GO:",
            ],
            "Reactome_Pathways_2024": [
                "Extracellular Matrix Organization",
                "Collagen Formation",
                "Collagen Degradation",
                "ECM Proteoglycans",
            ],
        },
        "interpretation_boundary": "ESCC bulk 中极强但混杂风险高；只作为背景、分层或校正轴，除非后续出现非泛基质的独立证据。",
    },
    {
        "axis_id": "A3",
        "axis_name_cn": "增殖/复制-细胞周期候选轴",
        "axis_role": "泛癌背景/校正轴",
        "composition_risk": "中高",
        "terms": {
            "MSigDB_Hallmark_2020": [
                "E2F Targets",
                "G2-M Checkpoint",
                "Mitotic Spindle",
                "MYC Targets V1",
                "MYC Targets V2",
            ],
            "GO_Biological_Process_2026": [
                "DNA Replication (GO:",
                "Mitotic Nuclear Division (GO:",
                "Chromosome Segregation (GO:",
                "Cell Cycle G2/M Phase Transition (GO:",
            ],
            "Reactome_Pathways_2024": [
                "Cell Cycle",
                "DNA Replication",
                "Mitotic Prometaphase",
            ],
        },
        "interpretation_boundary": "可用于肿瘤上皮增殖状态和模型性能基线，但不能直接作为 ESCC 特异机制。",
    },
    {
        "axis_id": "A4",
        "axis_name_cn": "鳞状上皮分化/屏障候选轴",
        "axis_role": "组织组成/分化背景轴",
        "composition_risk": "高",
        "terms": {
            "GO_Biological_Process_2026": [
                "Keratinocyte Differentiation (GO:",
                "Epidermis Development (GO:",
                "Epidermal Cell Differentiation (GO:",
                "Cornification (GO:",
                "Keratinization (GO:",
                "Skin Development (GO:",
            ],
            "Reactome_Pathways_2024": [
                "Formation of the Cornified Envelope",
                "Keratinization",
            ],
        },
        "interpretation_boundary": "很可能反映正常鳞状上皮比例或分化状态下降；后续必须用上皮内分层而不是 bulk 直接解释。",
    },
    {
        "axis_id": "A5",
        "axis_name_cn": "代谢/脂质-转运候选轴",
        "axis_role": "候选主轴并行复核",
        "composition_risk": "中",
        "terms": {
            "MSigDB_Hallmark_2020": [
                "Fatty Acid Metabolism",
                "Bile Acid Metabolism",
                "Cholesterol Homeostasis",
                "Xenobiotic Metabolism",
                "Glycolysis",
                "Oxidative Phosphorylation",
            ],
            "GO_Biological_Process_2026": [
                "Lipid Metabolic Process (GO:",
                "Steroid Metabolic Process (GO:",
                "Organic Anion Transport (GO:",
                "Carboxylic Acid Transport (GO:",
            ],
            "Reactome_Pathways_2024": [
                "Metabolism of Lipids",
                "Cholesterol Biosynthesis",
                "ABC Transporters in Lipid Homeostasis",
                "Transport of Small Molecules",
            ],
        },
        "interpretation_boundary": "若与特定 tumor-associated module 和外部验证稳定耦合，可作为非增殖/非基质的候选方向；仍需排除正常组织代谢差异。",
    },
    {
        "axis_id": "A6",
        "axis_name_cn": "肿瘤应激/p53-KRAS-缺氧候选轴",
        "axis_role": "候选主轴并行复核",
        "composition_risk": "中",
        "terms": {
            "MSigDB_Hallmark_2020": [
                "p53 Pathway",
                "KRAS Signaling Up",
                "KRAS Signaling Dn",
                "Hypoxia",
                "Apoptosis",
                "Reactive Oxygen Species Pathway",
            ],
            "GO_Biological_Process_2026": [
                "Response to Oxidative Stress (GO:",
                "Regulation of Apoptotic Process (GO:",
                "Cellular Response to Hypoxia (GO:",
            ],
            "Reactome_Pathways_2024": [
                "Cellular Responses to Stress",
                "TP53 Regulates Transcription of Cell Death Genes",
                "Cellular Response to Hypoxia",
            ],
        },
        "interpretation_boundary": "优先作为候选轴，不提前命名为具体机制；若被单一角蛋白或泛应激牵引，应降级。",
    },
]


def fetch_library(library: str) -> dict[str, set[str]]:
    params = urllib.parse.urlencode({"mode": "text", "libraryName": library})
    request = urllib.request.Request(
        f"{ENRICHR_LIBRARY_URL}?{params}",
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        text = response.read().decode("utf-8", errors="replace")
    gene_sets: dict[str, set[str]] = {}
    for line in text.splitlines():
        parts = [part.strip() for part in line.split("\t") if part.strip()]
        if len(parts) < 3:
            continue
        gene_sets[parts[0]] = {gene.upper() for gene in parts[1:] if gene}
    return gene_sets


def collect_axis_gene_sets() -> tuple[pd.DataFrame, pd.DataFrame]:
    libraries = sorted({lib for axis in AXIS_DEFINITIONS for lib in axis["terms"]})
    library_data: dict[str, dict[str, set[str]]] = {}
    for library in libraries:
        library_data[library] = fetch_library(library)

    gene_rows: list[dict[str, object]] = []
    term_rows: list[dict[str, object]] = []
    access_date = date.today().isoformat()
    for axis in AXIS_DEFINITIONS:
        for library, requested_terms in axis["terms"].items():
            available = library_data[library]
            for requested in requested_terms:
                matches = [
                    term_name
                    for term_name in available
                    if term_name.lower() == requested.lower() or requested.lower() in term_name.lower()
                ]
                if not matches:
                    term_rows.append(
                        {
                            "axis_id": axis["axis_id"],
                            "axis_name_cn": axis["axis_name_cn"],
                            "source_library": library,
                            "requested_term": requested,
                            "matched_term": "",
                            "matched_gene_count": 0,
                            "api_access_date": access_date,
                        }
                    )
                    continue
                for matched in sorted(matches):
                    genes = sorted(available[matched])
                    term_rows.append(
                        {
                            "axis_id": axis["axis_id"],
                            "axis_name_cn": axis["axis_name_cn"],
                            "source_library": library,
                            "requested_term": requested,
                            "matched_term": matched,
                            "matched_gene_count": len(genes),
                            "api_access_date": access_date,
                        }
                    )
                    for gene in genes:
                        gene_rows.append(
                            {
                                "axis_id": axis["axis_id"],
                                "axis_name_cn": axis["axis_name_cn"],
                                "axis_role": axis["axis_role"],
                                "composition_risk": axis["composition_risk"],
                                "source_library": library,
                                "source_term": matched,
                                "gene_symbol": gene,
                                "api_access_date": access_date,
                                "interpretation_boundary": axis["interpretation_boundary"],
                            }
                        )
    gene_df = pd.DataFrame(gene_rows).drop_duplicates()
    term_df = pd.DataFrame(term_rows).drop_duplicates()
    return gene_df, term_df


def representative_terms(values: pd.Series, limit: int = 5) -> str:
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values.dropna().astype(str):
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
        if len(ordered) >= limit:
            break
    return " | ".join(ordered)


def rank_genes(df: pd.DataFrame, limit: int = 24) -> str:
    if df.empty:
        return ""
    ranked = df.copy()
    ranked["abs_module_membership_cor"] = pd.to_numeric(ranked["abs_module_membership_cor"], errors="coerce").fillna(0)
    ranked["discovery_fdr_bh"] = pd.to_numeric(ranked["discovery_fdr_bh"], errors="coerce").fillna(1)
    ranked = ranked.sort_values(
        ["validation_tier", "abs_module_membership_cor", "discovery_fdr_bh", "gene_symbol"],
        ascending=[True, False, True, True],
    )
    return ";".join(ranked["gene_symbol"].drop_duplicates().head(limit).tolist())


def count_score(n: int) -> float:
    if n <= 0:
        return 0.0
    if 10 <= n <= 80:
        return 1.0
    if n < 10:
        return n / 10.0
    return max(0.1, 80.0 / n)


def risk_penalty(risk: str) -> float:
    return {"高": 0.35, "中高": 0.25, "中": 0.10, "低": 0.0}.get(risk, 0.15)


def log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return float("-inf")
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def hypergeom_sf(k: int, population: int, successes: int, draws: int) -> float:
    upper = min(successes, draws)
    if k > upper:
        return 0.0
    logs = [
        log_comb(successes, i) + log_comb(population - successes, draws - i) - log_comb(population, draws)
        for i in range(k, upper + 1)
    ]
    max_log = max(logs)
    return float(math.exp(max_log) * sum(math.exp(value - max_log) for value in logs))


def bh_fdr(values: list[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    adjusted = [1.0] * n
    running = 1.0
    for rank, (idx, value) in enumerate(reversed(indexed), start=1):
        original_rank = n - rank + 1
        running = min(running, value * n / original_rank)
        adjusted[idx] = min(1.0, running)
    return adjusted


def build_intersections(axis_gene_sets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    stable = pd.read_csv(RESULTS / "stable_candidate_gene_evidence.csv")
    modules = pd.read_csv(RESULTS / "wgcna_trait_modules.csv")
    membership = pd.read_csv(RESULTS / "wgcna_gene_membership.csv")

    primary = stable[stable["validation_tier"].eq("primary_core_validated")].copy()
    trait_module_ids = set(modules.loc[modules["tumor_fdr"] < 0.05, "module_id"])
    trait_membership = membership[membership["module_id"].isin(trait_module_ids)].copy()
    primary_trait = trait_membership.merge(
        primary[
            [
                "gene_symbol",
                "validation_tier",
                "discovery_direction",
                "discovery_log2_fc",
                "discovery_fdr_bh",
                "gse23400_gpl96_log2_fc",
                "gse23400_gpl96_fdr_bh",
                "gse75241_log2_fc",
                "gse75241_fdr_bh",
            ]
        ],
        on="gene_symbol",
        how="inner",
        suffixes=("", "_primary"),
    )

    axis_unique = axis_gene_sets.drop_duplicates(["axis_id", "gene_symbol"]).copy()
    all_candidates = primary_trait.merge(axis_unique, on="gene_symbol", how="inner")
    all_candidates = all_candidates.merge(
        modules[
            [
                "module_id",
                "module_gene_count",
                "primary_core_overlap_count",
                "tumor_correlation",
                "tumor_fdr",
                "module_direction",
            ]
        ],
        on="module_id",
        how="left",
    )
    source_terms = axis_gene_sets.groupby(["axis_id", "gene_symbol"])["source_term"].apply(lambda s: representative_terms(s, 6)).reset_index()
    all_candidates = all_candidates.drop(columns=["source_term"]).merge(source_terms, on=["axis_id", "gene_symbol"], how="left")
    all_candidates = all_candidates.drop_duplicates(["axis_id", "gene_symbol", "module_id"]).sort_values(
        ["axis_id", "module_id", "discovery_fdr_bh", "gene_symbol"]
    )

    universe = set(primary_trait["gene_symbol"])
    module_primary_sets = {
        module_id: set(sub["gene_symbol"])
        for module_id, sub in primary_trait.groupby("module_id")
    }
    axis_gene_sets_in_universe = {
        axis_id: set(axis_unique[axis_unique["axis_id"].eq(axis_id)]["gene_symbol"]) & universe
        for axis_id in axis_unique["axis_id"].drop_duplicates()
    }
    enrichment_rows: list[dict[str, object]] = []
    population = len(universe)
    for axis_id, axis_genes in axis_gene_sets_in_universe.items():
        successes = len(axis_genes)
        for module_id, module_genes in module_primary_sets.items():
            overlap = axis_genes & module_genes
            draws = len(module_genes)
            p_value = hypergeom_sf(len(overlap), population, successes, draws) if population and successes and draws else 1.0
            enrichment_rows.append(
                {
                    "axis_id": axis_id,
                    "module_id": module_id,
                    "axis_genes_in_primary_trait_universe": successes,
                    "module_primary_core_genes": draws,
                    "overlap_candidate_genes": len(overlap),
                    "population_primary_trait_genes": population,
                    "hypergeometric_p_value": p_value,
                    "overlap_genes": ";".join(sorted(overlap)),
                }
            )
    module_enrichment = pd.DataFrame(enrichment_rows)
    if not module_enrichment.empty:
        module_enrichment["axis_module_fdr"] = bh_fdr(module_enrichment["hypergeometric_p_value"].tolist())
    else:
        module_enrichment["axis_module_fdr"] = []
    module_enrichment = module_enrichment.merge(
        modules[["module_id", "tumor_correlation", "tumor_fdr", "module_direction"]],
        on="module_id",
        how="left",
    )
    enriched_pairs = module_enrichment[
        (module_enrichment["axis_module_fdr"] < 0.05) & (module_enrichment["overlap_candidate_genes"] >= 3)
    ][["axis_id", "module_id"]].drop_duplicates()
    if enriched_pairs.empty:
        focused_candidates = all_candidates.iloc[0:0].copy()
    else:
        focused_candidates = all_candidates.merge(enriched_pairs, on=["axis_id", "module_id"], how="inner")
    focused_candidates = focused_candidates.merge(
        module_enrichment[["axis_id", "module_id", "axis_module_fdr", "overlap_candidate_genes"]],
        on=["axis_id", "module_id"],
        how="left",
    )
    focused_candidates = focused_candidates.sort_values(["axis_id", "axis_module_fdr", "module_id", "discovery_fdr_bh", "gene_symbol"])

    module_counts = focused_candidates.groupby(["axis_id", "module_id"])["gene_symbol"].nunique().reset_index(name="candidate_count_in_module")
    top_module_text: dict[str, str] = {}
    for axis_id, sub in module_counts.groupby("axis_id"):
        sub = sub.sort_values("candidate_count_in_module", ascending=False)
        top_module_text[axis_id] = ";".join(f"{row.module_id}:{int(row.candidate_count_in_module)}" for row in sub.head(6).itertuples())

    summary_rows: list[dict[str, object]] = []
    axis_meta = {axis["axis_id"]: axis for axis in AXIS_DEFINITIONS}
    for axis_id, axis_genes in axis_unique.groupby("axis_id"):
        axis = axis_meta[axis_id]
        all_sub = all_candidates[all_candidates["axis_id"].eq(axis_id)].copy()
        sub = focused_candidates[focused_candidates["axis_id"].eq(axis_id)].copy()
        n = int(sub["gene_symbol"].nunique())
        all_n = int(all_sub["gene_symbol"].nunique())
        modules_hit = int(sub["module_id"].nunique()) if n else 0
        up_count = int(sub[sub["discovery_direction"].eq("up_in_tumor")]["gene_symbol"].nunique()) if n else 0
        down_count = int(sub[sub["discovery_direction"].eq("down_in_tumor")]["gene_symbol"].nunique()) if n else 0
        module_focus = 0.0
        if n:
            max_module = module_counts[module_counts["axis_id"].eq(axis_id)]["candidate_count_in_module"].max()
            module_focus = float(max_module / n)
        role_bonus = 0.10 if "候选主轴" in axis["axis_role"] else 0.0
        score = max(
            0.0,
            min(
                1.0,
                0.45 * count_score(n)
                + 0.20 * min(1.0, modules_hit / 4.0)
                + 0.15 * module_focus
                + role_bonus
                - risk_penalty(axis["composition_risk"]),
            ),
        )
        summary_rows.append(
            {
                "axis_id": axis_id,
                "axis_name_cn": axis["axis_name_cn"],
                "axis_role": axis["axis_role"],
                "composition_risk": axis["composition_risk"],
                "prior_axis_gene_count": int(axis_genes["gene_symbol"].nunique()),
                "all_three_way_candidate_gene_count": all_n,
                "axis_enriched_module_count": modules_hit,
                "candidate_gene_count": n,
                "candidate_up_in_tumor_count": up_count,
                "candidate_down_in_tumor_count": down_count,
                "trait_modules_hit_count": modules_hit,
                "top_modules_by_candidate_count": top_module_text.get(axis_id, ""),
                "module_focus_fraction": round(module_focus, 4),
                "review_priority_score": round(score, 4),
                "top_candidate_genes": rank_genes(sub),
                "representative_source_terms": representative_terms(axis_genes["source_term"], 6),
                "interpretation_boundary": axis["interpretation_boundary"],
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(
        ["review_priority_score", "candidate_gene_count"], ascending=[False, False]
    )
    summary["priority_rank"] = range(1, summary.shape[0] + 1)
    summary["priority_tier"] = summary.apply(
        lambda row: (
            "暂不进入下一轮"
            if row["candidate_gene_count"] == 0
            else "作为背景/校正轴保留"
            if "校正轴" in str(row["axis_role"])
            else "作为背景/校正轴保留"
            if row["composition_risk"] == "高"
            else
            "优先进入 PPI/机器学习复核"
            if row["review_priority_score"] >= 0.50 and row["candidate_gene_count"] >= 10 and row["composition_risk"] != "高"
            else "并行观察"
        ),
        axis=1,
    )
    return all_candidates, focused_candidates, module_enrichment, summary


def text_width(value: object, font_size: int = 13) -> float:
    width = 0.0
    for ch in str(value):
        width += font_size * (1.0 if ord(ch) > 127 else 0.55)
    return width


def wrap_text(value: object, max_width: int, font_size: int = 13) -> list[str]:
    parts = str(value).replace("；", "； ").replace("，", "， ").replace("。", "。 ").replace("|", "| ").split()
    lines: list[str] = []
    current = ""
    for part in parts:
        candidate = part if not current else current + " " + part
        if text_width(candidate, font_size) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = part
    if current:
        lines.append(current)
    return lines or [str(value)]


def svg_text(svg: list[str], x: float, y: float, value: object, size: int = 13, weight: str = "400", fill: str = "#1f2933", anchor: str = "start") -> None:
    svg.append(
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}">{html.escape(str(value))}</text>'
    )


def rect(svg: list[str], x: float, y: float, w: float, h: float, fill: str, stroke: str = "#d8dee8") -> None:
    svg.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1"/>')


def score_color(score: float) -> str:
    low = (240, 244, 247)
    high = (45, 101, 116)
    score = max(0.0, min(1.0, score))
    rgb = tuple(round(low[i] + (high[i] - low[i]) * score) for i in range(3))
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"


def draw_summary_svg(summary: pd.DataFrame, path: Path) -> None:
    summary = summary.fillna("")
    rows = summary.sort_values("priority_rank").to_dict("records")
    width = 1460
    top = 132
    row_h = 138
    height = top + len(rows) * row_h + 94
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:"Songti SC","SimSun","Times New Roman",serif;}</style>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    svg_text(svg, 42, 42, "ESCC 先验轴交集面板", 25, "700")
    svg_text(svg, 42, 72, "聚焦定义：primary_core_validated ∩ axis-enriched tumor module ∩ curated prior-axis genes。", 13, "400", "#52606d")
    svg_text(svg, 42, 104, "候选轴", 13, "700")
    svg_text(svg, 470, 104, "候选基因", 13, "700", anchor="middle")
    svg_text(svg, 575, 104, "模块", 13, "700", anchor="middle")
    svg_text(svg, 675, 104, "复核分", 13, "700", anchor="middle")
    svg_text(svg, 742, 104, "代表基因与边界", 13, "700")

    for i, row in enumerate(rows):
        y = top + i * row_h
        rect(svg, 32, y - 28, width - 64, row_h - 14, "#fbfcfd" if i % 2 == 0 else "#ffffff", "#e1e7ef")
        svg_text(svg, 48, y - 4, f'{row["priority_rank"]}. {row["axis_id"]}  {row["axis_name_cn"]}', 15, "700")
        svg_text(svg, 48, y + 22, row["priority_tier"], 12, "700", "#2f6f4e" if "优先" in row["priority_tier"] else "#7a3e2f")
        svg_text(svg, 48, y + 44, f'角色：{row["axis_role"]}；混杂风险：{row["composition_risk"]}', 12, "400", "#52606d")
        for j, line in enumerate(wrap_text(row["representative_source_terms"], 360, 11)[:2]):
            svg_text(svg, 48, y + 67 + j * 16, line, 11, "400", "#6b7280")

        rect(svg, 430, y - 18, 80, 46, "#eef2f6")
        svg_text(svg, 470, y + 10, int(row["candidate_gene_count"]), 16, "700", "#1f2933", "middle")
        rect(svg, 535, y - 18, 80, 46, "#eef2f6")
        svg_text(svg, 575, y + 10, int(row["trait_modules_hit_count"]), 16, "700", "#1f2933", "middle")
        score = float(row["review_priority_score"])
        rect(svg, 635, y - 18, 80, 46, score_color(score))
        svg_text(svg, 675, y + 10, f"{score:.2f}", 16, "700", "#ffffff" if score >= 0.55 else "#1f2933", "middle")

        genes = f'代表基因：{row["top_candidate_genes"]}'
        modules = f'模块分布：{row["top_modules_by_candidate_count"]}'
        for j, line in enumerate(wrap_text(genes, 650, 12)[:2]):
            svg_text(svg, 742, y - 8 + j * 17, line, 12, "400", "#344054")
        svg_text(svg, 742, y + 31, modules, 12, "400", "#52606d")
        for j, line in enumerate(wrap_text(row["interpretation_boundary"], 650, 12)[:2]):
            svg_text(svg, 742, y + 55 + j * 17, line, 12, "400", "#6b7280")

    svg_text(svg, 42, height - 38, "边界：本图用于选择后续 PPI/机器学习入口，不等于机制定论；高混杂轴默认作为校正和解释背景。", 13, "700", "#334e68")
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    axis_gene_sets, source_terms = collect_axis_gene_sets()
    all_candidates, focused_candidates, module_enrichment, summary = build_intersections(axis_gene_sets)

    axis_gene_sets.to_csv(RESULTS / "prior_axis_gene_sets.csv", index=False)
    source_terms.to_csv(RESULTS / "prior_axis_source_terms.csv", index=False)
    all_candidates.to_csv(RESULTS / "prior_axis_all_three_way_candidate_genes.csv", index=False)
    focused_candidates.to_csv(RESULTS / "prior_axis_candidate_genes.csv", index=False)
    module_enrichment.to_csv(RESULTS / "prior_axis_module_enrichment.csv", index=False)
    summary.to_csv(RESULTS / "prior_axis_intersection_summary.csv", index=False)
    draw_summary_svg(summary, FIGURES / "prior_axis_intersection.svg")

    print(
        "prior_axis_intersection",
        f"axes={summary.shape[0]}",
        "top_axis=" + str(summary.iloc[0]["axis_id"]) if not summary.empty else "top_axis=none",
        "top_candidates=" + str(int(summary.iloc[0]["candidate_gene_count"])) if not summary.empty else "top_candidates=0",
    )


if __name__ == "__main__":
    main()
