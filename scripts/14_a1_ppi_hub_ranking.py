#!/usr/bin/env python3
from __future__ import annotations

import html
import math
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from io import StringIO
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
STRING_API = "https://string-db.org/api/tsv"
CALLER_IDENTITY = "escc_public_analysis_a1_ppi"
REQUIRED_SCORE = 400


SIGNAL_LABELS = {
    "interferon_antiviral": {"IFI30", "IFI35", "IFI44L", "IFI6", "IFIT1", "ISG15", "HERC5", "DDX60", "RSAD2", "PARP12"},
    "chemokine_inflammation": {"CXCL1", "CXCL6", "TNFAIP6", "MFHAS1", "PLA2G7", "APOE", "PANX1", "CHST2", "PROCR"},
    "matrix_remodeling": {"COL1A2", "COL3A1", "FN1", "TNC", "THY1", "ITGAV", "MMP2", "MMP9", "MMP13", "SERPINE1", "PLAUR", "F2R"},
    "growth_stress_response": {"INHBA", "PMEPA1", "TWIST1", "IRS1", "LPCAT1"},
}

SIGNAL_COLORS = {
    "interferon_antiviral": "#3567a8",
    "chemokine_inflammation": "#3a8366",
    "matrix_remodeling": "#a04f3c",
    "growth_stress_response": "#7d5ca8",
    "other": "#6b7280",
}


def request_tsv(method: str, params: dict[str, object]) -> pd.DataFrame:
    url = f"{STRING_API}/{method}?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=120) as response:
        text = response.read().decode("utf-8", errors="replace")
    if not text.strip():
        return pd.DataFrame()
    return pd.read_csv(StringIO(text), sep="\t")


def load_a1_candidates() -> pd.DataFrame:
    candidates = pd.read_csv(RESULTS / "prior_axis_candidate_genes.csv")
    a1 = candidates[candidates["axis_id"].eq("A1")].copy()
    a1 = a1.sort_values(["axis_module_fdr", "discovery_fdr_bh", "gene_symbol"])
    a1 = a1.drop_duplicates("gene_symbol", keep="first").reset_index(drop=True)
    return a1


def map_string_ids(genes: list[str]) -> pd.DataFrame:
    mapping = request_tsv(
        "get_string_ids",
        {
            "identifiers": "\r".join(genes),
            "species": 9606,
            "caller_identity": CALLER_IDENTITY,
        },
    )
    if mapping.empty:
        return pd.DataFrame(columns=["query_gene_symbol", "stringId", "preferredName", "annotation", "mapping_status"])
    mapping = mapping.sort_values(["queryIndex", "preferredName"]).drop_duplicates("queryIndex", keep="first")
    mapping["query_gene_symbol"] = [genes[int(i)] for i in mapping["queryIndex"]]
    mapping["mapping_status"] = "mapped"
    mapped = set(mapping["query_gene_symbol"])
    missing = pd.DataFrame(
        [
            {
                "queryIndex": genes.index(gene),
                "query_gene_symbol": gene,
                "stringId": "",
                "ncbiTaxonId": "",
                "taxonName": "",
                "preferredName": "",
                "annotation": "",
                "mapping_status": "not_mapped",
            }
            for gene in genes
            if gene not in mapped
        ]
    )
    if not missing.empty:
        mapping = pd.concat([mapping, missing], ignore_index=True, sort=False)
    return mapping.sort_values("queryIndex").reset_index(drop=True)


def fetch_network_edges(genes: list[str]) -> pd.DataFrame:
    edges = request_tsv(
        "network",
        {
            "identifiers": "\r".join(genes),
            "species": 9606,
            "required_score": REQUIRED_SCORE,
            "caller_identity": CALLER_IDENTITY,
        },
    )
    if edges.empty:
        return pd.DataFrame(
            columns=[
                "gene_a",
                "gene_b",
                "string_id_a",
                "string_id_b",
                "combined_score",
                "nscore",
                "fscore",
                "pscore",
                "ascore",
                "escore",
                "dscore",
                "tscore",
            ]
        )
    input_genes = set(genes)
    edges = edges.rename(
        columns={
            "preferredName_A": "gene_a",
            "preferredName_B": "gene_b",
            "stringId_A": "string_id_a",
            "stringId_B": "string_id_b",
            "score": "combined_score",
        }
    )
    edges = edges[edges["gene_a"].isin(input_genes) & edges["gene_b"].isin(input_genes)].copy()
    for column in ["combined_score", "nscore", "fscore", "pscore", "ascore", "escore", "dscore", "tscore"]:
        if column in edges.columns:
            edges[column] = pd.to_numeric(edges[column], errors="coerce").fillna(0.0)
    return edges[
        [
            "gene_a",
            "gene_b",
            "string_id_a",
            "string_id_b",
            "combined_score",
            "nscore",
            "fscore",
            "pscore",
            "ascore",
            "escore",
            "dscore",
            "tscore",
        ]
    ].sort_values(["combined_score", "gene_a", "gene_b"], ascending=[False, True, True])


def fetch_ppi_enrichment(genes: list[str]) -> pd.DataFrame:
    enrichment = request_tsv(
        "ppi_enrichment",
        {
            "identifiers": "\r".join(genes),
            "species": 9606,
            "caller_identity": CALLER_IDENTITY,
        },
    )
    return enrichment


def graph_adjacency(genes: list[str], edges: pd.DataFrame) -> dict[str, set[str]]:
    adjacency = {gene: set() for gene in genes}
    for row in edges.itertuples(index=False):
        adjacency[row.gene_a].add(row.gene_b)
        adjacency[row.gene_b].add(row.gene_a)
    return adjacency


def weighted_degrees(genes: list[str], edges: pd.DataFrame) -> dict[str, float]:
    weights = {gene: 0.0 for gene in genes}
    for row in edges.itertuples(index=False):
        score = float(row.combined_score)
        weights[row.gene_a] += score
        weights[row.gene_b] += score
    return weights


def betweenness_centrality(genes: list[str], adjacency: dict[str, set[str]]) -> dict[str, float]:
    centrality = {gene: 0.0 for gene in genes}
    for source in genes:
        stack: list[str] = []
        predecessors = {gene: [] for gene in genes}
        sigma = {gene: 0.0 for gene in genes}
        distance = {gene: -1 for gene in genes}
        sigma[source] = 1.0
        distance[source] = 0
        queue: deque[str] = deque([source])
        while queue:
            vertex = queue.popleft()
            stack.append(vertex)
            for neighbor in sorted(adjacency[vertex]):
                if distance[neighbor] < 0:
                    queue.append(neighbor)
                    distance[neighbor] = distance[vertex] + 1
                if distance[neighbor] == distance[vertex] + 1:
                    sigma[neighbor] += sigma[vertex]
                    predecessors[neighbor].append(vertex)
        dependency = {gene: 0.0 for gene in genes}
        while stack:
            vertex = stack.pop()
            for predecessor in predecessors[vertex]:
                if sigma[vertex]:
                    dependency[predecessor] += (sigma[predecessor] / sigma[vertex]) * (1 + dependency[vertex])
            if vertex != source:
                centrality[vertex] += dependency[vertex]
    if len(genes) > 2:
        scale = 1 / ((len(genes) - 1) * (len(genes) - 2))
        centrality = {gene: value * scale for gene, value in centrality.items()}
    return centrality


def normalized(values: pd.Series) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce").fillna(0.0)
    max_value = values.max()
    if max_value <= 0:
        return values * 0.0
    return values / max_value


def capped_neg_log10(value: object, cap: float = 12.0) -> float:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric) or numeric <= 0:
        return cap
    return min(cap, -math.log10(max(float(numeric), 1e-300)))


def mean_capped_fdr_score(row: pd.Series) -> float:
    columns = ["discovery_fdr_bh", "gse23400_gpl96_fdr_bh", "gse75241_fdr_bh"]
    return sum(capped_neg_log10(row[column]) for column in columns) / (12.0 * len(columns))


def mean_log2fc_score(row: pd.Series) -> float:
    columns = ["discovery_log2_fc", "gse23400_gpl96_log2_fc", "gse75241_log2_fc"]
    values = [abs(float(row[column])) for column in columns if not pd.isna(row[column])]
    return min(1.0, sum(values) / max(1, len(values)) / 2.5)


def signal_label(gene: str) -> str:
    for label, genes in SIGNAL_LABELS.items():
        if gene in genes:
            return label
    return "other"


def build_ranking(candidates: pd.DataFrame, mapping: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    genes = candidates["gene_symbol"].tolist()
    adjacency = graph_adjacency(genes, edges)
    weighted = weighted_degrees(genes, edges)
    betweenness = betweenness_centrality(genes, adjacency)
    rows: list[dict[str, object]] = []
    mapping_by_gene = mapping.set_index("query_gene_symbol").to_dict("index") if not mapping.empty else {}
    for row in candidates.itertuples(index=False):
        gene = row.gene_symbol
        mapping_row = mapping_by_gene.get(gene, {})
        rows.append(
            {
                "gene_symbol": gene,
                "signal_label": signal_label(gene),
                "string_id": mapping_row.get("stringId", ""),
                "string_preferred_name": mapping_row.get("preferredName", ""),
                "string_mapping_status": mapping_row.get("mapping_status", "not_mapped"),
                "degree": len(adjacency[gene]),
                "weighted_degree": round(weighted[gene], 6),
                "betweenness": round(betweenness[gene], 6),
                "module_id": row.module_id,
                "abs_module_membership_cor": row.abs_module_membership_cor,
                "discovery_log2_fc": row.discovery_log2_fc,
                "discovery_fdr_bh": row.discovery_fdr_bh,
                "gse23400_gpl96_log2_fc": row.gse23400_gpl96_log2_fc,
                "gse23400_gpl96_fdr_bh": row.gse23400_gpl96_fdr_bh,
                "gse75241_log2_fc": row.gse75241_log2_fc,
                "gse75241_fdr_bh": row.gse75241_fdr_bh,
                "axis_module_fdr": row.axis_module_fdr,
                "source_term": row.source_term,
            }
        )
    ranking = pd.DataFrame(rows)
    ranking["degree_norm"] = normalized(ranking["degree"])
    ranking["weighted_degree_norm"] = normalized(ranking["weighted_degree"])
    ranking["betweenness_norm"] = normalized(ranking["betweenness"])
    ranking["ppi_hub_score"] = (
        0.60 * ranking["weighted_degree_norm"]
        + 0.25 * ranking["degree_norm"]
        + 0.15 * ranking["betweenness_norm"]
    )
    ranking["validation_fdr_score"] = ranking.apply(mean_capped_fdr_score, axis=1)
    ranking["log2fc_score"] = ranking.apply(mean_log2fc_score, axis=1)
    ranking["integrated_priority_score"] = (
        0.45 * ranking["ppi_hub_score"]
        + 0.20 * pd.to_numeric(ranking["abs_module_membership_cor"], errors="coerce").fillna(0.0)
        + 0.20 * ranking["validation_fdr_score"]
        + 0.15 * ranking["log2fc_score"]
    )
    ranking["ppi_rank"] = ranking["ppi_hub_score"].rank(method="first", ascending=False).astype(int)
    ranking["integrated_rank"] = ranking["integrated_priority_score"].rank(method="first", ascending=False).astype(int)
    ranking["shortlist_tier"] = ranking["integrated_rank"].apply(lambda rank: "A1_PPI_shortlist" if rank <= 10 else "A1_background_candidate")
    ranking = ranking.sort_values(["integrated_rank", "ppi_rank", "gene_symbol"]).reset_index(drop=True)
    balanced_genes = set(ranking.loc[ranking["integrated_rank"] <= 10, "gene_symbol"])
    for label, sub in ranking[ranking["signal_label"].ne("matrix_remodeling")].groupby("signal_label"):
        balanced_genes.update(sub.sort_values("integrated_rank")["gene_symbol"].head(3).tolist())
    ranking["balanced_review_shortlist"] = ranking["gene_symbol"].isin(balanced_genes)
    ranking["balanced_review_reason"] = ranking.apply(
        lambda row: (
            "global_top10"
            if row["integrated_rank"] <= 10
            else f"top_nonmatrix_{row['signal_label']}"
            if row["balanced_review_shortlist"]
            else "not_shortlisted"
        ),
        axis=1,
    )
    return ranking


def build_summary(ranking: pd.DataFrame, edges: pd.DataFrame, enrichment: pd.DataFrame) -> pd.DataFrame:
    signal_counts = ranking.groupby("signal_label")["gene_symbol"].nunique().to_dict()
    shortlist = ranking[ranking["shortlist_tier"].eq("A1_PPI_shortlist")]
    top_by_signal = (
        shortlist.sort_values(["signal_label", "integrated_rank"])
        .groupby("signal_label")["gene_symbol"]
        .apply(lambda genes: ";".join(genes.head(5)))
        .to_dict()
    )
    balanced = ranking[ranking["balanced_review_shortlist"]].sort_values("integrated_rank")
    ppi_row = enrichment.iloc[0].to_dict() if not enrichment.empty else {}
    return pd.DataFrame(
        [
            {
                "input_gene_count": int(ranking.shape[0]),
                "mapped_gene_count": int(ranking["string_mapping_status"].eq("mapped").sum()),
                "string_required_score": REQUIRED_SCORE,
                "ppi_edge_count": int(edges.shape[0]),
                "ppi_average_node_degree": ppi_row.get("average_node_degree", ""),
                "ppi_expected_edges": ppi_row.get("expected_number_of_edges", ""),
                "ppi_enrichment_p_value": ppi_row.get("p_value", ""),
                "top10_integrated_genes": ";".join(shortlist.sort_values("integrated_rank")["gene_symbol"].tolist()),
                "top10_signal_labels": ";".join(f"{key}:{value}" for key, value in sorted(shortlist["signal_label"].value_counts().to_dict().items())),
                "balanced_review_gene_count": int(balanced.shape[0]),
                "balanced_review_genes": ";".join(balanced["gene_symbol"].tolist()),
                "balanced_review_signal_labels": ";".join(f"{key}:{value}" for key, value in sorted(balanced["signal_label"].value_counts().to_dict().items())),
                "all_signal_label_counts": ";".join(f"{key}:{value}" for key, value in sorted(signal_counts.items())),
                "top_shortlist_by_signal": ";".join(f"{key}:{value}" for key, value in sorted(top_by_signal.items())),
                "interpretation_boundary": "STRING PPI favors well-studied ECM/remodeling proteins, so hub rank is used as one evidence layer and not as a mechanism conclusion.",
            }
        ]
    )


def edge_lookup(edges: pd.DataFrame) -> dict[tuple[str, str], float]:
    lookup: dict[tuple[str, str], float] = {}
    for row in edges.itertuples(index=False):
        lookup[tuple(sorted([row.gene_a, row.gene_b]))] = float(row.combined_score)
    return lookup


def circle_layout(nodes: list[str], ranking: pd.DataFrame) -> dict[str, tuple[float, float]]:
    center_x, center_y = 650.0, 420.0
    radii = {
        "matrix_remodeling": 250.0,
        "chemokine_inflammation": 190.0,
        "interferon_antiviral": 130.0,
        "growth_stress_response": 210.0,
        "other": 280.0,
    }
    offsets = {
        "matrix_remodeling": -0.25 * math.pi,
        "chemokine_inflammation": 0.55 * math.pi,
        "interferon_antiviral": 1.25 * math.pi,
        "growth_stress_response": 0.05 * math.pi,
        "other": 1.75 * math.pi,
    }
    layout: dict[str, tuple[float, float]] = {}
    labels = ranking.set_index("gene_symbol")["signal_label"].to_dict()
    grouped: dict[str, list[str]] = defaultdict(list)
    for gene in nodes:
        grouped[labels.get(gene, "other")].append(gene)
    for label, genes in grouped.items():
        genes = sorted(genes, key=lambda gene: int(ranking.loc[ranking["gene_symbol"].eq(gene), "integrated_rank"].iloc[0]))
        spread = 0.82 * math.pi
        start = offsets.get(label, 0.0) - spread / 2
        if len(genes) == 1:
            angles = [offsets.get(label, 0.0)]
        else:
            angles = [start + spread * idx / (len(genes) - 1) for idx in range(len(genes))]
        radius = radii.get(label, 230.0)
        for angle, gene in zip(angles, genes):
            layout[gene] = (center_x + radius * math.cos(angle), center_y + radius * math.sin(angle))
    return layout


def add_text(svg: list[str], x: float, y: float, text: object, size: int = 13, weight: str = "400", fill: str = "#1f2933", anchor: str = "start") -> None:
    svg.append(
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{html.escape(str(text))}</text>'
    )


def draw_network_svg(ranking: pd.DataFrame, edges: pd.DataFrame, path: Path) -> None:
    width, height = 1320, 900
    nodes = ranking["gene_symbol"].tolist()
    layout = circle_layout(nodes, ranking)
    edge_scores = edge_lookup(edges)
    node_rows = ranking.set_index("gene_symbol").to_dict("index")
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:"Songti SC","SimSun","Times New Roman",serif;} .small{font-size:12px;}</style>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    add_text(svg, 42, 44, "A1 候选基因 STRING PPI/hub 网络", 25, "700")
    add_text(svg, 42, 74, f"输入 36 个 A1 聚焦候选；STRING medium confidence required_score={REQUIRED_SCORE}；节点大小为综合排序，连线粗细为 combined score。", 13, "400", "#52606d")
    for edge in edges.itertuples(index=False):
        x1, y1 = layout[edge.gene_a]
        x2, y2 = layout[edge.gene_b]
        score = float(edge.combined_score)
        stroke_width = 0.8 + 4.0 * score
        opacity = 0.18 + 0.55 * score
        svg.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#6b7280" stroke-width="{stroke_width:.2f}" opacity="{opacity:.2f}"/>'
        )
    for gene in nodes:
        row = node_rows[gene]
        x, y = layout[gene]
        score = float(row["integrated_priority_score"])
        radius = 8.0 + 14.0 * max(0.0, 1.0 - (int(row["integrated_rank"]) - 1) / max(1, ranking.shape[0] - 1))
        fill = SIGNAL_COLORS.get(row["signal_label"], "#6b7280")
        stroke = "#111827" if row["shortlist_tier"] == "A1_PPI_shortlist" else "#ffffff"
        stroke_width = 2.3 if row["shortlist_tier"] == "A1_PPI_shortlist" else 1.0
        svg.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width:.1f}" opacity="0.94">'
            f'<title>{html.escape(gene)} rank={row["integrated_rank"]} score={score:.3f}</title></circle>'
        )
        add_text(svg, x, y - radius - 6, gene, 12 if len(gene) <= 6 else 11, "700", "#1f2933", "middle")
    legend_x, legend_y = 980, 142
    add_text(svg, legend_x, legend_y - 28, "信号标签", 14, "700")
    for idx, (label, color) in enumerate(SIGNAL_COLORS.items()):
        y = legend_y + idx * 26
        svg.append(f'<circle cx="{legend_x:.1f}" cy="{y:.1f}" r="7" fill="{color}"/>')
        add_text(svg, legend_x + 18, y + 4, label, 12, "400", "#344054")
    add_text(svg, 42, height - 58, "边界：PPI hub 偏向已被充分研究的蛋白互作；本图只用于把 A1-36 压缩成下一轮复核短名单。", 13, "700", "#334e68")
    add_text(svg, 42, height - 34, "后续必须用单细胞来源和背景轴校正区分免疫/炎症、基质重塑和肿瘤上皮反应。", 13, "400", "#52606d")
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    candidates = load_a1_candidates()
    genes = candidates["gene_symbol"].tolist()
    mapping = map_string_ids(genes)
    edges = fetch_network_edges(genes)
    enrichment = fetch_ppi_enrichment(genes)
    ranking = build_ranking(candidates, mapping, edges)
    summary = build_summary(ranking, edges, enrichment)

    mapping.to_csv(RESULTS / "a1_string_ppi_mapping.csv", index=False)
    edges.to_csv(RESULTS / "a1_string_ppi_edges.csv", index=False)
    ranking.to_csv(RESULTS / "a1_string_ppi_hub_ranking.csv", index=False)
    ranking[ranking["balanced_review_shortlist"]].to_csv(RESULTS / "a1_string_ppi_review_shortlist.csv", index=False)
    summary.to_csv(RESULTS / "a1_string_ppi_summary.csv", index=False)
    draw_network_svg(ranking, edges, FIGURES / "a1_string_ppi_network.svg")

    print(
        "a1_ppi_hub_ranking",
        f"genes={len(genes)}",
        f"mapped={int(mapping['mapping_status'].eq('mapped').sum()) if not mapping.empty else 0}",
        f"edges={edges.shape[0]}",
        "top10=" + ";".join(ranking.head(10)["gene_symbol"].tolist()),
    )


if __name__ == "__main__":
    main()
