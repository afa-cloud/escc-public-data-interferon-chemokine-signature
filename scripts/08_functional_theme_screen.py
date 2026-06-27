#!/usr/bin/env python3
"""
Screen functional and network-related themes for primary-core validated genes.

This step uses public Enrichr libraries to summarize candidate biological
themes. It is a theme-screening layer only; enriched terms are not treated as
mechanistic conclusions.
"""

from __future__ import annotations

import csv
import json
import math
import urllib.parse
import urllib.request
import uuid
from datetime import date
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

ENRICHR_BASE = "https://maayanlab.cloud/Enrichr"
LIBRARIES = [
    "GO_Biological_Process_2026",
    "Reactome_Pathways_2024",
    "KEGG_2026",
    "MSigDB_Hallmark_2020",
    "WikiPathway_2023_Human",
    "PPI_Hub_Proteins",
    "ChEA_2022",
    "ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X",
]


def post_gene_list(genes: list[str], description: str) -> int:
    boundary = f"----ESCCFormBoundary{uuid.uuid4().hex}"
    fields = {"list": "\n".join(genes), "description": description}
    chunks = []
    for name, value in fields.items():
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{value}\r\n"
            ).encode("utf-8")
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    payload = b"".join(chunks)
    request = urllib.request.Request(
        f"{ENRICHR_BASE}/addList",
        data=payload,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "Mozilla/5.0",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.loads(response.read().decode("utf-8"))
    return int(data["userListId"])


def fetch_enrichment(user_list_id: int, library: str) -> list[list]:
    params = urllib.parse.urlencode({"userListId": user_list_id, "backgroundType": library})
    with urllib.request.urlopen(f"{ENRICHR_BASE}/enrich?{params}", timeout=90) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data.get(library, [])


def clean_genes(values: pd.Series) -> list[str]:
    genes = sorted({str(g).strip() for g in values if str(g).strip() and str(g).strip().lower() != "nan"})
    return genes


def read_gene_sets() -> dict[str, list[str]]:
    candidates = pd.read_csv(RESULTS_DIR / "stable_candidate_gene_evidence.csv")
    core = candidates[candidates["validation_tier"] == "primary_core_validated"].copy()
    return {
        "core_all": clean_genes(core["gene_symbol"]),
        "core_up_in_tumor": clean_genes(core.loc[core["discovery_direction"] == "up_in_tumor", "gene_symbol"]),
        "core_down_in_tumor": clean_genes(core.loc[core["discovery_direction"] == "down_in_tumor", "gene_symbol"]),
    }


def run_enrichr(gene_sets: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    status_rows = []
    enrichment_rows = []
    access_date = date.today().isoformat()
    for gene_set_name, genes in gene_sets.items():
        description = f"ESCC {gene_set_name} primary_core_validated"
        try:
            user_list_id = post_gene_list(genes, description)
            status_rows.append(
                {
                    "gene_set": gene_set_name,
                    "n_genes": len(genes),
                    "api": "Enrichr",
                    "api_access_date": access_date,
                    "status": "submitted",
                    "user_list_id": user_list_id,
                    "genes": ";".join(genes),
                }
            )
        except Exception as exc:  # noqa: BLE001
            status_rows.append(
                {
                    "gene_set": gene_set_name,
                    "n_genes": len(genes),
                    "api": "Enrichr",
                    "api_access_date": access_date,
                    "status": f"submit_failed: {exc}",
                    "user_list_id": "",
                    "genes": ";".join(genes),
                }
            )
            continue

        for library in LIBRARIES:
            try:
                records = fetch_enrichment(user_list_id, library)
            except Exception as exc:  # noqa: BLE001
                enrichment_rows.append(
                    {
                        "gene_set": gene_set_name,
                        "library": library,
                        "rank": "",
                        "term_name": f"fetch_failed: {exc}",
                        "p_value": "",
                        "z_score": "",
                        "combined_score": "",
                        "adjusted_p_value": "",
                        "overlap_count": "",
                        "overlap_genes": "",
                    }
                )
                continue
            for rec in records:
                overlap_genes = rec[5] if len(rec) > 5 and isinstance(rec[5], list) else []
                enrichment_rows.append(
                    {
                        "gene_set": gene_set_name,
                        "library": library,
                        "rank": rec[0],
                        "term_name": rec[1],
                        "p_value": rec[2],
                        "z_score": rec[3],
                        "combined_score": rec[4],
                        "adjusted_p_value": rec[6] if len(rec) > 6 else "",
                        "overlap_count": len(overlap_genes),
                        "overlap_genes": ";".join(overlap_genes),
                    }
                )
    return pd.DataFrame(status_rows), pd.DataFrame(enrichment_rows)


def build_top_terms(enrichment: pd.DataFrame) -> pd.DataFrame:
    df = enrichment.copy()
    numeric_cols = ["rank", "p_value", "z_score", "combined_score", "adjusted_p_value", "overlap_count"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["adjusted_p_value"])
    df = df.sort_values(["gene_set", "library", "adjusted_p_value", "rank"])
    top = df.groupby(["gene_set", "library"], as_index=False, group_keys=False).head(10).copy()
    top["significant_fdr_0.05"] = top["adjusted_p_value"] < 0.05
    return top


def build_screen_summary(top_terms: pd.DataFrame) -> pd.DataFrame:
    rows = []
    labels = {
        "core_up_in_tumor": "上调核心候选",
        "core_down_in_tumor": "下调核心候选",
        "core_all": "全部核心候选",
    }
    function_libraries = {
        "GO_Biological_Process_2026",
        "Reactome_Pathways_2024",
        "KEGG_2026",
        "MSigDB_Hallmark_2020",
        "WikiPathway_2023_Human",
    }
    network_libraries = {
        "PPI_Hub_Proteins",
        "ChEA_2022",
        "ENCODE_and_ChEA_Consensus_TFs_from_ChIP-X",
    }
    for gene_set in ["core_up_in_tumor", "core_down_in_tumor", "core_all"]:
        sub = top_terms[(top_terms["gene_set"] == gene_set) & (top_terms["adjusted_p_value"] < 0.05)].sort_values(
            "adjusted_p_value"
        )
        function_terms = sub[sub["library"].isin(function_libraries)]["term_name"].head(8).astype(str).tolist()
        network_terms = sub[sub["library"].isin(network_libraries)]["term_name"].head(6).astype(str).tolist()
        rows.append(
            {
                "gene_set": gene_set,
                "label_cn": labels[gene_set],
                "significant_top_terms": int(sub.shape[0]),
                "top_function_terms": " | ".join(function_terms),
                "top_network_or_tf_terms": " | ".join(network_terms),
                "boundary": "主题初筛；不能直接解释为机制结论",
            }
        )
    return pd.DataFrame(rows)


def svg_text(x: float, y: float, text: str, size: int = 12, anchor: str = "start", weight: str = "normal", rotate: int | None = None) -> str:
    text = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    transform = "" if rotate is None else f' transform="rotate({rotate} {x:.2f} {y:.2f})"'
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial" font-size="{size}" '
        f'text-anchor="{anchor}" font-weight="{weight}"{transform}>{text}</text>'
    )


def write_library_overview(path: Path, top_terms: pd.DataFrame) -> None:
    df = top_terms.copy()
    counts = (
        df[df["significant_fdr_0.05"]]
        .groupby(["gene_set", "library"])
        .size()
        .reset_index(name="significant_top10_terms")
    )
    gene_sets = ["core_all", "core_up_in_tumor", "core_down_in_tumor"]
    libraries = LIBRARIES
    width, height = 1120, 620
    left, right, top, bottom = 160, 40, 70, 140
    plot_w = width - left - right
    plot_h = height - top - bottom
    cell_w = plot_w / len(libraries)
    cell_h = plot_h / len(gene_sets)
    max_count = 10
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(width / 2, 36, "Functional theme screening overview", 19, "middle", "bold"),
    ]
    for i, gene_set in enumerate(gene_sets):
        y = top + i * cell_h
        parts.append(svg_text(left - 10, y + cell_h / 2 + 5, gene_set, 12, "end", "bold"))
        for j, library in enumerate(libraries):
            x = left + j * cell_w
            hit = counts[(counts["gene_set"] == gene_set) & (counts["library"] == library)]
            value = int(hit["significant_top10_terms"].iloc[0]) if not hit.empty else 0
            intensity = value / max_count
            fill = f"rgb({int(247 - 120 * intensity)},{int(247 - 80 * intensity)},{int(247 - 40 * intensity)})"
            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{cell_w:.2f}" height="{cell_h:.2f}" fill="{fill}" stroke="white"/>'
            )
            parts.append(svg_text(x + cell_w / 2, y + cell_h / 2 + 5, str(value), 13, "middle", "bold"))
    for j, library in enumerate(libraries):
        x = left + j * cell_w + cell_w / 2
        label = library.replace("_", " ")
        parts.append(svg_text(x, height - 40, label, 10, "end", "normal", -45))
    parts.extend(
        [
            svg_text(left, top - 15, "Number of FDR<0.05 terms among each library top 10", 12),
            "</svg>",
        ]
    )
    path.write_text("\n".join(parts), encoding="utf-8")


def shorten_term(term: str, max_len: int = 76) -> str:
    term = term.replace("_", " ")
    if len(term) <= max_len:
        return term
    return term[: max_len - 3] + "..."


def write_top_terms_dotplot(path: Path, top_terms: pd.DataFrame) -> None:
    df = top_terms.copy()
    df = df[df["adjusted_p_value"] < 0.05].copy()
    preferred = df[df["library"].isin(["GO_Biological_Process_2026", "Reactome_Pathways_2024", "MSigDB_Hallmark_2020", "KEGG_2026"])]
    preferred = preferred.sort_values(["gene_set", "adjusted_p_value", "rank"]).groupby("gene_set", group_keys=False).head(12)
    preferred = preferred.sort_values(["gene_set", "adjusted_p_value"], ascending=[True, False])
    width = 1180
    row_h = 21
    top = 70
    bottom = 55
    left = 470
    right = 190
    height = top + bottom + row_h * max(1, preferred.shape[0])
    max_score = float((-preferred["adjusted_p_value"].clip(lower=1e-300).map(math.log10)).max()) if not preferred.empty else 1
    max_overlap = int(preferred["overlap_count"].max()) if not preferred.empty else 1
    gene_set_x = {
        "core_all": left + 110,
        "core_up_in_tumor": left + 310,
        "core_down_in_tumor": left + 520,
    }
    library_colors = {
        "GO_Biological_Process_2026": "#4C72B0",
        "Reactome_Pathways_2024": "#55A868",
        "KEGG_2026": "#C44E52",
        "MSigDB_Hallmark_2020": "#8172B2",
    }
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(width / 2, 35, "Top enriched functional themes", 19, "middle", "bold"),
    ]
    for label, x in gene_set_x.items():
        parts.append(svg_text(x, top - 18, label, 12, "middle", "bold"))
    for idx, (_, row) in enumerate(preferred.iterrows()):
        y = top + idx * row_h
        parts.append(svg_text(left - 12, y + 14, shorten_term(row["term_name"]), 10, "end"))
        x = gene_set_x.get(row["gene_set"], left)
        score = -math.log10(max(float(row["adjusted_p_value"]), 1e-300))
        radius = 3.5 + 8.5 * math.sqrt(max(int(row["overlap_count"]), 1) / max_overlap)
        opacity = 0.25 + 0.75 * min(score / max_score, 1)
        color = library_colors.get(row["library"], "#777777")
        parts.append(
            f'<circle cx="{x:.2f}" cy="{y + 9:.2f}" r="{radius:.2f}" fill="{color}" fill-opacity="{opacity:.3f}" stroke="#333" stroke-width="0.4"/>'
        )
    legend_x = width - right + 20
    legend_y = top
    parts.append(svg_text(legend_x, legend_y, "Library", 12, "start", "bold"))
    for i, (lib, color) in enumerate(library_colors.items()):
        y = legend_y + 24 + i * 22
        parts.append(f'<circle cx="{legend_x + 8:.2f}" cy="{y - 4:.2f}" r="6" fill="{color}"/>')
        parts.append(svg_text(legend_x + 22, y, lib.replace("_", " "), 10))
    parts.append(svg_text(legend_x, legend_y + 130, "Circle size: overlap", 10))
    parts.append(svg_text(legend_x, legend_y + 150, "Opacity: -log10(FDR)", 10))
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    gene_sets = read_gene_sets()
    status, enrichment = run_enrichr(gene_sets)
    top_terms = build_top_terms(enrichment)
    screen_summary = build_screen_summary(top_terms)

    status.to_csv(RESULTS_DIR / "functional_theme_input_gene_sets.csv", index=False)
    enrichment.to_csv(RESULTS_DIR / "functional_theme_enrichment.csv", index=False)
    top_terms.to_csv(RESULTS_DIR / "functional_theme_top_terms.csv", index=False)
    screen_summary.to_csv(RESULTS_DIR / "functional_theme_screen_summary.csv", index=False)

    write_library_overview(FIGURES_DIR / "functional_theme_library_overview.svg", top_terms)
    write_top_terms_dotplot(FIGURES_DIR / "functional_theme_top_terms.svg", top_terms)

    significant = top_terms[top_terms["adjusted_p_value"] < 0.05]
    print(f"gene_sets={len(gene_sets)}")
    print(f"libraries={len(LIBRARIES)}")
    print(f"enrichment_rows={enrichment.shape[0]}")
    print(f"significant_top_terms={significant.shape[0]}")
    print(f"top_terms={RESULTS_DIR / 'functional_theme_top_terms.csv'}")


if __name__ == "__main__":
    main()
