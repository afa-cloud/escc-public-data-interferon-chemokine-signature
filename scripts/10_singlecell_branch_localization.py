#!/usr/bin/env python3
"""
Single-cell branch localization review using GSE160269 processed matrices.

This script streams processed UMI matrices from GEO and calculates branch
gene expression summaries by broad annotated cell type. It parses only branch
gene rows to keep the review lightweight. It is not a full scRNA-seq QC,
clustering, or annotation workflow.
"""

from __future__ import annotations

import gzip
import math
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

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


def parse_sample_status(cell_id: str) -> tuple[str, str]:
    sample = cell_id.split("-")[0]
    if sample.endswith("T"):
        status = "tumor"
    elif sample.endswith("N"):
        status = "normal"
    else:
        status = "unknown"
    return sample, status


def read_branch_genes() -> dict[str, set[str]]:
    membership = pd.read_csv(RESULTS_DIR / "candidate_branch_gene_membership.csv")
    return {
        branch_id: set(sub["gene_symbol"].astype(str))
        for branch_id, sub in membership.groupby("branch_id")
    }


def summarize_scores(scores: np.ndarray) -> dict[str, float]:
    if scores.size == 0:
        return {
            "mean_branch_umi_per_cell": math.nan,
            "median_branch_umi_per_cell": math.nan,
            "pct_cells_branch_umi_gt_0": math.nan,
            "pct_cells_branch_umi_gt_1": math.nan,
        }
    return {
        "mean_branch_umi_per_cell": float(np.mean(scores)),
        "median_branch_umi_per_cell": float(np.median(scores)),
        "pct_cells_branch_umi_gt_0": float(np.mean(scores > 0)),
        "pct_cells_branch_umi_gt_1": float(np.mean(scores > 1)),
    }


def stream_matrix(cell_type: str, filename: str, branch_genes: dict[str, set[str]]) -> tuple[list[dict], list[dict], dict]:
    url = f"{GSE160269_SUPPL}/{filename}"
    branch_ids = sorted(branch_genes)
    all_branch_genes = set().union(*branch_genes.values())
    present_genes = {branch_id: set() for branch_id in branch_ids}
    branch_counts = None
    cells = []
    samples = []
    statuses = []
    genes_seen = 0

    process = subprocess.Popen(
        ["bash", "-lc", f"curl -L --silent --show-error {url!r} | gzip -dc"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1024 * 1024,
    )
    assert process.stdout is not None
    try:
        header_line = process.stdout.readline()
        if not header_line:
            stderr = process.stderr.read() if process.stderr is not None else ""
            raise RuntimeError(f"empty matrix stream for {cell_type}: {stderr}")
        header = header_line.strip().split()
        cells = header
        samples_status = [parse_sample_status(cell) for cell in cells]
        samples = [x[0] for x in samples_status]
        statuses = [x[1] for x in samples_status]
        n_cells = len(cells)
        branch_counts = {branch_id: np.zeros(n_cells, dtype=np.float64) for branch_id in branch_ids}

        for line in process.stdout:
            line = line.strip()
            if not line:
                continue
            genes_seen += 1
            gene, _, rest = line.partition(" ")
            if gene not in all_branch_genes:
                continue
            values = np.fromiter((float(x) for x in rest.split()), dtype=np.float64, count=n_cells)
            if values.size != n_cells:
                continue
            for branch_id, genes in branch_genes.items():
                if gene in genes:
                    branch_counts[branch_id] += values
                    present_genes[branch_id].add(gene)
        return_code = process.wait()
        if return_code != 0:
            stderr = process.stderr.read() if process.stderr is not None else ""
            raise RuntimeError(f"matrix stream failed for {cell_type}: {stderr}")
    finally:
        if process.poll() is None:
            process.kill()

    sample_status = pd.DataFrame({"cell": cells, "sample": samples, "sample_status": statuses})
    rows = []
    status_rows = []
    for branch_id in branch_ids:
        scores = branch_counts[branch_id]
        base = {
            "dataset": "GSE160269",
            "cell_type": cell_type,
            "branch_id": branch_id,
            "cells": int(len(cells)),
            "samples": int(len(set(samples))),
            "genes_seen": int(genes_seen),
            "branch_genes_total": int(len(branch_genes[branch_id])),
            "branch_genes_detected": int(len(present_genes[branch_id])),
            "branch_gene_detection_fraction": len(present_genes[branch_id]) / len(branch_genes[branch_id]) if branch_genes[branch_id] else 0,
            "source_url": url,
        }
        base.update(summarize_scores(scores))
        rows.append(base)

        score_df = sample_status.copy()
        score_df["score"] = scores
        for status, sub in score_df.groupby("sample_status"):
            status_base = {
                "dataset": "GSE160269",
                "cell_type": cell_type,
                "branch_id": branch_id,
                "sample_status": status,
                "cells": int(sub.shape[0]),
                "samples": int(sub["sample"].nunique()),
            }
            status_base.update(summarize_scores(sub["score"].to_numpy()))
            status_rows.append(status_base)

    inventory = {
        "dataset": "GSE160269",
        "cell_type": cell_type,
        "matrix_file": filename,
        "source_url": url,
        "cells": int(len(cells)),
        "samples": int(len(set(samples))),
        "tumor_cells": int(sum(status == "tumor" for status in statuses)),
        "normal_cells": int(sum(status == "normal" for status in statuses)),
        "unknown_status_cells": int(sum(status == "unknown" for status in statuses)),
        "genes_seen": int(genes_seen),
    }
    return rows, status_rows, inventory


def rank_localization(summary: pd.DataFrame) -> pd.DataFrame:
    ranked_rows = []
    for branch_id, sub in summary.groupby("branch_id"):
        sub = sub.copy()
        max_score = sub["mean_branch_umi_per_cell"].max()
        sub["relative_to_branch_max"] = sub["mean_branch_umi_per_cell"] / max_score if max_score > 0 else 0
        sub = sub.sort_values("mean_branch_umi_per_cell", ascending=False)
        sub["rank_within_branch"] = range(1, sub.shape[0] + 1)
        ranked_rows.append(sub)
    return pd.concat(ranked_rows, axis=0, ignore_index=True)


def svg_text(x: float, y: float, text: str, size: int = 12, anchor: str = "start", weight: str = "normal", rotate: int | None = None) -> str:
    text = str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    transform = "" if rotate is None else f' transform="rotate({rotate} {x:.2f} {y:.2f})"'
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-family="Arial" font-size="{size}" '
        f'text-anchor="{anchor}" font-weight="{weight}"{transform}>{text}</text>'
    )


def write_heatmap_svg(path: Path, ranked: pd.DataFrame) -> None:
    branches = ["B1", "B2", "B3"]
    cell_types = ["Epithelia", "Fibroblast", "FRC", "Endothelial", "Pericytes", "Myeloid", "Tcell", "Bcell"]
    width, height = 820, 560
    left, top = 140, 78
    cell_w, cell_h = 150, 44
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        svg_text(width / 2, 34, "GSE160269 branch localization review", 19, "middle", "bold"),
        svg_text(width / 2, 55, "Color shows mean branch UMI per cell relative to the branch maximum", 11, "middle"),
    ]
    for j, branch in enumerate(branches):
        x = left + j * cell_w + cell_w / 2
        parts.append(svg_text(x, top - 16, branch, 13, "middle", "bold"))
    for i, cell_type in enumerate(cell_types):
        y = top + i * cell_h
        parts.append(svg_text(left - 12, y + 28, cell_type, 12, "end"))
        for j, branch in enumerate(branches):
            hit = ranked[(ranked["branch_id"] == branch) & (ranked["cell_type"] == cell_type)]
            value = float(hit["relative_to_branch_max"].iloc[0]) if not hit.empty else 0.0
            mean_score = float(hit["mean_branch_umi_per_cell"].iloc[0]) if not hit.empty else 0.0
            fill = f"rgb({int(247 - 80 * value)},{int(247 - 130 * value)},{int(247 - 60 * value)})"
            x = left + j * cell_w
            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{cell_w:.2f}" height="{cell_h:.2f}" fill="{fill}" stroke="white"/>'
            )
            parts.append(svg_text(x + cell_w / 2, y + 27, f"{mean_score:.4f}", 10, "middle"))
    parts.append(svg_text(left + 1.5 * cell_w, height - 35, "Processed GSE160269 broad cell-type matrices; branch-gene-only scan", 11, "middle"))
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    branch_genes = read_branch_genes()
    summary_rows = []
    status_rows = []
    inventory_rows = []
    for cell_type, filename in MATRIX_FILES:
        rows, per_status, inventory = stream_matrix(cell_type, filename, branch_genes)
        summary_rows.extend(rows)
        status_rows.extend(per_status)
        inventory_rows.append(inventory)
        print(f"processed={cell_type} cells={inventory['cells']} genes={inventory['genes_seen']}", flush=True)

    summary = pd.DataFrame(summary_rows)
    ranked = rank_localization(summary)
    per_status = pd.DataFrame(status_rows)
    inventory = pd.DataFrame(inventory_rows)

    inventory.to_csv(RESULTS_DIR / "singlecell_gse160269_matrix_inventory.csv", index=False)
    ranked.to_csv(RESULTS_DIR / "singlecell_branch_localization_summary.csv", index=False)
    per_status.to_csv(RESULTS_DIR / "singlecell_branch_localization_by_sample_status.csv", index=False)
    write_heatmap_svg(FIGURES_DIR / "singlecell_branch_localization_heatmap.svg", ranked)

    top = ranked.sort_values(["branch_id", "rank_within_branch"]).groupby("branch_id").head(3)
    print(f"summary={RESULTS_DIR / 'singlecell_branch_localization_summary.csv'}")
    print("top_cell_types=" + ";".join(f"{r.branch_id}:{r.cell_type}" for r in top.itertuples()))


if __name__ == "__main__":
    main()
