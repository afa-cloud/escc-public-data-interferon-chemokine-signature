#!/usr/bin/env python3
"""
Evaluate whether the current A1 signal can support downstream
single-cell subtype, CellChat, and spatial interpretation layers.

This script only writes compact final tables and one SVG decision figure. It
does not download large single-cell matrices.
"""

from __future__ import annotations

import csv
import html
import math
import re
import textwrap
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"

INVENTORY = RESULTS / "geo_escc_cohort_inventory.csv"
A1_SOURCE = RESULTS / "a1_singlecell_source_interpretation.csv"

SUPPLEMENT_OUT = RESULTS / "a1_downstream_geo_supplement_files.csv"
FEASIBILITY_OUT = RESULTS / "a1_downstream_context_feasibility.csv"
FIGURE_OUT = FIGURES / "a1_downstream_context_feasibility.svg"

USER_AGENT = "ESCCPublicDataSignature/1.0"


TARGET_ACCESSIONS = [
    ("GSE160269", "已用于 A1 broad cell type 来源定位；ESCC 生态背景最直接"),
    ("GSE196756", "三例 ESCC 肿瘤/旁癌配对，覆盖上皮、成纤维细胞和免疫细胞"),
    ("GSE203067", "原始摘要明确包含原发/转移 ESCC 和 18 个髓系亚群"),
    ("GSE145370", "ESCC 免疫微环境单细胞/TCR 数据，适合免疫背景校准"),
    ("GSE188900", "ESCC 上皮细胞身份混乱主题，适合上皮反证层"),
    ("GSE197677", "新辅助化疗背景免疫单细胞数据，适合治疗背景后置校准"),
    ("GSE221561", "新辅助治疗背景单细胞数据，适合治疗背景后置校准"),
    ("GSE199654", "癌前/肿瘤上皮 stemness 主题，适合上皮背景后置校准"),
    ("GSE203115", "肿瘤内微生物与免疫主题，适合免疫背景后置校准"),
    ("GSE309392", "CAF/肺转移主题，偏向强基质先验，只作后置参照"),
    ("GSE79366", "空间异质性表述来自表观遗传空间取样，不是 10x Visium 空间转录组"),
]


def read_csv_if_exists(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def geo_suppl_url(accession: str) -> str:
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{accession[:6]}nnn/{accession}/suppl/"


def fetch_text(url: str, timeout: int = 25) -> str:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def parse_supplement_directory(accession: str) -> tuple[list[dict], str]:
    url = geo_suppl_url(accession)
    try:
        page = fetch_text(url)
    except HTTPError as exc:
        return [], f"HTTP {exc.code}"
    except (URLError, TimeoutError) as exc:
        return [], type(exc).__name__

    rows: list[dict] = []
    for raw_name in re.findall(r'href="([^"]+)"', page):
        name = html.unescape(raw_name)
        if not name or name in {"../", "/"}:
            continue
        if name.startswith("?") or name.startswith("http") or name.startswith("/geo/"):
            continue
        rows.append(
            {
                "accession": accession,
                "listing_source": "supplement_directory",
                "file_name": name,
                "file_role": infer_file_role(name),
                "source_url": url + name,
                "listing_status": "ok",
                "file_size_bytes": "",
                "file_time": "",
            }
        )
    return rows, "ok"


def parse_filelist(accession: str) -> list[dict]:
    url = geo_suppl_url(accession) + "filelist.txt"
    try:
        text = fetch_text(url)
    except Exception:
        return []

    rows: list[dict] = []
    reader = csv.DictReader(text.splitlines(), delimiter="\t")
    for row in reader:
        name = (row.get("Name") or "").strip()
        if not name:
            continue
        rows.append(
            {
                "accession": accession,
                "listing_source": "filelist_txt",
                "file_name": name,
                "file_role": infer_file_role(name),
                "source_url": url,
                "listing_status": "ok",
                "file_size_bytes": row.get("Size", ""),
                "file_time": row.get("Time", ""),
            }
        )
    return rows


def infer_file_role(file_name: str) -> str:
    lower = file_name.lower()
    if any(token in lower for token in ["visium", "spatial", "tissue_positions", "spaceranger"]):
        return "spatial_transcriptomics_candidate"
    if any(lower.endswith(ext) for ext in [".rds", ".rds.gz", ".h5ad", ".h5", ".loom"]):
        return "processed_single_cell_object"
    if "contig" in lower or "tcr" in lower or "bcr" in lower:
        return "immune_receptor_annotation"
    if "metadata" in lower or "celltype" in lower or "cells.txt" in lower or "annotation" in lower:
        return "cell_annotation_or_metadata"
    if "readme" in lower or "barcode-description" in lower:
        return "sample_or_barcode_description"
    if "umi_matrix" in lower:
        return "broad_celltype_expression_matrix"
    if any(token in lower for token in ["matrix.mtx", "features.tsv", "genes.tsv", "barcodes.tsv", "filtered_feature_bc_matrix"]):
        return "raw_10x_matrix_component"
    if lower.endswith(".tar") or lower.endswith(".tar.gz"):
        return "raw_archive"
    if lower == "filelist.txt":
        return "supplement_manifest"
    return "other"


def get_inventory_row(inventory: pd.DataFrame, accession: str) -> dict:
    if inventory.empty or "accession" not in inventory.columns:
        return {}
    row = inventory.loc[inventory["accession"].astype(str).str.strip().eq(accession)]
    if row.empty:
        return {}
    return row.iloc[0].to_dict()


def summarize_accessions(supp: pd.DataFrame, inventory: pd.DataFrame) -> pd.DataFrame:
    records = []
    for accession, manual_note in TARGET_ACCESSIONS:
        row = get_inventory_row(inventory, accession)
        sub = supp[supp["accession"].eq(accession)] if not supp.empty else pd.DataFrame()
        roles = set(sub["file_role"].dropna()) if not sub.empty else set()
        records.append(
            {
                "accession": accession,
                "title": row.get("title", ""),
                "publication_date": row.get("publication_date", ""),
                "n_samples": row.get("n_samples", ""),
                "project_note": manual_note,
                "has_broad_celltype_matrix": "broad_celltype_expression_matrix" in roles,
                "has_raw_10x_matrix": "raw_10x_matrix_component" in roles,
                "has_processed_object": "processed_single_cell_object" in roles,
                "has_cell_annotation_or_metadata": "cell_annotation_or_metadata" in roles,
                "has_sample_or_barcode_description": "sample_or_barcode_description" in roles,
                "has_spatial_transcriptomics_candidate": "spatial_transcriptomics_candidate" in roles,
                "supplement_file_count": int(len(sub)),
                "summary": row.get("summary", ""),
            }
        )
    return pd.DataFrame(records)


def source_summary_text(a1_source: pd.DataFrame) -> str:
    if a1_source.empty:
        return "A1 broad cell type 来源定位结果缺失"
    parts = []
    for _, row in a1_source.iterrows():
        gene_set = row.get("gene_set_label_cn", row.get("gene_set_id", ""))
        top = row.get("top_cell_type", "")
        parts.append(f"{gene_set}:{top}")
    return "；".join(parts)


def build_feasibility_table(accession_summary: pd.DataFrame, a1_source: pd.DataFrame) -> pd.DataFrame:
    by_acc = {
        row["accession"]: row
        for _, row in accession_summary.iterrows()
    }

    def has(acc: str, field: str) -> bool:
        row = by_acc.get(acc)
        if row is None:
            return False
        return bool(row.get(field, False))

    gse196756_ready = has("GSE196756", "has_raw_10x_matrix")
    gse203067_ready = has("GSE203067", "has_raw_10x_matrix")
    gse160269_annotation = has("GSE160269", "has_cell_annotation_or_metadata")
    gse188900_object = has("GSE188900", "has_processed_object")
    gse197677_object = has("GSE197677", "has_processed_object")
    has_spatial = accession_summary["has_spatial_transcriptomics_candidate"].fillna(False).any()

    source_text = source_summary_text(a1_source)
    rows = [
        {
            "option_id": "A1_broad_source_layer_completed",
            "hu_template_layer": "scRNA 来源定位",
            "question": "A1 信号主要来自哪类 broad cell type",
            "candidate_data": "GSE160269 broad cell type UMI 矩阵",
            "current_evidence": source_text,
            "feasibility_level": "已完成",
            "feasibility_score": 4,
            "priority_rank": 6,
            "recommended_next_action": "作为来源定位基线保留，不再重复跑同一层",
            "interpretation_boundary": "只能说明 broad 来源，不能说明亚群、配体受体通讯或空间共定位",
        },
        {
            "option_id": "A1_primary_paired_subtype_review",
            "hu_template_layer": "scRNA 亚群解释",
            "question": "Fibroblast/Myeloid 双来源能否在原发 ESCC 配对样本中细分",
            "candidate_data": "GSE196756",
            "current_evidence": "标题和摘要覆盖 ESCC 肿瘤/旁癌配对、上皮、成纤维细胞和免疫细胞；GEO filelist 提供 6 个样本的 10x matrix/barcode/features 组件",
            "feasibility_level": "中高" if gse196756_ready else "低",
            "feasibility_score": 3 if gse196756_ready else 1,
            "priority_rank": 1,
            "recommended_next_action": "优先做聚焦但完整的 scRNA 复核：覆盖基础 QC、归一化、HVG、降维聚类、marker-based broad/subtype 注释和 A1 来源定位",
            "interpretation_boundary": "GEO 未直接给出整理好的细胞亚群注释；需要先复核样本和 marker，不能先命名 CAF/免疫机制",
        },
        {
            "option_id": "A1_myeloid_subcluster_review",
            "hu_template_layer": "scRNA 亚群解释",
            "question": "A1 趋化/炎症子集是否集中在特定髓系亚群",
            "candidate_data": "GSE203067",
            "current_evidence": "摘要说明 85,263 个细胞，并将 7,196 个髓系细胞分成 18 个亚群；GEO 提供合并 10x matrix 和 barcode-sample 描述",
            "feasibility_level": "中高" if gse203067_ready else "低",
            "feasibility_score": 3 if gse203067_ready else 1,
            "priority_rank": 2,
            "recommended_next_action": "作为髓系验证分支，读取矩阵和样本来源，优先评估 APOE/PLA2G7/CXCL1/TNFAIP6 所在髓系状态",
            "interpretation_boundary": "队列包含原发、淋巴结和正常来源，更适合髓系状态验证，不等同 discovery tumor-normal 主证据",
        },
        {
            "option_id": "A1_cellchat_after_annotation",
            "hu_template_layer": "CellChat 通讯解释",
            "question": "能否复刻 Hu 的 ligand-receptor 网络层",
            "candidate_data": "GSE196756 或 GSE203067 完整细胞矩阵 + 注释后再做",
            "current_evidence": "GSE160269 broad 矩阵不足以做真实 CellChat；GSE196756/GSE203067 有原始 10x 矩阵但需先完成可靠细胞注释",
            "feasibility_level": "中",
            "feasibility_score": 2,
            "priority_rank": 4,
            "recommended_next_action": "先做亚群来源复核；只有注释稳定后才进入 CellChat",
            "interpretation_boundary": "不能用 broad cell type 均值或手工 ligand-receptor 对替代 CellChat",
        },
        {
            "option_id": "A1_bulk_immune_deconvolution_bridge",
            "hu_template_layer": "CIBERSORT/免疫浸润桥接",
            "question": "bulk 层是否支持 A1 趋化/炎症子集对应髓系/巨噬细胞浸润",
            "candidate_data": "当前 discovery 和 validation bulk 矩阵",
            "current_evidence": "核心基因后需要组成层桥接；本项目尚未做 bulk 免疫浸润桥接",
            "feasibility_level": "中高",
            "feasibility_score": 3,
            "priority_rank": 3,
            "recommended_next_action": "可用公开免疫 signature 做可重复的 marker score，作为 scRNA 亚群前的 bulk 桥接验证",
            "interpretation_boundary": "去卷积是组成估计，不是细胞通讯；需防止把 bulk 浸润差异写成机制因果",
        },
        {
            "option_id": "A1_spatial_transcriptomics",
            "hu_template_layer": "空间转录组解释",
            "question": "能否复刻 Hu 的 10x Visium 空间定位层",
            "candidate_data": "当前 ESCC GEO inventory",
            "current_evidence": "目前只看到 GSE79366 的 spatial intratumor heterogeneity 表述，但属于表观遗传空间取样；未发现 ESCC 10x Visium 空间转录组补充文件",
            "feasibility_level": "低" if not has_spatial else "中",
            "feasibility_score": 1 if not has_spatial else 2,
            "priority_rank": 5,
            "recommended_next_action": "暂不作为下一步主线；后续如发现 ESCC Visium/空间转录组再接入",
            "interpretation_boundary": "没有空间转录组数据时，不能写空间共定位或组织生态位结论",
        },
        {
            "option_id": "A1_manual_broad_lr_proxy",
            "hu_template_layer": "通讯代理层",
            "question": "能否用 broad 矩阵手工构造 ligand-receptor 代理",
            "candidate_data": "GSE160269 broad cell type UMI 矩阵",
            "current_evidence": "技术上可计算均值，但会强依赖手工配体受体选择，容易把假设伪装成结果",
            "feasibility_level": "不推荐",
            "feasibility_score": 0,
            "priority_rank": 7,
            "recommended_next_action": "不做；等完整 scRNA 注释后再做真实 CellChat",
            "interpretation_boundary": "避免一拍脑门选配体受体对，尤其避免被基质/CAF 高引力方向牵引",
        },
        {
            "option_id": "A1_caf_biased_reference_only",
            "hu_template_layer": "外部参照",
            "question": "是否直接转向 CAF 专题数据",
            "candidate_data": "GSE309392 等 CAF/转移主题数据",
            "current_evidence": "GSE309392 有 ESCC scRNA 矩阵，但题目本身以 CAF 和肺转移为强先验",
            "feasibility_level": "中",
            "feasibility_score": 2,
            "priority_rank": 8,
            "recommended_next_action": "仅在 A1 亚群复核后作为参照，不作为当前首选",
            "interpretation_boundary": "用户已指出基质/CAF/EMT 是 ESCC bulk 高引力陷阱；不能让后置参照反向决定主线",
        },
    ]
    return pd.DataFrame(rows).sort_values("priority_rank")


def escape(text: object) -> str:
    return html.escape("" if pd.isna(text) else str(text), quote=True)


def wrap_svg_text(text: str, width: int) -> list[str]:
    if not text:
        return [""]
    chunks = []
    current = ""
    for token in re.split(r"(\s+|/|；|，|、)", str(text)):
        if not token:
            continue
        probe = current + token
        visual_len = sum(2 if ord(ch) > 127 else 1 for ch in probe)
        if visual_len > width and current:
            chunks.append(current.strip())
            current = token.strip()
        else:
            current = probe
    if current.strip():
        chunks.append(current.strip())
    return chunks[:3]


def draw_feasibility_svg(feasibility: pd.DataFrame, path: Path) -> None:
    colors = {
        "已完成": "#6B9E78",
        "中高": "#3F7CAC",
        "中": "#D09C37",
        "低": "#C66B5C",
        "不推荐": "#8A8F98",
    }
    width = 1380
    row_h = 84
    top = 120
    left = 42
    height = top + row_h * len(feasibility) + 70

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#F7F7F4"/>',
        '<text x="42" y="48" font-family="Times New Roman, SimSun, serif" font-size="26" font-weight="700" fill="#222">A1 下游解释层可行性评估</text>',
        '<text x="42" y="78" font-family="Times New Roman, SimSun, serif" font-size="15" fill="#555">原则：先验证数据承载能力，再决定是否进入 CellChat 或空间层；不使用 broad 矩阵手工伪造通讯结论。</text>',
        '<line x1="42" y1="100" x2="1338" y2="100" stroke="#D6D2C8" stroke-width="1"/>',
    ]

    headers = [
        ("优先级", 42, 70),
        ("Hu 对应层", 120, 150),
        ("问题", 290, 300),
        ("数据/证据", 620, 390),
        ("可行性", 1040, 110),
        ("下一步", 1168, 170),
    ]
    for label, x, _ in headers:
        svg.append(f'<text x="{x}" y="{top - 18}" font-family="Times New Roman, SimSun, serif" font-size="14" font-weight="700" fill="#444">{escape(label)}</text>')

    for i, (_, row) in enumerate(feasibility.iterrows()):
        y = top + i * row_h
        fill = "#FFFFFF" if i % 2 == 0 else "#FBFAF7"
        svg.append(f'<rect x="{left}" y="{y}" width="{width - 84}" height="{row_h - 8}" rx="6" fill="{fill}" stroke="#E2DED4"/>')
        svg.append(f'<text x="65" y="{y + 46}" font-family="Times New Roman, SimSun, serif" font-size="22" font-weight="700" fill="#333">{int(row["priority_rank"])}</text>')
        svg.append(f'<text x="120" y="{y + 33}" font-family="Times New Roman, SimSun, serif" font-size="15" fill="#333">{escape(row["hu_template_layer"])}</text>')
        svg.append(f'<text x="120" y="{y + 56}" font-family="Times New Roman, SimSun, serif" font-size="13" fill="#777">{escape(row["option_id"])}</text>')

        for j, line in enumerate(wrap_svg_text(row["question"], 36)):
            svg.append(f'<text x="290" y="{y + 27 + 20*j}" font-family="Times New Roman, SimSun, serif" font-size="14" fill="#333">{escape(line)}</text>')
        evidence = f'{row["candidate_data"]}：{row["current_evidence"]}'
        for j, line in enumerate(wrap_svg_text(evidence, 46)):
            svg.append(f'<text x="620" y="{y + 24 + 18*j}" font-family="Times New Roman, SimSun, serif" font-size="13" fill="#444">{escape(line)}</text>')

        level = row["feasibility_level"]
        color = colors.get(level, "#8A8F98")
        svg.append(f'<rect x="1040" y="{y + 22}" width="96" height="30" rx="5" fill="{color}"/>')
        svg.append(f'<text x="1088" y="{y + 42}" text-anchor="middle" font-family="Times New Roman, SimSun, serif" font-size="14" font-weight="700" fill="white">{escape(level)}</text>')
        for j, line in enumerate(wrap_svg_text(row["recommended_next_action"], 21)):
            svg.append(f'<text x="1168" y="{y + 27 + 19*j}" font-family="Times New Roman, SimSun, serif" font-size="13" fill="#333">{escape(line)}</text>')

    svg.append(f'<text x="42" y="{height - 26}" font-family="Times New Roman, SimSun, serif" font-size="12" fill="#666">输出：results/a1_downstream_context_feasibility.csv；results/a1_downstream_geo_supplement_files.csv。边界：可行性评估不是机制结论。</text>')
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    inventory = read_csv_if_exists(INVENTORY)
    a1_source = read_csv_if_exists(A1_SOURCE)

    supplement_rows: list[dict] = []
    for accession, _ in TARGET_ACCESSIONS:
        rows, status = parse_supplement_directory(accession)
        if rows:
            supplement_rows.extend(rows)
        else:
            supplement_rows.append(
                {
                    "accession": accession,
                    "listing_source": "supplement_directory",
                    "file_name": "",
                    "file_role": "unavailable",
                    "source_url": geo_suppl_url(accession),
                    "listing_status": status,
                    "file_size_bytes": "",
                    "file_time": "",
                }
            )
        supplement_rows.extend(parse_filelist(accession))

    supplement = pd.DataFrame(supplement_rows)
    supplement = supplement.drop_duplicates(["accession", "listing_source", "file_name"]).sort_values(
        ["accession", "listing_source", "file_role", "file_name"]
    )
    supplement.to_csv(SUPPLEMENT_OUT, index=False)

    accession_summary = summarize_accessions(supplement, inventory)
    feasibility = build_feasibility_table(accession_summary, a1_source)
    feasibility.to_csv(FEASIBILITY_OUT, index=False)
    draw_feasibility_svg(feasibility, FIGURE_OUT)

    print(f"Wrote {FEASIBILITY_OUT.relative_to(PROJECT)} ({len(feasibility)} rows)")
    print(f"Wrote {SUPPLEMENT_OUT.relative_to(PROJECT)} ({len(supplement)} rows)")
    print(f"Wrote {FIGURE_OUT.relative_to(PROJECT)}")
    top = feasibility.iloc[0]
    print(f"Top next action: {top['option_id']} - {top['recommended_next_action']}")


if __name__ == "__main__":
    main()
