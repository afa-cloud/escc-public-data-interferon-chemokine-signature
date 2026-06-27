#!/usr/bin/env python3
from __future__ import annotations

import csv
import html
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

BRANCH_SOURCE_LABEL = {
    "B1": "肿瘤上皮增殖状态",
    "B2": "基质/间质来源信号",
    "B3": "鳞状上皮分化降低信号",
}

NEXT_HYPOTHESES = {
    "B1": {
        "hypothesis": "ESCC 肿瘤组织中稳定上调的 B1 分支主要反映肿瘤上皮细胞的增殖/细胞周期状态。",
        "test": "在单细胞上皮细胞内计算 B1 分支分数，并与 MKI67、PCNA、TOP2A 等增殖标志及细胞周期评分共同建模；若 B1 信号被增殖评分完全解释，则作为背景增殖轴处理。",
        "do_not": "不能把 B1 单独写成 ESCC 特异机制，也不能跳过增殖校正直接作为主线。",
    },
    "B2": {
        "hypothesis": "ESCC 肿瘤组织中稳定上调的 B2 分支主要来自肿瘤相关基质/间质细胞，反映 ECM 重塑、胶原形成/降解和 EMT 样组织重塑背景。",
        "test": "在单细胞或空间数据中细分 fibroblast、pericyte、FRC 等基质细胞来源，并检查 COL1A1、POSTN、THBS2、MMP1、COL10A1 等代表基因是否集中于特定基质亚群。",
        "do_not": "当前只能称为 broad stromal/mesenchymal localization，不能直接命名为 CAF 机制、免疫微环境机制或肿瘤细胞内在 EMT。",
    },
    "B3": {
        "hypothesis": "ESCC 肿瘤组织中稳定下调的 B3 分支主要反映正常鳞状上皮分化/角化和相关代谢程序在肿瘤样本中的降低。",
        "test": "在上皮细胞层面区分正常鳞状上皮、肿瘤上皮和不同分化状态，检查 B3 是否在正常/分化上皮中高表达而在肿瘤上皮中降低。",
        "do_not": "不能直接解释为单一抑癌机制；必须先排除正常组织比例、鳞状分化状态和样本组成差异。",
    },
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def fnum(value: str | float | int | None, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        if value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def normalize(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    max_value = max(values.values())
    if max_value <= 0:
        return {key: 0.0 for key in values}
    return {key: value / max_value for key, value in values.items()}


def first_matching_status(
    status_rows: list[dict[str, str]], branch_id: str, cell_type: str, sample_status: str
) -> dict[str, str] | None:
    for row in status_rows:
        if (
            row["branch_id"] == branch_id
            and row["cell_type"] == cell_type
            and row["sample_status"] == sample_status
        ):
            return row
    return None


def top_genes_for_branch(membership_rows: list[dict[str, str]], branch_id: str, limit: int = 8) -> str:
    genes = [row["gene_symbol"] for row in membership_rows if row["branch_id"] == branch_id]
    return ";".join(genes[:limit])


def text_width(text: str, font_size: int = 13) -> float:
    width = 0.0
    for ch in text:
        width += font_size * (1.0 if ord(ch) > 127 else 0.56)
    return width


def wrap_text(text: str, max_width: int, font_size: int = 13) -> list[str]:
    pieces: list[str] = []
    current = ""
    for part in text.replace("；", "； ").replace("，", "， ").split():
        candidate = part if not current else current + " " + part
        if text_width(candidate, font_size) <= max_width:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = part
    if current:
        pieces.append(current)
    return pieces or [text]


def rect(svg: list[str], x: float, y: float, w: float, h: float, fill: str, stroke: str = "#d5d8df") -> None:
    svg.append(
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
        f'rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
    )


def text(
    svg: list[str],
    x: float,
    y: float,
    value: str,
    size: int = 13,
    weight: str = "400",
    fill: str = "#182026",
    anchor: str = "start",
) -> None:
    escaped = html.escape(value)
    svg.append(
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}">{escaped}</text>'
    )


def color_for_score(score: float) -> str:
    score = max(0.0, min(1.0, score))
    low = (238, 242, 246)
    high = (42, 111, 151)
    rgb = tuple(round(low[i] + (high[i] - low[i]) * score) for i in range(3))
    return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"


def draw_priority_svg(rows: list[dict[str, object]], path: Path) -> None:
    columns = [
        ("bulk_support_score", "bulk稳定"),
        ("functional_coherence_score", "功能聚合"),
        ("singlecell_source_score", "定位清晰"),
        ("tumor_status_direction_score", "状态方向"),
        ("overall_evidence_score", "综合证据"),
    ]
    width = 1180
    top = 118
    row_h = 92
    left = 310
    col_w = 122
    height = top + row_h * len(rows) + 90
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:"Songti SC","SimSun","Times New Roman",serif;} .latin{font-family:"Times New Roman",serif;}</style>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    text(svg, 40, 42, "候选分支三层证据优先级矩阵", 24, "700")
    text(
        svg,
        40,
        70,
        "分数来自前序最终表：bulk 外部验证、功能富集、GSE160269 单细胞定位和 normal/tumor 状态方向；排序不是最终主线。",
        13,
        "400",
        "#52606d",
    )

    text(svg, 40, top - 20, "分支", 13, "700")
    for i, (_, label) in enumerate(columns):
        text(svg, left + i * col_w + col_w / 2, top - 20, label, 13, "700", anchor="middle")
    text(svg, left + len(columns) * col_w + 28, top - 20, "下一轮验证定位", 13, "700")

    sorted_rows = sorted(rows, key=lambda r: int(r["priority_rank"]))
    for r, row in enumerate(sorted_rows):
        y = top + r * row_h
        rect(svg, 32, y - 34, width - 64, row_h - 12, "#fbfcfd", "#e4e7ec")
        text(svg, 46, y - 8, f'{row["branch_id"]}  {row["branch_name_cn"]}', 14, "700")
        text(svg, 46, y + 18, f'优先级 {row["priority_rank"]}：{row["priority_tier"]}', 13, "400", "#52606d")
        text(svg, 46, y + 44, f'Top细胞：{row["top_cell_type"]}；状态比：{row["status_ratio"]}', 12, "400", "#52606d")
        for i, (field, _) in enumerate(columns):
            score = float(row[field])
            x = left + i * col_w
            fill = color_for_score(score)
            rect(svg, x, y - 28, col_w - 14, 54, fill, "#d5d8df")
            label_fill = "#ffffff" if score >= 0.56 else "#182026"
            text(svg, x + (col_w - 14) / 2, y + 5, f"{score:.2f}", 18, "700", label_fill, "middle")
        note_x = left + len(columns) * col_w + 28
        for j, line in enumerate(wrap_text(str(row["next_test_focus"]), 330, 12)[:3]):
            text(svg, note_x, y - 10 + j * 18, line, 12, "400", "#344054")

    legend_y = height - 38
    text(svg, 40, legend_y, "判读边界：B1 需做增殖校正；B2 当前不能直接叫 CAF；B3 需排除正常上皮比例和分化状态混杂。", 13, "400", "#52606d")
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    branch_rows = read_csv(RESULTS / "candidate_branch_summary.csv")
    membership_rows = read_csv(RESULTS / "candidate_branch_gene_membership.csv")
    sc_rows = read_csv(RESULTS / "singlecell_branch_localization_summary.csv")
    status_rows = read_csv(RESULTS / "singlecell_branch_localization_by_sample_status.csv")

    branch_by_id = {row["branch_id"]: row for row in branch_rows}
    top_sc = {
        row["branch_id"]: row
        for row in sc_rows
        if int(fnum(row.get("rank_within_branch"), 999)) == 1
    }
    second_sc = {
        row["branch_id"]: row
        for row in sc_rows
        if int(fnum(row.get("rank_within_branch"), 999)) == 2
    }

    fdr_strength = {
        bid: -math.log10(max(fnum(row["min_theme_fdr"], 1.0), 1e-300))
        for bid, row in branch_by_id.items()
    }
    term_strength = {
        bid: math.log1p(fnum(row["matched_significant_terms"], 0.0))
        for bid, row in branch_by_id.items()
    }
    fdr_norm = normalize(fdr_strength)
    term_norm = normalize(term_strength)

    direction_ratio_values: dict[str, float] = {}
    localization_contrast_values: dict[str, float] = {}
    detail_rows: list[dict[str, object]] = []

    for bid, branch in branch_by_id.items():
        top = top_sc[bid]
        second = second_sc.get(bid)
        top_cell_type = top["cell_type"]
        top_mean = fnum(top["mean_branch_umi_per_cell"])
        second_mean = fnum(second["mean_branch_umi_per_cell"]) if second else 0.0
        localization_contrast = 1.0 - (second_mean / top_mean) if top_mean > 0 else 0.0
        localization_contrast_values[bid] = max(0.0, localization_contrast)

        normal = first_matching_status(status_rows, bid, top_cell_type, "normal")
        tumor = first_matching_status(status_rows, bid, top_cell_type, "tumor")
        normal_mean = fnum(normal["mean_branch_umi_per_cell"]) if normal else 0.0
        tumor_mean = fnum(tumor["mean_branch_umi_per_cell"]) if tumor else 0.0
        if branch["direction"] == "down_in_tumor":
            ratio = (normal_mean + 1e-9) / (tumor_mean + 1e-9)
            direction_label = "normal>tumor"
        else:
            ratio = (tumor_mean + 1e-9) / (normal_mean + 1e-9)
            direction_label = "tumor>normal"
        direction_ratio_values[bid] = math.log2(max(ratio, 1.0))

        detail_rows.append(
            {
                "branch_id": bid,
                "branch_name_cn": branch["branch_name_cn"],
                "direction": branch["direction"],
                "bulk_support_score": fnum(branch["primary_validation_support_rate"]),
                "functional_coherence_score": 0.65 * fdr_norm[bid] + 0.35 * term_norm[bid],
                "top_cell_type": top_cell_type,
                "top_cell_type_mean_branch_umi_per_cell": round(top_mean, 6),
                "second_cell_type": second["cell_type"] if second else "",
                "second_cell_type_mean_branch_umi_per_cell": round(second_mean, 6),
                "localization_contrast": localization_contrast,
                "branch_gene_detection_fraction_top_cell_type": fnum(top["branch_gene_detection_fraction"]),
                "normal_mean_in_top_cell_type": round(normal_mean, 6),
                "tumor_mean_in_top_cell_type": round(tumor_mean, 6),
                "status_direction_label": direction_label,
                "status_ratio": round(ratio, 4),
                "source_label": BRANCH_SOURCE_LABEL[bid],
                "representative_genes": top_genes_for_branch(membership_rows, bid),
            }
        )

    direction_norm = normalize(direction_ratio_values)
    contrast_norm = normalize(localization_contrast_values)
    for row in detail_rows:
        bid = str(row["branch_id"])
        row["singlecell_source_score"] = (
            0.5 * fnum(row["branch_gene_detection_fraction_top_cell_type"])
            + 0.5 * contrast_norm[bid]
        )
        row["tumor_status_direction_score"] = direction_norm[bid]
        row["overall_evidence_score"] = (
            0.30 * fnum(row["bulk_support_score"])
            + 0.30 * fnum(row["functional_coherence_score"])
            + 0.20 * fnum(row["singlecell_source_score"])
            + 0.20 * fnum(row["tumor_status_direction_score"])
        )

    detail_rows.sort(key=lambda row: fnum(row["overall_evidence_score"]), reverse=True)
    for rank, row in enumerate(detail_rows, start=1):
        row["priority_rank"] = rank
        row["priority_tier"] = "优先进入下一轮验证" if rank == 1 else "并行保留复核"
        row["next_test_focus"] = NEXT_HYPOTHESES[str(row["branch_id"])]["test"]
        row["interpretation_boundary"] = NEXT_HYPOTHESES[str(row["branch_id"])]["do_not"]

    evidence_fields = [
        "priority_rank",
        "priority_tier",
        "branch_id",
        "branch_name_cn",
        "direction",
        "bulk_support_score",
        "functional_coherence_score",
        "singlecell_source_score",
        "tumor_status_direction_score",
        "overall_evidence_score",
        "top_cell_type",
        "top_cell_type_mean_branch_umi_per_cell",
        "second_cell_type",
        "second_cell_type_mean_branch_umi_per_cell",
        "localization_contrast",
        "branch_gene_detection_fraction_top_cell_type",
        "normal_mean_in_top_cell_type",
        "tumor_mean_in_top_cell_type",
        "status_direction_label",
        "status_ratio",
        "source_label",
        "representative_genes",
        "next_test_focus",
        "interpretation_boundary",
    ]
    rounded_rows: list[dict[str, object]] = []
    for row in detail_rows:
        rounded = dict(row)
        for key in [
            "bulk_support_score",
            "functional_coherence_score",
            "singlecell_source_score",
            "tumor_status_direction_score",
            "overall_evidence_score",
            "localization_contrast",
        ]:
            rounded[key] = round(fnum(rounded[key]), 4)
        rounded_rows.append(rounded)
    write_csv(RESULTS / "branch_priority_evidence_matrix.csv", rounded_rows, evidence_fields)

    hypothesis_rows: list[dict[str, object]] = []
    for row in rounded_rows:
        bid = str(row["branch_id"])
        hypothesis_rows.append(
            {
                "priority_rank": row["priority_rank"],
                "branch_id": bid,
                "branch_name_cn": row["branch_name_cn"],
                "data_driven_hypothesis": NEXT_HYPOTHESES[bid]["hypothesis"],
                "supporting_evidence": (
                    f'bulk主验证支持率={row["bulk_support_score"]}; '
                    f'功能聚合分数={row["functional_coherence_score"]}; '
                    f'单细胞Top细胞={row["top_cell_type"]}; '
                    f'状态方向={row["status_direction_label"]}, 比值={row["status_ratio"]}'
                ),
                "next_validation_test": NEXT_HYPOTHESES[bid]["test"],
                "do_not_overclaim": NEXT_HYPOTHESES[bid]["do_not"],
            }
        )
    write_csv(
        RESULTS / "branch_next_hypotheses.csv",
        hypothesis_rows,
        [
            "priority_rank",
            "branch_id",
            "branch_name_cn",
            "data_driven_hypothesis",
            "supporting_evidence",
            "next_validation_test",
            "do_not_overclaim",
        ],
    )
    draw_priority_svg(rounded_rows, FIGURES / "branch_priority_evidence_matrix.svg")

    print("wrote=results/branch_priority_evidence_matrix.csv")
    print("wrote=results/branch_next_hypotheses.csv")
    print("wrote=figures/branch_priority_evidence_matrix.svg")
    print(
        "priority_order="
        + ";".join(f'{row["branch_id"]}:{row["priority_rank"]}' for row in rounded_rows)
    )


if __name__ == "__main__":
    main()
