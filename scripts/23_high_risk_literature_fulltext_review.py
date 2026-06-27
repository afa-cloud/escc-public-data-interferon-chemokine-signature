#!/usr/bin/env python3
from __future__ import annotations

import csv
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
DATE = "2026-06-26"


PRIORITY = {
    "APOE": "core",
    "PLA2G7": "core",
    "CXCL10": "support",
    "STAT1": "support",
    "MMP9": "boundary",
}

PIPELINE_TERMS = {
    "hdwgcnA": "hdWGCNA",
    "wgcna": "WGCNA",
    "single-cell": "single-cell",
    "single cell": "single-cell",
    "gse196756": "GSE196756",
    "cellchat": "CellChat",
    "limma": "limma",
    "lasso": "LASSO",
    "svm-rfe": "SVM-RFE",
    "immune infiltration": "immune infiltration",
    "drug prediction": "drug prediction",
    "molecular docking": "molecular docking",
    "bioinformatics": "bioinformatics",
}

WETLAB_TERMS = [
    "in vitro",
    "qpcr",
    "rt-qpcr",
    "taqman",
    "western blot",
    "immunohistochemical",
    "immunohistochemistry",
    "ihc",
    "silencing",
    "knockdown",
    "cell proliferation",
    "migration",
    "invasion",
    "functional assays",
    "tissue microarray",
]


def clean_html(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = text.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")
    return " ".join(text.split())


def read_prior_manifest() -> pd.DataFrame:
    path = RESULTS / "manual_download_manifest.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if {"gene_symbol", "pmid", "title", "target_path", "source_url", "doi"}.issubset(df.columns):
        return df.copy()
    if {"gene_symbol", "pmid", "source_article", "target_relative_path"}.issubset(df.columns):
        converted = df.rename(
            columns={
                "source_article": "title",
                "target_relative_path": "target_path",
                "url": "source_url",
                "doi_or_pmid": "doi",
            }
        )
        if "doi" not in converted.columns:
            converted["doi"] = converted["pmid"]
        return converted
    raise ValueError("manual_download_manifest.csv lacks expected columns")


def europe_pmc_record(pmid: str) -> dict[str, Any]:
    params = {
        "query": f"EXT_ID:{pmid} AND SRC:MED",
        "format": "json",
        "pageSize": 1,
        "resultType": "core",
    }
    response = requests.get(EUROPE_PMC, params=params, timeout=45)
    response.raise_for_status()
    result = response.json().get("resultList", {}).get("result", [])
    time.sleep(0.25)
    return result[0] if result else {}


def fulltext_urls(record: dict[str, Any]) -> tuple[str, str, str]:
    pdf_urls: list[str] = []
    html_urls: list[str] = []
    doi_urls: list[str] = []
    for item in record.get("fullTextUrlList", {}).get("fullTextUrl", []) or []:
        url = item.get("url", "")
        if not url:
            continue
        style = str(item.get("documentStyle", "")).lower()
        availability = str(item.get("availabilityCode", "")).upper()
        if availability == "OA" and style == "pdf":
            pdf_urls.append(url)
        elif availability == "OA" and style in {"html", "doi"}:
            html_urls.append(url)
        elif style == "doi":
            doi_urls.append(url)
    return ";".join(dict.fromkeys(pdf_urls)), ";".join(dict.fromkeys(html_urls)), ";".join(dict.fromkeys(doi_urls))


def try_download_pdf(urls: str, target: Path) -> tuple[str, int]:
    if target.exists() and target.stat().st_size > 5000:
        return "local_file_exists", target.stat().st_size
    for url in [u for u in urls.split(";") if u]:
        try:
            response = requests.get(url, timeout=60, headers={"User-Agent": "escc-literature-gate/1.0"})
            if response.status_code != 200:
                continue
            content = response.content
            if not content.startswith(b"%PDF"):
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            return "downloaded_open_access_pdf", target.stat().st_size
        except Exception:
            continue
    return ("missing_not_open_access" if not urls else "open_access_download_failed", 0)


def pdf_text_status(path: Path) -> tuple[bool, int, str]:
    if not path.exists() or path.stat().st_size == 0:
        return False, 0, ""
    try:
        reader = PdfReader(str(path))
        pages = len(reader.pages)
        parts = []
        for page in reader.pages[:8]:
            parts.append(page.extract_text() or "")
        return True, pages, " ".join(" ".join(parts).split())[:2000]
    except Exception as exc:
        return False, 0, f"PDF_READ_ERROR: {exc!r}"


def risk_from_abstract(gene: str, title: str, abstract: str) -> dict[str, Any]:
    text = f"{title} {abstract}"
    low = text.lower()
    matched_pipeline_terms = [label for key, label in PIPELINE_TERMS.items() if key.lower() in low]
    matched_wetlab_terms = [term for term in WETLAB_TERMS if term in low]
    gene_in_abstract = bool(re.search(rf"\b{re.escape(gene.lower())}\b", low))
    diagnostic_or_prognostic = any(term in low for term in ["diagnostic", "prognos", "survival", "biomarker", "auc"])
    macrophage_or_immune = any(term in low for term in ["macrophage", "myeloid", "immune", "immunosuppressive", "infiltration"])
    same_escc = "esophageal squamous cell carcinoma" in low or "escc" in low

    if gene == "APOE" and gene_in_abstract and same_escc and len(matched_pipeline_terms) >= 5:
        decision = "NO-GO_as_named_core_gene"
        action = "停止把 APOE 写成题目级核心新发现；只能作为已知 APOE/C1Q/TAM 文献背景和 A1 来源解释锚点。"
    elif gene == "PLA2G7" and gene_in_abstract and same_escc and diagnostic_or_prognostic:
        decision = "NO-GO_as_single_diagnostic_gene"
        action = "停止把 PLA2G7 写成全新诊断标志物；若保留，只能作为 A1 中的已知 signature 成员或待复核背景。"
    elif gene in {"CXCL10", "STAT1", "MMP9"} and gene_in_abstract and same_escc:
        decision = "background_only"
        action = "仅作为支持层或边界层文献背景，不作为主创新入口。"
    elif gene_in_abstract and same_escc:
        decision = "Conditional_GO_needs_fulltext"
        action = "摘要提示同癌种同基因重叠，需全文和补表后再决定。"
    else:
        decision = "needs_fulltext_or_manual_review"
        action = "摘要证据不足，仍需全文和补充表复核。"

    return {
        "abstract_gene_mentioned": gene_in_abstract,
        "abstract_escc_context": same_escc,
        "abstract_diagnostic_or_prognostic": diagnostic_or_prognostic,
        "abstract_macrophage_or_immune": macrophage_or_immune,
        "abstract_pipeline_overlap_terms": ";".join(matched_pipeline_terms),
        "abstract_wetlab_terms": ";".join(matched_wetlab_terms),
        "abstract_level_decision": decision,
        "recommended_project_action": action,
    }


def build_outputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prior = read_prior_manifest()
    rows = []
    manifest_rows = []
    for i, item in enumerate(prior.itertuples(index=False), start=1):
        gene = str(getattr(item, "gene_symbol"))
        pmid = str(getattr(item, "pmid"))
        fallback_title = str(getattr(item, "title"))
        target_rel = str(getattr(item, "target_path"))
        target = ROOT / target_rel
        doi = "" if pd.isna(getattr(item, "doi", "")) else str(getattr(item, "doi", ""))
        source_url = str(getattr(item, "source_url", f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"))

        record = europe_pmc_record(pmid)
        title = record.get("title") or fallback_title
        abstract = clean_html(record.get("abstractText", ""))
        pdf_urls, html_urls, doi_urls = fulltext_urls(record)
        download_status, file_size = try_download_pdf(pdf_urls, target)
        readable, page_count, local_excerpt = pdf_text_status(target)
        risk = risk_from_abstract(gene, str(title), abstract)
        required = risk["abstract_level_decision"] in {
            "NO-GO_as_named_core_gene",
            "NO-GO_as_single_diagnostic_gene",
            "Conditional_GO_needs_fulltext",
            "background_only",
        }
        failure = ""
        if not target.exists():
            failure = "Europe PMC 未提供开放 PDF，或开放链接不可自动下载。"
        elif not readable:
            failure = "本地 PDF 存在但未通过基础可读性检查。"

        rows.append(
            {
                "gene_symbol": gene,
                "candidate_layer": PRIORITY.get(gene, ""),
                "pmid": pmid,
                "title": title,
                "doi": record.get("doi") or doi,
                "journal": record.get("journalTitle", "") or record.get("journalInfo", {}).get("journal", {}).get("title", ""),
                "publication_year": record.get("pubYear", ""),
                "is_open_access": record.get("isOpenAccess", ""),
                "has_pdf": record.get("hasPDF", ""),
                "has_supplement": record.get("hasSuppl", ""),
                "in_pmc": record.get("inPMC", ""),
                "pmcid": record.get("pmcid", ""),
                "oa_pdf_urls": pdf_urls,
                "oa_html_urls": html_urls,
                "doi_urls": doi_urls,
                "target_path": target_rel,
                "local_file_exists": target.exists(),
                "local_file_size_bytes": target.stat().st_size if target.exists() else file_size,
                "local_pdf_readable": readable,
                "local_pdf_page_count": page_count,
                "auto_download_status": download_status,
                "fulltext_gate_status": "reviewable_local_pdf" if readable else "blocked_manual_download",
                "abstract_text": abstract,
                "local_pdf_text_excerpt": local_excerpt,
                **risk,
            }
        )

        manifest_rows.append(
            {
                "item_id": f"{gene}_{pmid}",
                "source_article": title,
                "file_label": "full_text_pdf_and_supplement_if_available",
                "url": source_url or doi_urls,
                "doi_or_pmid": record.get("doi") or doi or pmid,
                "expected_filename": Path(target_rel).name,
                "target_relative_path": target_rel,
                "file_type": "pdf",
                "required_for_gate": "yes" if required else "context_only",
                "download_status": "present" if readable else "missing",
                "failure_reason": failure,
                "notes": risk["recommended_project_action"],
                "gene_symbol": gene,
                "pmid": pmid,
            }
        )

    status = pd.DataFrame(rows)
    manifest = pd.DataFrame(manifest_rows)
    decisions = []
    for gene, sub in status.groupby("gene_symbol", sort=False):
        labels = set(sub["abstract_level_decision"].astype(str))
        if "NO-GO_as_named_core_gene" in labels:
            gene_decision = "NO-GO_as_named_core_gene"
            action = "不得继续作为题目级核心基因；将其改为已发表 APOE/C1Q 巨噬细胞背景证据。"
        elif "NO-GO_as_single_diagnostic_gene" in labels:
            gene_decision = "NO-GO_as_single_gene_marker"
            action = "不得继续作为单基因诊断/生信创新点；可在 A1 signature 中保留为非新颖背景成员。"
        elif gene in {"CXCL10", "STAT1", "MMP9"}:
            gene_decision = "background_only"
            action = "只保留为支持层或边界层，不进入主线候选。"
        else:
            gene_decision = "Conditional_GO_needs_fulltext"
            action = "需要全文和补充表复核后再定。"
        decisions.append(
            {
                "gene_symbol": gene,
                "candidate_layer": PRIORITY.get(gene, ""),
                "gene_level_decision_after_abstract_review": gene_decision,
                "manual_fulltext_items": int(sub["fulltext_gate_status"].eq("blocked_manual_download").sum()),
                "reviewable_local_pdf_items": int(sub["fulltext_gate_status"].eq("reviewable_local_pdf").sum()),
                "highest_risk_pmids": ";".join(sub.loc[sub["abstract_level_decision"].str.startswith("NO-GO"), "pmid"].astype(str)),
                "recommended_project_action_cn": action,
            }
        )
    return status, manifest, pd.DataFrame(decisions)


def write_text_outputs(status: pd.DataFrame, decisions: pd.DataFrame) -> None:
    apoe_hit = status[(status["gene_symbol"].eq("APOE")) & (status["pmid"].astype(str).eq("42136238"))]
    apoe_sentence = ""
    if not apoe_hit.empty:
        row = apoe_hit.iloc[0]
        terms = row["abstract_pipeline_overlap_terms"] or "同类 bulk/scRNA/WGCNA/机器学习流程"
        apoe_sentence = (
            f"- APOE PMID 42136238 摘要已显示 ESCC、macrophage-related genes、{terms}，"
            "并明确包含 APOE 四基因模型和体外功能验证；APOE 不能再作为题目级核心新发现。"
        )

    lines = [
        "# 重复风险判断",
        "",
        "- 总体判断：A1 signature 仍为 Conditional GO；`APOE` 作为命名核心基因为 NO-GO；`PLA2G7` 作为单基因诊断/标志物创新点为 NO-GO 或至少高风险。",
        "- 原因：第 23 模块对高风险文献摘要、开放全文链接、本地 PDF 可读性和手动下载缺口进行了复核。",
        apoe_sentence,
        "- 对当前项目的影响：后续不应再使用 A1-PLA2G7/APOE 作为题目级双核心命名；更稳妥的方向是 A1 髓系炎症 signature 的公共数据来源定位，或重新在 A1 中排除已发表高风险基因后再筛新候选。",
        "",
        "## 基因级决策",
    ]
    for row in decisions.itertuples(index=False):
        lines.append(
            f"- {row.gene_symbol}: {row.gene_level_decision_after_abstract_review}; "
            f"人工全文缺口 {row.manual_fulltext_items}; {row.recommended_project_action_cn}"
        )
    (RESULTS / "risk_of_duplication.txt").write_text("\n".join([x for x in lines if x]) + "\n", encoding="utf-8")

    decision_lines = [
        "# 候选决策",
        "",
        "- 当前决策：A1 signature Conditional GO；`APOE` 题目级核心 NO-GO；`PLA2G7` 单基因标志物创新点高风险/不宜作为主线。",
        "- 立即调整：停止把主线命名为 A1-`PLA2G7/APOE` 双核心；改为 A1 髓系炎症 signature 的公共数据验证与来源定位，或下一步在 A1 中剔除已发表高风险基因后重新收敛候选。",
        "- 保留内容：`APOE/C1Q` 巨噬细胞仍可作为已知 ESCC 髓系生态背景和来源解释，不作为本文新发现。",
        "- 公共验证边界：HPA 仍只能作为公开数据库层证据；未完成本项目湿实验，不能写成 qPCR、IHC、细胞或动物验证。",
        "- 下一步：运行或复核第 24 模块，对剔除高重复风险入口后的 A1 post-gate signature 做 bulk、外部验证、单细胞来源定位和第二轮文献门禁。",
    ]
    (RESULTS / "candidate_decision.txt").write_text("\n".join(decision_lines) + "\n", encoding="utf-8")

    novelty_lines = [
        "# 可写作的新颖性边界",
        "",
        "- 可写：基于多证据公共数据路径，呈现 A1 髓系炎症 signature 的公共数据验证、来源定位和证据边界。",
        "- 可写：`APOE/C1Q` 巨噬细胞、干扰素/趋化 hub 与基质/生长应激背景共同解释 A1 的混合来源，但必须说明这些是公共数据关联和已知文献背景。",
        "- 不可写：不能把 `APOE` 或 `PLA2G7` 写成本文题目级新核心、首次发现或新的单基因诊断/预后标志物。",
        "- 不可写：不能声称已经完成 qPCR、Western blot、IHC、细胞或动物实验验证。",
        "- 不可写：不能把 HPA 公开数据库证据写成本文新做蛋白实验。",
        "- 后续选择：要么排除高重复风险基因后在 A1 中重新收敛候选，要么将稿件定位为 ESCC 公共数据 signature 分析与来源定位，而非单基因创新稿。",
    ]
    (RESULTS / "novelty_statement.txt").write_text("\n".join(novelty_lines) + "\n", encoding="utf-8")

    instructions = [
        "# 手动下载说明",
        "",
        "- 清单位置：`results/manual_download_manifest.csv`。",
        "- 文件放置位置：清单中的 `target_relative_path`，均位于 `data/` 下。",
        "- 可运行脚本：`python3 scripts/23_high_risk_literature_fulltext_review.py`。",
        "- 若使用 PowerShell，可在项目根目录运行：`python scripts/23_high_risk_literature_fulltext_review.py`。",
        "- 脚本会跳过已经存在且可读的 PDF，并继续检查仍缺失的文件。",
        "- 下载完成后请回复：`已下载，继续审查`。",
        "- 注意：对 `APOE_42136238`，即使全文未下载，摘要已足以触发 APOE 题目级核心 NO-GO；全文主要用于确认补充表和细节边界。",
    ]
    (RESULTS / "manual_download_instructions.txt").write_text("\n".join(instructions) + "\n", encoding="utf-8")


def main() -> None:
    status, manifest, decisions = build_outputs()
    status.to_csv(RESULTS / "high_risk_literature_fulltext_status.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    manifest.to_csv(RESULTS / "manual_download_manifest.csv", index=False)
    decisions.to_csv(RESULTS / "high_risk_literature_duplication_decision.csv", index=False)
    write_text_outputs(status, decisions)
    print("high_risk_literature_fulltext_review_done")
    print(decisions.to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
