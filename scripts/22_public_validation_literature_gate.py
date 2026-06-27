#!/usr/bin/env python3
from __future__ import annotations

import html
import io
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
NCBI_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
HPA_BASE = "https://www.proteinatlas.org"
DATE = "2026-06-26"


@dataclass(frozen=True)
class Candidate:
    gene_symbol: str
    candidate_layer: str
    expected_project_role: str


CANDIDATES = [
    Candidate("PLA2G7", "core", "APOE/C1Q 髓系核心候选"),
    Candidate("APOE", "core", "APOE/C1Q 髓系核心候选"),
    Candidate("CXCL10", "support", "干扰素/趋化 hub 支持层"),
    Candidate("STAT1", "support", "干扰素/趋化 hub 支持层"),
    Candidate("MMP9", "boundary", "基质/生长应激引力项"),
]

ESCC_TERMS = '("esophageal squamous cell carcinoma"[Title/Abstract] OR ESCC[Title/Abstract])'
EC_TERMS = '("esophageal cancer"[Title/Abstract] OR "esophageal carcinoma"[Title/Abstract] OR "esophageal neoplasm"[Title/Abstract])'
RISK_TERMS = "(prognos*[Title/Abstract] OR survival[Title/Abstract] OR immune[Title/Abstract] OR infiltration[Title/Abstract] OR microenvironment[Title/Abstract] OR biomarker[Title/Abstract] OR diagnostic[Title/Abstract] OR multi-omics[Title/Abstract] OR bioinformatics[Title/Abstract] OR single-cell[Title/Abstract] OR spatial[Title/Abstract])"
WETLAB_TERMS = ("qPCR", "RT-qPCR", "western blot", "immunohistochemistry", "IHC", "cell proliferation", "migration", "invasion", "xenograft", "knockdown", "overexpression")
PMC_TEXT_CACHE: dict[str, str] = {}


def urlopen_text(url: str, timeout: int = 60) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "escc-public-validation/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def eutils_json(endpoint: str, params: dict[str, object]) -> dict:
    url = f"{NCBI_EUTILS}/{endpoint}?" + urllib.parse.urlencode(params)
    text = urlopen_text(url)
    time.sleep(0.34)
    return json.loads(text)


def eutils_xml(endpoint: str, params: dict[str, object]) -> ET.Element:
    url = f"{NCBI_EUTILS}/{endpoint}?" + urllib.parse.urlencode(params)
    text = urlopen_text(url)
    time.sleep(0.34)
    return ET.fromstring(text)


def pubmed_search(term: str, retmax: int = 40) -> tuple[int, list[str]]:
    data = eutils_json("esearch.fcgi", {"db": "pubmed", "retmode": "json", "retmax": retmax, "sort": "relevance", "term": term})
    result = data.get("esearchresult", {})
    return int(result.get("count", 0)), result.get("idlist", [])


def fetch_pubmed_records(pmids: list[str]) -> list[dict[str, object]]:
    if not pmids:
        return []
    root = eutils_xml("efetch.fcgi", {"db": "pubmed", "retmode": "xml", "id": ",".join(pmids)})
    records = []
    for article in root.findall(".//PubmedArticle"):
        citation = article.find("./MedlineCitation")
        medline_article = citation.find("./Article") if citation is not None else None
        pmid = citation.findtext("./PMID", default="") if citation is not None else ""
        title = "".join(medline_article.findtext("./ArticleTitle", default="").split()) if False else medline_article.findtext("./ArticleTitle", default="")
        abstract_parts = []
        for node in medline_article.findall("./Abstract/AbstractText"):
            label = node.attrib.get("Label")
            text = "".join(node.itertext())
            abstract_parts.append(f"{label}: {text}" if label else text)
        journal = medline_article.findtext("./Journal/Title", default="")
        year = (
            medline_article.findtext("./Journal/JournalIssue/PubDate/Year")
            or medline_article.findtext("./Journal/JournalIssue/PubDate/MedlineDate")
            or ""
        )
        article_ids = {node.attrib.get("IdType", ""): node.text or "" for node in article.findall("./PubmedData/ArticleIdList/ArticleId")}
        records.append(
            {
                "pmid": pmid,
                "title": title,
                "abstract": " ".join(abstract_parts),
                "journal": journal,
                "year": year,
                "doi": article_ids.get("doi", ""),
                "pmcid": article_ids.get("pmc", ""),
                "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
                "pmc_url": f"https://www.ncbi.nlm.nih.gov/pmc/articles/{article_ids.get('pmc', '')}/" if article_ids.get("pmc") else "",
            }
        )
    return records


def fetch_pmc_plain_text(pmcid: str) -> str:
    if not pmcid:
        return ""
    if pmcid in PMC_TEXT_CACHE:
        return PMC_TEXT_CACHE[pmcid]
    try:
        root = eutils_xml("efetch.fcgi", {"db": "pmc", "retmode": "xml", "id": pmcid})
        parts = []
        for node in root.iter():
            if node.tag.split("}")[-1] in {"title", "p", "caption", "td", "th", "label"}:
                text = " ".join(" ".join(node.itertext()).split())
                if text:
                    parts.append(text)
        text = " ".join(parts)
    except Exception:
        text = ""
    PMC_TEXT_CACHE[pmcid] = text
    return text


def pmc_gene_review(gene: str, pmcid: str) -> dict[str, object]:
    text = fetch_pmc_plain_text(pmcid)
    if not pmcid:
        return {
            "pmc_review_status": "not_applicable",
            "pmc_text_gene_mention_count": 0,
            "pmc_text_risk_context_count": 0,
            "pmc_text_excerpt": "",
        }
    if not text:
        return {
            "pmc_review_status": "pmc_fetch_failed",
            "pmc_text_gene_mention_count": 0,
            "pmc_text_risk_context_count": 0,
            "pmc_text_excerpt": "",
        }
    text_low = text.lower()
    gene_low = gene.lower()
    mention_count = len(re.findall(rf"\b{re.escape(gene_low)}\b", text_low))
    risk_words = ["prognos", "survival", "immune", "infiltration", "microenvironment", "macrophage", "single-cell", "signature", "biomarker"]
    risk_context_count = 0
    excerpt = ""
    for match in re.finditer(rf"\b{re.escape(gene_low)}\b", text_low):
        start = max(0, match.start() - 180)
        end = min(len(text), match.end() + 180)
        window = text[start:end]
        if any(word in window.lower() for word in risk_words):
            risk_context_count += 1
            if not excerpt:
                excerpt = " ".join(window.split())
    if not excerpt and mention_count:
        match = re.search(rf"\b{re.escape(gene_low)}\b", text_low)
        if match:
            excerpt = " ".join(text[max(0, match.start() - 160) : min(len(text), match.end() + 160)].split())
    return {
        "pmc_review_status": "pmc_text_reviewed",
        "pmc_text_gene_mention_count": int(mention_count),
        "pmc_text_risk_context_count": int(risk_context_count),
        "pmc_text_excerpt": excerpt[:500],
    }


def classify_article(gene: str, record: dict[str, object]) -> dict[str, object]:
    text = f"{record.get('title', '')} {record.get('abstract', '')}"
    text_low = text.lower()
    title_low = str(record.get("title", "")).lower()
    escc_exact = any(term in text_low for term in ["esophageal squamous cell carcinoma", "escc"])
    broad_ec = any(term in text_low for term in ["esophageal cancer", "esophageal carcinoma", "esophageal neoplasm"])
    immune_story = any(term in text_low for term in ["immune", "infiltration", "microenvironment", "macrophage", "myeloid", "apoe", "c1q"])
    prognosis_story = any(term in text_low for term in ["prognos", "survival", "overall survival", "diagnostic", "biomarker"])
    multiomics_story = any(term in text_low for term in ["multi-omics", "bioinformatics", "single-cell", "spatial", "machine learning", "signature"])
    wetlab_story = any(term.lower() in text_low for term in WETLAB_TERMS)
    same_gene_title = gene.lower() in title_low
    gene_in_text = gene.lower() in text_low
    high_risk = gene_in_text and escc_exact and (prognosis_story or immune_story or multiomics_story)
    risk_score = sum([escc_exact, broad_ec, immune_story, prognosis_story, multiomics_story, wetlab_story, same_gene_title])
    if high_risk and wetlab_story:
        risk_label = "high_wetlab_overlap"
    elif high_risk:
        risk_label = "high_topic_overlap"
    elif gene_in_text and (escc_exact or broad_ec):
        risk_label = "context_overlap"
    else:
        risk_label = "low_relevance"
    return {
        "gene_symbol": gene,
        "escc_exact_context": escc_exact,
        "broad_esophageal_context": broad_ec,
        "immune_context": immune_story,
        "prognosis_or_biomarker_context": prognosis_story,
        "multiomics_context": multiomics_story,
        "wetlab_context_in_abstract": wetlab_story,
        "same_gene_in_title": same_gene_title,
        "gene_in_title_or_abstract": gene_in_text,
        "duplication_risk_score": int(risk_score),
        "duplication_risk_label": risk_label,
        "full_text_status": "pmc_available" if record.get("pmcid") else "abstract_only",
        "manual_fulltext_review_needed": bool(high_risk and not record.get("pmcid")),
    }


def literature_gate() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    query_rows = []
    article_rows = []
    seen_pmids: set[tuple[str, str]] = set()
    for candidate in CANDIDATES:
        gene = candidate.gene_symbol
        queries = {
            "exact_escc": f"{gene}[Title/Abstract] AND {ESCC_TERMS}",
            "exact_escc_risk": f"{gene}[Title/Abstract] AND {ESCC_TERMS} AND {RISK_TERMS}",
            "broad_esophageal": f"{gene}[Title/Abstract] AND {EC_TERMS}",
            "broad_esophageal_risk": f"{gene}[Title/Abstract] AND {EC_TERMS} AND {RISK_TERMS}",
        }
        for profile, term in queries.items():
            count, pmids = pubmed_search(term)
            query_rows.append(
                {
                    "gene_symbol": gene,
                    "candidate_layer": candidate.candidate_layer,
                    "expected_project_role": candidate.expected_project_role,
                    "search_profile": profile,
                    "query": term,
                    "pubmed_count": count,
                    "retrieved_pmids": ";".join(pmids),
                    "query_date": DATE,
                    "source": "NCBI PubMed E-utilities",
                }
            )
            for record in fetch_pubmed_records(pmids[:20]):
                key = (gene, record["pmid"])
                if key in seen_pmids:
                    continue
                seen_pmids.add(key)
                article_classification = classify_article(gene, record)
                if candidate.candidate_layer == "core" and record.get("pmcid") and article_classification["duplication_risk_label"] in {"high_wetlab_overlap", "high_topic_overlap", "context_overlap"}:
                    pmc_review = pmc_gene_review(gene, str(record.get("pmcid", "")))
                else:
                    pmc_review = {
                        "pmc_review_status": "not_run_support_or_low_risk",
                        "pmc_text_gene_mention_count": 0,
                        "pmc_text_risk_context_count": 0,
                        "pmc_text_excerpt": "",
                    }
                row = {
                    "candidate_layer": candidate.candidate_layer,
                    "expected_project_role": candidate.expected_project_role,
                    **record,
                    **article_classification,
                    **pmc_review,
                }
                article_rows.append(row)

    query_df = pd.DataFrame(query_rows)
    articles = pd.DataFrame(article_rows)
    gap_rows = []
    for candidate in CANDIDATES:
        gene = candidate.gene_symbol
        sub = articles[articles["gene_symbol"].eq(gene)].copy()
        queries = query_df[query_df["gene_symbol"].eq(gene)]
        if sub.empty:
            high_count = context_count = pmc_count = manual_count = 0
            top_titles = ""
            max_score = 0
        else:
            high_count = int(sub["duplication_risk_label"].isin(["high_wetlab_overlap", "high_topic_overlap"]).sum())
            context_count = int(sub["duplication_risk_label"].eq("context_overlap").sum())
            pmc_count = int(sub["full_text_status"].eq("pmc_available").sum())
            manual_count = int(sub["manual_fulltext_review_needed"].sum())
            max_score = int(sub["duplication_risk_score"].max())
            top_titles = " | ".join(sub.sort_values(["duplication_risk_score", "year"], ascending=[False, False]).head(3)["title"].astype(str))
        exact_count = int(queries.loc[queries["search_profile"].eq("exact_escc"), "pubmed_count"].max())
        exact_risk_count = int(queries.loc[queries["search_profile"].eq("exact_escc_risk"), "pubmed_count"].max())
        broad_count = int(queries.loc[queries["search_profile"].eq("broad_esophageal"), "pubmed_count"].max())
        if high_count > 0 and candidate.candidate_layer == "core":
            gate = "Conditional GO"
            interpretation = "存在同基因 ESCC 主题重叠，必须把本项目定位为 A1-APOE/C1Q 髓系来源再评估和扩展，而不是单基因全新发现。"
        elif high_count > 0:
            gate = "background_only"
            interpretation = "支持层或边界层基因存在重叠风险，不宜作为主创新入口。"
        elif broad_count > 0:
            gate = "Conditional GO"
            interpretation = "有食管癌语境文献，但未见强同题重叠；可继续作为公共数据候选，需全文复核。"
        else:
            gate = "GO"
            interpretation = "未检出明显同题 PubMed 摘要重叠；仍需全文/补充表层面复核。"
        gap_rows.append(
            {
                "gene_symbol": gene,
                "candidate_layer": candidate.candidate_layer,
                "expected_project_role": candidate.expected_project_role,
                "pubmed_exact_escc_count": exact_count,
                "pubmed_exact_escc_risk_count": exact_risk_count,
                "pubmed_broad_esophageal_count": broad_count,
                "retrieved_article_count": int(sub.shape[0]),
                "high_overlap_article_count": high_count,
                "context_overlap_article_count": context_count,
                "pmc_available_article_count": pmc_count,
                "manual_fulltext_review_needed_count": manual_count,
                "max_duplication_risk_score": max_score,
                "gate_decision_gene_level": gate,
                "top_overlap_titles": top_titles,
                "interpretation_cn": interpretation,
            }
        )
    return query_df, articles, pd.DataFrame(gap_rows)


def parse_hpa_chart_for_esophageal(cancer_html: str, gene: str) -> dict[str, object]:
    rows = []
    for array_match in re.finditer(r"barChart\((\[.*?\])", cancer_html, flags=re.S):
        arr = array_match.group(1)
        if "Esophageal" not in arr and "esoph" not in arr.lower():
            continue
        for tooltip_match in re.finditer(r'"tooltip":"(.*?)"', arr):
            tooltip = html.unescape(tooltip_match.group(1).replace("\\/", "/").replace("<br>", " ").replace("<\\/i>", "").replace("<i>", " "))
            if "Esophageal" in tooltip or "esoph" in tooltip.lower():
                rows.append(tooltip)
    return {
        "hpa_esophageal_ihc_auto_extracted": bool(rows),
        "hpa_esophageal_ihc_text": " || ".join(rows),
    }


def hpa_validation() -> pd.DataFrame:
    rows = []
    for candidate in CANDIDATES:
        gene = candidate.gene_symbol
        search_url = f"{HPA_BASE}/search/{urllib.parse.quote(gene)}?format=tsv&download=yes"
        try:
            tsv = urlopen_text(search_url, timeout=60)
            df = pd.read_csv(io.StringIO(tsv), sep="\t")
            row = df[df["Gene"].eq(gene)].iloc[0] if "Gene" in df.columns and df["Gene"].eq(gene).any() else df.iloc[0]
            ensembl = str(row.get("Ensembl", ""))
            cancer_url = f"{HPA_BASE}/{ensembl}-{gene}/cancer" if ensembl else ""
            cancer_html = urlopen_text(cancer_url, timeout=60) if cancer_url else ""
            chart = parse_hpa_chart_for_esophageal(cancer_html, gene) if cancer_html else {}
            rows.append(
                {
                    "gene_symbol": gene,
                    "candidate_layer": candidate.candidate_layer,
                    "expected_project_role": candidate.expected_project_role,
                    "hpa_search_url": search_url,
                    "hpa_gene_url": f"{HPA_BASE}/{ensembl}-{gene}" if ensembl else "",
                    "hpa_cancer_url": cancer_url,
                    "hpa_ensembl": ensembl,
                    "hpa_evidence": row.get("Evidence", ""),
                    "hpa_hpa_evidence": row.get("HPA evidence", ""),
                    "hpa_rna_cancer_specificity": row.get("RNA cancer specificity", ""),
                    "hpa_rna_cancer_distribution": row.get("RNA cancer distribution", ""),
                    "hpa_rna_cancer_specific_ptpm": row.get("RNA cancer specific pTPM", ""),
                    "hpa_protein_tissue_specificity": row.get("Protein tissue specificity", ""),
                    "hpa_protein_tissue_distribution": row.get("Protein tissue distribution", ""),
                    "hpa_protein_cell_type_specificity": row.get("Protein cell type specificity", ""),
                    "hpa_protein_cell_type_distribution": row.get("Protein cell type distribution", ""),
                    "hpa_subcellular_location": row.get("Subcellular location", ""),
                    **chart,
                    "protein_validation_interpretation_cn": "HPA 仅作为公开数据库层证据；若未自动抽取食管癌 IHC，不可写成食管癌蛋白验证。",
                }
            )
            time.sleep(0.5)
        except Exception as exc:
            rows.append(
                {
                    "gene_symbol": gene,
                    "candidate_layer": candidate.candidate_layer,
                    "expected_project_role": candidate.expected_project_role,
                    "hpa_search_url": search_url,
                    "hpa_error": repr(exc),
                    "protein_validation_interpretation_cn": "HPA 自动访问失败；需人工复核，不能作为支持证据。",
                }
            )
    return pd.DataFrame(rows)


def write_text_outputs(query_df: pd.DataFrame, articles: pd.DataFrame, gap: pd.DataFrame, hpa: pd.DataFrame) -> None:
    strategy_lines = [
        "# 文献与公共蛋白验证检索策略",
        "",
        f"- 检索日期：{DATE}",
        "- 文献来源：NCBI PubMed E-utilities。",
        "- 公共蛋白/RNA来源：The Human Protein Atlas gene search TSV 与 cancer 页面。",
        "- 核心候选：PLA2G7、APOE；支持层：CXCL10、STAT1；边界层：MMP9。",
        "- PubMed 检索包含 exact ESCC、exact ESCC+risk terms、broad esophageal、broad esophageal+risk terms 四类。",
        "- 风险词包含 prognosis/survival/immune/infiltration/microenvironment/biomarker/diagnostic/multi-omics/bioinformatics/single-cell/spatial。",
        "- 该脚本只把 PMC 可用项视为可自动全文进入；非 PMC 高风险项标记为需要人工全文复核。",
        "",
        "## 查询式",
    ]
    for row in query_df.itertuples(index=False):
        strategy_lines.append(f"- {row.gene_symbol} / {row.search_profile}: {row.query}")
    (RESULTS / "literature_search_strategy.txt").write_text("\n".join(strategy_lines) + "\n", encoding="utf-8")

    high = gap[gap["high_overlap_article_count"] > 0]
    manual_needed = int(gap["manual_fulltext_review_needed_count"].sum())
    if any((gap["gene_symbol"].isin(["PLA2G7", "APOE"])) & (gap["gate_decision_gene_level"].eq("GO"))):
        main_decision = "Conditional GO"
    else:
        main_decision = "Conditional GO"
    risk_lines = [
        "# 重复风险判断",
        "",
        f"- 总体判断：{main_decision}",
        "- 原因：当前候选不是单基因新发现，而是 ESCC 公共数据多证据链中收敛出的 A1 髓系炎症候选信号；`PLA2G7/APOE` 只能作为第一轮候选，必须接受后续高风险文献门禁。",
        "- 若 PubMed 已有同基因 ESCC 免疫/预后/生信文章，本项目必须改写为多证据再评估、来源定位和候选机制扩展，不能声称首次发现。",
        f"- 需人工全文复核的高风险非 PMC 文献数：{manual_needed}",
        "",
        "## 基因级风险",
    ]
    for row in gap.itertuples(index=False):
        risk_lines.append(
            f"- {row.gene_symbol}: {row.gate_decision_gene_level}; exact ESCC={row.pubmed_exact_escc_count}; high_overlap={row.high_overlap_article_count}; {row.interpretation_cn}"
        )
    (RESULTS / "risk_of_duplication.txt").write_text("\n".join(risk_lines) + "\n", encoding="utf-8")

    novelty_lines = [
        "# 可写作的新颖性边界",
        "",
        "- 可写：基于多证据公共数据路径，在 ESCC 中发现 A1 免疫炎症候选轴，并复核其与 APOE/C1Q 巨噬细胞信号的公共数据来源关系。",
        "- 可写：干扰素/趋化 hub 与 APOE/C1Q 髓系信号共同解释 A1 的免疫炎症侧；基质/生长应激项作为必须校正的背景层。",
        "- 不可写：不能声称已经完成 qPCR、Western blot、IHC、细胞或动物实验验证。",
        "- 不可写：不能把 HPA 公开数据库证据写成本文新做蛋白实验。",
        "- 待全文复核后再决定：是否剔除高重复风险基因后重新收敛候选，或把主线降为 A1 髓系炎症 signature 而非单基因故事。",
    ]
    (RESULTS / "novelty_statement.txt").write_text("\n".join(novelty_lines) + "\n", encoding="utf-8")

    decision_lines = [
        "# 候选决策",
        "",
        f"- 当前决策：{main_decision}",
        "- 第一轮候选方向：A1 髓系炎症候选信号；`PLA2G7/APOE` 需后续高风险文献门禁确认，不能直接作为题目级双核心。",
        "- 保留条件：完成高风险文献全文/补充表复核后，如果已有同题单基因 ESCC 免疫预后故事，应避免单基因命名，改成多证据来源定位和保守 signature 叙事。",
        "- 公共蛋白边界：HPA 支持只能作为公开数据库层证据；若食管癌 IHC 未自动抽取，不能用于蛋白验证结论。",
        "- 下一步：人工/自动全文复核高风险文献，必要时生成手动下载清单；同时准备 manuscript 的公共数据方法和限制段。",
    ]
    (RESULTS / "candidate_decision.txt").write_text("\n".join(decision_lines) + "\n", encoding="utf-8")

    manual_rows = articles[articles.get("manual_fulltext_review_needed", pd.Series(dtype=bool)).astype(bool)].copy()
    if manual_rows.empty:
        pd.DataFrame(columns=["gene_symbol", "pmid", "title", "target_path", "source_url", "reason"]).to_csv(RESULTS / "manual_download_manifest.csv", index=False)
        (RESULTS / "manual_download_instructions.txt").write_text(
            "# 手动下载说明\n\n当前自动检索未发现必须手动下载的高风险非 PMC 全文；后续如扩展 Google Scholar/出版社补充表，再更新此文件。\n",
            encoding="utf-8",
        )
    else:
        manual = manual_rows[["gene_symbol", "pmid", "title", "pubmed_url", "doi"]].copy()
        manual["target_path"] = manual.apply(lambda r: f"data/{r['gene_symbol']}_{r['pmid']}_fulltext.pdf", axis=1)
        manual["reason"] = "PubMed 摘要显示同基因 ESCC 免疫/预后/生信重叠风险，但没有 PMC 自动全文；需要人工下载全文和补充表。"
        manual = manual.rename(columns={"pubmed_url": "source_url"})
        manual[["gene_symbol", "pmid", "title", "target_path", "source_url", "doi", "reason"]].to_csv(RESULTS / "manual_download_manifest.csv", index=False)
        lines = ["# 手动下载说明", "", "以下文献需要人工下载全文和补充表，放入 manifest 指定路径后再复核：", ""]
        for row in manual.itertuples(index=False):
            lines.append(f"- {row.gene_symbol} PMID {row.pmid}: {row.target_path}")
        (RESULTS / "manual_download_instructions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    query_df, articles, gap = literature_gate()
    hpa = hpa_validation()
    query_df.to_csv(RESULTS / "public_validation_pubmed_query_counts.csv", index=False)
    articles.to_csv(RESULTS / "fulltext_table_duplication_gate.csv", index=False)
    gap.to_csv(RESULTS / "literature_gap_table.csv", index=False)
    hpa.to_csv(RESULTS / "public_protein_hpa_validation.csv", index=False)
    write_text_outputs(query_df, articles, gap, hpa)
    print("public_validation_literature_gate_done")
    print(gap[["gene_symbol", "gate_decision_gene_level", "pubmed_exact_escc_count", "high_overlap_article_count", "manual_fulltext_review_needed_count"]].to_string(index=False))
    print(hpa[["gene_symbol", "hpa_evidence", "hpa_rna_cancer_specificity", "hpa_esophageal_ihc_auto_extracted"]].to_string(index=False))


if __name__ == "__main__":
    main()
