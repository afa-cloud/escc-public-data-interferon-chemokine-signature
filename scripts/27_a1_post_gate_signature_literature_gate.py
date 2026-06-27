#!/usr/bin/env python3
from __future__ import annotations

import csv
import html
import json
import math
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
NCBI_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
CHINESE_FONT = Path("/System/Library/Fonts/Supplemental/Arial Unicode.ttf")
DATE = "2026-06-26"

ESCC_TERMS = '("esophageal squamous cell carcinoma"[Title/Abstract] OR ESCC[Title/Abstract])'
EC_TERMS = '("esophageal cancer"[Title/Abstract] OR "esophageal carcinoma"[Title/Abstract] OR "esophageal neoplasm"[Title/Abstract] OR esophageal[Title/Abstract])'
RISK_TERMS = (
    "(prognos*[Title/Abstract] OR survival[Title/Abstract] OR immune[Title/Abstract] "
    "OR infiltration[Title/Abstract] OR microenvironment[Title/Abstract] OR biomarker[Title/Abstract] "
    "OR diagnostic[Title/Abstract] OR signature[Title/Abstract] OR multi-omics[Title/Abstract] "
    "OR bioinformatics[Title/Abstract] OR single-cell[Title/Abstract] OR spatial[Title/Abstract] "
    "OR machine learning[Title/Abstract] OR WGCNA[Title/Abstract] OR interferon[Title/Abstract] "
    "OR chemokine[Title/Abstract])"
)
WETLAB_TERMS = [
    "qpcr",
    "rt-qpcr",
    "western blot",
    "immunohistochemistry",
    "ihc",
    "knockdown",
    "overexpression",
    "cell proliferation",
    "migration",
    "invasion",
    "xenograft",
    "taqman",
]
RISK_WORDS = [
    "prognos",
    "survival",
    "immune",
    "infiltration",
    "microenvironment",
    "biomarker",
    "diagnostic",
    "signature",
    "single-cell",
    "single cell",
    "spatial",
    "wgcna",
    "machine learning",
    "interferon",
    "chemokine",
    "macrophage",
    "myeloid",
]
PMC_TEXT_CACHE: dict[str, str] = {}


def urlopen_text(url: str, timeout: int = 60) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "escc-post-gate-literature-gate/1.0"})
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


def pubmed_search(term: str, retmax: int = 50) -> tuple[int, list[str], str]:
    try:
        data = eutils_json("esearch.fcgi", {"db": "pubmed", "retmode": "json", "retmax": retmax, "sort": "relevance", "term": term})
        result = data.get("esearchresult", {})
        return int(result.get("count", 0)), result.get("idlist", []), "ok"
    except Exception as exc:
        return -1, [], f"failed:{type(exc).__name__}:{exc}"


def fetch_pubmed_records(pmids: list[str]) -> list[dict[str, object]]:
    if not pmids:
        return []
    try:
        root = eutils_xml("efetch.fcgi", {"db": "pubmed", "retmode": "xml", "id": ",".join(pmids)})
    except Exception:
        return []
    records = []
    for article in root.findall(".//PubmedArticle"):
        citation = article.find("./MedlineCitation")
        medline_article = citation.find("./Article") if citation is not None else None
        if citation is None or medline_article is None:
            continue
        pmid = citation.findtext("./PMID", default="")
        title_node = medline_article.find("./ArticleTitle")
        title = " ".join(" ".join(title_node.itertext()).split()) if title_node is not None else ""
        abstract_parts = []
        for node in medline_article.findall("./Abstract/AbstractText"):
            label = node.attrib.get("Label")
            text = " ".join(" ".join(node.itertext()).split())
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
                "title": " ".join(title.split()),
                "abstract": " ".join(" ".join(abstract_parts).split()),
                "journal": journal,
                "year": year,
                "doi": article_ids.get("doi", ""),
                "pmcid": article_ids.get("pmc", ""),
                "pubmed_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
                "pmc_url": f"https://www.ncbi.nlm.nih.gov/pmc/articles/{article_ids.get('pmc', '')}/" if article_ids.get("pmc") else "",
            }
        )
    return records


def europe_pmc_record(pmid: str) -> dict[str, object]:
    try:
        response = requests.get(
            EUROPE_PMC,
            params={"query": f"EXT_ID:{pmid} AND SRC:MED", "format": "json", "pageSize": 1, "resultType": "core"},
            timeout=45,
            headers={"User-Agent": "escc-post-gate-literature-gate/1.0"},
        )
        response.raise_for_status()
        result = response.json().get("resultList", {}).get("result", [])
        time.sleep(0.25)
        return result[0] if result else {}
    except Exception:
        return {}


def europe_pmc_fulltext_flags(record: dict[str, object]) -> tuple[bool, str, str]:
    urls = []
    has_oa_pdf = False
    has_oa_html = False
    for item in record.get("fullTextUrlList", {}).get("fullTextUrl", []) or []:
        url = item.get("url", "")
        if not url:
            continue
        style = str(item.get("documentStyle", "")).lower()
        availability = str(item.get("availabilityCode", "")).upper()
        urls.append(f"{style}:{availability}:{url}")
        if availability == "OA" and style == "pdf":
            has_oa_pdf = True
        if availability == "OA" and style in {"html", "doi"}:
            has_oa_html = True
    return has_oa_pdf or has_oa_html, ";".join(urls), str(record.get("pmcid", ""))


def fetch_pmc_plain_text(pmcid: str) -> str:
    if not pmcid:
        return ""
    if pmcid in PMC_TEXT_CACHE:
        return PMC_TEXT_CACHE[pmcid]
    try:
        root = eutils_xml("efetch.fcgi", {"db": "pmc", "retmode": "xml", "id": pmcid})
        parts = []
        for node in root.iter():
            tag = node.tag.split("}")[-1]
            if tag in {"article-title", "title", "p", "caption", "td", "th", "label"}:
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
            "pmc_review_status": "not_available",
            "pmc_gene_mention_count": 0,
            "pmc_risk_context_count": 0,
            "pmc_excerpt": "",
        }
    if not text:
        return {
            "pmc_review_status": "fetch_failed",
            "pmc_gene_mention_count": 0,
            "pmc_risk_context_count": 0,
            "pmc_excerpt": "",
        }
    low = text.lower()
    gene_low = gene.lower()
    mentions = list(re.finditer(rf"\b{re.escape(gene_low)}\b", low))
    risk_count = 0
    excerpt = ""
    for match in mentions:
        start = max(0, match.start() - 220)
        end = min(len(text), match.end() + 220)
        window = text[start:end]
        if any(word in window.lower() for word in RISK_WORDS):
            risk_count += 1
            if not excerpt:
                excerpt = " ".join(window.split())
    if not excerpt and mentions:
        match = mentions[0]
        excerpt = " ".join(text[max(0, match.start() - 200) : min(len(text), match.end() + 200)].split())
    return {
        "pmc_review_status": "reviewed",
        "pmc_gene_mention_count": int(len(mentions)),
        "pmc_risk_context_count": int(risk_count),
        "pmc_excerpt": excerpt[:600],
    }


def load_signature_genes() -> list[str]:
    definitions = pd.read_csv(RESULTS / "a1_post_literature_gate_signature_definitions.csv")
    row = definitions[definitions["gene_set_id"].eq("A1_post_gate_interferon_signature")].iloc[0]
    return [gene.strip().upper() for gene in str(row["gene_symbols"]).split(";") if gene.strip()]


def classify_article(gene: str, record: dict[str, object], pmc_review: dict[str, object]) -> dict[str, object]:
    title = str(record.get("title", ""))
    abstract = str(record.get("abstract", ""))
    text = f"{title} {abstract}"
    low = text.lower()
    gene_low = gene.lower()
    escc_context = any(term in low for term in ["esophageal squamous cell carcinoma", "escc"])
    broad_ec_context = any(term in low for term in ["esophageal cancer", "esophageal carcinoma", "esophageal neoplasm", "esophageal"])
    risk_context = any(term in low for term in RISK_WORDS)
    wetlab_context = any(term in low for term in WETLAB_TERMS)
    same_gene_title = bool(re.search(rf"\b{re.escape(gene_low)}\b", title.lower()))
    gene_in_text = bool(re.search(rf"\b{re.escape(gene_low)}\b", low))
    multiomics_context = any(term in low for term in ["bioinformatics", "multi-omics", "machine learning", "wgcna", "single-cell", "single cell", "spatial"])
    prognostic_context = any(term in low for term in ["prognos", "survival", "diagnostic", "biomarker", "signature", "auc"])
    immune_context = any(term in low for term in ["immune", "microenvironment", "macrophage", "myeloid", "infiltration", "interferon", "chemokine"])
    pmc_risk = int(pmc_review.get("pmc_risk_context_count", 0) or 0)
    pmc_mentions = int(pmc_review.get("pmc_gene_mention_count", 0) or 0)

    risk_score = int(
        escc_context
        + broad_ec_context
        + risk_context
        + wetlab_context
        + same_gene_title
        + multiomics_context
        + prognostic_context
        + immune_context
        + min(pmc_risk, 3)
    )
    if gene_in_text and escc_context and same_gene_title and (prognostic_context or immune_context or multiomics_context or wetlab_context):
        risk_label = "single_gene_no_go_risk"
    elif gene_in_text and escc_context and (prognostic_context or immune_context or multiomics_context or wetlab_context):
        risk_label = "high_topic_overlap"
    elif pmc_mentions > 0 and pmc_risk > 0:
        risk_label = "fulltext_or_table_overlap"
    elif gene_in_text and broad_ec_context:
        risk_label = "context_overlap"
    else:
        risk_label = "low_relevance"
    return {
        "gene_symbol": gene,
        "gene_in_title_or_abstract": gene_in_text,
        "same_gene_in_title": same_gene_title,
        "escc_context": escc_context,
        "broad_esophageal_context": broad_ec_context,
        "immune_or_interferon_context": immune_context,
        "prognostic_or_biomarker_context": prognostic_context,
        "multiomics_context": multiomics_context,
        "wetlab_context_in_abstract": wetlab_context,
        "duplication_risk_score": risk_score,
        "duplication_risk_label": risk_label,
        "manual_fulltext_review_needed": risk_label in {"single_gene_no_go_risk", "high_topic_overlap", "context_overlap"} and not record.get("pmcid"),
    }


def build_literature_tables(genes: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    query_rows = []
    article_rows = []
    seen: set[tuple[str, str]] = set()
    for gene in genes:
        queries = {
            "exact_escc": f"{gene}[Title/Abstract] AND {ESCC_TERMS}",
            "exact_escc_risk": f"{gene}[Title/Abstract] AND {ESCC_TERMS} AND {RISK_TERMS}",
            "broad_esophageal": f"{gene}[Title/Abstract] AND {EC_TERMS}",
            "broad_esophageal_risk": f"{gene}[Title/Abstract] AND {EC_TERMS} AND {RISK_TERMS}",
            "signature_esophageal": f"{gene}[Title/Abstract] AND {EC_TERMS} AND (signature[Title/Abstract] OR biomarker[Title/Abstract] OR model[Title/Abstract])",
        }
        retrieved: list[str] = []
        for profile, query in queries.items():
            count, pmids, status = pubmed_search(query, retmax=60)
            retrieved.extend(pmids)
            query_rows.append(
                {
                    "gene_symbol": gene,
                    "search_profile": profile,
                    "query": query,
                    "pubmed_count": count,
                    "retrieved_pmids": ";".join(pmids),
                    "query_status": status,
                    "query_date": DATE,
                    "source": "NCBI PubMed E-utilities",
                }
            )
        for record in fetch_pubmed_records(list(dict.fromkeys(retrieved))[:80]):
            key = (gene, str(record.get("pmid", "")))
            if key in seen:
                continue
            seen.add(key)
            europe = europe_pmc_record(str(record.get("pmid", "")))
            oa_available, fulltext_urls, europe_pmcid = europe_pmc_fulltext_flags(europe)
            if not record.get("pmcid") and europe_pmcid:
                record["pmcid"] = europe_pmcid
                record["pmc_url"] = f"https://www.ncbi.nlm.nih.gov/pmc/articles/{europe_pmcid}/"
            pmc_review = pmc_gene_review(gene, str(record.get("pmcid", "")))
            classification = classify_article(gene, record, pmc_review)
            article_rows.append(
                {
                    **record,
                    "europe_pmc_is_open_access": europe.get("isOpenAccess", ""),
                    "europe_pmc_has_pdf": europe.get("hasPDF", ""),
                    "europe_pmc_has_supplement": europe.get("hasSuppl", ""),
                    "europe_pmc_fulltext_urls": fulltext_urls,
                    "oa_fulltext_available": oa_available,
                    **classification,
                    **pmc_review,
                }
            )

    query_df = pd.DataFrame(query_rows)
    articles = pd.DataFrame(article_rows)
    if articles.empty:
        articles = pd.DataFrame(
            columns=[
                "gene_symbol",
                "pmid",
                "title",
                "duplication_risk_label",
                "manual_fulltext_review_needed",
                "pmcid",
                "pmc_review_status",
                "pmc_gene_mention_count",
                "pmc_risk_context_count",
            ]
        )

    gap_rows = []
    manual_rows = []
    for gene in genes:
        q = query_df[query_df["gene_symbol"].eq(gene)]
        sub = articles[articles["gene_symbol"].eq(gene)].copy()
        high = int(sub["duplication_risk_label"].isin(["single_gene_no_go_risk", "high_topic_overlap"]).sum()) if not sub.empty else 0
        fulltext = int(sub["duplication_risk_label"].eq("fulltext_or_table_overlap").sum()) if not sub.empty else 0
        context = int(sub["duplication_risk_label"].eq("context_overlap").sum()) if not sub.empty else 0
        manual = int(sub["manual_fulltext_review_needed"].fillna(False).sum()) if not sub.empty else 0
        pmc_reviewed = int(sub["pmc_review_status"].eq("reviewed").sum()) if not sub.empty else 0
        exact_count = int(q.loc[q["search_profile"].eq("exact_escc"), "pubmed_count"].max()) if not q.empty else -1
        exact_risk_count = int(q.loc[q["search_profile"].eq("exact_escc_risk"), "pubmed_count"].max()) if not q.empty else -1
        broad_count = int(q.loc[q["search_profile"].eq("broad_esophageal"), "pubmed_count"].max()) if not q.empty else -1
        if high > 0:
            decision = "NO-GO_as_single_gene_core"
            interpretation = "存在同基因 ESCC 主题重叠；不得作为单基因核心创新点。"
        elif fulltext > 0 or context >= 2 or exact_risk_count >= 2:
            decision = "Conditional_GO_signature_member_only"
            interpretation = "存在摘要或全文/表格层面重叠；可作为 signature 成员，不能单独包装。"
        elif exact_count > 0 or broad_count > 0:
            decision = "Conditional_GO_needs_manual_fulltext"
            interpretation = "有食管癌语境文献；需要人工全文/补表复核后再放大。"
        else:
            decision = "GO_low_pubmed_overlap"
            interpretation = "未检出明显 PubMed 摘要同题重叠；仍需补充表和全文层面复核。"
        top_titles = ""
        if not sub.empty:
            top_titles = " | ".join(
                sub.sort_values(["duplication_risk_score", "year"], ascending=[False, False]).head(4)["title"].astype(str)
            )
        gap_rows.append(
            {
                "gene_symbol": gene,
                "pubmed_exact_escc_count": exact_count,
                "pubmed_exact_escc_risk_count": exact_risk_count,
                "pubmed_broad_esophageal_count": broad_count,
                "retrieved_article_count": int(sub.shape[0]),
                "high_topic_overlap_article_count": high,
                "fulltext_or_table_overlap_article_count": fulltext,
                "context_overlap_article_count": context,
                "pmc_reviewed_article_count": pmc_reviewed,
                "manual_fulltext_review_needed_count": manual,
                "max_duplication_risk_score": int(sub["duplication_risk_score"].max()) if not sub.empty else 0,
                "gene_level_decision": decision,
                "top_overlap_titles": top_titles,
                "interpretation_cn": interpretation,
            }
        )
        needs = sub[sub["manual_fulltext_review_needed"].fillna(False)].copy() if not sub.empty else pd.DataFrame()
        for row in needs.itertuples(index=False):
            target = f"data/post_gate_literature/{gene}_{row.pmid}_fulltext.pdf"
            manual_rows.append(
                {
                    "item_id": f"{gene}_{row.pmid}",
                    "gene_symbol": gene,
                    "pmid": row.pmid,
                    "source_article": row.title,
                    "url": row.pubmed_url,
                    "doi_or_pmid": row.doi or row.pmid,
                    "expected_filename": Path(target).name,
                    "target_relative_path": target,
                    "file_type": "pdf_or_supplement",
                    "required_for_gate": "yes",
                    "download_status": "missing",
                    "failure_reason": "No PMCID/full text available through automatic NCBI PMC review; manual publisher PDF/supplement check required.",
                    "notes": "检查主文、表格、补充表和 signature/model gene list 是否包含该基因及 ESCC 同题风险。",
                }
            )
    manual = pd.DataFrame(manual_rows)
    if manual.empty:
        manual = pd.DataFrame(
            columns=[
                "item_id",
                "gene_symbol",
                "pmid",
                "source_article",
                "url",
                "doi_or_pmid",
                "expected_filename",
                "target_relative_path",
                "file_type",
                "required_for_gate",
                "download_status",
                "failure_reason",
                "notes",
            ]
        )
    return query_df, articles, pd.DataFrame(gap_rows), manual


def decide_signature(gap: pd.DataFrame) -> tuple[str, str]:
    no_go = gap[gap["gene_level_decision"].eq("NO-GO_as_single_gene_core")]
    conditional_member = gap[gap["gene_level_decision"].eq("Conditional_GO_signature_member_only")]
    low = gap[gap["gene_level_decision"].eq("GO_low_pubmed_overlap")]
    if no_go.shape[0] >= 2 or (no_go.shape[0] >= 1 and conditional_member.shape[0] >= 3):
        return (
            "Conditional GO_signature_only",
            "post-gate 10 基因中已有多个基因存在 ESCC 同题或近同题风险；不适合再挑单基因核心，但可作为 A1 signature 公共数据分析层继续。",
        )
    if no_go.shape[0] == 0 and conditional_member.shape[0] <= 2 and low.shape[0] >= 5:
        return (
            "Conditional GO_with_shortlist",
            "多数基因 PubMed 摘要重叠较低，可在全文/补表复核后筛选低风险成员，但仍建议以 signature 为主。",
        )
    return (
        "Conditional GO_signature_preferred",
        "重复风险并未彻底清零；建议优先保留 signature 叙事，不把任一成员直接升为单基因核心。",
    )


def write_text_outputs(genes: list[str], gap: pd.DataFrame, manual: pd.DataFrame) -> None:
    signature_decision, reason = decide_signature(gap)
    low_genes = gap[gap["gene_level_decision"].eq("GO_low_pubmed_overlap")]["gene_symbol"].tolist()
    no_go_genes = gap[gap["gene_level_decision"].eq("NO-GO_as_single_gene_core")]["gene_symbol"].tolist()
    conditional_genes = gap[gap["gene_level_decision"].str.startswith("Conditional")]["gene_symbol"].tolist()
    lines = [
        "# A1 post-gate signature 第二轮文献门禁决策",
        "",
        f"- signature genes: {';'.join(genes)}。",
        f"- 总体决策：{signature_decision}。",
        f"- 理由：{reason}",
        f"- 单基因 NO-GO 风险成员：{';'.join(no_go_genes) if no_go_genes else '无'}。",
        f"- 条件保留成员：{';'.join(conditional_genes) if conditional_genes else '无'}。",
        f"- PubMed 摘要低重叠成员：{';'.join(low_genes) if low_genes else '无'}。",
        f"- 手动全文/补表缺口：{manual.shape[0]} 项。",
        "- 写作边界：不得把 post-gate signature 包装为已经完成湿实验验证的诊断工具或治疗靶点；目前只能写成公共数据验证、来源定位和假设生成。",
        "",
        "## 基因级门禁",
    ]
    for row in gap.itertuples(index=False):
        lines.append(
            f"- {row.gene_symbol}: {row.gene_level_decision}; exact ESCC risk count={row.pubmed_exact_escc_risk_count}; "
            f"high={row.high_topic_overlap_article_count}; table/fulltext={row.fulltext_or_table_overlap_article_count}; {row.interpretation_cn}"
        )
    (RESULTS / "a1_post_gate_signature_candidate_decision.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    risk_lines = [
        "# A1 post-gate signature 重复风险",
        "",
        f"- 总体：{signature_decision}。",
        f"- 风险解释：{reason}",
        "- 已用来源：NCBI PubMed E-utilities 摘要检索、PubMed XML、Europe PMC 开放全文状态、PMC XML 主文/表格文本复核。",
        "- 未完成：对无开放全文的高风险论文，仍需人工检查 publisher PDF、补充表和模型 gene list。",
        "- 影响：后续 manuscript 应优先写 signature 层，不建议再塑造单一核心基因故事。",
    ]
    (RESULTS / "a1_post_gate_signature_risk_of_duplication.txt").write_text("\n".join(risk_lines) + "\n", encoding="utf-8")

    novelty = [
        "# A1 post-gate signature 新颖性边界",
        "",
        "- 可写：ESCC 公共数据多证据路径中，A1 post-gate 干扰素/趋化样 signature 在 bulk 外部验证中稳定 tumor-high，并有混合血管-基质、内皮、T/NK 与髓系来源证据。",
        "- 可写：该 signature 是剔除 `APOE`、`PLA2G7`、`CXCL10`、`STAT1`、`MMP9` 后的保守收敛层。",
        "- 谨慎写：低 PubMed 摘要重叠成员可作为后续候选，但需全文/补表确认。",
        "- 不可写：不能宣称任一成员是 ESCC 首次发现的单基因诊断、预后、免疫或治疗靶点。",
        "- 不可写：不能把 PMC/PubMed/HPA/公开 scRNA 证据写成本文新做湿实验验证。",
    ]
    (RESULTS / "a1_post_gate_signature_novelty_statement.txt").write_text("\n".join(novelty) + "\n", encoding="utf-8")

    instructions = [
        "# A1 post-gate signature 手动全文下载说明",
        "",
        "- 清单位置：`results/a1_post_gate_signature_manual_download_manifest.csv`。",
        "- 若清单非空，请下载对应 publisher PDF、supplementary table、model coefficient table 或 data sheet。",
        "- 建议放置位置为清单中的 `target_relative_path`。",
        "- 下载完成后重新运行：`python3 scripts/27_a1_post_gate_signature_literature_gate.py`。",
        "- 若清单为空，说明当前自动门禁未发现必须人工下载的非开放高风险条目，但仍不等于全文/补表 gate 绝对完成。",
    ]
    (RESULTS / "a1_post_gate_signature_manual_download_instructions.txt").write_text("\n".join(instructions) + "\n", encoding="utf-8")

    strategy = [
        "# A1 post-gate signature 文献检索策略",
        "",
        f"- 查询日期：{DATE}。",
        "- 数据源：NCBI PubMed E-utilities、PubMed XML、NCBI PMC XML、Europe PMC REST。",
        f"- 基因：{';'.join(genes)}。",
        "- ESCC 精确词：`esophageal squamous cell carcinoma` OR `ESCC`。",
        "- 食管癌宽泛词：`esophageal cancer` OR `esophageal carcinoma` OR `esophageal neoplasm` OR `esophageal`。",
        "- 风险词：prognosis/survival/immune/infiltration/microenvironment/biomarker/diagnostic/signature/multi-omics/bioinformatics/single-cell/spatial/machine learning/WGCNA/interferon/chemokine。",
        "- 判定：摘要层同基因 ESCC + 预后/免疫/多组学/湿实验为高风险；PMC 主文/表格中出现基因并带风险上下文为 fulltext/table overlap；无开放全文的高风险条目进入手动下载清单。",
    ]
    (RESULTS / "a1_post_gate_signature_literature_search_strategy.txt").write_text("\n".join(strategy) + "\n", encoding="utf-8")


def plot_gate(gap: pd.DataFrame) -> None:
    if CHINESE_FONT.exists():
        font_manager.fontManager.addfont(str(CHINESE_FONT))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(CHINESE_FONT)).get_name()
    plt.rcParams["svg.fonttype"] = "none"
    order = gap.sort_values(["max_duplication_risk_score", "pubmed_exact_escc_risk_count"], ascending=[False, False]).copy()
    colors = {
        "NO-GO_as_single_gene_core": "#d73027",
        "Conditional_GO_signature_member_only": "#fdae61",
        "Conditional_GO_needs_manual_fulltext": "#fee08b",
        "GO_low_pubmed_overlap": "#66bd63",
    }
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    y = range(order.shape[0])
    ax.barh(list(y), order["max_duplication_risk_score"], color=[colors.get(x, "#bdbdbd") for x in order["gene_level_decision"]], edgecolor="#333333", linewidth=0.4)
    ax.set_yticks(list(y), order["gene_symbol"])
    ax.invert_yaxis()
    ax.set_xlabel("重复风险分数")
    ax.set_title("A1 post-gate signature 第二轮文献门禁")
    for i, row in enumerate(order.itertuples(index=False)):
        ax.text(row.max_duplication_risk_score + 0.1, i, row.gene_level_decision, va="center", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.45)
    fig.tight_layout()
    out = FIGURES / "a1_post_gate_signature_literature_gate.svg"
    fig.savefig(out, format="svg")
    plt.close(fig)
    out.write_text("\n".join(line.rstrip() for line in out.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")


def main() -> None:
    genes = load_signature_genes()
    query_df, articles, gap, manual = build_literature_tables(genes)
    query_df.to_csv(RESULTS / "a1_post_gate_signature_literature_query_counts.csv", index=False)
    articles.to_csv(RESULTS / "a1_post_gate_signature_literature_hits.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    gap.to_csv(RESULTS / "a1_post_gate_signature_literature_gap_table.csv", index=False)
    articles.to_csv(RESULTS / "a1_post_gate_signature_fulltext_table_duplication_gate.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    manual.to_csv(RESULTS / "a1_post_gate_signature_manual_download_manifest.csv", index=False)
    write_text_outputs(genes, gap, manual)
    plot_gate(gap)
    print("a1_post_gate_signature_literature_gate_done")
    print(gap[["gene_symbol", "pubmed_exact_escc_risk_count", "high_topic_overlap_article_count", "fulltext_or_table_overlap_article_count", "gene_level_decision"]].to_string(index=False))


if __name__ == "__main__":
    main()
