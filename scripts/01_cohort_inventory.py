#!/usr/bin/env python3
"""
Build a first-pass GEO cohort inventory for an ESCC public-data analysis.

This script intentionally does not choose genes, pathways, or mechanisms.
It only retrieves public GEO metadata and assigns preliminary cohort roles.
"""

from __future__ import annotations

import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

SEARCH_QUERIES = {
    "bulk_tumor_normal": (
        '("esophageal squamous cell carcinoma" OR ESCC) AND '
        '(tumor OR tumour) AND (normal OR adjacent OR paired) AND '
        'Homo sapiens[Organism]'
    ),
    "clinical_survival": (
        '("esophageal squamous cell carcinoma" OR ESCC) AND '
        '(survival OR prognosis OR clinical) AND Homo sapiens[Organism]'
    ),
    "single_cell": (
        '("esophageal squamous cell carcinoma" OR ESCC) AND '
        '("single-cell" OR scRNA OR "single cell" OR 10x) AND '
        'Homo sapiens[Organism]'
    ),
    "spatial": (
        '("esophageal squamous cell carcinoma" OR ESCC) AND '
        '(spatial OR Visium OR "spatial transcriptomics") AND '
        'Homo sapiens[Organism]'
    ),
    "treatment": (
        '("esophageal squamous cell carcinoma" OR ESCC) AND '
        '(neoadjuvant OR treatment OR therapy OR resistant OR resistance) AND '
        'Homo sapiens[Organism]'
    ),
}

# Accessions from the first verified GEO metadata pass. They are not automatic
# inclusions; the script fetches live metadata and still assigns only provisional roles.
REVIEW_ACCESSIONS = [
    "GSE20347",
    "GSE26886",
    "GSE45670",
    "GSE53625",
    "GSE53624",
    "GSE53622",
    "GSE160269",
    "GSE221561",
    "GSE23400",
    "GSE75241",
    "GSE69925",
    "GSE38129",
    "GSE67269",
]


def fetch_json(endpoint: str, params: dict[str, str | int]) -> dict:
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
        + endpoint
        + "?"
        + urllib.parse.urlencode(params)
    )
    with urllib.request.urlopen(url, timeout=45) as handle:
        return json.load(handle)


def esearch(term: str, retmax: int = 80) -> list[str]:
    data = fetch_json(
        "esearch.fcgi",
        {
            "db": "gds",
            "term": term,
            "retmax": retmax,
            "retmode": "json",
            "sort": "relevance",
        },
    )
    return data.get("esearchresult", {}).get("idlist", [])


def esearch_accession(accession: str) -> list[str]:
    data = fetch_json(
        "esearch.fcgi",
        {"db": "gds", "term": f"{accession}[ACCN]", "retmax": 10, "retmode": "json"},
    )
    return data.get("esearchresult", {}).get("idlist", [])


def esummary(ids: list[str]) -> dict[str, dict]:
    if not ids:
        return {}
    data = fetch_json(
        "esummary.fcgi",
        {"db": "gds", "id": ",".join(ids), "retmode": "json"},
    )
    result = data.get("result", {})
    return {uid: result[uid] for uid in result.get("uids", [])}


def text_blob(record: dict) -> str:
    sample_titles = " ".join(s.get("title", "") for s in record.get("samples", []))
    return " ".join(
        [
            record.get("accession", ""),
            record.get("title", ""),
            record.get("summary", ""),
            record.get("ptechtype", ""),
            record.get("platformtitle", ""),
            sample_titles,
        ]
    ).lower()


def provisional_role(record: dict) -> tuple[str, str]:
    text = text_blob(record)
    n_samples = int(record.get("n_samples") or 0)

    if "homo sapiens" not in str(record.get("taxon", "")).lower():
        return "exclude_non_human", "not Homo sapiens"

    non_mrna_terms = [
        "microrna",
        "mirna",
        "methylation",
        "methylome",
        "cell-free dna",
        "chip-seq",
        "cut&tag",
        "cuttag",
        "atac-seq",
        "rip-seq",
        "clip-seq",
    ]
    mrna_rescue_terms = ["mrna", "gene expression", "transcriptom", "rna-seq", "rna sequencing"]
    if any(x in text for x in non_mrna_terms) and not any(x in text for x in mrna_rescue_terms):
        return "non_mrna_omics_review", "non-mRNA omics; not a primary transcriptome discovery cohort"

    if any(x in text for x in ["single-cell", "single cell", "scrna", "10x genomics"]):
        if any(x in text for x in ["neoadjuvant", "therapy", "chemotherapy", "chemoradiotherapy"]):
            return "treatment_single_cell_context_candidate", "single-cell ESCC treatment context"
        return "single_cell_context_candidate", "single-cell ESCC ecosystem context"

    if any(x in text for x in ["visium", "spatial transcriptomics", "spatial"]):
        return "spatial_context_candidate", "possible spatial or spatially framed ESCC data"

    if any(x in text for x in ["cell line", "kyse", "te-", "eca109", "ec109", "overexpress", "knockdown", "sirna", "shrna"]):
        return "cell_line_perturbation", "cell-line perturbation, not primary tissue discovery"

    paired_terms = ["matched normal", "paired tumor", "paired", "adjacent normal", "normal adjacent", "tumor and normal"]
    normal_terms = ["normal tissue", "normal esophageal", "nonmalignant", "surrounding mucosa", "squamous epithelium"]
    tumor_terms = ["tumor", "tumour", "cancer tissue", "carcinoma"]
    has_tumor_normal = any(x in text for x in tumor_terms) and (
        any(x in text for x in normal_terms) or any(x in text for x in paired_terms)
    )

    if has_tumor_normal and n_samples >= 30:
        if any(x in text for x in ["survival", "prognosis", "clinical"]):
            return "clinical_calibration_candidate", "tumor-normal tissue with clinical/prognostic framing"
        return "bulk_tumor_normal_candidate", "tumor-normal bulk expression candidate"

    if any(x in text for x in ["survival", "prognosis", "clinical"]) and n_samples >= 80:
        return "clinical_calibration_candidate", "clinical/prognostic expression cohort candidate"

    if any(x in text for x in ["neoadjuvant", "therapy", "resistance", "resistant", "chemoradiotherapy"]):
        return "treatment_context_candidate", "treatment or resistance context"

    return "manual_review", "metadata mentions ESCC but role is unclear"


def compact_record(record: dict, source_tags: set[str]) -> dict[str, str | int]:
    role, reason = provisional_role(record)
    accession = record.get("accession", "")
    sample_titles = "; ".join(s.get("title", "") for s in record.get("samples", [])[:12])
    return {
        "accession": accession,
        "title": record.get("title", ""),
        "taxon": record.get("taxon", ""),
        "n_samples": record.get("n_samples", ""),
        "platform": record.get("gpl", ""),
        "platform_title": record.get("platformtitle", ""),
        "technology": record.get("ptechtype", ""),
        "publication_date": record.get("pdat", ""),
        "provisional_role": role,
        "role_reason": reason,
        "source_tags": ";".join(sorted(source_tags)),
        "summary": record.get("summary", "").replace("\n", " "),
        "sample_title_preview": sample_titles,
        "geo_url": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession}",
    }


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)

    uid_sources: dict[str, set[str]] = {}
    for name, query in SEARCH_QUERIES.items():
        for uid in esearch(query):
            uid_sources.setdefault(uid, set()).add(f"query:{name}")
        time.sleep(0.34)

    for accession in REVIEW_ACCESSIONS:
        for uid in esearch_accession(accession):
            uid_sources.setdefault(uid, set()).add(f"accession_check:{accession}")
        time.sleep(0.34)

    records: dict[str, dict] = {}
    uids = list(uid_sources)
    for i in range(0, len(uids), 100):
        records.update(esummary(uids[i : i + 100]))
        time.sleep(0.34)

    rows = []
    seen_accessions = set()
    for uid, record in records.items():
        accession = record.get("accession", "")
        if not accession or accession in seen_accessions:
            continue
        if not accession.startswith("GSE"):
            continue
        seen_accessions.add(accession)
        row = compact_record(record, uid_sources.get(uid, set()))
        if "escc" in text_blob(record) or "esophageal squamous cell carcinoma" in text_blob(record):
            rows.append(row)

    role_rank = {
        "bulk_tumor_normal_candidate": 1,
        "clinical_calibration_candidate": 2,
        "single_cell_context_candidate": 3,
        "treatment_single_cell_context_candidate": 4,
        "spatial_context_candidate": 5,
        "treatment_context_candidate": 6,
        "manual_review": 7,
        "non_mrna_omics_review": 8,
        "cell_line_perturbation": 9,
        "exclude_non_human": 10,
    }
    rows.sort(key=lambda r: (role_rank.get(str(r["provisional_role"]), 99), str(r["accession"])))

    inventory_path = RESULTS_DIR / "geo_escc_cohort_inventory.csv"
    fieldnames = list(rows[0].keys()) if rows else []
    with inventory_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    decision_roles = {
        "bulk_tumor_normal_candidate",
        "clinical_calibration_candidate",
        "single_cell_context_candidate",
        "treatment_single_cell_context_candidate",
        "spatial_context_candidate",
        "treatment_context_candidate",
    }
    decision_rows = [r for r in rows if r["provisional_role"] in decision_roles]
    decision_path = RESULTS_DIR / "geo_escc_cohort_decision_table.csv"
    with decision_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(decision_rows)

    print(f"inventory_rows={len(rows)}")
    print(f"decision_rows={len(decision_rows)}")
    print(f"inventory={inventory_path}")
    print(f"decision_table={decision_path}")


if __name__ == "__main__":
    main()
