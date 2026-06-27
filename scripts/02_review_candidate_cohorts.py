#!/usr/bin/env python3
"""
Review first-pass ESCC GEO candidates using Series/Sample metadata.

This script reviews cohorts only. It does not select genes, pathways, or
mechanistic branches.
"""

from __future__ import annotations

import csv
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
INPUT_TABLE = RESULTS_DIR / "geo_escc_cohort_decision_table.csv"
OUTPUT_TABLE = RESULTS_DIR / "geo_escc_cohort_review.csv"


def fetch_json(endpoint: str, params: dict[str, str | int]) -> dict:
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
        + endpoint
        + "?"
        + urllib.parse.urlencode(params)
    )
    with urllib.request.urlopen(url, timeout=45) as handle:
        import json

        return json.load(handle)


def accession_to_gds_uid(accession: str) -> str:
    return str(200000000 + int(accession[3:]))


def blank_metadata(accession: str) -> dict:
    metadata = {
        "accession": accession,
        "metadata_source": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession}",
        "series_title": "",
        "series_summary": "",
        "series_overall_design": "",
        "series_type": [],
        "platforms": [],
        "samples": [],
        "fetch_error": "",
    }
    return metadata


def metadata_from_esummary(accession: str, record: dict | None) -> dict:
    metadata = blank_metadata(accession)
    if not record:
        metadata["fetch_error"] = "not found by batched ESummary"
        return metadata
    metadata["series_title"] = record.get("title", "")
    metadata["series_summary"] = record.get("summary", "")
    metadata["series_overall_design"] = record.get("ssinfo", "")
    metadata["series_type"] = [
        x for x in [record.get("gdstype", ""), record.get("ptechtype", "")] if x
    ]
    metadata["platforms"] = [x for x in str(record.get("gpl", "")).split(";") if x]
    metadata["samples"] = [
        {
            "accession": sample.get("accession", ""),
            "title": sample.get("title", ""),
            "source": "",
            "characteristics": [],
            "molecule": "",
            "library_strategy": "",
        }
        for sample in record.get("samples", [])
    ]
    return metadata


def fetch_esummary_metadata(accession: str) -> dict:
    metadata = blank_metadata(accession)
    try:
        search = fetch_json(
            "esearch.fcgi",
            {"db": "gds", "term": f"{accession}[ACCN]", "retmax": 10, "retmode": "json"},
        )
        ids = search.get("esearchresult", {}).get("idlist", [])
        if not ids:
            metadata["fetch_error"] = "not found by ESearch"
            return metadata
        summary = fetch_json(
            "esummary.fcgi",
            {"db": "gds", "id": ",".join(ids), "retmode": "json"},
        ).get("result", {})
        record = None
        for uid in summary.get("uids", []):
            candidate = summary.get(uid, {})
            if candidate.get("accession") == accession:
                record = candidate
                break
        if record is None:
            record = summary.get(summary.get("uids", [""])[0], {})

        metadata = metadata_from_esummary(accession, record)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        metadata["fetch_error"] = str(exc)
    return metadata


def sample_text(sample: dict) -> str:
    return " ".join(
        [
            sample.get("title", ""),
            sample.get("source", ""),
            " ".join(sample.get("characteristics", [])),
            sample.get("molecule", ""),
            sample.get("library_strategy", ""),
        ]
    ).lower()


def all_text(metadata: dict) -> str:
    return " ".join(
        [
            metadata.get("series_title", ""),
            metadata.get("series_summary", ""),
            metadata.get("series_overall_design", ""),
            " ".join(metadata.get("series_type", [])),
            " ".join(sample_text(s) for s in metadata.get("samples", [])),
        ]
    ).lower()


def count_patterns(samples: list[dict]) -> dict[str, int]:
    counts = {
        "tumor_samples": 0,
        "normal_samples": 0,
        "cell_line_or_organoid_samples": 0,
        "treatment_samples": 0,
        "unclear_samples": 0,
    }
    tumor_terms = ["tumor", "tumour", "cancer", "carcinoma", "escc"]
    normal_terms = ["normal", "nonmalignant", "non-malignant", "adjacent", "control", "healthy", "epithelium", "mucosa"]
    cell_terms = ["kyse", "te-", "eca109", "ec109", "organoid", "xenograft", "pdox", "pdx"]
    treatment_terms = ["neoadjuvant", "chemotherapy", "chemoradiotherapy", "radiotherapy", "resistan", "responder", "treated", " gy "]
    tumor_code_pat = re.compile(r"(^|[^a-z])[a-z]*\d+t([^a-z]|$)", re.I)
    normal_code_pat = re.compile(r"(^|[^a-z])[a-z]*\d+n([^a-z]|$)", re.I)
    te_cell_pat = re.compile(r"(^|[^a-z])te[- ]?\d+([^a-z]|$)", re.I)
    cell_line_pat = re.compile(r"(^|[^a-z])cell[- ]lines?([^a-z]|$)", re.I)

    for sample in samples:
        text = sample_text(sample)
        matched = False
        if any(term in text for term in tumor_terms) or tumor_code_pat.search(text):
            counts["tumor_samples"] += 1
            matched = True
        if any(term in text for term in normal_terms) or normal_code_pat.search(text):
            counts["normal_samples"] += 1
            matched = True
        if any(term in text for term in cell_terms) or te_cell_pat.search(text) or cell_line_pat.search(text):
            counts["cell_line_or_organoid_samples"] += 1
            matched = True
        if any(term in text for term in treatment_terms):
            counts["treatment_samples"] += 1
            matched = True
        if not matched:
            counts["unclear_samples"] += 1
    return counts


def infer_data_kind(text: str) -> str:
    if any(x in text for x in ["single-cell", "single cell", "scrna", "10x genomics", "10x"]):
        return "single_cell_transcriptome"
    if any(x in text for x in ["spatial transcriptomics", "visium"]):
        return "spatial_transcriptome"
    if any(x in text for x in ["atac-seq", "cut&tag", "chip-seq", "methylation", "methylome", "cell-free dna"]):
        return "non_expression_omics"
    if any(x in text for x in ["microrna", "mirna", "circrna", "circular rna"]):
        if any(x in text for x in ["mrna", "gene expression", "transcriptom"]):
            return "mixed_transcriptome_noncoding"
        return "noncoding_only"
    if any(x in text for x in ["lncrna"]):
        if any(x in text for x in ["mrna", "gene expression", "transcriptom"]):
            return "mixed_mrna_lnrna"
        return "lncrna_focused"
    if any(x in text for x in ["rna-seq", "rna sequencing", "mrna", "gene expression", "expression profiling", "transcriptom"]):
        return "bulk_transcriptome"
    return "unclear"


def review(metadata: dict, first_pass: dict) -> dict[str, str]:
    text = all_text(metadata)
    samples = metadata.get("samples", [])
    counts = count_patterns(samples)
    data_kind = infer_data_kind(text)
    accession = metadata["accession"]
    title = metadata.get("series_title") or first_pass.get("title", "")
    lower_title = title.lower()
    treatment_text = any(
        x in text
        for x in ["neoadjuvant", "chemotherapy", "chemoradiotherapy", "radiotherapy", "resistan", "responder"]
    )
    model_text = (
        any(x in text for x in ["kyse", "te-", "eca109", "ec109", "organoid", "xenograft", "pdox", "pdx"])
        or re.search(r"(^|[^a-z])te[- ]?\d+([^a-z]|$)", text, re.I)
        or re.search(r"(^|[^a-z])cell[- ]lines?([^a-z]|$)", text, re.I)
    )
    mixed_esophageal_subtypes = any(x in text for x in ["barrett", "adenocarcinoma"]) and "squamous" in text
    n_samples = len(samples) or first_pass.get("n_samples", "")
    tumor = counts["tumor_samples"]
    normal = counts["normal_samples"]
    model = counts["cell_line_or_organoid_samples"]
    treated = counts["treatment_samples"]

    status = "manual_review"
    recommended_layer = "manual_review"
    decision_reason = "metadata insufficient or mixed; inspect sample table manually"
    next_check = "inspect full GEO sample table and platform annotation"

    if metadata.get("fetch_error"):
        status = "manual_review_metadata_fetch_failed"
        recommended_layer = "manual_review"
        decision_reason = "could not fetch GEO SOFT metadata"
        next_check = "open GEO page manually"
    elif "adenocarcinoma" in lower_title and "squamous" not in lower_title:
        status = "exclude"
        recommended_layer = "exclude_non_escc"
        decision_reason = "title indicates esophageal adenocarcinoma rather than ESCC"
        next_check = "none unless user expands to adenocarcinoma"
    elif "small cell carcinoma" in lower_title and "squamous" not in lower_title:
        status = "exclude"
        recommended_layer = "exclude_non_escc"
        decision_reason = "title indicates small-cell carcinoma rather than ESCC"
        next_check = "none unless user expands disease scope"
    elif data_kind in {"non_expression_omics", "noncoding_only"}:
        status = "exclude_or_background"
        recommended_layer = "background_only"
        decision_reason = f"{data_kind}; not suitable as primary mRNA/transcriptome discovery cohort"
        next_check = "keep only if later question needs this omics type"
    elif model >= max(1, int(0.5 * len(samples))) or model_text:
        status = "exclude_primary_discovery"
        recommended_layer = "model_or_cell_line_context"
        decision_reason = "mostly cell-line/organoid/model perturbation samples"
        next_check = "use only after tissue-derived hypothesis exists"
    elif data_kind == "single_cell_transcriptome":
        status = "include_context_candidate"
        recommended_layer = "single_cell_context"
        if treated > 0 or treatment_text:
            recommended_layer = "treatment_single_cell_context"
            decision_reason = "single-cell ESCC cohort with treatment or response context"
        else:
            decision_reason = "single-cell ESCC cohort for cell-source/context interpretation"
        next_check = "verify raw/processed availability and cell annotations"
    elif data_kind == "spatial_transcriptome":
        status = "include_context_candidate"
        recommended_layer = "spatial_context"
        decision_reason = "spatial transcriptome metadata detected"
        next_check = "verify whether expression matrix and tissue coordinates are public"
    elif data_kind in {"bulk_transcriptome", "mixed_transcriptome_noncoding", "mixed_mrna_lnrna", "lncrna_focused"}:
        if tumor > 0 and normal > 0:
            status = "include_tissue_candidate"
            if mixed_esophageal_subtypes:
                recommended_layer = "mixed_esophageal_subtype_subset"
                decision_reason = "mixed esophageal subtype cohort; ESCC and normal squamous subsets must be extracted"
            elif treatment_text:
                recommended_layer = "bulk_tumor_normal_treatment_context"
                decision_reason = "tumor/normal transcriptome with treatment or response context"
            elif any(x in text for x in ["survival", "prognosis", "clinical"]) and int(n_samples or 0) >= 80:
                recommended_layer = "clinical_calibration"
                decision_reason = "primary ESCC tissue with tumor/normal and clinical/prognostic framing"
            elif int(n_samples or 0) >= 30:
                recommended_layer = "bulk_tumor_normal"
                decision_reason = "primary ESCC tissue with tumor/normal contrast"
            else:
                recommended_layer = "low_sample_tumor_normal"
                decision_reason = "tumor/normal contrast but small sample size"
            next_check = "download expression matrix and verify sample pairing/groups"
        elif treated > 0:
            status = "include_context_candidate"
            recommended_layer = "treatment_context"
            decision_reason = "ESCC transcriptome cohort with treatment/response context"
            next_check = "verify whether groups are patient tissue and whether response labels are usable"
        else:
            status = "manual_review"
            recommended_layer = "tumor_only_or_unclear"
            decision_reason = "transcriptome data but tumor/normal or clinical grouping not clear from SOFT"
            next_check = "inspect sample table and supplementary clinical metadata"

    preview = " | ".join(
        [
            f"{s.get('accession','')}:{s.get('title','')}"
            for s in samples[:8]
        ]
    )
    return {
        "accession": accession,
        "title": title,
        "first_pass_role": first_pass.get("provisional_role", ""),
        "review_status": status,
        "recommended_layer": recommended_layer,
        "decision_reason": decision_reason,
        "data_kind": data_kind,
        "series_type": "; ".join(metadata.get("series_type", [])),
        "n_samples_soft": str(n_samples),
        "tumor_samples_detected": str(tumor),
        "normal_samples_detected": str(normal),
        "cell_line_or_organoid_samples_detected": str(model),
        "treatment_samples_detected": str(treated),
        "unclear_samples_detected": str(counts["unclear_samples"]),
        "next_check": next_check,
        "sample_title_preview": preview,
        "metadata_source": metadata.get("metadata_source", ""),
        "fetch_error": metadata.get("fetch_error", ""),
    }


def main() -> None:
    candidates = list(csv.DictReader(INPUT_TABLE.open(encoding="utf-8")))
    uid_by_accession = {row["accession"]: accession_to_gds_uid(row["accession"]) for row in candidates}
    summary = fetch_json(
        "esummary.fcgi",
        {"db": "gds", "id": ",".join(uid_by_accession.values()), "retmode": "json"},
    ).get("result", {})
    record_by_accession = {}
    for uid in summary.get("uids", []):
        record = summary.get(uid, {})
        if record.get("accession"):
            record_by_accession[record["accession"]] = record

    rows = []
    for candidate in candidates:
        metadata = metadata_from_esummary(
            candidate["accession"], record_by_accession.get(candidate["accession"])
        )
        if metadata.get("fetch_error"):
            metadata = fetch_esummary_metadata(candidate["accession"])
        rows.append(review(metadata, candidate))

    fieldnames = list(rows[0].keys()) if rows else []
    with OUTPUT_TABLE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"review_rows={len(rows)}")
    print(f"output={OUTPUT_TABLE}")


if __name__ == "__main__":
    main()
