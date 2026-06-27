#!/usr/bin/env python3
"""
Download and review high-priority ESCC bulk GEO Series Matrix files.

This step checks whether candidate cohorts have usable expression matrices,
sample grouping, and platform annotation. It does not perform differential
expression or mechanism discovery.
"""

from __future__ import annotations

import csv
import gzip
import re
from html.parser import HTMLParser
import urllib.error
import urllib.request
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

TARGET_COHORTS = [
    {"accession": "GSE20347", "intended_layer": "bulk_tumor_normal"},
    {"accession": "GSE38129", "intended_layer": "bulk_tumor_normal"},
    {"accession": "GSE75241", "intended_layer": "bulk_tumor_normal"},
    {"accession": "GSE26886", "intended_layer": "mixed_esophageal_subtype_subset"},
    {"accession": "GSE23400", "intended_layer": "clinical_calibration"},
    {"accession": "GSE45670", "intended_layer": "bulk_tumor_normal_treatment_context"},
    {"accession": "GSE53625", "intended_layer": "clinical_calibration_superseries"},
    {"accession": "GSE53624", "intended_layer": "clinical_calibration_subseries"},
    {"accession": "GSE53622", "intended_layer": "clinical_calibration_subseries"},
]


def gse_prefix(accession: str) -> str:
    return f"GSE{int(accession[3:]) // 1000}nnn"


def gpl_prefix(platform: str) -> str:
    number = int(platform[3:])
    if number < 1000:
        return "GPLnnn"
    return f"GPL{number // 1000}nnn"


class LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        href = dict(attrs).get("href")
        if href:
            self.links.append(href)


def download(url: str, dest: Path) -> tuple[bool, str]:
    if dest.exists() and dest.stat().st_size > 0:
        return True, "exists"
    try:
        with urllib.request.urlopen(url, timeout=90) as response:
            dest.write_bytes(response.read())
        return True, "downloaded"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return False, str(exc)


def matrix_url(accession: str) -> str:
    return (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/"
        f"{gse_prefix(accession)}/{accession}/matrix/{accession}_series_matrix.txt.gz"
    )


def list_matrix_urls(accession: str) -> list[tuple[str, str]]:
    directory_url = (
        "https://ftp.ncbi.nlm.nih.gov/geo/series/"
        f"{gse_prefix(accession)}/{accession}/matrix/"
    )
    try:
        with urllib.request.urlopen(directory_url, timeout=45) as response:
            html = response.read().decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, OSError):
        return [(f"{accession}_series_matrix.txt.gz", matrix_url(accession))]
    parser = LinkParser()
    parser.feed(html)
    names = sorted(link for link in parser.links if link.endswith("_series_matrix.txt.gz"))
    if not names:
        return [(f"{accession}_series_matrix.txt.gz", matrix_url(accession))]
    return [(name, directory_url + name) for name in names]


def platform_annot_url(platform: str) -> str:
    return (
        "https://ftp.ncbi.nlm.nih.gov/geo/platforms/"
        f"{gpl_prefix(platform)}/{platform}/annot/{platform}.annot.gz"
    )


def platform_soft_url(platform: str) -> str:
    return (
        "https://ftp.ncbi.nlm.nih.gov/geo/platforms/"
        f"{gpl_prefix(platform)}/{platform}/soft/{platform}_family.soft.gz"
    )


def split_geo_line(line: str) -> tuple[str, list[str]]:
    parts = next(csv.reader([line], delimiter="\t"))
    key = parts[0].split("=", 1)[0].strip()
    if "=" in parts[0]:
        first_value = parts[0].split("=", 1)[1].strip()
        values = [first_value] + parts[1:]
    else:
        values = parts[1:]
    return key, [value.strip().strip('"') for value in values]


def merge_values(existing: list[str], incoming: list[str]) -> list[str]:
    if not existing:
        return incoming
    return [f"{a}; {b}" if b else a for a, b in zip(existing, incoming)]


def parse_series_matrix(path: Path) -> dict:
    sample_meta: dict[str, list[str]] = {}
    in_table = False
    header: list[str] = []
    probe_count = 0
    bad_width_rows = 0
    first_probe_ids: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line == "!series_matrix_table_begin":
                in_table = True
                continue
            if line == "!series_matrix_table_end":
                in_table = False
                continue
            if not in_table:
                if line.startswith("!Sample_"):
                    key, values = split_geo_line(line)
                    sample_meta[key] = merge_values(sample_meta.get(key, []), values)
                continue
            row = next(csv.reader([line], delimiter="\t"))
            if not header:
                header = [x.strip().strip('"') for x in row]
                continue
            probe_count += 1
            if len(row) != len(header):
                bad_width_rows += 1
            if len(first_probe_ids) < 5:
                first_probe_ids.append(row[0].strip().strip('"'))

    accessions = sample_meta.get("!Sample_geo_accession", [])
    titles = sample_meta.get("!Sample_title", [])
    platforms = sample_meta.get("!Sample_platform_id", [])
    source = sample_meta.get("!Sample_source_name_ch1", [])
    characteristics = sample_meta.get("!Sample_characteristics_ch1", [])
    molecule = sample_meta.get("!Sample_molecule_ch1", [])
    sample_rows = []
    n = len(accessions)
    for i in range(n):
        sample_rows.append(
            {
                "sample_accession": accessions[i] if i < len(accessions) else "",
                "sample_title": titles[i] if i < len(titles) else "",
                "sample_platform": platforms[i] if i < len(platforms) else "",
                "source_name": source[i] if i < len(source) else "",
                "characteristics": characteristics[i] if i < len(characteristics) else "",
                "molecule": molecule[i] if i < len(molecule) else "",
            }
        )
    return {
        "probe_count": probe_count,
        "sample_count": len(header) - 1 if header else 0,
        "bad_width_rows": bad_width_rows,
        "sample_rows": sample_rows,
        "platforms": sorted({s["sample_platform"] for s in sample_rows if s["sample_platform"]}),
        "first_probe_ids": ";".join(first_probe_ids),
    }


def sample_text(sample: dict) -> str:
    return " ".join(
        [
            sample.get("sample_title", ""),
            sample.get("source_name", ""),
            sample.get("characteristics", ""),
            sample.get("molecule", ""),
        ]
    ).lower()


def assign_group(accession: str, sample: dict) -> tuple[str, str]:
    text = sample_text(sample)
    title = sample.get("sample_title", "").lower()

    if accession == "GSE26886":
        if "esophageal squamous cell carcinoma" in text:
            return "escc_tumor", "mixed cohort: ESCC sample"
        if "esophageal squamous epithelium" in text:
            return "normal_squamous_epithelium", "mixed cohort: normal squamous epithelium sample"
        if "adenocarcinoma" in text:
            return "exclude_adenocarcinoma", "mixed cohort: adenocarcinoma"
        if "barrett" in text:
            return "exclude_barrett", "mixed cohort: Barrett sample"
        return "manual_review", "mixed cohort: unclear sample title"

    if "nonmalignant" in text or "non-malignant" in text:
        return "normal_or_nonmalignant", "nonmalignant sample"
    if any(x in text for x in ["normal", "adjacent", "healthy", "control"]):
        return "normal_or_nonmalignant", "normal/control sample"

    if any(x in text for x in ["tumor", "tumour", "cancer tissue", "carcinoma", "escc"]):
        if "non_responder" in text or "non-responder" in text:
            return "tumor_non_responder", "tumor sample with non-responder label"
        if "responder" in text:
            return "tumor_responder", "tumor sample with responder label"
        return "tumor", "tumor/cancer sample"

    if re.search(r"(^|[^a-z])[a-z]*\d+t([^a-z]|$)", title):
        return "tumor", "title code ends with T"
    if re.search(r"(^|[^a-z])[a-z]*\d+n([^a-z]|$)", title):
        return "normal_or_nonmalignant", "title code ends with N"

    return "manual_review", "sample title not classifiable"


def parse_platform_annotation(path: Path, platform: str) -> dict:
    header: list[str] = []
    row_count = 0
    nonempty_by_column: dict[str, int] = {}
    candidate_terms = ["symbol", "gene", "gb_acc", "refseq", "entrez", "unigene", "transcript"]
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith(("#", "!", "^")) or not line.strip():
                continue
            row = next(csv.reader([line.rstrip("\n")], delimiter="\t"))
            if not header:
                header = row
                nonempty_by_column = {col: 0 for col in header}
                continue
            row_count += 1
            for col, value in zip(header, row):
                if value.strip():
                    nonempty_by_column[col] += 1
    candidate_columns = [
        col
        for col in header
        if any(term in col.lower() for term in candidate_terms)
    ]
    symbol_columns = [col for col in header if "symbol" in col.lower()]
    return {
        "platform": platform,
        "annotation_path": str(path),
        "annotation_rows": row_count,
        "annotation_columns": len(header),
        "candidate_gene_columns": ";".join(candidate_columns[:20]),
        "symbol_columns": ";".join(symbol_columns),
        "nonempty_symbol_counts": ";".join(
            f"{col}:{nonempty_by_column.get(col, 0)}" for col in symbol_columns
        ),
    }


def summarize_platform_table(
    header: list[str],
    row_count: int,
    nonempty_by_column: dict[str, int],
    platform: str,
    source: str,
    status: str,
) -> dict:
    candidate_terms = ["symbol", "gene", "gb_acc", "refseq", "entrez", "unigene", "transcript"]
    candidate_columns = [
        col
        for col in header
        if any(term in col.lower() for term in candidate_terms)
    ]
    symbol_columns = [col for col in header if "symbol" in col.lower()]
    return {
        "platform": platform,
        "annotation_path": source,
        "annotation_rows": row_count,
        "annotation_columns": len(header),
        "candidate_gene_columns": ";".join(candidate_columns[:20]),
        "symbol_columns": ";".join(symbol_columns),
        "nonempty_symbol_counts": ";".join(
            f"{col}:{nonempty_by_column.get(col, 0)}" for col in symbol_columns
        ),
        "annotation_status": status,
    }


def parse_platform_soft_stream(platform: str) -> dict:
    url = platform_soft_url(platform)
    header: list[str] = []
    row_count = 0
    nonempty_by_column: dict[str, int] = {}
    in_table = False
    try:
        with urllib.request.urlopen(url, timeout=90) as response:
            with gzip.GzipFile(fileobj=response) as gz:
                for raw in gz:
                    line = raw.decode("utf-8", "replace").rstrip("\n")
                    if line == "!platform_table_begin":
                        in_table = True
                        continue
                    if line == "!platform_table_end":
                        break
                    if not in_table:
                        continue
                    row = next(csv.reader([line], delimiter="\t"))
                    if not header:
                        header = row
                        nonempty_by_column = {col: 0 for col in header}
                        continue
                    row_count += 1
                    for col, value in zip(header, row):
                        if value.strip():
                            nonempty_by_column[col] += 1
        return summarize_platform_table(header, row_count, nonempty_by_column, platform, url, "soft_streamed")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return summarize_platform_table([], 0, {}, platform, url, f"soft_stream_failed: {exc}")


def recommended_role(accession: str, intended_layer: str, group_counts: dict[str, int], platforms: list[str]) -> tuple[str, str]:
    tumor_like = sum(v for k, v in group_counts.items() if k.startswith("tumor"))
    normal_like = group_counts.get("normal_or_nonmalignant", 0) + group_counts.get("normal_squamous_epithelium", 0)
    if accession in {"GSE20347", "GSE38129"} and tumor_like > 0 and normal_like > 0 and platforms == ["GPL571"]:
        return "discovery_candidate_same_platform", "clean paired tumor/normal on GPL571; can be combined after batch check"
    if accession in {"GSE75241", "GSE23400"} and tumor_like > 0 and normal_like > 0:
        return "external_validation_candidate", "tumor/normal expression matrix on independent platform"
    if accession == "GSE26886" and group_counts.get("escc_tumor", 0) > 0 and group_counts.get("normal_squamous_epithelium", 0) > 0:
        return "subset_validation_candidate", "usable after extracting ESCC and normal squamous epithelium only"
    if accession == "GSE45670":
        return "treatment_context_candidate", "tumor/normal matrix includes CRT response labels; use after primary discovery"
    if accession.startswith("GSE536"):
        return "clinical_calibration_candidate", "large paired clinical/prognostic lncRNA platform; gene mapping must be verified"
    return "manual_review", f"needs manual review for {intended_layer}"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    matrix_rows = []
    sample_rows_out = []
    platform_rows_by_id: dict[str, dict] = {}

    for cohort in TARGET_COHORTS:
        accession = cohort["accession"]
        intended_layer = cohort["intended_layer"]
        for matrix_name, url in list_matrix_urls(accession):
            matrix_id = matrix_name.replace("_series_matrix.txt.gz", "")
            matrix_path = DATA_DIR / matrix_name
            ok, status = download(url, matrix_path)
            if not ok:
                matrix_rows.append(
                    {
                        "accession": accession,
                        "matrix_id": matrix_id,
                        "intended_layer": intended_layer,
                        "matrix_status": "download_failed",
                        "matrix_note": status,
                        "matrix_path": str(matrix_path),
                        "platforms": "",
                        "probe_count": 0,
                        "sample_count": 0,
                        "bad_width_rows": 0,
                        "group_counts": "",
                        "recommended_role": "manual_review",
                        "role_reason": "series matrix download failed",
                        "first_probe_ids": "",
                    }
                )
                continue

            parsed = parse_series_matrix(matrix_path)
            group_counts: dict[str, int] = {}
            for sample in parsed["sample_rows"]:
                group, reason = assign_group(accession, sample)
                group_counts[group] = group_counts.get(group, 0) + 1
                out = {
                    "accession": accession,
                    "matrix_id": matrix_id,
                    **sample,
                    "assigned_group": group,
                    "group_reason": reason,
                }
                sample_rows_out.append(out)

            role, reason = recommended_role(accession, intended_layer, group_counts, parsed["platforms"])
            matrix_rows.append(
                {
                    "accession": accession,
                    "matrix_id": matrix_id,
                    "intended_layer": intended_layer,
                    "matrix_status": status,
                    "matrix_note": "",
                    "matrix_path": str(matrix_path),
                    "platforms": ";".join(parsed["platforms"]),
                    "probe_count": parsed["probe_count"],
                    "sample_count": parsed["sample_count"],
                    "bad_width_rows": parsed["bad_width_rows"],
                    "group_counts": ";".join(f"{k}:{v}" for k, v in sorted(group_counts.items())),
                    "recommended_role": role,
                    "role_reason": reason,
                    "first_probe_ids": parsed["first_probe_ids"],
                }
            )

            for platform in parsed["platforms"]:
                if platform in platform_rows_by_id:
                    continue
                annot_path = DATA_DIR / f"{platform}.annot.gz"
                annot_ok, annot_status = download(platform_annot_url(platform), annot_path)
                if annot_ok:
                    platform_review = parse_platform_annotation(annot_path, platform)
                    platform_review["annotation_status"] = annot_status
                else:
                    platform_review = parse_platform_soft_stream(platform)
                    if platform_review["annotation_status"] == "soft_streamed":
                        platform_review["annotation_status"] = f"soft_streamed_after_annot_failed: {annot_status}"
                platform_rows_by_id[platform] = platform_review

    matrix_out = RESULTS_DIR / "bulk_expression_matrix_review.csv"
    with matrix_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(matrix_rows[0].keys()))
        writer.writeheader()
        writer.writerows(matrix_rows)

    sample_out = RESULTS_DIR / "bulk_sample_group_review.csv"
    with sample_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sample_rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(sample_rows_out)

    platform_rows = list(platform_rows_by_id.values())
    platform_out = RESULTS_DIR / "platform_annotation_review.csv"
    with platform_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(platform_rows[0].keys()))
        writer.writeheader()
        writer.writerows(platform_rows)

    recommendation_rows = [
        {
            "analysis_role": "discovery",
            "accession_or_matrix": "GSE20347;GSE38129",
            "use_status": "recommend",
            "reason": "同为 GPL571，均为 ESCC 肿瘤/正常配对组织，可模拟原文同平台发现队列合并策略；后续仍需做批次校正和 PCA 质控。",
            "do_not_overclaim": "只用于发现 ESCC 稳定差异表达和模块，不产生机制假设。",
        },
        {
            "analysis_role": "external_validation",
            "accession_or_matrix": "GSE23400-GPL96;GSE23400-GPL97",
            "use_status": "recommend",
            "reason": "独立平台、配对肿瘤/正常样本量较大，可作为跨平台外部验证；GPL96/GPL97 需分别注释后再合并到基因层。",
            "do_not_overclaim": "只能验证表达方向和模型泛化，不作为发现队列。",
        },
        {
            "analysis_role": "external_validation",
            "accession_or_matrix": "GSE75241",
            "use_status": "recommend_with_mapping_check",
            "reason": "15 对肿瘤/非恶性组织，独立 GPL5175 平台；平台没有标准 annot 文件，但 SOFT 中有 gene_assignment，可后续解析。",
            "do_not_overclaim": "平台注释需单独处理，不能直接进入基因层分析。",
        },
        {
            "analysis_role": "subset_validation",
            "accession_or_matrix": "GSE26886",
            "use_status": "recommend_after_subset",
            "reason": "混合 Barrett/腺癌/ESCC/正常鳞状上皮；只可提取 9 个 ESCC 与 19 个正常鳞状上皮样本作子集验证。",
            "do_not_overclaim": "不能把全队列当 ESCC 队列使用。",
        },
        {
            "analysis_role": "treatment_context",
            "accession_or_matrix": "GSE45670",
            "use_status": "defer_until_after_primary_signal",
            "reason": "含 28 个 ESCC 肿瘤样本、10 个正常上皮，并带 CRT responder/non-responder 标签；适合后续治疗背景校准。",
            "do_not_overclaim": "不作为主发现队列，避免治疗背景混入基础 ESCC 差异。",
        },
        {
            "analysis_role": "clinical_calibration",
            "accession_or_matrix": "GSE53625;GSE53624;GSE53622",
            "use_status": "defer_mapping_required",
            "reason": "大样本配对和临床/预后价值高，但 GPL18109 平台表无直接基因符号列，必须先解决探针到基因映射。",
            "do_not_overclaim": "在映射完成前不能作为常规 mRNA 外部验证。",
        },
    ]
    recommendation_out = RESULTS_DIR / "bulk_cohort_role_recommendation.csv"
    with recommendation_out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(recommendation_rows[0].keys()))
        writer.writeheader()
        writer.writerows(recommendation_rows)

    print(f"matrix_rows={len(matrix_rows)}")
    print(f"sample_rows={len(sample_rows_out)}")
    print(f"platform_rows={len(platform_rows)}")
    print(f"matrix_review={matrix_out}")
    print(f"sample_review={sample_out}")
    print(f"platform_review={platform_out}")
    print(f"role_recommendation={recommendation_out}")


if __name__ == "__main__":
    main()
