#!/usr/bin/env python3
"""
Prepare gene-level external validation matrices.

This step prepares validation matrices for GSE23400-GPL96, GSE23400-GPL97,
and GSE75241. It reviews gene mapping coverage and discovery DEG overlap only;
it does not validate individual genes or propose mechanisms.
"""

from __future__ import annotations

import csv
import gzip
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

VALIDATION_MATRICES = [
    {
        "matrix_id": "GSE23400-GPL96",
        "series_path": DATA_DIR / "GSE23400-GPL96_series_matrix.txt.gz",
        "platform": "GPL96",
        "annotation_source": DATA_DIR / "GPL96.annot.gz",
        "annotation_type": "gpl_annot",
        "output_stem": "GSE23400_GPL96",
    },
    {
        "matrix_id": "GSE23400-GPL97",
        "series_path": DATA_DIR / "GSE23400-GPL97_series_matrix.txt.gz",
        "platform": "GPL97",
        "annotation_source": DATA_DIR / "GPL97.annot.gz",
        "annotation_type": "gpl_annot",
        "output_stem": "GSE23400_GPL97",
    },
    {
        "matrix_id": "GSE75241",
        "series_path": DATA_DIR / "GSE75241_series_matrix.txt.gz",
        "platform": "GPL5175",
        "annotation_source": "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL5nnn/GPL5175/soft/GPL5175_family.soft.gz",
        "annotation_type": "gpl5175_soft_stream",
        "output_stem": "GSE75241",
    },
]


def split_symbols(raw_symbol: str) -> list[str]:
    symbols: list[str] = []
    for symbol in str(raw_symbol).replace(" /// ", "///").split("///"):
        symbol = symbol.strip()
        if symbol and symbol != "---" and symbol.lower() != "nan":
            symbols.append(symbol)
    return sorted(set(symbols))


def read_affy_annotation(path: Path) -> pd.DataFrame:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        reader = None
        for line in handle:
            if line.startswith(("#", "!", "^")) or not line.strip():
                continue
            header = next(csv.reader([line.rstrip("\n")], delimiter="\t"))
            reader = csv.DictReader(handle, fieldnames=header, delimiter="\t")
            break
        if reader is None:
            raise RuntimeError(f"annotation table was not found: {path}")
        for row in reader:
            probe = (row.get("ID") or "").strip()
            if not probe:
                continue
            symbols = split_symbols(row.get("Gene symbol", ""))
            if not symbols:
                rows.append({"probe_id": probe, "gene_symbol": ""})
            else:
                for symbol in symbols:
                    rows.append({"probe_id": probe, "gene_symbol": symbol})
    return pd.DataFrame(rows)


def read_series_matrix(path: Path) -> pd.DataFrame:
    in_table = False
    header = None
    rows = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line == "!series_matrix_table_begin":
                in_table = True
                continue
            if line == "!series_matrix_table_end":
                break
            if not in_table:
                continue
            parsed = next(csv.reader([line], delimiter="\t"))
            parsed = [value.strip().strip('"') for value in parsed]
            if header is None:
                header = parsed
                continue
            rows.append(parsed)
    if header is None:
        raise RuntimeError(f"series matrix table was not found: {path}")
    df = pd.DataFrame(rows, columns=header)
    df = df.rename(columns={"ID_REF": "probe_id"})
    for col in df.columns:
        if col != "probe_id":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def parse_gene_assignment_symbols(gene_assignment: str) -> list[str]:
    symbols: list[str] = []
    if not gene_assignment or gene_assignment == "---":
        return symbols
    for item in gene_assignment.split(" /// "):
        parts = [part.strip() for part in item.split(" // ")]
        if len(parts) >= 2:
            symbol = parts[1]
            if symbol and symbol != "---":
                symbols.append(symbol)
    return sorted(set(symbols))


def read_gpl5175_soft_annotation(url: str, wanted_probes: set[str]) -> tuple[pd.DataFrame, str]:
    rows = []
    in_table = False
    header = None
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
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
                    parsed = next(csv.reader([line], delimiter="\t"))
                    if header is None:
                        header = parsed
                        continue
                    row = dict(zip(header, parsed))
                    probe = (row.get("ID") or "").strip()
                    if probe not in wanted_probes:
                        continue
                    symbols = parse_gene_assignment_symbols(row.get("gene_assignment", ""))
                    if not symbols:
                        rows.append({"probe_id": probe, "gene_symbol": ""})
                    else:
                        for symbol in symbols:
                            rows.append({"probe_id": probe, "gene_symbol": symbol})
        return pd.DataFrame(rows), "soft_streamed_gene_assignment"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return pd.DataFrame(columns=["probe_id", "gene_symbol"]), f"soft_stream_failed: {exc}"


def read_sample_metadata() -> pd.DataFrame:
    sample_meta = pd.read_csv(RESULTS_DIR / "bulk_sample_group_review.csv")
    wanted = [entry["matrix_id"] for entry in VALIDATION_MATRICES]
    sample_meta = sample_meta[sample_meta["matrix_id"].isin(wanted)].copy()
    sample_meta["group"] = sample_meta["assigned_group"].map(
        {
            "tumor": "tumor",
            "normal_or_nonmalignant": "normal",
        }
    )
    sample_meta = sample_meta.dropna(subset=["group"])
    keep_cols = [
        "accession",
        "matrix_id",
        "sample_accession",
        "sample_title",
        "sample_platform",
        "source_name",
        "characteristics",
        "assigned_group",
        "group",
    ]
    return sample_meta[keep_cols].reset_index(drop=True)


def collapse_to_gene(matrix: pd.DataFrame, annotation: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    merged = annotation.merge(matrix, on="probe_id", how="inner")
    annotated = merged[merged["gene_symbol"].astype(str).str.len() > 0].copy()
    sample_cols = [col for col in matrix.columns if col != "probe_id"]
    gene_matrix = annotated.groupby("gene_symbol", sort=True)[sample_cols].median()
    summary = {
        "input_probes": int(matrix.shape[0]),
        "annotation_rows_after_expansion": int(annotation.shape[0]),
        "annotated_probe_symbol_rows": int(annotated.shape[0]),
        "gene_symbols": int(gene_matrix.shape[0]),
    }
    return gene_matrix, summary


def prepare_one_matrix(entry: dict, sample_meta: pd.DataFrame, discovery_sig: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    matrix = read_series_matrix(entry["series_path"])
    wanted_samples = sample_meta.loc[sample_meta["matrix_id"] == entry["matrix_id"], "sample_accession"].tolist()
    matrix = matrix[["probe_id", *wanted_samples]]

    if entry["annotation_type"] == "gpl_annot":
        annotation = read_affy_annotation(Path(entry["annotation_source"]))
        annotation_status = "local_gpl_annot"
    elif entry["annotation_type"] == "gpl5175_soft_stream":
        annotation, annotation_status = read_gpl5175_soft_annotation(str(entry["annotation_source"]), set(matrix["probe_id"]))
    else:
        raise ValueError(f"unsupported annotation type: {entry['annotation_type']}")

    gene_matrix, summary = collapse_to_gene(matrix, annotation)
    gene_matrix = gene_matrix[wanted_samples]
    out_path = RESULTS_DIR / f"validation_gene_expression_{entry['output_stem']}.csv"
    gene_matrix.to_csv(out_path)

    sub_meta = sample_meta[sample_meta["matrix_id"] == entry["matrix_id"]]
    normal_n = int((sub_meta["group"] == "normal").sum())
    tumor_n = int((sub_meta["group"] == "tumor").sum())
    sig_genes = set(discovery_sig["gene_symbol"])
    sig_up = set(discovery_sig.loc[discovery_sig["direction"] == "up_in_tumor", "gene_symbol"])
    sig_down = set(discovery_sig.loc[discovery_sig["direction"] == "down_in_tumor", "gene_symbol"])
    validation_genes = set(gene_matrix.index)

    matrix_summary = {
        "matrix_id": entry["matrix_id"],
        "platform": entry["platform"],
        "samples": len(wanted_samples),
        "normal_samples": normal_n,
        "tumor_samples": tumor_n,
        "input_probes": summary["input_probes"],
        "annotation_rows_after_expansion": summary["annotation_rows_after_expansion"],
        "annotated_probe_symbol_rows": summary["annotated_probe_symbol_rows"],
        "gene_symbols": summary["gene_symbols"],
        "annotation_status": annotation_status,
        "expression_output": str(out_path),
    }
    coverage = {
        "matrix_id": entry["matrix_id"],
        "validation_gene_symbols": len(validation_genes),
        "discovery_significant_deg": len(sig_genes),
        "overlap_significant_deg": len(sig_genes & validation_genes),
        "overlap_up_in_tumor": len(sig_up & validation_genes),
        "overlap_down_in_tumor": len(sig_down & validation_genes),
        "coverage_fraction": len(sig_genes & validation_genes) / len(sig_genes) if sig_genes else 0,
    }
    return gene_matrix, matrix_summary, coverage


def main() -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    sample_meta = read_sample_metadata()
    discovery_sig = pd.read_csv(RESULTS_DIR / "discovery_deg_tumor_vs_normal_significant.csv")

    matrix_summaries = []
    coverage_rows = []
    prepared_matrices = []
    for entry in VALIDATION_MATRICES:
        _, summary, coverage = prepare_one_matrix(entry, sample_meta, discovery_sig)
        matrix_summaries.append(summary)
        coverage_rows.append(coverage)
        prepared_matrices.append(entry["matrix_id"])

    sample_meta.to_csv(RESULTS_DIR / "validation_sample_metadata.csv", index=False)
    pd.DataFrame(matrix_summaries).to_csv(RESULTS_DIR / "validation_matrix_summary.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(RESULTS_DIR / "validation_discovery_deg_coverage.csv", index=False)

    print(f"prepared_matrices={';'.join(prepared_matrices)}")
    print(f"validation_samples={sample_meta.shape[0]}")
    print(f"matrix_summary={RESULTS_DIR / 'validation_matrix_summary.csv'}")
    print(f"deg_coverage={RESULTS_DIR / 'validation_discovery_deg_coverage.csv'}")


if __name__ == "__main__":
    main()
