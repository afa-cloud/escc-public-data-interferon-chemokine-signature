# ESCC Public-Data Signature Analysis

This repository contains reproducible public transcriptomic and single-cell analysis files for an esophageal squamous cell carcinoma (ESCC) tumor-high interferon/chemokine-like signature.

## Scope

- Disease context: esophageal squamous cell carcinoma.
- Evidence type: public bulk expression cohorts, public single-cell RNA sequencing datasets, co-expression analysis, network prioritization, machine-learning discrimination metrics, literature-risk review, and figure/table source files.
- Study boundary: secondary analysis of public datasets only; no newly collected human specimens, animal experiments, wet-lab validation, clinical diagnostic tool, treatment recommendation, CellChat inference, or spatial niche claim is provided here.

## Main Signature

- Signature genes: `IFI44;IFI35;GBP1;IFIT1;ISG15;IFIT3;IRF1;DDX58;CXCL11;IFI6`.
- Current interpretation: tumor-high interferon/chemokine-like signature with mixed single-cell source localization.
- Claim level: computational, association-based, and hypothesis-generating.

## Data Sources

- Public dataset identifiers used in the analysis tables: `GSE160269;GSE196756;GSE203067;GSE20347;GSE23400;GSE26886;GSE38129;GSE45670;GSE53622;GSE53624;GSE53625;GSE75241`.
- Dataset roles, sample counts, platforms, and boundaries are listed in `results/submission_supplementary_table_s1_dataset_overview.csv`.
- Raw public data access should follow the original GEO records and source-database policies.

## Reproducible Entry Points

- Stage-level evidence tables: `results/submission_supplementary_table_manifest.csv` and the listed Tables S1-S10.
- Public analysis scripts: trace-clean numbered analysis scripts under `scripts/`.
- Figure source and rendered files: PDF, PNG, and SVG files under `figures/`.
- Public run-plan stage count: `9`.

## Core Output Files

- Supplementary tables: `results/submission_supplementary_table_manifest.csv` and Tables S1-S10 under `results/`.
- Final figures: PDF, PNG, and SVG files under `figures/`.
- References and citation-manager import files: formatted reference table, external verification table, RIS, and BibTeX files under `results/`.
- Public analysis code: numbered scripts under `scripts/` corresponding to the analysis steps.

## Evidence Boundary

The analysis supports a conservative public-data signature-level hypothesis. It does not establish causality, clinical deployment, treatment selection, single-cell exclusivity, spatial organization, or experimentally validated mechanism.
