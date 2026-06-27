#!/usr/bin/env python3
from __future__ import annotations

import html
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - environment check is recorded in output.
    XGBClassifier = None


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RANDOM_STATE = 20260626

warnings.filterwarnings("ignore", category=RuntimeWarning, module=r"sklearn\.utils\.extmath")
warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\.ensemble\._weight_boosting")


@dataclass
class Cohort:
    cohort_id: str
    expression_file: str
    metadata_file: str
    metadata_filter: str | None = None


COHORTS = [
    Cohort("discovery", "discovery_gene_expression_batch_adjusted.csv", "discovery_sample_metadata.csv"),
    Cohort(
        "GSE23400_GPL96",
        "validation_gene_expression_GSE23400_GPL96.csv",
        "validation_sample_metadata.csv",
        "matrix_id == 'GSE23400-GPL96'",
    ),
    Cohort(
        "GSE75241",
        "validation_gene_expression_GSE75241.csv",
        "validation_sample_metadata.csv",
        "matrix_id == 'GSE75241'",
    ),
]


def read_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "gene_symbol" not in df.columns:
        raise ValueError(f"gene_symbol column not found in {path}")
    df["gene_symbol"] = df["gene_symbol"].astype(str).str.upper()
    df = df.drop_duplicates("gene_symbol", keep="first").set_index("gene_symbol")
    return df


def read_metadata(cohort: Cohort) -> pd.DataFrame:
    metadata = pd.read_csv(RESULTS / cohort.metadata_file)
    if cohort.metadata_filter:
        metadata = metadata.query(cohort.metadata_filter).copy()
    metadata = metadata[metadata["group"].isin(["normal", "tumor"])].copy()
    metadata["binary_group"] = metadata["group"].map({"normal": 0, "tumor": 1}).astype(int)
    return metadata


def zscore_rows(matrix: pd.DataFrame) -> pd.DataFrame:
    means = matrix.mean(axis=1)
    sds = matrix.std(axis=1, ddof=0).replace(0, np.nan)
    return matrix.sub(means, axis=0).div(sds, axis=0).fillna(0.0)


def build_gene_sets() -> pd.DataFrame:
    ranking = pd.read_csv(RESULTS / "a1_string_ppi_hub_ranking.csv")
    review = pd.read_csv(RESULTS / "a1_string_ppi_review_shortlist.csv")
    gene_sets = [
        {
            "gene_set_id": "A1_global_top10",
            "gene_set_label_cn": "A1 全局 PPI/表达 Top10",
            "gene_symbols": ";".join(ranking.sort_values("integrated_rank").head(10)["gene_symbol"]),
            "gene_count": 10,
            "set_role": "主要比较组；可能受 ECM/基质 hub 牵引",
        },
        {
            "gene_set_id": "A1_balanced_16",
            "gene_set_label_cn": "A1 平衡复核 16 基因",
            "gene_symbols": ";".join(review.sort_values("integrated_rank")["gene_symbol"]),
            "gene_count": int(review.shape[0]),
            "set_role": "主要比较组；保留非基质代表，降低单一 hub 偏倚",
        },
    ]
    for label, group in [
        ("matrix_remodeling", "A1 基质重塑子集"),
        ("interferon_antiviral", "A1 干扰素/抗病毒子集"),
        ("chemokine_inflammation", "A1 趋化/炎症子集"),
        ("growth_stress_response", "A1 生长/应激子集"),
    ]:
        sub = ranking[ranking["signal_label"].eq(label)].sort_values("integrated_rank").head(5)
        gene_sets.append(
            {
                "gene_set_id": f"A1_{label}_top",
                "gene_set_label_cn": group,
                "gene_symbols": ";".join(sub["gene_symbol"]),
                "gene_count": int(sub.shape[0]),
                "set_role": "分量诊断组；用于判断模型是否被单一信号层驱动",
            }
        )
    return pd.DataFrame(gene_sets)


def classifier_specs() -> list[tuple[str, Any, str]]:
    specs: list[tuple[str, Any, str]] = [
        ("LDA", LinearDiscriminantAnalysis(), "linear_discriminant_analysis"),
        ("Logistic_L2", LogisticRegression(penalty="l2", solver="liblinear", max_iter=5000, random_state=RANDOM_STATE), "logistic_regression"),
        ("Logistic_L1", LogisticRegression(penalty="l1", solver="liblinear", max_iter=5000, random_state=RANDOM_STATE), "lasso_logistic_regression"),
        (
            "ElasticNet_Logistic",
            LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, max_iter=8000, random_state=RANDOM_STATE),
            "elastic_net_logistic_regression",
        ),
        ("Ridge", RidgeClassifier(), "ridge_classifier"),
        ("Linear_SVM", CalibratedClassifierCV(SVC(kernel="linear", probability=False, C=1.0, random_state=RANDOM_STATE), cv=3), "support_vector_machine"),
        ("RBF_SVM", SVC(kernel="rbf", probability=True, C=1.0, gamma="scale", random_state=RANDOM_STATE), "support_vector_machine"),
        ("RandomForest", RandomForestClassifier(n_estimators=500, max_features="sqrt", class_weight="balanced", random_state=RANDOM_STATE), "random_forest"),
        ("ExtraTrees", ExtraTreesClassifier(n_estimators=500, max_features="sqrt", class_weight="balanced", random_state=RANDOM_STATE), "extra_trees"),
        ("GradientBoosting", GradientBoostingClassifier(random_state=RANDOM_STATE), "gradient_boosting"),
        (
            "AdaBoost",
            AdaBoostClassifier(
                estimator=DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
                n_estimators=200,
                algorithm="SAMME",
                random_state=RANDOM_STATE,
            ),
            "adaboost",
        ),
        ("GaussianNB", GaussianNB(), "naive_bayes"),
        ("KNN", KNeighborsClassifier(n_neighbors=7), "k_nearest_neighbors"),
    ]
    if XGBClassifier is not None:
        specs.append(
            (
                "XGBoost",
                XGBClassifier(
                    n_estimators=250,
                    max_depth=2,
                    learning_rate=0.05,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                    n_jobs=2,
                ),
                "xgboost",
            )
        )
    return specs


def make_pipeline(model: Any) -> Pipeline:
    return Pipeline([("scale", StandardScaler()), ("model", model)])


def decision_scores(model: Any, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x)
        if proba.ndim == 2 and proba.shape[1] > 1:
            return proba[:, 1].astype(float)
    if hasattr(model, "decision_function"):
        score = model.decision_function(x)
        return np.asarray(score, dtype=float).ravel()
    return np.asarray(model.predict(x), dtype=float).ravel()


def metric_row(y_true: np.ndarray, scores: np.ndarray, threshold: float | None = None) -> dict[str, float]:
    if len(np.unique(y_true)) < 2:
        auc = float("nan")
    else:
        auc = float(roc_auc_score(y_true, scores))
    if threshold is None:
        threshold = 0.5 if np.nanmin(scores) >= 0 and np.nanmax(scores) <= 1 else 0.0
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    return {
        "auc": auc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def load_cohort_data() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    cohort_data: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for cohort in COHORTS:
        expr = read_matrix(RESULTS / cohort.expression_file)
        meta = read_metadata(cohort)
        sample_ids = [sample for sample in meta["sample_accession"].tolist() if sample in expr.columns]
        meta = meta[meta["sample_accession"].isin(sample_ids)].copy()
        meta = meta.set_index("sample_accession").loc[sample_ids].reset_index()
        expr = expr[sample_ids]
        cohort_data[cohort.cohort_id] = (zscore_rows(expr), meta)
    return cohort_data


def feature_matrix(z_matrix: pd.DataFrame, metadata: pd.DataFrame, genes: list[str]) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    available = [gene for gene in genes if gene in z_matrix.index]
    missing = [gene for gene in genes if gene not in z_matrix.index]
    if not available:
        raise ValueError("No requested genes available in matrix")
    sample_ids = metadata["sample_accession"].tolist()
    x = z_matrix.loc[available, sample_ids].T.to_numpy(dtype=float)
    y = metadata["binary_group"].to_numpy(dtype=int)
    return x, y, available, missing


def evaluate_gene_sets(gene_sets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cohort_data = load_cohort_data()
    discovery_z, discovery_meta = cohort_data["discovery"]
    specs = classifier_specs()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=RANDOM_STATE)
    performance_rows: list[dict[str, object]] = []
    score_rows: list[dict[str, object]] = []

    for gene_set in gene_sets.itertuples(index=False):
        genes = [gene.upper() for gene in str(gene_set.gene_symbols).split(";") if gene]
        x_train, y_train, available_train, missing_train = feature_matrix(discovery_z, discovery_meta, genes)
        for classifier_name, estimator, algorithm_family in specs:
            fold_metrics: list[dict[str, float]] = []
            fold_id = 0
            for train_idx, test_idx in cv.split(x_train, y_train):
                fold_id += 1
                model = make_pipeline(clone(estimator))
                model.fit(x_train[train_idx], y_train[train_idx])
                scores = decision_scores(model, x_train[test_idx])
                metrics = metric_row(y_train[test_idx], scores)
                fold_metrics.append(metrics)
                for sample_id, truth, score in zip(discovery_meta.iloc[test_idx]["sample_accession"], y_train[test_idx], scores):
                    score_rows.append(
                        {
                            "gene_set_id": gene_set.gene_set_id,
                            "gene_set_label_cn": gene_set.gene_set_label_cn,
                            "classifier_name": classifier_name,
                            "algorithm_family": algorithm_family,
                            "cohort_id": "discovery",
                            "evaluation_mode": "repeated_cv_out_of_fold",
                            "fold_id": fold_id,
                            "sample_accession": sample_id,
                            "group": "tumor" if int(truth) == 1 else "normal",
                            "binary_group": int(truth),
                            "model_score": float(score),
                            "predicted_group": "tumor" if score >= (0.5 if 0 <= score <= 1 else 0.0) else "normal",
                        }
                    )
            cv_df = pd.DataFrame(fold_metrics)
            performance_rows.append(
                {
                    "gene_set_id": gene_set.gene_set_id,
                    "gene_set_label_cn": gene_set.gene_set_label_cn,
                    "classifier_name": classifier_name,
                    "algorithm_family": algorithm_family,
                    "cohort_id": "discovery",
                    "evaluation_mode": "repeated_5fold_cv_10repeats",
                    "available_gene_count": len(available_train),
                    "missing_genes": ";".join(missing_train),
                    "normal_sample_count": int((y_train == 0).sum()),
                    "tumor_sample_count": int((y_train == 1).sum()),
                    "auc": float(cv_df["auc"].mean()),
                    "auc_sd": float(cv_df["auc"].std(ddof=1)),
                    "balanced_accuracy": float(cv_df["balanced_accuracy"].mean()),
                    "balanced_accuracy_sd": float(cv_df["balanced_accuracy"].std(ddof=1)),
                    "accuracy": float(cv_df["accuracy"].mean()),
                    "sensitivity": float(cv_df["sensitivity"].mean()),
                    "specificity": float(cv_df["specificity"].mean()),
                    "tp": int(cv_df["tp"].sum()),
                    "tn": int(cv_df["tn"].sum()),
                    "fp": int(cv_df["fp"].sum()),
                    "fn": int(cv_df["fn"].sum()),
                }
            )

            final_model = make_pipeline(clone(estimator))
            final_model.fit(x_train, y_train)
            train_scores = decision_scores(final_model, x_train)
            train_metrics = metric_row(y_train, train_scores)
            performance_rows.append(
                {
                    "gene_set_id": gene_set.gene_set_id,
                    "gene_set_label_cn": gene_set.gene_set_label_cn,
                    "classifier_name": classifier_name,
                    "algorithm_family": algorithm_family,
                    "cohort_id": "discovery",
                    "evaluation_mode": "train_fit",
                    "available_gene_count": len(available_train),
                    "missing_genes": ";".join(missing_train),
                    "normal_sample_count": int((y_train == 0).sum()),
                    "tumor_sample_count": int((y_train == 1).sum()),
                    "auc": train_metrics["auc"],
                    "auc_sd": math.nan,
                    "balanced_accuracy": train_metrics["balanced_accuracy"],
                    "balanced_accuracy_sd": math.nan,
                    "accuracy": train_metrics["accuracy"],
                    "sensitivity": train_metrics["sensitivity"],
                    "specificity": train_metrics["specificity"],
                    "tp": train_metrics["tp"],
                    "tn": train_metrics["tn"],
                    "fp": train_metrics["fp"],
                    "fn": train_metrics["fn"],
                }
            )
            for sample_id, truth, score in zip(discovery_meta["sample_accession"], y_train, train_scores):
                score_rows.append(
                    {
                        "gene_set_id": gene_set.gene_set_id,
                        "gene_set_label_cn": gene_set.gene_set_label_cn,
                        "classifier_name": classifier_name,
                        "algorithm_family": algorithm_family,
                        "cohort_id": "discovery",
                        "evaluation_mode": "train_fit",
                        "fold_id": "",
                        "sample_accession": sample_id,
                        "group": "tumor" if int(truth) == 1 else "normal",
                        "binary_group": int(truth),
                        "model_score": float(score),
                        "predicted_group": "tumor" if score >= (0.5 if 0 <= score <= 1 else 0.0) else "normal",
                    }
                )

            for cohort_id in ["GSE23400_GPL96", "GSE75241"]:
                z, meta = cohort_data[cohort_id]
                x_ext, y_ext, available_ext, missing_ext = feature_matrix(z, meta, genes)
                scores = decision_scores(final_model, x_ext)
                metrics = metric_row(y_ext, scores)
                performance_rows.append(
                    {
                        "gene_set_id": gene_set.gene_set_id,
                        "gene_set_label_cn": gene_set.gene_set_label_cn,
                        "classifier_name": classifier_name,
                        "algorithm_family": algorithm_family,
                        "cohort_id": cohort_id,
                        "evaluation_mode": "external_validation_cohort_z",
                        "available_gene_count": len(available_ext),
                        "missing_genes": ";".join(missing_ext),
                        "normal_sample_count": int((y_ext == 0).sum()),
                        "tumor_sample_count": int((y_ext == 1).sum()),
                        "auc": metrics["auc"],
                        "auc_sd": math.nan,
                        "balanced_accuracy": metrics["balanced_accuracy"],
                        "balanced_accuracy_sd": math.nan,
                        "accuracy": metrics["accuracy"],
                        "sensitivity": metrics["sensitivity"],
                        "specificity": metrics["specificity"],
                        "tp": metrics["tp"],
                        "tn": metrics["tn"],
                        "fp": metrics["fp"],
                        "fn": metrics["fn"],
                    }
                )
                for sample_id, truth, score in zip(meta["sample_accession"], y_ext, scores):
                    score_rows.append(
                        {
                            "gene_set_id": gene_set.gene_set_id,
                            "gene_set_label_cn": gene_set.gene_set_label_cn,
                            "classifier_name": classifier_name,
                            "algorithm_family": algorithm_family,
                            "cohort_id": cohort_id,
                            "evaluation_mode": "external_validation_cohort_z",
                            "fold_id": "",
                            "sample_accession": sample_id,
                            "group": "tumor" if int(truth) == 1 else "normal",
                            "binary_group": int(truth),
                            "model_score": float(score),
                            "predicted_group": "tumor" if score >= (0.5 if 0 <= score <= 1 else 0.0) else "normal",
                        }
                    )
    return pd.DataFrame(performance_rows), pd.DataFrame(score_rows)


def summarize_models(performance: pd.DataFrame, gene_sets: pd.DataFrame) -> pd.DataFrame:
    external = performance[performance["evaluation_mode"].eq("external_validation_cohort_z")].copy()
    cv = performance[performance["evaluation_mode"].eq("repeated_5fold_cv_10repeats")].copy()
    rows: list[dict[str, object]] = []
    for (gene_set_id, classifier_name), sub in external.groupby(["gene_set_id", "classifier_name"]):
        cv_row = cv[(cv["gene_set_id"].eq(gene_set_id)) & (cv["classifier_name"].eq(classifier_name))].iloc[0]
        meta = gene_sets[gene_sets["gene_set_id"].eq(gene_set_id)].iloc[0]
        rows.append(
            {
                "gene_set_id": gene_set_id,
                "gene_set_label_cn": meta["gene_set_label_cn"],
                "gene_count": int(meta["gene_count"]),
                "classifier_name": classifier_name,
                "algorithm_family": cv_row["algorithm_family"],
                "discovery_cv_mean_auc": cv_row["auc"],
                "discovery_cv_sd_auc": cv_row["auc_sd"],
                "discovery_cv_mean_balanced_accuracy": cv_row["balanced_accuracy"],
                "external_mean_auc": sub["auc"].mean(),
                "external_min_auc": sub["auc"].min(),
                "external_mean_balanced_accuracy": sub["balanced_accuracy"].mean(),
                "gse23400_auc": sub[sub["cohort_id"].eq("GSE23400_GPL96")]["auc"].iloc[0],
                "gse75241_auc": sub[sub["cohort_id"].eq("GSE75241")]["auc"].iloc[0],
                "model_role": meta["set_role"],
                "gene_symbols": meta["gene_symbols"],
            }
        )
    summary = pd.DataFrame(rows).sort_values(
        ["external_mean_auc", "external_min_auc", "discovery_cv_mean_auc"],
        ascending=[False, False, False],
    )
    summary["rank_overall"] = range(1, summary.shape[0] + 1)
    summary["rank_within_gene_set"] = summary.groupby("gene_set_id")["rank_overall"].rank(method="first").astype(int)
    return summary


def svg_text(svg: list[str], x: float, y: float, value: object, size: int = 12, weight: str = "400", fill: str = "#1f2933", anchor: str = "start") -> None:
    svg.append(
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{html.escape(str(value))}</text>'
    )


def bar_color(name: str) -> str:
    palette = {
        "A1_global_top10": "#9a4f3f",
        "A1_balanced_16": "#2f6f73",
        "A1_interferon_antiviral_top": "#3567a8",
        "A1_chemokine_inflammation_top": "#3a8366",
        "A1_growth_stress_response_top": "#7d5ca8",
        "A1_matrix_remodeling_top": "#a35d3d",
    }
    return palette.get(name, "#52606d")


def draw_performance_svg(performance: pd.DataFrame, summary: pd.DataFrame, path: Path) -> None:
    top = summary.head(12).copy()
    width, height = 1560, 980
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:"Songti SC","SimSun","Times New Roman",serif;}</style>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    svg_text(svg, 42, 44, "A1 候选短名单多算法机器学习验证", 25, "700")
    svg_text(svg, 42, 74, "模型：12+ classifier，discovery 重复 5 折交叉验证 10 次；外部队列使用 cohort-level z 标准化后验证。指标为 AUC。", 13, "400", "#52606d")

    left, top_y = 92, 128
    bar_w, row_h = 760, 48
    svg_text(svg, left, top_y - 22, "Top model × gene set by external mean AUC", 15, "700")
    for tick in [0.5, 0.7, 0.9, 1.0]:
        x = left + 430 + (tick - 0.5) / 0.5 * bar_w
        svg.append(f'<line x1="{x:.1f}" y1="{top_y-8}" x2="{x:.1f}" y2="{top_y + row_h * len(top) + 8}" stroke="#e5eaf0"/>')
        svg_text(svg, x, top_y + row_h * len(top) + 28, f"{tick:.1f}", 10, "400", "#6b7280", "middle")
    for i, row in enumerate(top.itertuples(index=False)):
        y = top_y + i * row_h
        fill = "#fbfcfd" if i % 2 == 0 else "#ffffff"
        svg.append(f'<rect x="{left-18}" y="{y-22}" width="1250" height="38" fill="{fill}" stroke="#e5eaf0"/>')
        label = f"{row.gene_set_label_cn} | {row.classifier_name}"
        svg_text(svg, left, y, label[:48], 12, "700")
        x0 = left + 430
        bw = max(0, (row.external_mean_auc - 0.5) / 0.5 * bar_w)
        svg.append(f'<rect x="{x0:.1f}" y="{y-13:.1f}" width="{bw:.1f}" height="18" fill="{bar_color(row.gene_set_id)}" opacity="0.86"/>')
        svg_text(svg, x0 + bw + 8, y + 2, f"外部均值 {row.external_mean_auc:.3f} / CV {row.discovery_cv_mean_auc:.3f}", 11, "700")

    table_x, table_y = 92, top_y + row_h * len(top) + 90
    svg_text(svg, table_x, table_y, "每个 gene set 的最佳模型", 16, "700")
    best = summary.sort_values(["gene_set_id", "rank_within_gene_set"]).groupby("gene_set_id").head(1)
    headers = [("候选集", 0), ("模型", 300), ("CV AUC", 510), ("外部均值", 630), ("GSE23400", 760), ("GSE75241", 890)]
    for h, dx in headers:
        svg_text(svg, table_x + dx, table_y + 34, h, 12, "700", "#344054")
    for i, row in enumerate(best.itertuples(index=False)):
        y = table_y + 66 + i * 36
        svg.append(f'<rect x="{table_x-14}" y="{y-22}" width="1040" height="30" fill="{"#fbfcfd" if i % 2 == 0 else "#ffffff"}" stroke="#e5eaf0"/>')
        svg_text(svg, table_x, y, str(row.gene_set_label_cn)[:22], 11, "700")
        svg_text(svg, table_x + 300, y, row.classifier_name, 11, "400")
        svg_text(svg, table_x + 535, y, f"{row.discovery_cv_mean_auc:.3f}", 11, "700", anchor="middle")
        svg_text(svg, table_x + 665, y, f"{row.external_mean_auc:.3f}", 11, "700", anchor="middle")
        svg_text(svg, table_x + 795, y, f"{row.gse23400_auc:.3f}", 11, "700", anchor="middle")
        svg_text(svg, table_x + 925, y, f"{row.gse75241_auc:.3f}", 11, "700", anchor="middle")

    svg_text(svg, 42, height - 58, "边界：这是公共队列诊断签名复核，不等于临床部署模型；模型稳定性仍需更多外部队列和前瞻性样本验证。", 13, "700", "#334e68")
    svg_text(svg, 42, height - 34, "解释优先级仍回到 gene set 来源、细胞来源和机制边界，不能只按 AUC 选择故事。", 13, "400", "#52606d")
    svg.append("</svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    gene_sets = build_gene_sets()
    performance, scores = evaluate_gene_sets(gene_sets)
    summary = summarize_models(performance, gene_sets)

    gene_sets.to_csv(RESULTS / "a1_ml_gene_sets.csv", index=False)
    performance.to_csv(RESULTS / "a1_ml_performance.csv", index=False)
    scores.to_csv(RESULTS / "a1_ml_sample_scores.csv", index=False)
    summary.to_csv(RESULTS / "a1_ml_model_summary.csv", index=False)
    draw_performance_svg(performance, summary, FIGURES / "a1_ml_validation_performance.svg")

    top = summary.iloc[0]
    print(
        "a1_ml_validation",
        f"gene_sets={gene_sets.shape[0]}",
        f"classifiers={performance['classifier_name'].nunique()}",
        f"top_model={top['gene_set_id']}:{top['classifier_name']}",
        f"external_mean_auc={top['external_mean_auc']:.3f}",
        f"external_min_auc={top['external_min_auc']:.3f}",
    )


if __name__ == "__main__":
    main()
