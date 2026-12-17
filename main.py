"""ROC-AUC and MCC study: Random Forest vs XGBoost with mean imputation.

Order of work
-------------
a. ``load_clean``: parse the ``Data`` sheet (722 text cells rescued:
   396 feature + 326 outcome in 10 spellings; 157 missing markers to
   NaN), then drop 8 exact duplicates (776 -> 768).
b. ``draw_eda``: four ``crest`` charts from a masked descriptive copy.
c. Stratified 85/15 and 65/35 splits, seed 99.
d. ``make_pipe``: ``BioZeroAgeMasker -> SimpleImputer(mean) ->
   classifier``, fitted on training rows or CV training folds only.
e. ``imputer_sensitivity``: 5-fold CV on the training rows only,
   comparing mean imputation with median + RobustScaler and median +
   QuantileTransformer(normal). The outer test rows are never used.
f. ``tune``: ``GridSearchCV`` (5-fold stratified, ROC-AUC) for both
   models, then the diagnostics.

Run ``python3 main.py``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    make_scorer,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler
from xgboost import XGBClassifier

RANDOM_STATE = 99
BASE = Path(__file__).resolve().parent
XLSX = BASE.parent / "data" / "MLNN_assignment_data_2026A.xlsx"
FIG = BASE / "figures"
RESULTS = BASE / "results_summary.json"
SPLIT_PLAN = [("85/15", 0.15), ("65/35", 0.35)]
K = 5
DPI = 300
QUANTILES = 200  # below the smallest CV training fold (about 399 rows)

RENAME = {
    "Pregnancies": "Pregnancies",
    "glucose_level (mg/dL)": "Glucose",
    "Blood Pressure": "BloodPressure",
    "SKIN_THICKNESS": "SkinThickness",
    "Insulin (mu U/ml)": "Insulin",
    "BMI": "BMI",
    "Diabetes_Pedigree_Func": "DiabetesPedigreeFunction",
    "Age": "Age",
    "Outcome / Target": "Outcome",
}
Y = "Outcome"
X_COLS = [c for c in RENAME.values() if c != Y]
BIO_ZERO = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
AGE_OK = (18.0, 100.0)
NA_WORDS = {"?", "n/a", "na", "null", "none", "missing", "-999", ""}
YES_NO = {
    "1": 1,
    "yes": 1,
    "pos": 1,
    "positive": 1,
    "true": 1,
    "0": 0,
    "no": 0,
    "neg": 0,
    "negative": 0,
    "false": 0,
}
CREST = sns.color_palette("crest", 8)
COL0, COL1 = CREST[1], CREST[6]  # light green-teal for 0, deep blue for 1

MCC = make_scorer(matthews_corrcoef)
CV_METRICS = {
    "roc_auc": "roc_auc",
    "mcc": MCC,
    "pr_auc": "average_precision",
    "recall": "recall",
    "f1": "f1",
}
TEST_ORDER = (
    "roc_auc",
    "mcc",
    "pr_auc",
    "recall",
    "precision",
    "f1",
    "f2",
    "balanced_accuracy",
    "accuracy",
)
GRIDS = {
    "RandomForest": {
        "clf__n_estimators": [300, 600],
        "clf__max_depth": [5, 8, None],
        "clf__min_samples_leaf": [1, 4],
        "clf__max_features": ["sqrt", 0.5],
    },
    "XGBoost": {
        "clf__n_estimators": [150, 350],
        "clf__max_depth": [2, 4],
        "clf__learning_rate": [0.03, 0.1],
        "clf__subsample": [0.8],
        "clf__colsample_bytree": [0.8],
        "clf__min_child_weight": [1, 5],
    },
}


def rd(x: float) -> float:
    return round(float(x), 4)


def classes(y: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in y.value_counts().sort_index().items()}


# ---------------------------------------------------------------------------
# a. Load and clean
# ---------------------------------------------------------------------------
def numeric_cell(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def clean_feature(col: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    is_num = col.map(numeric_cell)
    txt = col[~is_num].astype(str).str.strip()
    gone = txt.str.lower().isin(NA_WORDS)
    rescued = pd.to_numeric(
        txt[~gone]
        .str.strip("\"'")
        .str.replace(r"\s*(mg/dl|mmhg|kg/m2)$", "", case=False, regex=True)
        .str.replace(",", ".", regex=False)
        .str.replace(r"^zero$", "0", case=False, regex=True),
        errors="raise",
    )
    out = pd.Series(np.nan, index=col.index, name=col.name)
    out[is_num] = col[is_num].astype(float)
    out[rescued.index] = rescued
    sentinel = out.eq(-999)
    out[sentinel] = np.nan
    return out, {
        "recovered_text_cells": len(rescued),
        "missing_markers": int(gone.sum() + sentinel.sum()),
    }


def clean_outcome(col: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    is_num = col.map(numeric_cell)
    words = col[~is_num].astype(str).str.strip().str.lower()
    odd = sorted(set(words) - set(YES_NO))
    if odd:
        raise ValueError(f"unknown outcome text: {odd}")
    out = pd.Series(0, index=col.index, dtype=int, name=col.name)
    out[is_num] = col[is_num].astype(int)
    out[words.index] = words.map(YES_NO).astype(int)
    spell = col[~is_num].map(repr).value_counts()
    return out, {
        "recovered_text_cells": len(words),
        "missing_markers": 0,
        "spellings": {k: int(v) for k, v in sorted(spell.items())},
    }


def load_clean() -> tuple[pd.DataFrame, dict[str, Any]]:
    sheet = pd.read_excel(
        XLSX, sheet_name="Data", header=1, dtype=object, keep_default_na=False
    )
    sheet.columns = [str(c).strip() for c in sheet.columns]
    missing = set(RENAME) - set(sheet.columns)
    if missing:
        raise KeyError(f"absent headers: {sorted(missing)}")
    sheet = sheet.rename(columns=RENAME)[list(RENAME.values())]
    cols, log = {}, {}
    for c in X_COLS:
        cols[c], log[c] = clean_feature(sheet[c])
    cols[Y], log[Y] = clean_outcome(sheet[Y])
    full = pd.DataFrame(cols)
    data = full.drop_duplicates().reset_index(drop=True)
    remaining = int(data.duplicated().sum())
    assert remaining == 0, "duplicates still present"
    feat = sum(log[c]["recovered_text_cells"] for c in X_COLS)
    tgt = log[Y]["recovered_text_cells"]
    ages = data["Age"].dropna()
    return data, {
        "per_column": log,
        "recovered_feature_cells": feat,
        "recovered_target_cells": tgt,
        "recovered_total_cells": feat + tgt,
        "missing_markers_total": sum(
            v["missing_markers"] for v in log.values()
        ),
        "target_spellings": len(log[Y]["spellings"]),
        "deduplication": {
            "rows_before": len(full),
            "rows_after": len(data),
            "removed": len(full) - len(data),
            "remaining": remaining,
        },
        "class_counts": classes(data[Y]),
        "positive_rate": rd(data[Y].mean()),
        "biological_zeros_768": {
            c: int(data[c].eq(0).sum()) for c in BIO_ZERO
        },
        "impossible_ages": sorted(
            float(a) for a in ages[~ages.between(*AGE_OK)]
        ),
    }


# ---------------------------------------------------------------------------
# d. Pipeline
# ---------------------------------------------------------------------------
class BioZeroAgeMasker(TransformerMixin, BaseEstimator):
    """Biological zeros and ages outside 18-100 become NaN (no state)."""

    def __init__(self, zero_cols=tuple(BIO_ZERO), age_ok=AGE_OK):
        self.zero_cols = zero_cols
        self.age_ok = age_ok

    def fit(self, X: pd.DataFrame, y=None) -> BioZeroAgeMasker:
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(X, columns=self.feature_names_in_).copy()
        cols = list(self.zero_cols)
        out[cols] = out[cols].mask(out[cols].eq(0))
        out["Age"] = out["Age"].where(out["Age"].between(*self.age_ok))
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return self.feature_names_in_


def make_pipe(clf: BaseEstimator, variant: str = "mean") -> Pipeline:
    """Masker -> imputation variant -> classifier, names kept."""
    steps: list[tuple[str, Any]] = [("mask", BioZeroAgeMasker())]
    if variant == "mean":
        steps.append(("impute", SimpleImputer(strategy="mean")))
    elif variant == "median_robust":
        steps += [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", RobustScaler()),
        ]
    elif variant == "median_quantile":
        steps += [
            ("impute", SimpleImputer(strategy="median")),
            (
                "scale",
                QuantileTransformer(
                    n_quantiles=QUANTILES,
                    output_distribution="normal",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    else:
        raise ValueError(variant)
    steps.append(("clf", clf))
    return Pipeline(steps).set_output(transform="pandas")


def base_models() -> dict[str, BaseEstimator]:
    return {
        "RandomForest": RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=1
        ),
        "XGBoost": XGBClassifier(
            random_state=RANDOM_STATE, n_jobs=1, eval_metric="logloss"
        ),
    }


def folds() -> StratifiedKFold:
    return StratifiedKFold(n_splits=K, shuffle=True, random_state=RANDOM_STATE)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def assess(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    pred = pipe.predict(X)
    prob = pipe.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {
        "roc_auc": roc_auc_score(y, prob),
        "mcc": matthews_corrcoef(y, pred),
        "pr_auc": average_precision_score(y, prob),
        "recall": recall_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "f2": fbeta_score(y, pred, beta=2, zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy": accuracy_score(y, pred),
    }
    out: dict[str, Any] = {k: rd(m[k]) for k in TEST_ORDER}
    out["confusion"] = {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    return out


def gap(cv: dict[str, float], test: dict[str, Any]) -> dict[str, float]:
    """CV mean minus test score; positive means CV was more optimistic."""
    return {k: rd(cv[k] - test[k]) for k in CV_METRICS}


# ---------------------------------------------------------------------------
# e. Imputation sensitivity (training rows only)
# ---------------------------------------------------------------------------
def imputer_sensitivity(X_tr: pd.DataFrame, y_tr: pd.Series) -> dict:
    masked = BioZeroAgeMasker().fit(X_tr).transform(X_tr)
    skewness = {c: rd(skew(masked[c].dropna())) for c in X_COLS}
    gaps_mm = {c: rd(masked[c].mean() - masked[c].median()) for c in X_COLS}
    out: dict[str, Any] = {
        "rows": len(y_tr),
        "training_skewness_observed": skewness,
        "training_mean_minus_median": gaps_mm,
        "models": {},
    }
    for name, clf in base_models().items():
        out["models"][name] = {}
        for variant in ("mean", "median_robust", "median_quantile"):
            cv = cross_validate(
                make_pipe(clone(clf), variant),
                X_tr,
                y_tr,
                cv=folds(),
                scoring=CV_METRICS,
                n_jobs=1,
            )
            out["models"][name][variant] = {
                k: {
                    "mean": rd(np.mean(cv[f"test_{k}"])),
                    "std": rd(np.std(cv[f"test_{k}"])),
                }
                for k in ("roc_auc", "mcc", "pr_auc")
            }
        ref = out["models"][name]["mean"]
        out["models"][name]["difference_vs_mean"] = {
            v: {
                k: rd(out["models"][name][v][k]["mean"] - ref[k]["mean"])
                for k in ("roc_auc", "mcc", "pr_auc")
            }
            for v in ("median_robust", "median_quantile")
        }
    return out


# ---------------------------------------------------------------------------
# f. Tuning
# ---------------------------------------------------------------------------
def tune(split: dict[str, Any]) -> tuple[dict[str, Pipeline], dict]:
    Xtr, Xte, ytr, yte = (split[k] for k in ("Xtr", "Xte", "ytr", "yte"))
    tuned, rec = {}, {}
    for name, clf in base_models().items():
        print(f"  [{split['label']}] {name}: default CV + grid search")
        default = make_pipe(clf)
        cv = cross_validate(
            default, Xtr, ytr, cv=folds(), scoring=CV_METRICS, n_jobs=1
        )
        cv_def = {k: rd(np.mean(cv[f"test_{k}"])) for k in CV_METRICS}
        default.fit(Xtr, ytr)
        t_def = assess(default, Xte, yte)

        gs = GridSearchCV(
            make_pipe(clone(clf)),
            GRIDS[name],
            scoring=CV_METRICS,
            refit="roc_auc",
            cv=folds(),
            n_jobs=1,
        )
        gs.fit(Xtr, ytr)
        best = gs.best_estimator_
        tuned[name] = best
        i = int(gs.best_index_)
        res = gs.cv_results_
        cv_best = {k: rd(res[f"mean_test_{k}"][i]) for k in CV_METRICS}
        t_best = assess(best, Xte, yte)
        rec[name] = {
            "default": {
                "cv_mean": cv_def,
                "train_refit": assess(default, Xtr, ytr),
                "test": t_def,
                "cv_minus_test": gap(cv_def, t_def),
            },
            "tuned": {
                "candidates": len(res["params"]),
                "fits": len(res["params"]) * K,
                "best_index": i,
                "best_params": {
                    k.removeprefix("clf__"): v
                    for k, v in sorted(gs.best_params_.items())
                },
                "cv_mean": cv_best,
                "cv_std": {k: rd(res[f"std_test_{k}"][i]) for k in CV_METRICS},
                "cv_per_fold": {
                    k: [rd(res[f"split{f}_test_{k}"][i]) for f in range(K)]
                    for k in ("roc_auc", "mcc")
                },
                "train_refit": assess(best, Xtr, ytr),
                "test": t_best,
                "cv_minus_test": gap(cv_best, t_best),
            },
        }
    return tuned, rec


# ---------------------------------------------------------------------------
# b. EDA and diagnostics figures
# ---------------------------------------------------------------------------
SAVED: list[str] = []


def save(fig: plt.Figure, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        FIG / name, dpi=DPI, bbox_inches="tight", metadata={"Software": None}
    )
    plt.close(fig)
    SAVED.append(f"figures/{name}")


def descriptive(data: pd.DataFrame) -> pd.DataFrame:
    return (
        BioZeroAgeMasker()
        .fit(data[X_COLS])
        .transform(data[X_COLS])
        .assign(**{Y: data[Y].to_numpy()})
    )


def eda_class_bar(data, splits) -> None:
    rows = [("All 768 rows", data[Y])]
    for s in splits:
        rows += [
            (f"{s['label']} train", s["ytr"]),
            (f"{s['label']} test", s["yte"]),
        ]
    rows = rows[::-1]  # first row at the top
    yloc = np.arange(len(rows))
    n0 = np.array([int((r == 0).sum()) for _, r in rows])
    n1 = np.array([int((r == 1).sum()) for _, r in rows])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.barh(yloc, n0, 0.62, color=COL0, label="Outcome 0")
    ax.barh(yloc, n1, 0.62, left=n0, color=COL1, label="Outcome 1")
    for i in yloc:
        tot = n0[i] + n1[i]
        ax.text(
            n0[i] / 2,
            i,
            f"{n0[i]}",
            ha="center",
            va="center",
            fontsize=9,
            color="black",
        )
        ax.text(
            n0[i] + n1[i] / 2,
            i,
            f"{n1[i]}",
            ha="center",
            va="center",
            fontsize=9,
            color="white",
        )
        ax.text(
            tot + 8,
            i,
            f"n={tot}  |  {n0[i] / tot:.1%} / {n1[i] / tot:.1%}",
            va="center",
            fontsize=9,
        )
    ax.set_yticks(yloc, [lab for lab, _ in rows])
    ax.set_xlim(0, (n0 + n1).max() * 1.32)
    ax.set_xlabel("Patients")
    ax.set_title(
        "Class balance: deduplicated data and the 85/15 and 65/35 "
        "stratified splits (shares: outcome 0 / outcome 1)"
    )
    ax.legend(
        frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12)
    )
    sns.despine(ax=ax)
    save(fig, "eda_1_horizontal_class_bar.png")


def eda_kde_medians(view) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for ax, col in zip(axes.ravel(), X_COLS):
        for cls, colour in ((0, COL0), (1, COL1)):
            vals = view.loc[view[Y] == cls, col].dropna()
            sns.kdeplot(
                vals, color=colour, fill=True, alpha=0.25, lw=1.6, cut=0, ax=ax
            )
            ax.axvline(vals.median(), color=colour, ls="--", lw=1.4)
        ax.set_title(f"{col} (observed n={int(view[col].notna().sum())})")
        ax.set_xlabel(col)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COL0, alpha=0.5),
        plt.Rectangle((0, 0), 1, 1, color=COL1, alpha=0.5),
        plt.Line2D([], [], color="grey", ls="--"),
    ]
    fig.legend(
        handles,
        ["Outcome 0", "Outcome 1", "Class median"],
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, -0.03),
    )
    fig.suptitle(
        "KDE by outcome with class medians (biological zeros and "
        "impossible ages hidden)",
        y=1.0,
    )
    fig.tight_layout()
    save(fig, "eda_2_kde_median_lines.png")


def eda_spearman(view) -> None:
    corr = view[X_COLS + [Y]].corr(method="spearman")
    crest = sns.color_palette("crest", as_cmap=True)
    cmap = sns.blend_palette([crest(0.05), "white", crest(0.9)], as_cmap=True)
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(
        corr,
        cmap=cmap,
        vmin=-1,
        vmax=1,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Spearman rho", "shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Spearman rank correlation (pairwise observed values)")
    save(fig, "eda_3_spearman_heatmap.png")


def eda_recovery(report) -> None:
    log = report["per_column"]
    cols = X_COLS + [Y]
    rec = np.array([log[c]["recovered_text_cells"] for c in cols])
    miss = np.array([log[c]["missing_markers"] for c in cols])
    yloc = np.arange(len(cols))[::-1]
    fig, ax = plt.subplots(figsize=(11, 6.5))
    b1 = ax.barh(
        yloc + 0.2, rec, 0.4, color=CREST[3], label="Recovered text cells"
    )
    b2 = ax.barh(
        yloc - 0.2,
        miss,
        0.4,
        color=CREST[7],
        label="Raw missing tokens -> NaN",
    )
    ax.bar_label(b1, padding=3, fontsize=9)
    ax.bar_label(b2, padding=3, fontsize=9)
    ax.set_yticks(yloc, cols)
    ax.set_xlim(0, max(rec.max(), miss.max()) * 1.12)
    ax.set_xlabel("Cells in the raw sheet (776 rows)")
    ax.set_title(
        f"Recovery per column: {report['recovered_total_cells']} text cells "
        f"rescued, {report['missing_markers_total']} missing tokens"
    )
    ax.legend(frameon=False, loc="center right")
    sns.despine(ax=ax)
    save(fig, "eda_4_recovery_count_bar.png")


def draw_eda(data, splits, report) -> None:
    view = descriptive(data)
    eda_class_bar(data, splits)
    eda_kde_medians(view)
    eda_spearman(view)
    eda_recovery(report)


def confusion_pairs(splits, tuned, records) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    cmap = sns.color_palette("crest", as_cmap=True)
    for r, s in enumerate(splits):
        for c, name in enumerate(("RandomForest", "XGBoost")):
            cm = confusion_matrix(
                s["yte"],
                tuned[s["label"]][name].predict(s["Xte"]),
                labels=[0, 1],
            )
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap=cmap,
                cbar=False,
                square=True,
                annot_kws={"size": 14},
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["True 0", "True 1"],
                ax=axes[r, c],
            )
            t = records[s["label"]]["models"][name]["tuned"]["test"]
            axes[r, c].set_title(
                f"{s['label']} tuned {name}\n"
                f"ROC-AUC {t['roc_auc']:.3f} | MCC {t['mcc']:.3f}"
            )
    fig.tight_layout()
    save(fig, "confusion_tuned_paired.png")


def convergence(splits, tuned) -> dict[str, Any]:
    out: dict[str, Any] = {}
    fig, axes = plt.subplots(2, len(splits), figsize=(14, 9.5))
    for col, s in enumerate(splits):
        Xa, Xb, ya, yb = train_test_split(
            s["Xtr"],
            s["ytr"],
            test_size=0.2,
            stratify=s["ytr"],
            random_state=RANDOM_STATE,
        )
        xgb = tuned[s["label"]]["XGBoost"]
        prep = clone(xgb[:-1]).fit(Xa, ya)
        A, B = prep.transform(Xa), prep.transform(Xb)
        params = {**xgb.named_steps["clf"].get_params(), "n_estimators": 600}
        booster = XGBClassifier(**params).fit(
            A, ya, eval_set=[(A, ya), (B, yb)], verbose=False
        )
        h = booster.evals_result()
        tr, va = h["validation_0"]["logloss"], h["validation_1"]["logloss"]
        low = int(np.argmin(va)) + 1
        n_tuned = int(xgb.named_steps["clf"].n_estimators)
        ax = axes[0, col]
        it = np.arange(1, len(tr) + 1)
        ax.plot(it, tr, color=COL1, lw=2, label="Train")
        ax.plot(it, va, color=CREST[3], lw=2, label="Inner validation")
        ax.axvline(
            low,
            color=CREST[5],
            ls="--",
            lw=1.2,
            label=f"Lowest validation ({low})",
        )
        ax.axvline(
            n_tuned,
            color="grey",
            ls=":",
            lw=1.5,
            label=f"Tuned rounds ({n_tuned})",
        )
        ax.set_title(f"{s['label']}: XGBoost log-loss by round")
        ax.set_xlabel("Boosting round")
        ax.set_ylabel("Log-loss")
        ax.legend(
            frameon=False,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            fontsize=9,
        )

        rf = tuned[s["label"]]["RandomForest"]
        prep = clone(rf[:-1]).fit(Xa, ya)
        A, B = prep.transform(Xa), prep.transform(Xb)
        rp = rf.named_steps["clf"].get_params()
        trees, tr_auc, va_auc, va_mcc, oob_auc = [], [], [], [], []
        for n in range(25, 601, 25):
            f = RandomForestClassifier(
                **{**rp, "n_estimators": n, "oob_score": True}
            ).fit(A, ya)
            trees.append(n)
            tr_auc.append(rd(roc_auc_score(ya, f.predict_proba(A)[:, 1])))
            va_auc.append(rd(roc_auc_score(yb, f.predict_proba(B)[:, 1])))
            va_mcc.append(rd(matthews_corrcoef(yb, f.predict(B))))
            oob_auc.append(
                rd(roc_auc_score(ya, f.oob_decision_function_[:, 1]))
            )
        ax = axes[1, col]
        ax.plot(trees, tr_auc, "o-", ms=3, color=COL1, label="Train ROC-AUC")
        ax.plot(
            trees,
            va_auc,
            "s-",
            ms=3,
            color=CREST[3],
            label="Validation ROC-AUC",
        )
        ax.plot(
            trees, oob_auc, "^--", ms=3, color=CREST[5], label="OOB ROC-AUC"
        )
        ax.plot(
            trees, va_mcc, "d:", ms=3, color=CREST[0], label="Validation MCC"
        )
        n_rf = int(rp["n_estimators"])
        ax.axvline(
            n_rf, color="grey", ls=":", lw=1.5, label=f"Tuned trees ({n_rf})"
        )
        ax.set_title(f"{s['label']}: Random Forest vs number of trees")
        ax.set_xlabel("Number of trees")
        ax.set_ylabel("Score")
        ax.legend(
            frameon=False,
            ncol=3,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            fontsize=9,
        )
        out[s["label"]] = {
            "inner_holdout_rows": {"fit": len(ya), "validation": len(yb)},
            "xgboost": {
                "lowest_validation_round": low,
                "lowest_validation_logloss": rd(min(va)),
                "tuned_rounds": n_tuned,
                "train_logloss_at_tuned": rd(tr[n_tuned - 1]),
                "validation_logloss_at_tuned": rd(va[n_tuned - 1]),
            },
            "random_forest": {
                "trees": trees,
                "train_roc_auc": tr_auc,
                "validation_roc_auc": va_auc,
                "oob_roc_auc": oob_auc,
                "validation_mcc": va_mcc,
                "tuned_trees": n_rf,
            },
        }
    fig.tight_layout(h_pad=3.0)
    save(fig, "convergence_train_validation.png")
    return out


def importance(s, models) -> dict[str, Any]:
    out: dict[str, Any] = {}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for r, name in enumerate(("RandomForest", "XGBoost")):
        pipe = models[name]
        clf = pipe.named_steps["clf"]
        bi = pd.Series(clf.feature_importances_, index=clf.feature_names_in_)
        pi = permutation_importance(
            pipe,
            s["Xte"],
            s["yte"],
            scoring="roc_auc",
            n_repeats=10,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )
        pm = pd.Series(pi.importances_mean, index=X_COLS)
        ps = pd.Series(pi.importances_std, index=X_COLS)
        b = bi.sort_values()
        o = pm.sort_values().index
        axes[r, 0].barh(b.index, b.values, color=CREST[4])
        axes[r, 0].set_title(f"{name}: built-in importance")
        axes[r, 1].barh(o, pm[o], xerr=ps[o], color=CREST[2], ecolor="grey")
        axes[r, 1].axvline(0, color="black", lw=0.8)
        axes[r, 1].set_title(f"{name}: test permutation (ROC-AUC drop)")
        out[name] = {
            "builtin": {k: rd(v) for k, v in bi.items()},
            "permutation_roc_auc_mean": {k: rd(v) for k, v in pm.items()},
            "permutation_roc_auc_std": {k: rd(v) for k, v in ps.items()},
        }
    fig.suptitle(f"Feature importance, tuned models, {s['label']}", y=1.0)
    fig.tight_layout()
    save(fig, f"feature_importance_{s['label'].replace('/', '_')}.png")
    return out


def error_means(s, pipe: Pipeline) -> dict[str, Any]:
    """Masked (not imputed) test values averaged per confusion cell."""
    masked = pipe.named_steps["mask"].transform(s["Xte"])
    pred = pipe.predict(s["Xte"])
    truth = s["yte"].to_numpy()
    cells = {
        "TN": (truth == 0) & (pred == 0),
        "FP": (truth == 0) & (pred == 1),
        "FN": (truth == 1) & (pred == 0),
        "TP": (truth == 1) & (pred == 1),
    }
    out = {}
    for cell, sel in cells.items():
        part = masked[sel]
        out[cell] = {
            "patients": int(sel.sum()),
            "features": {
                f: {
                    "observed_n": int(part[f].notna().sum()),
                    "mean": (
                        round(float(part[f].mean()), 3)
                        if part[f].notna().any()
                        else None
                    ),
                }
                for f in X_COLS
            },
        }
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    sns.set_theme(style="whitegrid", palette="crest")
    data, report = load_clean()
    for c, lg in report["per_column"].items():
        print(
            f"{c:<26} recovered={lg['recovered_text_cells']:>4} "
            f"missing_markers={lg['missing_markers']:>3}"
        )
    dd = report["deduplication"]
    print(
        f"Recovered {report['recovered_total_cells']} cells "
        f"({report['recovered_feature_cells']} + "
        f"{report['recovered_target_cells']}, "
        f"{report['target_spellings']} spellings); "
        f"{report['missing_markers_total']} missing markers; "
        f"rows {dd['rows_before']} -> {dd['rows_after']}"
    )
    assert report["recovered_total_cells"] == 722
    assert report["missing_markers_total"] == 157
    assert dd["rows_after"] == 768 and dd["remaining"] == 0

    splits = []
    for label, share in SPLIT_PLAN:
        Xtr, Xte, ytr, yte = train_test_split(
            data[X_COLS],
            data[Y],
            test_size=share,
            stratify=data[Y],
            random_state=RANDOM_STATE,
        )
        assert len(yte) == math.ceil(share * len(data))
        splits.append(
            {"label": label, "Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte}
        )

    draw_eda(data, splits, report)

    records: dict[str, Any] = {}
    tuned: dict[str, dict[str, Pipeline]] = {}
    for s in splits:
        print(
            f"\nSplit {s['label']}: {len(s['ytr'])} train / "
            f"{len(s['yte'])} test"
        )
        print(f"  [{s['label']}] imputation sensitivity (training CV only)")
        sens = imputer_sensitivity(s["Xtr"], s["ytr"])
        tuned[s["label"]], models = tune(s)
        train_rows = set(s["Xtr"].index)
        records[s["label"]] = {
            "n_train": len(s["ytr"]),
            "n_test": len(s["yte"]),
            "train_classes": classes(s["ytr"]),
            "test_classes": classes(s["yte"]),
            "test_index_overlap_with_train": len(
                train_rows & set(s["Xte"].index)
            ),
            "imputation_sensitivity_train_cv": sens,
            "models": models,
        }

    confusion_pairs(splits, tuned, records)
    curves = convergence(splits, tuned)
    diagnostics = {
        s["label"]: {
            "feature_importance": importance(s, tuned[s["label"]]),
            "error_profile": {
                n: error_means(s, p) for n, p in tuned[s["label"]].items()
            },
            "convergence": curves[s["label"]],
        }
        for s in splits
    }

    lead = TEST_ORDER[:6]
    print(
        f"\n{'split':<6} {'model':<13} {'stage':<8}"
        + "".join(f"{c:>10}" for c in lead)
    )
    for label, rec in records.items():
        for name, st in rec["models"].items():
            for stage in ("default", "tuned"):
                t = st[stage]["test"]
                print(
                    f"{label:<6} {name:<13} {stage:<8}"
                    + "".join(f"{t[c]:>10.3f}" for c in lead)
                )
    print("\nImputation sensitivity (training CV ROC-AUC mean):")
    for label, rec in records.items():
        for name, v in rec["imputation_sensitivity_train_cv"][
            "models"
        ].items():
            row = "  ".join(
                f"{k}={v[k]['roc_auc']['mean']:.4f}"
                for k in ("mean", "median_robust", "median_quantile")
            )
            print(f"  {label} {name:<13} {row}")

    summary = {
        "settings": {
            "seed": RANDOM_STATE,
            "splits": dict(SPLIT_PLAN),
            "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=99)",
            "search": "GridSearchCV(scoring='roc_auc', n_jobs=1)",
            "pipeline": [
                (
                    "BioZeroAgeMasker (Glucose/BloodPressure/SkinThickness/"
                    "Insulin/BMI zeros and Age outside 18-100 -> NaN)"
                ),
                "SimpleImputer(strategy='mean')",
                "RandomForestClassifier | XGBClassifier",
            ],
            "grids": {
                m: {k.removeprefix("clf__"): v for k, v in g.items()}
                for m, g in GRIDS.items()
            },
            "sensitivity_variants": {
                "mean": "SimpleImputer(mean)",
                "median_robust": "SimpleImputer(median) + RobustScaler()",
                "median_quantile": (
                    "SimpleImputer(median) + QuantileTransformer("
                    f"n_quantiles={QUANTILES}, output_distribution='normal')"
                ),
                "scope": (
                    "default RF and XGBoost, 5-fold StratifiedKFold(seed 99) "
                    "on the outer training rows only"
                ),
                "note": (
                    "Tree models split on thresholds, so a monotonic "
                    "per-feature rescaling (RobustScaler, quantile map) "
                    "changes little by itself. Differences against the mean "
                    "variant mostly reflect mean versus median filling of "
                    "the masked cells."
                ),
            },
            "palette": "crest",
            "dpi": DPI,
        },
        "data": {"source": XLSX.name, **report},
        "splits": records,
        "diagnostics": diagnostics,
        "figures": SAVED,
    }
    RESULTS.write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"\nWrote {len(SAVED)} figures and {RESULTS.name}")


if __name__ == "__main__":
    main()
