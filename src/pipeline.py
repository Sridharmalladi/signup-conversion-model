"""
Predict which users will NOT convert, on the UCI Online Shoppers Purchasing
Intention dataset.

Analog of the install -> signup problem: a top-of-funnel event has already
happened (session start / app install) and we want to flag, early, the users
who are unlikely to complete the funnel so they can be targeted.

Target is inverted on purpose: no_convert = 1 means the user did NOT convert.
That makes the class of interest the positive class, so precision/recall read
the way the campaign team thinks about it.
"""


import json
import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "online_shoppers_intention.csv"
ART = ROOT / "artifacts"


warnings.filterwarnings("ignore")
RNG = 42

CATS = ["Month", "VisitorType", "Weekend", "OperatingSystems", "Browser", "Region", "TrafficType"]
MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load(drop_pagevalues: bool):
    df = pd.read_csv(DATA).drop_duplicates().reset_index(drop=True)
    df["no_convert"] = (~df["Revenue"]).astype(int)
    df["month_idx"] = df["Month"].map({m: i for i, m in enumerate(MONTH_ORDER)})
    y = df["no_convert"]
    X = df.drop(columns=["Revenue", "no_convert"])
    if drop_pagevalues:
        X = X.drop(columns=["PageValues"])
    for c in CATS:
        X[c] = X[c].astype("category")
    return X, y, df


def split_random(X, y):
    """60/20/20 stratified. Valid set exists only for early stopping."""
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=RNG
    )
    X_va, X_te, y_va, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=RNG
    )
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def split_temporal(X, y):
    """Train on Feb-Sep, validate on Oct, test on Nov-Dec. Honest deployment sim."""
    tr = X.month_idx <= 6          # Feb..Sep
    va = X.month_idx == 7          # Oct
    te = X.month_idx >= 8          # Nov, Dec
    return X[tr], y[tr], X[va], y[va], X[te], y[te]


def fit_xgb(X_tr, y_tr, X_va, y_va, tune=True):
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()  # balance toward the rare converters
    base = dict(
        objective="binary:logistic",
        tree_method="hist",
        enable_categorical=True,
        eval_metric="aucpr",
        random_state=RNG,
        n_jobs=4,
        scale_pos_weight=spw,
    )
    if tune:
        grid = {
            "max_depth": [3, 4, 5, 6, 8],
            "learning_rate": [0.02, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "min_child_weight": [1, 3, 5, 10],
            "reg_lambda": [0.5, 1.0, 5.0, 10.0],
            "gamma": [0, 0.5, 1.0],
        }
        search = RandomizedSearchCV(
            xgb.XGBClassifier(n_estimators=300, **base),
            grid,
            n_iter=40,
            scoring="roc_auc",
            cv=StratifiedKFold(4, shuffle=True, random_state=RNG),
            random_state=RNG,
            n_jobs=2,
            refit=False,
        )
        search.fit(X_tr, y_tr)
        params = {**base, **search.best_params_}
        cv_auc = search.best_score_
    else:
        params = {**base, "max_depth": 4, "learning_rate": 0.05}
        cv_auc = float("nan")

    model = xgb.XGBClassifier(n_estimators=2000, early_stopping_rounds=75, **params)
    model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    return model, params, cv_auc


def fit_logit(X_tr, y_tr):
    nums = [c for c in X_tr.columns if c not in CATS]
    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), nums),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATS),
        ])),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])
    pipe.fit(X_tr, y_tr)
    return pipe


def evaluate(name, y_true, p, thresh=0.5):
    y_true = np.asarray(y_true)
    pred = (p >= thresh).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "model": name,
        # AUC is symmetric, so it reads the same for either class
        "roc_auc": roc_auc_score(y_true, p),
        # PR-AUC for the majority "will not convert" class...
        "pr_auc_no_convert": average_precision_score(y_true, p),
        # ...and for the rare "will convert" class, which is the harder number
        "pr_auc_converter": average_precision_score(1 - y_true, 1 - p),
        "base_rate_no_convert": y_true.mean(),
        "brier": brier_score_loss(y_true, p),
        "log_loss": log_loss(y_true, p),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
        "recall": tp / (tp + fn) if (tp + fn) else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def decile_table(y_true, p):
    """Rank users by predicted P(no convert). Decile 1 = most at risk."""
    d = pd.DataFrame({"y": np.asarray(y_true), "p": p})
    d["decile"] = pd.qcut(d.p.rank(method="first", ascending=False), 10, labels=range(1, 11))
    t = d.groupby("decile", observed=True).agg(
        n=("y", "size"),
        mean_pred=("p", "mean"),
        actual_no_convert=("y", "mean"),
    )
    t["actual_convert"] = 1 - t.actual_no_convert
    t["lift_vs_base"] = t.actual_no_convert / d.y.mean()
    t["cum_share_of_all_non_converters"] = (
        (t.n * t.actual_no_convert).cumsum() / (d.y.sum())
    )
    return t.round(4)


def run(tag, drop_pagevalues, splitter):
    print("\n" + "=" * 78)
    print(f"RUN: {tag}")
    print("=" * 78)
    X, y, _ = load(drop_pagevalues)
    X_tr, y_tr, X_va, y_va, X_te, y_te = splitter(X, y)
    print(f"train={len(X_tr)}  valid={len(X_va)}  test={len(X_te)}  "
          f"| features={X.shape[1]}  | test base rate no_convert={y_te.mean():.4f}")

    rows = []
    # dumb baseline: predict everyone fails to convert
    rows.append(evaluate("majority (always no_convert)", y_te, np.full(len(y_te), y_tr.mean())))
    logit = fit_logit(X_tr, y_tr)
    rows.append(evaluate("logistic regression", y_te, logit.predict_proba(X_te)[:, 1]))

    model, params, cv_auc = fit_xgb(X_tr, y_tr, X_va, y_va)
    p_te = model.predict_proba(X_te)[:, 1]
    rows.append(evaluate("xgboost", y_te, p_te))

    res = pd.DataFrame(rows).set_index("model")
    print("\n--- test metrics ---")
    print(res[["roc_auc", "pr_auc_no_convert", "pr_auc_converter", "brier", "log_loss",
               "precision", "recall"]].round(4).to_string())
    print(f"\nxgb best trees: {model.best_iteration + 1} | cv roc_auc (train folds): {cv_auc:.4f}")
    print("xgb params:", {k: v for k, v in params.items()
                          if k not in ("objective", "tree_method", "enable_categorical",
                                       "eval_metric", "random_state", "n_jobs")})

    print("\n--- decile table (decile 1 = highest predicted risk of NOT converting) ---")
    print(decile_table(y_te, p_te).to_string())

    # calibration
    frac_pos, mean_pred = calibration_curve(y_te, p_te, n_bins=10, strategy="quantile")
    print("\n--- calibration (10 quantile bins) ---")
    print(pd.DataFrame({"mean_predicted": mean_pred.round(4),
                        "actual_frac": frac_pos.round(4)}).to_string(index=False))

    imp = pd.Series(model.get_booster().get_score(importance_type="gain")).sort_values(ascending=False)
    print("\n--- top 12 features by gain ---")
    print(imp.head(12).round(2).to_string())

    return {"tag": tag, "metrics": res.reset_index().to_dict("records"),
            "best_iteration": int(model.best_iteration), "cv_auc": float(cv_auc)}, model, X_te, y_te, p_te


if __name__ == "__main__":
    out = {}
    for tag, dropv, sp in [
        ("A. random split, ALL features (incl. PageValues)", False, split_random),
        ("B. random split, PageValues REMOVED (leakage-safe)", True, split_random),
        ("C. temporal split (train Feb-Sep, test Nov-Dec), PageValues REMOVED", True, split_temporal),
    ]:
        summary, model, X_te, y_te, p_te = run(tag, dropv, sp)
        out[tag] = summary
        if tag.startswith("B"):
            np.save(ART / "p_test_B.npy", p_te)
            y_te.to_frame().to_csv(ART / "y_test_B.csv", index=False)
            model.save_model(ART / "model_B.json")
    with open(ART / "metrics.json", "w") as f:
        json.dump(out, f, indent=2, default=float)
    print("\nwrote metrics.json")
