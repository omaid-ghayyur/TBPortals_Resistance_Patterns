from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, f1_score, log_loss, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

N_JOBS = 2


def prepare_X(X: pd.DataFrame, cols: list[str], is_cat) -> pd.DataFrame:
    """Explicit 'Missing' level for categorical fields (a fixed rule, not learned from data);
    numeric fields keep NaN for in-fold imputation."""
    Z = X[cols].copy()
    for c in cols:
        if is_cat(c):
            Z[c] = Z[c].astype(object).where(Z[c].notna(), "Missing").astype(str)
        else:
            Z[c] = pd.to_numeric(Z[c], errors="coerce").astype(float)
    return Z


def preprocessor(cols, is_cat, encoding="onehot", scale=False):
    cat = [c for c in cols if is_cat(c)]
    num = [c for c in cols if not is_cat(c)]
    num_steps = [("imp", SimpleImputer(strategy="median", add_indicator=True,
                                       keep_empty_features=True))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    if encoding == "onehot":
        cat_enc = OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False)
    else:  
        cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    trs = []
    if num:
        trs.append(("num", Pipeline(num_steps), num))
    if cat:
        trs.append(("cat", cat_enc, cat))
    return ColumnTransformer(trs, remainder="drop", verbose_feature_names_out=False)





def model_and_space(name: str, n_classes: int, seed: int, balanced: bool):
    cw = "balanced" if balanced else None
    if name == "LR":
        m = LogisticRegression(max_iter=3000, class_weight=cw)
        space = {"model__C": loguniform(1e-3, 1e2)}
        scale = True
    elif name == "RF":
        m = RandomForestClassifier(random_state=seed, n_jobs=1, class_weight=cw)
        space = {"model__n_estimators": [200, 400], "model__max_depth": [None, 6, 10, 16],
                 "model__min_samples_leaf": [1, 5, 10, 20], "model__max_features": ["sqrt", 0.3, 0.5]}
        scale = False
    elif name == "XGB":
        obj = "binary:logistic" if n_classes == 2 else "multi:softprob"
        m = xgb.XGBClassifier(objective=obj, eval_metric="logloss" if n_classes == 2 else "mlogloss",
                              random_state=seed, n_jobs=1, tree_method="hist")
        space = {"model__n_estimators": [100, 200, 300, 500], "model__max_depth": [3, 5, 7, 9],
                 "model__learning_rate": [0.01, 0.05, 0.1, 0.2], "model__subsample": [0.7, 0.8, 1.0],
                 "model__colsample_bytree": [0.7, 0.8, 1.0], "model__min_child_weight": [1, 5, 10]}
        scale = False
    elif name == "LGBM":
        m = lgb.LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1, class_weight=cw, subsample_freq=1)
        space = {"model__n_estimators": [100, 200, 300, 500], "model__num_leaves": [15, 31, 63],
                 "model__learning_rate": [0.01, 0.05, 0.1, 0.2], "model__subsample": [0.7, 0.8, 1.0],
                 "model__colsample_bytree": [0.7, 0.8, 1.0], "model__min_child_samples": [10, 20, 50]}
        scale = False
    elif name == "MLP":
        m = MLPClassifier(max_iter=300, early_stopping=True, random_state=seed)
        space = {"model__hidden_layer_sizes": [(32,), (64, 32), (128, 64)],
                 "model__alpha": loguniform(1e-5, 1e-1), "model__learning_rate_init": [1e-3, 3e-3]}
        scale = True
    else:
        raise ValueError(name)
    return m, space, scale


def needs_sample_weight(name):  
    return name in ("XGB", "MLP")





def binary_metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tp = ((yhat == 1) & (y == 1)).sum(); fn = ((yhat == 0) & (y == 1)).sum()
    tn = ((yhat == 0) & (y == 0)).sum(); fp = ((yhat == 1) & (y == 0)).sum()
    return {"AUROC": roc_auc_score(y, p), "AUPRC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p), "LogLoss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
            "BalAcc@0.5": balanced_accuracy_score(y, yhat),
            "Sens@0.5": tp / (tp + fn) if tp + fn else np.nan,
            "Spec@0.5": tn / (tn + fp) if tn + fp else np.nan, "Prevalence": float(np.mean(y))}


def multiclass_metrics(y, P, labels):
    yhat = np.asarray(labels)[P.argmax(1)]
    return {"Accuracy": accuracy_score(y, yhat), "BalAcc": balanced_accuracy_score(y, yhat),
            "MacroF1": f1_score(y, yhat, average="macro", labels=labels),
            "LogLoss": log_loss(y, np.clip(P, 1e-9, 1), labels=labels),
            "MacroAUROC_OvR": roc_auc_score(y, P, multi_class="ovr", average="macro", labels=labels)}





def nested_cv(X, y, groups, cols, is_cat, model_name, *, n_iter=15, repeats=2, outer_k=5,
              inner_k=3, seed=2026, balanced=None, encoding="onehot", resampler=None,
              fixed_params=None, perm_importance=False, log=print):
    """Returns dict with per-fold metrics, out-of-fold predictions (per repeat), best params.
    y: 1-D array of class labels (0/1 for binary). balanced=None -> True for multi-class."""
    y = np.asarray(y); groups = np.asarray(groups)
    labels = np.unique(y); n_classes = len(labels)
    binary = n_classes == 2
    if balanced is None:
        balanced = not binary
    Z = prepare_X(X, cols, is_cat)
    folds, oof, params, perm = [], [], [], []
    for r in range(repeats):
        outer = StratifiedGroupKFold(n_splits=outer_k, shuffle=True, random_state=seed + r)
        P = np.full((len(y), n_classes), np.nan)
        for k, (tr, te) in enumerate(outer.split(Z, y, groups)):
            t0 = time.time()
            m, space, scale = model_and_space(model_name, n_classes, seed + r, balanced)
            steps = [("prep", preprocessor(cols, is_cat, encoding, scale))]
            if resampler is not None:
                from imblearn.pipeline import Pipeline as IPipe
                steps.append(("res", clone(resampler)))
                steps.append(("model", m)); pipe = IPipe(steps)
            else:
                steps.append(("model", m)); pipe = Pipeline(steps)
            fit_kw = {}
            if balanced and needs_sample_weight(model_name) and resampler is None:
                fit_kw["model__sample_weight"] = compute_sample_weight("balanced", y[tr])
            if fixed_params is not None:
                est = clone(pipe).set_params(**fixed_params)
                est.fit(Z.iloc[tr], y[tr], **fit_kw)
                bp = fixed_params
            else:
                inner = StratifiedGroupKFold(n_splits=inner_k, shuffle=True, random_state=seed + 100 + r)
                search = RandomizedSearchCV(pipe, space, n_iter=n_iter, cv=inner,
                                            scoring="neg_log_loss", n_jobs=N_JOBS,
                                            random_state=seed + 10 * r + k, refit=True, error_score="raise")
                search.fit(Z.iloc[tr], y[tr], groups=groups[tr], **fit_kw)
                est, bp = search.best_estimator_, search.best_params_
            proba = est.predict_proba(Z.iloc[te])
            P[te] = proba
            met = binary_metrics(y[te], proba[:, 1]) if binary else multiclass_metrics(y[te], proba, labels)
            met.update({"repeat": r, "fold": k, "n_test": len(te), "seconds": round(time.time() - t0, 1)})
            folds.append(met); params.append({"repeat": r, "fold": k, **{kk: str(v) for kk, v in bp.items()}})
            if perm_importance:
                perm.append(_perm_importance(est, Z.iloc[te], y[te], cols, binary, labels, seed + k))
            log(f"  [{model_name}] rep {r} fold {k}: " + ", ".join(
                f"{kk}={vv:.3f}" for kk, vv in met.items() if isinstance(vv, float)) + f" ({met['seconds']}s)")
        oof.append(P)
    return {"folds": pd.DataFrame(folds), "oof": oof, "params": pd.DataFrame(params),
            "labels": labels, "perm": pd.concat(perm) if perm else None}


def _perm_importance(est, Zte, yte, cols, binary, labels, seed, n_repeats=5):
    """Grouped permutation importance on the held-out fold (raw input columns, so one-hot
    levels of a variable are permuted together). Score: AUROC (binary) or log-loss (multi)."""
    rng = np.random.default_rng(seed)
    def score(Zx):
        p = est.predict_proba(Zx)
        return roc_auc_score(yte, p[:, 1]) if binary else -log_loss(yte, np.clip(p, 1e-9, 1), labels=labels)
    base = score(Zte); rows = []
    for c in cols:
        drops = []
        for _ in range(n_repeats):
            Zp = Zte.copy(); Zp[c] = rng.permutation(Zp[c].values); drops.append(base - score(Zp))
        rows.append({"feature": c, "importance": float(np.mean(drops))})
    return pd.DataFrame(rows)


def summarise_folds(folds: pd.DataFrame) -> pd.DataFrame:
    num = folds.drop(columns=["repeat", "fold", "n_test", "seconds"], errors="ignore")
    return pd.DataFrame({"mean": num.mean(), "sd": num.std(ddof=1),
                         "q2.5": num.quantile(0.025), "q97.5": num.quantile(0.975)})


def pooled_ci(y, p, fn, n_boot=1000, seed=7, groups=None):
    """Patient-cluster bootstrap CI for a metric on pooled out-of-fold predictions."""
    rng = np.random.default_rng(seed); y = np.asarray(y); p = np.asarray(p)
    if groups is None:
        groups = np.arange(len(y))
    ug, inv = np.unique(groups, return_inverse=True)
    idx_by_g = pd.Series(np.arange(len(y))).groupby(inv).apply(list).values
    vals = []
    for _ in range(n_boot):
        gs = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([idx_by_g[g] for g in gs])
        try:
            vals.append(fn(y[idx], p[idx]))
        except ValueError:
            pass
    return float(fn(y, p)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
