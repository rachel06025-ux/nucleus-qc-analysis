#!/usr/bin/env python
"""Compare Ridge / Random Forest / MLP regressors for predicting morphological
features from DinoV2 embeddings, per batch, WT and HomMut only.

Outer loop: KFold(5, shuffle, rs=42). For RF and MLP, RandomizedSearchCV
(cv=3, n_iter=20, rs=42, scoring='r2') is fitted on the outer train fold only,
then the refit best estimator is evaluated on the outer test fold.
"""
import os
import time
import json
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.exceptions import ConvergenceWarning

# Silence MLP convergence warnings, including those raised in joblib workers
warnings.filterwarnings("ignore", category=ConvergenceWarning)
# ConvergenceWarning subclasses UserWarning; plain builtin category works in worker processes
os.environ["PYTHONWARNINGS"] = "ignore::UserWarning"

HOME = os.path.expanduser("~")
EMB_PATH = os.path.join(HOME, "Downloads/all_batches_embeddings.npz")
FEAT_PATH = os.path.join(HOME, "Downloads/results_morphology_all/morphology_features_all_batches.csv")
OUT_DIR = os.path.join(HOME, "Downloads/results_regression_models")

FEATURES = ["circularity", "solidity", "aspect_ratio", "eccentricity",
            "dice_ellipse_nucleus", "invagination_pct", "max_invagination_depth_rel"]
GENOTYPES = ["WT", "HomMut"]
GENO_COLORS = {"WT": "blue", "HomMut": "red"}
MODELS = ["Ridge", "RF", "MLP"]
SEED = 42
N_JOBS = -1

RF_SPACE = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "max_features": ["sqrt", "log2", 0.3],
}
MLP_SPACE = {
    "hidden_layer_sizes": [(256,), (256, 128), (256, 128, 64), (512, 256),
                           (512, 256, 128), (128, 64, 32)],
    "activation": ["relu", "tanh"],
    "alpha": [0.0001, 0.001, 0.01],
    "learning_rate": ["constant", "adaptive"],
    "max_iter": [500],
}
# MLP is wrapped: X standardized in a pipeline, y standardized via TransformedTargetRegressor
MLP_PREFIX = "regressor__mlp__"


def make_model(name):
    """Return (estimator, param_distributions or None)."""
    if name == "Ridge":
        return Ridge(alpha=1.0), None
    if name == "RF":
        return RandomForestRegressor(random_state=SEED, n_jobs=1), RF_SPACE
    if name == "MLP":
        pipe = Pipeline([("scaler", StandardScaler()),
                         ("mlp", MLPRegressor(random_state=SEED))])
        est = TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())
        return est, {MLP_PREFIX + k: v for k, v in MLP_SPACE.items()}
    raise ValueError(name)


def clean_params(params):
    return {k.replace(MLP_PREFIX, ""): v for k, v in params.items()}


def safe_pearson(y, p):
    if np.std(p) < 1e-12 or np.std(y) < 1e-12:
        return np.nan
    return pearsonr(y, p)[0]


def run_model(name, X, y, outer):
    """Outer 5-fold CV. Returns dict with per-fold metrics, OOF preds, per-fold params."""
    oof = np.full(len(y), np.nan)
    r2s, rmses, rs, params = [], [], [], []
    for fold, (tr, te) in enumerate(outer.split(X)):
        est, space = make_model(name)
        if space is None:
            est.fit(X[tr], y[tr])
            best, bp = est, {"alpha": 1.0}
        else:
            search = RandomizedSearchCV(est, space, n_iter=20, cv=3, scoring="r2",
                                        random_state=SEED, n_jobs=N_JOBS, refit=True)
            search.fit(X[tr], y[tr])
            best, bp = search.best_estimator_, clean_params(search.best_params_)
        pred = best.predict(X[te])
        oof[te] = pred
        r2s.append(r2_score(y[te], pred))
        rmses.append(np.sqrt(mean_squared_error(y[te], pred)))
        rs.append(safe_pearson(y[te], pred))
        params.append(bp)
    return {"r2": np.array(r2s), "rmse": np.array(rmses), "pearson": np.array(rs),
            "oof": oof, "params": params}


def fmt(a):
    return f"{np.nanmean(a):.3f}±{np.nanstd(a):.3f}"


def consensus_params(params):
    """Most frequent param set across folds (ties -> earliest fold)."""
    keys = [json.dumps(p, sort_keys=True, default=str) for p in params]
    top = Counter(keys).most_common(1)[0][0]
    return params[keys.index(top)], Counter(keys)[top]


def main():
    t_start = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---------- load & match ----------
    npz = np.load(EMB_PATH, allow_pickle=False)
    emb = npz["embeddings"].astype(np.float64)
    emb_fn = pd.Series([os.path.basename(f) for f in npz["filenames"]])
    emb_index = pd.Series(np.arange(len(emb_fn)), index=emb_fn)
    if emb_index.index.duplicated().any():
        raise ValueError("Duplicate filenames in embeddings file")

    df = pd.read_csv(FEAT_PATH)
    df["fname"] = df["filename"].map(os.path.basename)
    df = df[df["label"].isin(GENOTYPES)]
    df = df[df["fname"].isin(emb_index.index)].dropna(subset=FEATURES).reset_index(drop=True)
    X_all = emb[emb_index.loc[df["fname"]].values]
    print(f"Matched {len(df)} WT/HomMut samples; embedding dim = {X_all.shape[1]}")
    print(pd.crosstab(df["batch"], df["label"]), "\n")

    batches = sorted(df["batch"].unique())
    outer = KFold(n_splits=5, shuffle=True, random_state=SEED)

    per_batch_tables = {}
    summary_rows = {f: {} for f in FEATURES}
    hp_rows = []

    for b in batches:
        t_b = time.time()
        sel = (df["batch"] == b).values
        Xb, dfb = X_all[sel], df[sel].reset_index(drop=True)
        print(f"\n######## Batch {b}  (n={len(dfb)}: "
              f"WT={int((dfb.label == 'WT').sum())}, HomMut={int((dfb.label == 'HomMut').sum())}) ########")

        rows, best_info = [], {}
        for feat in FEATURES:
            y = dfb[feat].values.astype(float)
            res = {}
            for m in MODELS:
                t_m = time.time()
                print(f"  [B{b}] {feat:<27} -> {m:<5} ...", end=" ", flush=True)
                res[m] = run_model(m, Xb, y, outer)
                print(f"R²={fmt(res[m]['r2'])}  ({time.time() - t_m:.1f}s)", flush=True)

            best_m = max(MODELS, key=lambda m: np.nanmean(res[m]["r2"]))
            best_info[feat] = (best_m, res[best_m], y)
            row = {"Feature": feat}
            for m in MODELS:
                row[f"{m} R²"] = fmt(res[m]["r2"])
                row[f"{m} RMSE"] = fmt(res[m]["rmse"])
                row[f"{m} Pearson"] = fmt(res[m]["pearson"])
                row[f"{m} R² mean"] = np.nanmean(res[m]["r2"])
            row["Best model"] = best_m
            rows.append(row)
            summary_rows[feat][f"B{b}"] = f"{best_m}: {np.nanmean(res[best_m]['r2']):.3f}"

            cp, n_agree = consensus_params(res[best_m]["params"])
            hp_rows.append({"batch": b, "feature": feat, "best_model": best_m,
                            "best_params": json.dumps(cp, default=str),
                            "folds_agreeing": f"{n_agree}/5",
                            "per_fold_params": json.dumps(res[best_m]["params"], default=str)})

        tab = pd.DataFrame(rows)
        per_batch_tables[b] = tab

        # ---------- Output 1: per-batch comparison table ----------
        print(f"\n=== Batch {b} ===")
        print(f"{'Feature':<27}| {'Ridge R²':<14}| {'RF R²':<14}| {'MLP R²':<14}| Best model")
        for _, r in tab.iterrows():
            print(f"{r['Feature']:<27}| {r['Ridge R²']:<14}| {r['RF R²']:<14}| {r['MLP R²']:<14}| {r['Best model']}")

        # ---------- Output 3: scatter plots (best model, OOF) ----------
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()
        for ax, feat in zip(axes, FEATURES):
            best_m, r, y = best_info[feat]
            p = r["oof"]
            for g in GENOTYPES:
                gm = (dfb["label"] == g).values
                ax.scatter(y[gm], p[gm], s=10, alpha=0.6, c=GENO_COLORS[g], label=g, edgecolors="none")
            lo, hi = np.nanmin([y.min(), np.nanmin(p)]), np.nanmax([y.max(), np.nanmax(p)])
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            r2_oof, r_oof = r2_score(y, p), safe_pearson(y, p)
            ax.set_title(f"{feat}\n{best_m}: R²={np.nanmean(r['r2']):.3f}±{np.nanstd(r['r2']):.3f} "
                         f"(OOF {r2_oof:.3f}), r={r_oof:.3f}", fontsize=10)
            ax.set_xlabel("True")
            ax.set_ylabel("Predicted (out-of-fold)")
            ax.legend(fontsize=8, loc="upper left")
        axes[-1].axis("off")
        fig.suptitle(f"Batch {b} — best model per feature (5-fold OOF predictions)", fontsize=14)
        fig.tight_layout()
        out_png = os.path.join(OUT_DIR, f"scatter_best_batch{b}.png")
        fig.savefig(out_png, dpi=130)
        plt.close(fig)
        print(f"Saved {out_png}")
        print(f">>> Batch {b} done in {(time.time() - t_b) / 60:.1f} min "
              f"(total elapsed {(time.time() - t_start) / 60:.1f} min)")

        # write partial hyperparams after each batch so progress is not lost
        pd.DataFrame(hp_rows).to_csv(os.path.join(OUT_DIR, "best_hyperparams.csv"), index=False)

    # ---------- Output 2: summary table ----------
    bcols = [f"B{b}" for b in batches]
    summary = pd.DataFrame([{"Feature": f, **{c: summary_rows[f].get(c, "") for c in bcols}}
                            for f in FEATURES])
    print("\n\n=== Summary: best model and mean R² per feature per batch ===")
    print(f"{'Feature':<27}" + "".join(f"| {c:<14}" for c in bcols))
    for _, r in summary.iterrows():
        print(f"{r['Feature']:<27}" + "".join(f"| {r[c]:<14}" for c in bcols))

    # ---------- Output 4: best hyperparameters ----------
    hp = pd.DataFrame(hp_rows)
    hp_path = os.path.join(OUT_DIR, "best_hyperparams.csv")
    hp.to_csv(hp_path, index=False)
    print(f"\nSaved {hp_path}")

    # ---------- Excel ----------
    xlsx = os.path.join(OUT_DIR, "regression_comparison.xlsx")
    with pd.ExcelWriter(xlsx, engine="openpyxl") as w:
        summary.to_excel(w, sheet_name="Summary", index=False)
        for b, tab in per_batch_tables.items():
            tab.to_excel(w, sheet_name=f"Batch{b}", index=False)
        hp.to_excel(w, sheet_name="Best_hyperparams", index=False)
        for ws in w.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(width + 2, 60)
    print(f"Saved {xlsx}")
    print(f"\nTotal runtime: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
