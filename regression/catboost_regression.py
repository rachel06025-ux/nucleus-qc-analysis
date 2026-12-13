#!/usr/bin/env python
"""Predict morphological features from preprocessed DinoV2 embeddings with CatBoost regression, per batch."""
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.stats import pearsonr
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold

HOME = os.path.expanduser("~")
EMB_PATH = os.path.join(HOME, "Downloads/embeddings_preprocessed.npz")
FEAT_PATH = os.path.join(HOME, "Downloads/results_morphology_all/morphology_features_all_batches.csv")
OUT_DIR = os.path.join(HOME, "Downloads/results_catboost")
XLSX_PATH = os.path.join(OUT_DIR, "catboost_results.xlsx")

FEATURES = [
    "circularity", "solidity", "aspect_ratio", "eccentricity",
    "dice_ellipse_nucleus", "invagination_pct", "max_invagination_depth_rel",
]
GENOTYPES = ["WT", "HomMut"]
COLORS = {"WT": "blue", "HomMut": "red"}
BATCHES = range(1, 7)

CATBOOST_PARAMS = dict(
    iterations=500,
    learning_rate=0.05,
    depth=6,
    verbose=0,
    task_type="GPU",
    devices="0",
)


def load_data():
    npz = np.load(EMB_PATH)
    emb = npz["embeddings"]
    emb_names = [os.path.basename(f) for f in npz["filenames"]]
    emb_index = {name: i for i, name in enumerate(emb_names)}

    df = pd.read_csv(FEAT_PATH)
    df["basename"] = df["filename"].map(os.path.basename)
    df = df[df["label"].isin(GENOTYPES)].copy()
    df = df[df["basename"].isin(emb_index)].reset_index(drop=True)
    df["emb_row"] = df["basename"].map(emb_index)
    print(f"Matched {len(df)} WT/HomMut images "
          f"(WT={int((df.label == 'WT').sum())}, HomMut={int((df.label == 'HomMut').sum())})")
    return emb, df


def cv_catboost(X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros_like(y, dtype=float)
    r2s, rmses, rs = [], [], []
    for tr, te in kf.split(X):
        model = CatBoostRegressor(**CATBOOST_PARAMS)
        model.fit(X[tr], y[tr])
        pred = model.predict(X[te])
        oof[te] = pred
        r2s.append(r2_score(y[te], pred))
        rmses.append(np.sqrt(mean_squared_error(y[te], pred)))
        rs.append(pearsonr(y[te], pred)[0] if np.std(pred) > 0 and np.std(y[te]) > 0 else np.nan)
    return oof, np.array(r2s), np.array(rmses), np.array(rs)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    emb, df = load_data()
    sheets = {}
    r2_summary = {feat: {} for feat in FEATURES}
    pearson_summary = {feat: {} for feat in FEATURES}
    rmse_summary = {feat: {} for feat in FEATURES}

    for b in BATCHES:
        t0 = time.time()
        sub = df[df["batch"] == b].reset_index(drop=True)
        n = len(sub)
        n_wt = int((sub.label == "WT").sum())
        n_hommut = int((sub.label == "HomMut").sum())
        print(f"\n[Batch {b}] n={n} (WT={n_wt}, HomMut={n_hommut}) -- running CatBoost CV ...", flush=True)
        if n < 5:
            print(f"  Skipping batch {b}: fewer than 5 images")
            continue
        X = emb[sub["emb_row"].values].astype(np.float32)
        labels = sub["label"].values

        rows, oofs = [], {}
        for feat in FEATURES:
            print(f"  - {feat} ...", flush=True)
            y = sub[feat].values.astype(np.float64)
            oof, r2s, rmses, rs = cv_catboost(X, y)
            oofs[feat] = (y, oof, np.nanmean(r2s), np.nanmean(rs))
            rows.append({
                "feature": feat,
                "R2_mean": r2s.mean(), "R2_std": r2s.std(),
                "RMSE_mean": rmses.mean(), "RMSE_std": rmses.std(),
                "Pearson_mean": np.nanmean(rs), "Pearson_std": np.nanstd(rs),
            })
            r2_summary[feat][f"B{b}"] = f"{r2s.mean():.3f}"
            pearson_summary[feat][f"B{b}"] = f"{np.nanmean(rs):.3f}"
            rmse_summary[feat][f"B{b}"] = f"{rmses.mean():.3f}"
            print(f"    R2={r2s.mean():.3f}±{r2s.std():.3f}  RMSE={rmses.mean():.3f}±{rmses.std():.3f}  "
                  f"Pearson={np.nanmean(rs):.3f}±{np.nanstd(rs):.3f}", flush=True)
        res = pd.DataFrame(rows)
        sheets[f"Batch{b}"] = res

        elapsed = time.time() - t0
        print(f"[Batch {b}] elapsed: {elapsed:.1f}s", flush=True)

        # Output 1: performance table
        print(f"\n=== Batch {b} (n={n}, WT={n_wt} HomMut={n_hommut}) ===")
        print(f"{'Feature':<28} | {'R² mean±std':<16} | {'RMSE mean±std':<16} | Pearson mean±std")
        for r in rows:
            r2 = f"{r['R2_mean']:.3f} ± {r['R2_std']:.3f}"
            rmse = f"{r['RMSE_mean']:.3f} ± {r['RMSE_std']:.3f}"
            pr = f"{r['Pearson_mean']:.3f} ± {r['Pearson_std']:.3f}"
            print(f"{r['feature']:<28} | {r2:<16} | {rmse:<16} | {pr}")

        # Output 3: scatter plots
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.ravel()
        for ax, feat in zip(axes, FEATURES):
            y, oof, r2m, rm = oofs[feat]
            for g in GENOTYPES:
                m = labels == g
                ax.scatter(y[m], oof[m], s=10, alpha=0.6, c=COLORS[g], label=f"{g} (n={m.sum()})")
            lo, hi = min(y.min(), oof.min()), max(y.max(), oof.max())
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted (out-of-fold)")
            ax.set_title(f"{feat}\nR²={r2m:.3f}, r={rm:.3f}", fontsize=11)
            ax.legend(fontsize=8, loc="upper left")
        for ax in axes[len(FEATURES):]:
            ax.axis("off")
        fig.suptitle(f"CatBoost (GPU) on preprocessed DinoV2 — Batch {b} (n={n})", fontsize=14)
        fig.tight_layout()
        path = os.path.join(OUT_DIR, f"scatter_batch{b}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved {path}")

    # Output 2: summary tables
    def print_summary(title, summary_dict):
        print(f"\n{title}")
        cols = [f"B{b}" for b in BATCHES]
        header = f"{'Feature':<26}| " + " | ".join(f"{c:<6}" for c in cols)
        print(header)
        for feat in FEATURES:
            vals = [summary_dict[feat].get(c, "NA") for c in cols]
            print(f"{feat:<26}| " + " | ".join(f"{v:<6}" for v in vals))

    print_summary("R² summary across all batches:", r2_summary)
    print_summary("Pearson summary across all batches:", pearson_summary)
    print_summary("RMSE summary across all batches:", rmse_summary)

    r2_df = pd.DataFrame(r2_summary).T
    r2_df.index.name = "Feature"
    pearson_df = pd.DataFrame(pearson_summary).T
    pearson_df.index.name = "Feature"
    rmse_df = pd.DataFrame(rmse_summary).T
    rmse_df.index.name = "Feature"

    # Output 4: Excel
    with pd.ExcelWriter(XLSX_PATH, engine="openpyxl") as writer:
        for name, res in sheets.items():
            res.to_excel(writer, sheet_name=name, index=False)
        r2_df.reset_index().to_excel(writer, sheet_name="Summary_R2", index=False)
        pearson_df.reset_index().to_excel(writer, sheet_name="Summary_Pearson", index=False)
        rmse_df.reset_index().to_excel(writer, sheet_name="Summary_RMSE", index=False)
    print(f"\nSaved results to {XLSX_PATH}")


if __name__ == "__main__":
    main()
