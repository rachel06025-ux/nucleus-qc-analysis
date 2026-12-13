#!/usr/bin/env python
"""Ridge regression on all batches combined: predict morphological features from preprocessed DinoV2 embeddings."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold

HOME = os.path.expanduser("~")
EMB_PATH = os.path.join(HOME, "Downloads/embeddings_preprocessed.npz")
FEAT_PATH = os.path.join(HOME, "Downloads/results_morphology_all/morphology_features_all_batches.csv")
OUT_DIR = os.path.join(HOME, "Downloads/results_ridge_all")
XLSX_PATH = os.path.join(OUT_DIR, "ridge_all_results.xlsx")
PNG_PATH = os.path.join(OUT_DIR, "scatter_all_batches.png")

FEATURES = [
    "circularity", "solidity", "aspect_ratio", "eccentricity",
    "dice_ellipse_nucleus", "invagination_pct", "max_invagination_depth_rel",
]
GENOTYPES = ["WT", "HomMut"]
COLORS = {"WT": "blue", "HomMut": "red"}


def load_data():
    npz = np.load(EMB_PATH)
    emb = npz["embeddings"]
    emb_names = [os.path.basename(str(f)) for f in npz["filenames"]]
    emb_index = {name: i for i, name in enumerate(emb_names)}

    df = pd.read_csv(FEAT_PATH)
    df["basename"] = df["filename"].astype(str).map(os.path.basename)
    df = df[df["label"].isin(GENOTYPES)].copy()
    df = df[df["basename"].isin(emb_index)].reset_index(drop=True)
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    df["emb_row"] = df["basename"].map(emb_index)
    return emb, df


def cv_ridge(X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros_like(y, dtype=float)
    r2s, rmses, rs = [], [], []
    for tr, te in kf.split(X):
        pred = Ridge(alpha=1.0).fit(X[tr], y[tr]).predict(X[te])
        oof[te] = pred
        r2s.append(r2_score(y[te], pred))
        rmses.append(np.sqrt(mean_squared_error(y[te], pred)))
        rs.append(pearsonr(y[te], pred)[0] if np.std(pred) > 0 and np.std(y[te]) > 0 else np.nan)
    return oof, np.array(r2s), np.array(rmses), np.array(rs)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    emb, df = load_data()
    n = len(df)
    labels = df["label"].values
    n_wt, n_mut = int((labels == "WT").sum()), int((labels == "HomMut").sum())
    X = emb[df["emb_row"].values].astype(np.float64)

    rows, oofs = [], {}
    for feat in FEATURES:
        y = df[feat].values.astype(np.float64)
        oof, r2s, rmses, rs = cv_ridge(X, y)
        oofs[feat] = (y, oof, r2s.mean(), np.nanmean(rs))
        rows.append({
            "feature": feat,
            "R2_mean": r2s.mean(), "R2_std": r2s.std(),
            "RMSE_mean": rmses.mean(), "RMSE_std": rmses.std(),
            "Pearson_mean": np.nanmean(rs), "Pearson_std": np.nanstd(rs),
        })
    res = pd.DataFrame(rows)

    # Output 1: performance table
    print(f"\n=== All batches combined (n={n}, WT={n_wt} HomMut={n_mut}) ===")
    print(f"{'Feature':<28} | {'R² mean±std':<16} | {'RMSE mean±std':<16} | Pearson mean±std")
    for r in rows:
        r2 = f"{r['R2_mean']:.3f} ± {r['R2_std']:.3f}"
        rmse = f"{r['RMSE_mean']:.3f} ± {r['RMSE_std']:.3f}"
        pr = f"{r['Pearson_mean']:.3f} ± {r['Pearson_std']:.3f}"
        print(f"{r['feature']:<28} | {r2:<16} | {rmse:<16} | {pr}")

    # Output 2: scatter plots (out-of-fold)
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.ravel()
    for ax, feat in zip(axes, FEATURES):
        y, oof, r2m, rm = oofs[feat]
        for g in GENOTYPES:
            m = labels == g
            ax.scatter(y[m], oof[m], s=8, alpha=0.5, c=COLORS[g], label=f"{g} (n={m.sum()})")
        lo, hi = min(y.min(), oof.min()), max(y.max(), oof.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted (out-of-fold)")
        ax.set_title(f"{feat}\nR²={r2m:.3f}, Pearson r={rm:.3f}", fontsize=11)
        ax.legend(fontsize=8, loc="upper left")
    for ax in axes[len(FEATURES):]:
        ax.axis("off")
    fig.suptitle(f"Ridge (α=1.0) on preprocessed DinoV2 — all batches combined "
                 f"(n={n}, WT={n_wt}, HomMut={n_mut}), 5-fold CV", fontsize=14)
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=150)
    plt.close(fig)
    print(f"\nSaved scatter plots to {PNG_PATH}")

    # Output 3: Excel
    res.to_excel(XLSX_PATH, index=False, engine="openpyxl")
    print(f"Saved results to {XLSX_PATH}")


if __name__ == "__main__":
    main()
