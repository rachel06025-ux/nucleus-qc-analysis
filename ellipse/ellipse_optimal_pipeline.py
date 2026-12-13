#!/usr/bin/env python
"""Optimal fixed ellipse (semi-axes 50x25 -> 100x50 px): lossless PNG crops, Dice sanity check,
DinoV2 embeddings (texture + gray-filled silhouette), QC grid, and four Ridge regressions.

A: texture embeddings, all images
B: texture embeddings, clean images only (Dice >= clean threshold)
C: gray-filled silhouette embeddings, all images
D: gray-filled silhouette embeddings, clean images only (Dice >= clean threshold)

Clean threshold: Dice >= 0.9995 (practical "Dice = 1"). All crops are saved as PNG
(no compression) so the segmentation sees exactly the pixels that were cut out.
Crops are only recreated if the Dice CSV / npz files do not exist yet; existing embedding
files are loaded instead of re-extracted.
"""
import os
import re

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from torchvision import transforms

# Same segmentation pipeline as the earlier ellipse sanity checks
from ellipse_sanity_check import segment

HOME = os.path.expanduser("~")
DL = os.path.join(HOME, "Downloads")
IN_ROOT = os.path.join(DL, "preprocessed")
CROP_ROOT = os.path.join(DL, "preprocessed_ellipse_optimal")
GRAY_ROOT = os.path.join(DL, "preprocessed_ellipse_optimal_gray")
NPZ_TEX = os.path.join(DL, "embeddings_ellipse_optimal.npz")
NPZ_GRAY = os.path.join(DL, "embeddings_ellipse_optimal_gray.npz")
FEAT_PATH = os.path.join(DL, "results_morphology_all/morphology_features_all_batches.csv")
OUT_DIR = os.path.join(DL, "results_ellipse_optimal")
DICE_CSV = os.path.join(OUT_DIR, "dice_results_optimal.csv")
QC_PATH = os.path.join(OUT_DIR, "qc_batch1.png")

BATCHES = range(1, 7)
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
NAME_RE = re.compile(r"^B(\d+)_([^_]+)_(WT|HomMut|Het)_")
CANVAS = 224
AXES = (50, 25)
QC_BATCH = 1
QC_PER_GENOTYPE = 10
QC_SEED = 42
GRAY = 128
PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 0]
EMB_BATCH = 64
CLEAN_THRESHOLD = 0.9995  # practical "Dice = 1"; images kept in regressions B and D

KNOWN_MASK = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
cv2.ellipse(KNOWN_MASK, (112, 112), AXES, 0, 0, 360, 255, -1)
KNOWN_BOOL = KNOWN_MASK == 255

FEATURES = [
    "circularity", "solidity", "aspect_ratio", "eccentricity",
    "dice_ellipse_nucleus", "invagination_pct", "max_invagination_depth_rel",
]
DISPLAY = {"max_invagination_depth_rel": "max_invagination_depth"}
GENOTYPES = ["WT", "HomMut"]
COLORS = {"WT": "blue", "HomMut": "red"}


def dice(known, pred):
    inter = (known & pred).sum()
    denom = known.sum() + pred.sum()
    return 2.0 * inter / denom if denom > 0 else 0.0


def print_dice_line(prefix, s):
    n_bad = int((s < CLEAN_THRESHOLD).sum())
    n_one = int((s == 1.0).sum())
    print(f"  {prefix}: {len(s)} images, Dice mean={s.mean():.5f}, "
          f"Dice<{CLEAN_THRESHOLD}: {n_bad} ({100 * n_bad / len(s):.1f}%), "
          f"Dice=1.0: {n_one} ({100 * n_one / len(s):.1f}%)")


# ----------------------------------------------------------------------------
# Steps 1, 2, 4a - crops, Dice, gray-filled crops
# ----------------------------------------------------------------------------
def make_images():
    """Returns list of dicts: filename, batch, label, sample_id, crop_path, gray_path, dice_score."""
    print(f"[Step 1/2/4] Creating {2 * AXES[0]}x{2 * AXES[1]} ellipse crops, Dice check, gray fill")
    recs = []
    for b in BATCHES:
        in_dir = os.path.join(IN_ROOT, f"batch{b}")
        if not os.path.isdir(in_dir):
            print(f"  WARNING: {in_dir} not found - skipping batch {b}")
            continue
        crop_dir = os.path.join(CROP_ROOT, f"batch{b}")
        gray_dir = os.path.join(GRAY_ROOT, f"batch{b}")
        os.makedirs(crop_dir, exist_ok=True)
        os.makedirs(gray_dir, exist_ok=True)
        files = sorted(f for f in os.listdir(in_dir) if os.path.splitext(f)[1].lower() in EXTS)
        for f in files:
            m = NAME_RE.match(f)
            if not m:
                print(f"  WARNING: cannot parse label from {f} - skipping")
                continue
            img = cv2.imread(os.path.join(in_dir, f), cv2.IMREAD_COLOR)
            if img is None or img.shape[:2] != (CANVAS, CANVAS):
                print(f"  WARNING: cannot read {f} or wrong size - skipping")
                continue
            # Step 1 - ellipse crop
            canvas = np.zeros((CANVAS, CANVAS, 3), dtype=np.uint8)
            canvas[KNOWN_MASK == 255] = img[KNOWN_MASK == 255]
            name = os.path.splitext(f)[0] + ".png"
            crop_path = os.path.join(crop_dir, name)
            if not cv2.imwrite(crop_path, canvas, PNG_PARAMS):
                raise IOError(f"could not write {crop_path}")
            # Step 2 - segment the saved crop (what DinoV2 sees) and compare to the known ellipse
            crop = cv2.imread(crop_path, cv2.IMREAD_COLOR)
            pred = segment(crop)
            # Step 4a - gray-filled silhouette
            gray = np.zeros((CANVAS, CANVAS, 3), dtype=np.uint8)
            gray[pred] = [GRAY, GRAY, GRAY]
            gray_path = os.path.join(gray_dir, name)
            if not cv2.imwrite(gray_path, gray, PNG_PARAMS):
                raise IOError(f"could not write {gray_path}")
            recs.append({"filename": name, "batch": b, "label": m.group(3), "sample_id": m.group(2),
                         "crop_path": crop_path, "gray_path": gray_path,
                         "dice_score": dice(KNOWN_BOOL, pred)})
        s = pd.Series([r["dice_score"] for r in recs if r["batch"] == b])
        if len(s):
            print_dice_line(f"Batch {b}", s)
    df = pd.DataFrame(recs)
    df[["filename", "batch", "label", "sample_id", "dice_score"]].to_csv(DICE_CSV, index=False)
    print_dice_line("All", df["dice_score"])
    print(f"  Saved {DICE_CSV}")
    return df


# ----------------------------------------------------------------------------
# Steps 3, 4b - DinoV2 embeddings
# ----------------------------------------------------------------------------
_MODEL = {}


def get_model():
    if "m" not in _MODEL:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device != "cuda":
            print("WARNING: CUDA not available, running on CPU")
        print(f"  Loading dinov2_vitl14 on {device}...")
        _MODEL["m"] = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").to(device).eval()
        _MODEL["device"] = device
    return _MODEL["m"], _MODEL["device"]


def embed(df, path_col, npz_path, tag):
    if os.path.exists(npz_path):
        print(f"\n[{tag}] {npz_path} exists - loading and skipping extraction")
        z = np.load(npz_path)
        return z["embeddings"], [str(f) for f in z["filenames"]]

    print(f"\n[{tag}] Extracting DinoV2 embeddings -> {npz_path}")
    model, device = get_model()
    tf = transforms.Compose([  # NO Resize - images are already 224x224
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    embs, next_report, cur_batch = [], 100, None
    rows = df.to_dict("records")
    with torch.no_grad():
        for start in range(0, len(rows), EMB_BATCH):
            chunk = rows[start:start + EMB_BATCH]
            tensors = []
            for r in chunk:
                if r["batch"] != cur_batch:
                    cur_batch = r["batch"]
                    print(f"  -> batch {cur_batch}")
                img = cv2.imread(r[path_col], cv2.IMREAD_COLOR)
                tensors.append(tf(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            embs.append(model(torch.stack(tensors).to(device)).cpu().numpy())  # CLS token
            done = start + len(chunk)
            while done >= next_report:
                print(f"  {next_report}/{len(rows)} images embedded")
                next_report += 100
    embs = np.concatenate(embs).astype(np.float32)
    np.savez(npz_path, embeddings=embs, labels=np.array(df["label"].tolist(), dtype=str),
             sample_ids=np.array(df["sample_id"].tolist(), dtype=str),
             batches=df["batch"].to_numpy(np.int64), filenames=np.array(df["filename"].tolist(), dtype=str))
    print(f"  Saved embeddings {embs.shape} to {npz_path}")
    return embs, list(df["filename"])


# ----------------------------------------------------------------------------
# Step 5 - Ridge regressions
# ----------------------------------------------------------------------------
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


def regression(tag, title, emb, names, data):
    idx = {os.path.splitext(os.path.basename(n))[0]: i for i, n in enumerate(names)}
    data = data[data["basename"].isin(idx)].reset_index(drop=True)
    X = emb[data["basename"].map(idx).values].astype(np.float64)
    labels = data["label"].values
    n, n_wt, n_mut = len(data), int((labels == "WT").sum()), int((labels == "HomMut").sum())
    print(f"\n[Regression {tag}] {title} (n={n}, WT={n_wt} HomMut={n_mut})")


    rows, oofs = [], {}
    for feat in FEATURES:
        print(f"  - {feat} ...", flush=True)
        y = data[feat].values.astype(np.float64)
        oof, r2s, rmses, rs = cv_ridge(X, y)
        oofs[feat] = (y, oof, r2s.mean(), np.nanmean(rs))
        rows.append({"feature": feat, "R2_mean": r2s.mean(), "R2_std": r2s.std(),
                     "RMSE_mean": rmses.mean(), "RMSE_std": rmses.std(),
                     "Pearson_mean": np.nanmean(rs), "Pearson_std": np.nanstd(rs)})
    res = pd.DataFrame(rows)
    print(f"  {'Feature':<28} | {'R² mean±std':<16} | {'RMSE mean±std':<16} | Pearson mean±std")
    for r in rows:
        print(f"  {r['feature']:<28} | {r['R2_mean']:.3f} ± {r['R2_std']:.3f}".ljust(49)
              + f" | {r['RMSE_mean']:.3f} ± {r['RMSE_std']:.3f}".ljust(19)
              + f" | {r['Pearson_mean']:.3f} ± {r['Pearson_std']:.3f}")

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
        ax.set_title(f"{DISPLAY.get(feat, feat)}\nR²={r2m:.3f}, Pearson r={rm:.3f}", fontsize=11)
        ax.legend(fontsize=8, loc="upper left")
    for ax in axes[len(FEATURES):]:
        ax.axis("off")
    fig.suptitle(f"Ridge (α=1.0), optimal ellipse 100×50 — {tag}: {title} "
                 f"(n={n}, WT={n_wt}, HomMut={n_mut}), 5-fold CV", fontsize=14)
    fig.tight_layout()
    p = os.path.join(OUT_DIR, f"scatter_{tag}.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    print(f"  Saved {p}")
    return res, n


def qc_grid():
    """Batch 1: 10 random WT + 10 random HomMut, preprocessed nucleus (ellipse outline drawn)
    next to the saved optimal-ellipse crop."""
    print(f"\n[QC] Batch {QC_BATCH}: {QC_PER_GENOTYPE} WT + {QC_PER_GENOTYPE} HomMut")
    crop_dir = os.path.join(CROP_ROOT, f"batch{QC_BATCH}")
    in_dir = os.path.join(IN_ROOT, f"batch{QC_BATCH}")
    files = sorted(f for f in os.listdir(crop_dir) if NAME_RE.match(f))
    rng = np.random.default_rng(QC_SEED)
    picks = {}
    for g in GENOTYPES:
        cand = [f for f in files if NAME_RE.match(f).group(3) == g]
        picks[g] = sorted(rng.choice(cand, size=min(QC_PER_GENOTYPE, len(cand)), replace=False))
    # 5 rows x 8 cols: cols 0-3 = two WT pairs, cols 4-7 = two HomMut pairs
    rows = (QC_PER_GENOTYPE + 1) // 2
    fig, axes = plt.subplots(rows, 8, figsize=(20, 2.8 * rows + 0.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    outline = np.zeros((CANVAS, CANVAS), np.uint8)
    cv2.ellipse(outline, (112, 112), AXES, 0, 0, 360, 255, 1)
    for gi, g in enumerate(GENOTYPES):
        for k, f in enumerate(picks[g]):
            stem = os.path.splitext(f)[0]
            orig_name = next((n for n in os.listdir(in_dir) if os.path.splitext(n)[0] == stem), None)
            orig = cv2.imread(os.path.join(in_dir, orig_name), cv2.IMREAD_COLOR) if orig_name else None
            crop = cv2.imread(os.path.join(crop_dir, f), cv2.IMREAD_COLOR)
            r, c = k // 2, gi * 4 + (k % 2) * 2
            if orig is not None:
                o = cv2.cvtColor(orig, cv2.COLOR_BGR2RGB)
                o[outline > 0] = [255, 255, 0]  # crop boundary in yellow
                axes[r, c].imshow(o)
            axes[r, c].set_title(f"{g} | {stem[:28]}", fontsize=7)
            axes[r, c + 1].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            axes[r, c + 1].set_title("100×50 ellipse crop", fontsize=7)
    fig.suptitle(f"Batch {QC_BATCH} QC: preprocessed nucleus (yellow = 100×50 crop boundary) vs ellipse crop "
                 f"— left: WT, right: HomMut (random, seed={QC_SEED})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / (2.8 * rows + 0.6)))
    fig.savefig(QC_PATH, dpi=100)
    plt.close(fig)
    print(f"  Saved {QC_PATH}")


def main():
    thr = CLEAN_THRESHOLD
    xlsx_path = os.path.join(OUT_DIR, "ellipse_optimal_results.xlsx")
    print(f"Ellipse semi-axes {AXES} -> {2 * AXES[0]}x{2 * AXES[1]} px; clean threshold for B/D: Dice >= {thr}")
    os.makedirs(OUT_DIR, exist_ok=True)
    if all(os.path.exists(p) for p in (DICE_CSV, NPZ_TEX, NPZ_GRAY)):
        # Everything already exists - do not recreate crops or re-extract embeddings
        print(f"[Steps 1-4] {DICE_CSV} and both embedding files exist - skipping image creation")
        imgs = None
    else:
        imgs = make_images()
    emb_tex, names_tex = embed(imgs, "crop_path", NPZ_TEX, "Step 3 - texture embeddings")
    emb_gray, names_gray = embed(imgs, "gray_path", NPZ_GRAY, "Step 4 - gray embeddings")
    qc_grid()

    print("\n[Step 5] Ridge regressions")
    feats = pd.read_csv(FEAT_PATH)
    stem = lambda f: os.path.splitext(os.path.basename(str(f)))[0]
    feats["basename"] = feats["filename"].map(stem)
    feats = feats[feats["label"].isin(GENOTYPES)].dropna(subset=FEATURES)
    dice_df = pd.read_csv(DICE_CSV)[["filename", "dice_score"]]
    dice_df["basename"] = dice_df["filename"].map(stem)
    data = feats.merge(dice_df[["basename", "dice_score"]], on="basename", how="inner").reset_index(drop=True)
    clean = data[data["dice_score"] >= thr].reset_index(drop=True)
    print(f"  {len(data)} WT/HomMut images with features + Dice; {len(data) - len(clean)} have "
          f"Dice < {thr}")

    res_a, n_a = regression("A", "texture, all images", emb_tex, names_tex, data)
    res_b, n_b = regression("B", f"texture, clean only (Dice ≥ {thr})", emb_tex, names_tex, clean)
    res_c, n_c = regression("C", "gray-filled silhouette, all images", emb_gray, names_gray, data)
    res_d, n_d = regression("D", f"gray-filled silhouette, clean only (Dice ≥ {thr})",
                            emb_gray, names_gray, clean)

    comp = pd.DataFrame({
        "feature": res_a["feature"].map(lambda f: DISPLAY.get(f, f)),
        "R2_A_all": res_a["R2_mean"], "R2_B_clean": res_b["R2_mean"],
        "drop_A_to_B": res_b["R2_mean"] - res_a["R2_mean"],
        "R2_C_gray_all": res_c["R2_mean"], "R2_D_gray_clean": res_d["R2_mean"],
        "drop_C_to_D": res_d["R2_mean"] - res_c["R2_mean"],
        "drop_A_to_C": res_c["R2_mean"] - res_a["R2_mean"],
        "Pearson_A_all": res_a["Pearson_mean"], "Pearson_B_clean": res_b["Pearson_mean"],
        "Pearson_C_gray_all": res_c["Pearson_mean"], "Pearson_D_gray_clean": res_d["Pearson_mean"],
    })
    counts = pd.DataFrame({
        "regression": ["A", "B", "C", "D"],
        "description": ["texture, all", f"texture, clean (Dice >= {thr})",
                        "gray, all", f"gray, clean (Dice >= {thr})"],
        "n_images": [n_a, n_b, n_c, n_d],
        "removed": [0, n_a - n_b, 0, n_c - n_d],
    })

    print(f"\nImages in A (all):        {n_a}")
    print(f"Images in B (≥{thr}):    {n_b} (removed: {n_a - n_b})")
    print(f"Images in C (gray all):   {n_c}")
    print(f"Images in D (gray ≥{thr}): {n_d} (removed: {n_c - n_d})")
    tl = f"(≥{thr})"
    w = max(9, len(tl))
    print(f"\n{'Feature':<22} | {'R² A':<6} | {'R² B':<{w}} | {'Drop A→B':<8} | {'R² C':<6} | "
          f"{'R² D':<{w}} | Drop C→D")
    print(f"{'':<22} | {'(all)':<6} | {tl:<{w}} | {'':<8} | {'(gray)':<6} | {tl:<{w}} |")
    for _, r in comp.iterrows():
        print(f"{r['feature']:<22} | {r['R2_A_all']:<6.3f} | {r['R2_B_clean']:<{w}.3f} | "
              f"{r['drop_A_to_B']:<+8.3f} | {r['R2_C_gray_all']:<6.3f} | {r['R2_D_gray_clean']:<{w}.3f} | "
              f"{r['drop_C_to_D']:+.3f}")

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
        comp.to_excel(xw, sheet_name="comparison", index=False)
        counts.to_excel(xw, sheet_name="image_counts", index=False)
        res_a.to_excel(xw, sheet_name="A_texture_all", index=False)
        res_b.to_excel(xw, sheet_name="B_texture_clean", index=False)
        res_c.to_excel(xw, sheet_name="C_gray_all", index=False)
        res_d.to_excel(xw, sheet_name="D_gray_clean", index=False)
    print(f"\nSaved {xlsx_path}")


if __name__ == "__main__":
    main()
