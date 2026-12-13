#!/usr/bin/env python
"""Good vs invaginated nucleus classification: morphology features vs DinoV2 embeddings.

Step 1: count images in ~/nucleus_classification/{good,invaginated}/ (zips already extracted).
Step 2: tuned Otsu segmentation (red channel, 7x7 elliptical opening, hole fill, largest
        component) -> 6 morphology features -> logistic regression, 5-fold stratified CV.
Step 3: rotate major axis horizontal, scale nucleus width to 85% of 224 px, centre on a
        black 224x224 canvas -> DinoV2 ViT-L/14 CLS (no resize, ImageNet normalisation)
        -> logistic regression, 5-fold stratified CV.
Step 4: comparison table.
Step 5: Lamin B1 fold features (white top-hat x Meijering ridge inside the eroded nucleus)
        -> logistic regression on 6 Otsu + 6 fold features.
All CV (except the reference ungrouped morphology run) is StratifiedGroupKFold(5) grouped by
picture: "<series>.pic <n>" from the filename, with pictures that share a near-identical crop
(same series, crop coordinates within 15 px - the same nucleus in neighbouring pictures)
merged into one group so a nucleus never appears in both train and test.
Labels: good = 0, invaginated = 1. Results go to ~/nucleus_classification/results/.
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
from scipy import ndimage
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             roc_auc_score, roc_curve)
from skimage import filters as skfilters
from skimage import measure as skmeasure
from skimage import morphology as skmorph
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import transforms

HOME = os.path.expanduser("~")
ROOT = os.path.join(HOME, "nucleus_classification")
OUT = os.path.join(ROOT, "results")
PRE_DIR = os.path.join(OUT, "preprocessed_224")
CLASSES = {"good": 0, "invaginated": 1}
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
FEATURES = ["circularity", "solidity", "aspect_ratio", "eccentricity",
            "invagination_pct", "max_invagination_depth_rel"]
FOLD_FEATURES = ["fold_count", "small_fold_count", "long_fold_count", "fold_area_pct",
                 "mean_fold_length", "max_fold_length"]
PIC_RE = re.compile(r"(\d+)\.pic\s*(\d+)")
DUP_TOL = 15  # px - crops this close in the same series are treated as the same nucleus
CANVAS = 224
TARGET_WIDTH = round(0.85 * CANVAS)  # 190 px
CROP_PAD = 5
SEED = 42
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


# ----------------------------------------------------------------------------
# Segmentation (as specified)
# ----------------------------------------------------------------------------
def segment(img_bgr):
    red = img_bgr[:, :, 2]
    _, binary = cv2.threshold(red, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary = binary.astype(bool)
    # Polarity check. The original rule (invert if > 50% of pixels are foreground) wrongly
    # inverted most crops here, because these crops are tight and the nucleus fills > 50%.
    # Invert only if the image border - which should be background - is mostly foreground.
    border = np.concatenate([binary[0], binary[-1], binary[:, 0], binary[:, -1]])
    if border.mean() > 0.5:
        binary = ~binary
    opened = cv2.morphologyEx(binary.astype(np.uint8) * 255, cv2.MORPH_OPEN, KERNEL)
    binary = ndimage.binary_fill_holes(opened.astype(bool))
    labeled, n = ndimage.label(binary)
    if n == 0:
        raise ValueError("empty mask")
    sizes = ndimage.sum(binary, labeled, range(1, n + 1))
    return labeled == (np.argmax(sizes) + 1)


def largest_contour(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("no contour")
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 5:
        raise ValueError("contour too small")
    return cnt


# ----------------------------------------------------------------------------
# Step 2 - morphology (same definitions as morphology_all_batches.py)
# ----------------------------------------------------------------------------
def morphology(mask):
    cnt = largest_contour(mask)
    area = mask.sum()
    perimeter = cv2.arcLength(cnt, closed=True)
    hull = cv2.convexHull(cnt)
    if len(hull) < 5:
        raise ValueError("hull too small for ellipse fit")
    (cx, cy), (d1, d2), angle = cv2.fitEllipse(hull)
    semi_major, semi_minor = max(d1, d2) / 2.0, min(d1, d2) / 2.0
    if semi_minor <= 0:
        raise ValueError("degenerate ellipse")
    ellipse = np.zeros(mask.shape, np.uint8)
    cv2.ellipse(ellipse, ((cx, cy), (d1, d2), angle), 1, thickness=-1)
    ellipse = ellipse.astype(bool)
    hull_mask = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(hull_mask, [hull], -1, 1, thickness=-1)
    invag = ellipse & ~mask
    depth = ndimage.distance_transform_edt(invag).max() if invag.any() else 0.0
    return {
        "circularity": 4 * np.pi * area / perimeter ** 2,
        "solidity": area / hull_mask.sum(),  # pixel-count solidity, like skimage regionprops
        "aspect_ratio": semi_minor / semi_major,
        "eccentricity": np.sqrt(1 - (semi_minor / semi_major) ** 2),
        "invagination_pct": invag.sum() / ellipse.sum() * 100,
        "max_invagination_depth_rel": depth / semi_minor * 100,
    }


# ----------------------------------------------------------------------------
# Step 5 - Lamin B1 fold features
# ----------------------------------------------------------------------------
def extract_fold_features(img_bgr, nucleus_mask, return_mask=False):
    """Bright Lamin B1 folds inside the nucleus: white top-hat AND Meijering ridge seeds,
    grown by a conditional dilation inside the interior, then measured per component."""
    red = img_bgr[:, :, 2].astype(np.float64) / 255.0
    interior = ndimage.binary_erosion(nucleus_mask.astype(bool), structure=skmorph.disk(6))
    empty = {k: 0.0 for k in FOLD_FEATURES}
    if interior.sum() < 10:
        return (empty, np.zeros_like(interior)) if return_mask else empty

    wth = skmorph.white_tophat(red, skmorph.disk(10))
    ridge = skfilters.meijering(red, sigmas=[1.0, 1.5, 2.0, 2.5], black_ridges=False)
    w_in, r_in = wth[interior], ridge[interior]
    seeds = ((wth > w_in.mean() + 1.5 * w_in.std()) &
             (ridge > r_in.mean() + 1.5 * r_in.std()) & interior)
    folds = ndimage.binary_dilation(seeds, structure=skmorph.disk(3)) & interior

    lab = skmeasure.label(folds, connectivity=2)
    lengths = np.array([p.axis_major_length for p in skmeasure.regionprops(lab)])
    feats = {
        "fold_count": float(len(lengths)),
        "small_fold_count": float((lengths < 25).sum()),
        "long_fold_count": float((lengths >= 25).sum()),
        "fold_area_pct": folds.sum() / interior.sum() * 100,
        "mean_fold_length": float(lengths.mean()) if len(lengths) else 0.0,
        "max_fold_length": float(lengths.max()) if len(lengths) else 0.0,
    }
    return (feats, folds) if return_mask else feats


def picture_groups(filenames):
    """Group id per image: picture '<series>.pic <n>', merging pictures that contain a
    near-identical crop (same series, all crop coordinates within DUP_TOL px)."""
    keys, coords = [], []
    for f in filenames:
        m = PIC_RE.search(f)
        keys.append(f"{m.group(1)}_{m.group(2)}" if m else f)
        try:
            coords.append(tuple(int(v) for v in os.path.splitext(f)[0].rsplit(".", 1)[1].split("_")))
        except (IndexError, ValueError):
            coords.append(None)
    parent = {k: k for k in keys}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    merged = []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if (keys[i] != keys[j] and keys[i].split("_")[0] == keys[j].split("_")[0]
                    and coords[i] and coords[j] and len(coords[i]) == len(coords[j])
                    and max(abs(a - b) for a, b in zip(coords[i], coords[j])) <= DUP_TOL):
                merged.append((filenames[i], filenames[j]))
                parent[find(keys[i])] = find(keys[j])
    roots = [find(k) for k in keys]
    ids = {r: n for n, r in enumerate(sorted(set(roots)))}
    return np.array([ids[r] for r in roots]), len(set(keys)), merged


# ----------------------------------------------------------------------------
# Step 3 - orientation/scale normalisation
# ----------------------------------------------------------------------------
def preprocess(img, mask):
    m8 = mask.astype(np.uint8)
    _, (d1, d2), angle = cv2.fitEllipse(largest_contour(mask))
    major_angle = angle if d1 >= d2 else angle + 90.0
    M = cv2.moments(m8, binaryImage=True)
    cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]  # nucleus centroid
    h, w = m8.shape
    pad = int(np.ceil(np.hypot(h, w) / 2))  # pad so rotation never clips
    img_p = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    m_p = cv2.copyMakeBorder(m8, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    R = cv2.getRotationMatrix2D((cx + pad, cy + pad), major_angle, 1.0)
    size = (img_p.shape[1], img_p.shape[0])
    img_r = cv2.warpAffine(img_p, R, size, flags=cv2.INTER_CUBIC, borderValue=0)
    m_r = cv2.warpAffine(m_p, R, size, flags=cv2.INTER_NEAREST, borderValue=0)
    ys, xs = np.nonzero(m_r)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    H, W = m_r.shape
    crop = img_r[max(0, y0 - CROP_PAD):min(H, y1 + CROP_PAD), max(0, x0 - CROP_PAD):min(W, x1 + CROP_PAD)]
    s = TARGET_WIDTH / (x1 - x0)  # nucleus width -> 85% of canvas
    ch, cw = crop.shape[:2]
    nw, nh = max(1, round(cw * s)), max(1, round(ch * s))
    downscaled = False
    if nw > CANVAS or nh > CANVAS:  # very tall nucleus: shrink to fit
        f = min(CANVAS / nw, CANVAS / nh)
        nw, nh, downscaled = min(CANVAS, round(nw * f)), min(CANVAS, round(nh * f)), True
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
    canvas = np.zeros((CANVAS, CANVAS, 3), np.uint8)
    oy, ox = (CANVAS - nh) // 2, (CANVAS - nw) // 2
    canvas[oy:oy + nh, ox:ox + nw] = crop
    return canvas, downscaled


def embed(images):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Loading dinov2_vitl14 on {device}...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").to(device).eval()
    tf = transforms.Compose([transforms.ToTensor(),  # NO resize - already 224x224
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 32):
            x = torch.stack([tf(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in images[i:i + 32]])
            out.append(model(x.to(device)).cpu().numpy())  # CLS token
    return np.concatenate(out).astype(np.float32)


# ----------------------------------------------------------------------------
# Classification
# ----------------------------------------------------------------------------
def classify(name, X, y, groups=None):
    if groups is None:
        cv_name = "5-fold stratified CV"
        splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y)
    else:
        cv_name = "5-fold stratified CV grouped by picture"
        splits = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y, groups)
    prob = np.zeros(len(y))
    accs, aucs = [], []
    for tr, te in splits:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        prob[te] = p
        accs.append(accuracy_score(y[te], p >= 0.5))
        aucs.append(roc_auc_score(y[te], p))
    pred = (prob >= 0.5).astype(int)
    rep = classification_report(y, pred, target_names=list(CLASSES), digits=3, zero_division=0)
    cm = confusion_matrix(y, pred)
    print(f"\n[{name}] {cv_name} (n={len(y)}, {X.shape[1]} features)")
    print(f"  Accuracy: {np.mean(accs):.3f} ± {np.std(accs):.3f}   (pooled out-of-fold {accuracy_score(y, pred):.3f})")
    print(f"  AUC:      {np.mean(aucs):.3f} ± {np.std(aucs):.3f}   (pooled out-of-fold {roc_auc_score(y, prob):.3f})")
    print("  Confusion matrix (rows = true good / invaginated, cols = predicted):")
    print("   ", cm[0], "\n   ", cm[1])
    print("  Classification report (out-of-fold predictions):")
    print("    " + rep.replace("\n", "\n    "))
    rep_dict = classification_report(y, pred, target_names=list(CLASSES), output_dict=True, zero_division=0)
    return {"method": name, "cv": "grouped" if groups is not None else "ungrouped",
            "n_features": X.shape[1],
            "acc_mean": np.mean(accs), "acc_std": np.std(accs),
            "auc_mean": np.mean(aucs), "auc_std": np.std(aucs),
            "acc_pooled": accuracy_score(y, pred), "auc_pooled": roc_auc_score(y, prob),
            "precision_invag": rep_dict["invaginated"]["precision"],
            "recall_invag": rep_dict["invaginated"]["recall"],
            "f1_invag": rep_dict["invaginated"]["f1-score"],
            "recall_good": rep_dict["good"]["recall"], "f1_macro": rep_dict["macro avg"]["f1-score"],
            "report": rep, "prob": prob}


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(PRE_DIR, exist_ok=True)

    print("[Step 1] Images per class")
    items = []
    for cls, lab in CLASSES.items():
        d = os.path.join(ROOT, cls)
        files = sorted(f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in EXTS)
        print(f"  {cls:<12}: {len(files)} images  (label {lab})")
        items += [(cls, lab, os.path.join(d, f)) for f in files]
    print(f"  total       : {len(items)}")

    print("\n[Step 2/3] Segmenting, extracting morphology and preprocessing...")
    rows, pre_imgs, failed, n_down = [], [], [], 0
    for cls, lab, path in items:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        try:
            if img is None:
                raise ValueError("unreadable")
            mask = segment(img)
            feats = morphology(mask)
            feats.update(extract_fold_features(img, mask))
            canvas, down = preprocess(img, mask)
        except Exception as e:  # noqa: BLE001
            failed.append((cls, os.path.basename(path), str(e)))
            continue
        n_down += down
        name = os.path.basename(path)
        os.makedirs(os.path.join(PRE_DIR, cls), exist_ok=True)
        cv2.imwrite(os.path.join(PRE_DIR, cls, os.path.splitext(name)[0] + ".png"), canvas,
                    [cv2.IMWRITE_PNG_COMPRESSION, 3])
        rows.append({"class": cls, "label": lab, "filename": name,
                     "height": img.shape[0], "width": img.shape[1],
                     "mask_fraction": mask.mean(), **feats})
        pre_imgs.append(canvas)
    df = pd.DataFrame(rows)
    print(f"  processed {len(df)} images, failed {len(failed)}, shrunk-to-fit {n_down}")
    for f in failed:
        print(f"    FAILED {f}")
    groups, n_pics, merged = picture_groups(list(df["filename"]))
    df["group"] = groups
    df.to_csv(os.path.join(OUT, "morphology_features.csv"), index=False)
    print("  Feature means by class:")
    print(df.groupby("class")[FEATURES + FOLD_FEATURES].mean().T.round(3).to_string().replace("\n", "\n    "))
    print(f"\n  CV groups: {n_pics} pictures -> {len(set(groups))} groups after merging "
          f"{len(merged)} near-duplicate crop pairs")
    cls_of = dict(zip(df["filename"], df["class"]))
    for a, b in merged:
        flag = "   <-- LABEL CONFLICT" if cls_of[a] != cls_of[b] else ""
        print(f"    {cls_of[a]:<11} {a}  ~  {cls_of[b]:<11} {b}{flag}")

    y = df["label"].to_numpy()
    X_morph, X_fold = df[FEATURES].to_numpy(float), df[FOLD_FEATURES].to_numpy(float)
    res_morph_ungrouped = classify("Morphology (6) [previous, ungrouped]", X_morph, y)
    res_morph = classify("Morphology (6)", X_morph, y, groups)
    res_fold = classify("Fold features only (6)", X_fold, y, groups)
    res_both = classify("Morphology + fold (12)", np.hstack([X_morph, X_fold]), y, groups)

    print("\n[Step 3] DinoV2 embeddings")
    emb = embed(pre_imgs)
    np.savez(os.path.join(OUT, "dinov2_embeddings.npz"), embeddings=emb, labels=y,
             classes=df["class"].to_numpy(str), filenames=df["filename"].to_numpy(str))
    print(f"  embeddings {emb.shape}")
    res_dino = classify("DinoV2 ViT-L/14 CLS", emb, y, groups)

    # ---- Step 4: comparison ----
    results = [res_morph_ungrouped, res_morph, res_fold, res_both, res_dino]
    majority = max(np.mean(y), 1 - np.mean(y))
    print("\n[Step 4] Comparison (logistic regression, good=0 / invaginated=1; all rows except the "
          "first use 5-fold CV grouped by picture)")
    hdr = f"{'Method':<36} | {'Accuracy':<13} | {'AUC':<13} | {'Prec(inv)':<9} | {'Recall(inv)':<11} | {'Recall(good)':<12} | F1 macro"
    print(hdr + "\n" + "-" * len(hdr))
    for r in results:
        print(f"{r['method']:<36} | {r['acc_mean']:.3f} ± {r['acc_std']:.3f} | {r['auc_mean']:.3f} ± {r['auc_std']:.3f} | "
              f"{r['precision_invag']:<9.3f} | {r['recall_invag']:<11.3f} | {r['recall_good']:<12.3f} | {r['f1_macro']:.3f}")
    print(f"Majority-class baseline accuracy: {majority:.3f}")

    summary = pd.DataFrame([{k: v for k, v in r.items() if k not in ("report", "prob")} for r in results])
    summary.to_csv(os.path.join(OUT, "comparison.csv"), index=False)
    pd.DataFrame({"filename": df["filename"], "class": df["class"], "label": y,
                  "group": groups, "prob_invag_morphology": res_morph["prob"],
                  "prob_invag_fold": res_fold["prob"], "prob_invag_morph_fold": res_both["prob"],
                  "prob_invag_dinov2": res_dino["prob"]}
                 ).to_csv(os.path.join(OUT, "oof_predictions.csv"), index=False)
    with open(os.path.join(OUT, "classification_reports.txt"), "w") as fh:
        for r in results:
            fh.write(f"== {r['method']} ({r['cv']} CV) ==\nAccuracy {r['acc_mean']:.3f} ± {r['acc_std']:.3f}, "
                     f"AUC {r['auc_mean']:.3f} ± {r['auc_std']:.3f}\n{r['report']}\n")

    # ROC plot
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for r, c in zip(results[1:], ["#257de0", "#00b894", "#f2a600", "#f47230"]):
        fpr, tpr, _ = roc_curve(y, r["prob"])
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{r['method']} (AUC {r['auc_pooled']:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (invaginated)")
    ax.set_title("Good vs invaginated — out-of-fold ROC (grouped CV)", loc="left")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "roc_comparison.png"), dpi=150)
    plt.close(fig)

    # QC: segmentation + preprocessed images, 6 per class
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(4, 6, figsize=(15, 10.5))
    for ci, cls in enumerate(CLASSES):
        idx = rng.choice(np.where(df["class"] == cls)[0], size=6, replace=False)
        for k, i in enumerate(idx):
            path = os.path.join(ROOT, cls, df["filename"][i])
            img = cv2.imread(path)
            m = segment(img).astype(np.uint8)
            vis = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cs, -1, (255, 255, 0), 1)
            axes[ci * 2, k].imshow(vis)
            axes[ci * 2, k].set_title(f"{cls} | inv {df['invagination_pct'][i]:.1f}%", fontsize=8)
            axes[ci * 2 + 1, k].imshow(cv2.cvtColor(pre_imgs[i], cv2.COLOR_BGR2RGB))
            axes[ci * 2 + 1, k].set_title("preprocessed 224×224", fontsize=8)
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle("QC: Otsu mask (yellow) and rotated/scaled DinoV2 input — top: good, bottom: invaginated")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "qc_segmentation.png"), dpi=100)
    plt.close(fig)
    # QC: detected folds overlaid in red, 3 good + 3 invaginated (fixed seed)
    rng = np.random.default_rng(SEED + 1)
    fig, axes = plt.subplots(2, 6, figsize=(16, 6.2))
    for ci, cls in enumerate(CLASSES):
        idx = rng.choice(np.where(df["class"] == cls)[0], size=3, replace=False)
        for k, i in enumerate(idx):
            img = cv2.imread(os.path.join(ROOT, cls, df["filename"][i]))
            mask = segment(img)
            _, folds = extract_fold_features(img, mask, return_mask=True)
            interior = ndimage.binary_erosion(mask, structure=skmorph.disk(6)).astype(np.uint8)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            ov = rgb.copy()
            ov[folds] = [255, 0, 0]
            ov = cv2.addWeighted(rgb, 0.35, ov, 0.65, 0)
            cs, _ = cv2.findContours(interior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ov, cs, -1, (255, 255, 0), 1)
            a0, a1 = axes[0, ci * 3 + k], axes[1, ci * 3 + k]
            a0.imshow(rgb)
            a0.set_title(f"{cls}\n{df['filename'][i][:30]}", fontsize=7)
            a1.imshow(ov)
            r = df.iloc[i]
            a1.set_title(f"folds {int(r.fold_count)} (long {int(r.long_fold_count)}), "
                         f"area {r.fold_area_pct:.1f}%\nmax len {r.max_fold_length:.0f} px", fontsize=8)
    for a in axes.ravel():
        a.axis("off")
    fig.suptitle("Lamin B1 fold detection — top: original, bottom: folds (red) inside interior ROI (yellow)"
                 " — left 3: good, right 3: invaginated", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "qc_folds.png"), dpi=120)
    plt.close(fig)

    print(f"\nSaved results to {OUT}/ (comparison.csv, morphology_features.csv, oof_predictions.csv,\n"
          f"  classification_reports.txt, dinov2_embeddings.npz, roc_comparison.png, qc_segmentation.png,\n"
          f"  qc_folds.png, preprocessed_224/)")


if __name__ == "__main__":
    main()
