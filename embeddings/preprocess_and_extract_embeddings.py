#!/usr/bin/env python
"""Orientation-normalised nucleus preprocessing + DinoV2 re-embedding (no resize).

Step 1: per good image -> segment nucleus (red channel, Otsu x1, opening r=3,
        hole fill, largest component; same as morphology_all_batches.py but
        implemented with cv2/numpy) -> rotate so the ellipse major axis is
        horizontal -> crop to bbox + 5px -> scale major axis to 190px ->
        centre on a 224x224 black canvas -> save JPG (q=95).
Step 2: DinoV2 ViT-L/14 CLS embeddings of the 224x224 images, no Resize.
Step 3: per-batch logistic regression (WT vs HomMut, 5-fold CV), old vs new.
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from torchvision import transforms

DL = Path.home() / "Downloads"
OUT_IMG_ROOT = DL / "preprocessed"
OUT_NPZ = DL / "embeddings_preprocessed.npz"
OLD_RESULTS_CSV = DL / "results_logistic_per_batch" / "logistic_per_batch_results.csv"
BATCHES = [1, 2, 3, 4, 5, 6]
# batches 2 and 3 store their v6 QC output under non-standard folder names
GOOD_DIR_CANDIDATES = ["qc_results_v6", "qc_results_v6_batch{n}", "qc_results_v6_{n}"]
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
NAME_RE = re.compile(r"^B(\d+)_([^_]+)_(WT|HomMut|Het)_")

CANVAS = 224
TARGET_MAJOR = round(0.85 * CANVAS)  # 190 px
CROP_PAD = 5
OTSU_FACTOR = 1.0
OPENING_RADIUS = 3
JPG_QUALITY = 95
EMB_BATCH = 64

OLD_ACC_FALLBACK = {1: 0.889, 2: 0.831, 3: 0.821, 4: 0.898, 5: 0.864, 6: 0.815}


# ----------------------------------------------------------------------------
# Segmentation (cv2/numpy port of morphology_all_batches.segment)
# ----------------------------------------------------------------------------
def disk(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.uint8)


DISK = disk(OPENING_RADIUS)


def otsu_threshold(img_u8):
    """Otsu threshold on integer intensities (matches skimage for uint8 input)."""
    hist = np.bincount(img_u8.ravel(), minlength=256).astype(float)
    levels = np.arange(256, dtype=float)
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    m1 = np.cumsum(hist * levels) / np.maximum(w1, 1e-12)
    m2 = (np.cumsum((hist * levels)[::-1]) / np.maximum(w2[::-1], 1e-12))[::-1]
    var = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return levels[:-1][np.argmax(var)]


def fill_holes(mask_u8):
    """Fill background regions not 4-connected to the image border."""
    h, w = mask_u8.shape
    padded = np.zeros((h + 2, w + 2), np.uint8)
    padded[1:-1, 1:-1] = mask_u8
    flood = padded.copy()
    ff_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(flood, ff_mask, (0, 0), 1, flags=4)
    holes = flood[1:-1, 1:-1] == 0
    return (mask_u8.astype(bool) | holes).astype(np.uint8)


def segment(img_bgr):
    red = img_bgr[:, :, 2]
    if red.max() == red.min():
        raise ValueError("flat red channel")
    binary = (red > otsu_threshold(red) * OTSU_FACTOR).astype(np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, DISK)
    binary = fill_holes(binary)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        raise ValueError("empty mask")
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (lab == largest).astype(np.uint8)


# ----------------------------------------------------------------------------
# Preprocessing
# ----------------------------------------------------------------------------
def fit_to_canvas(img):
    """Scale down (bicubic) if needed so img fits in CANVAS x CANVAS."""
    h, w = img.shape[:2]
    if h <= CANVAS and w <= CANVAS:
        return img, False
    s = min(CANVAS / w, CANVAS / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    return cv2.resize(img, (min(nw, CANVAS), min(nh, CANVAS)), interpolation=cv2.INTER_CUBIC), True


def preprocess(img):
    """Return (224x224x3 BGR uint8, downscaled_to_fit flag). Raises on failure."""
    mask = segment(img)

    # 1b. orientation from ellipse fit on the nucleus contour
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 5:
        raise ValueError("contour too small for ellipse fit")
    _, (d1, d2), angle = cv2.fitEllipse(cnt)
    if min(d1, d2) <= 0:
        raise ValueError("degenerate ellipse")
    # fitEllipse's angle is the rotation of the d1 axis; the major axis is d2 if d2 > d1
    major_angle = angle if d1 >= d2 else angle + 90.0

    M = cv2.moments(mask, binaryImage=True)
    if M["m00"] == 0:
        raise ValueError("empty mask")
    cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]

    # Pad with black first so the rotation never clips the nucleus.
    h, w = mask.shape
    pad = int(np.ceil(np.hypot(h, w) / 2))
    img_p = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    mask_p = cv2.copyMakeBorder(mask, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    center = (cx + pad, cy + pad)
    # fitEllipse angle (y-down, clockwise) vs getRotationMatrix2D (counter-clockwise):
    # rotating by major_angle brings the major axis to horizontal (verified empirically).
    R = cv2.getRotationMatrix2D(center, major_angle, 1.0)
    size = (img_p.shape[1], img_p.shape[0])
    img_r = cv2.warpAffine(img_p, R, size, flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask_r = cv2.warpAffine(mask_p, R, size, flags=cv2.INTER_NEAREST,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 1c. crop to rotated-mask bbox + 5px
    ys, xs = np.nonzero(mask_r)
    if len(xs) == 0:
        raise ValueError("mask vanished after rotation")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bbox_w = x1 - x0
    H, W = mask_r.shape
    x0p, y0p = max(0, x0 - CROP_PAD), max(0, y0 - CROP_PAD)
    x1p, y1p = min(W, x1 + CROP_PAD), min(H, y1 + CROP_PAD)
    img_c = img_r[y0p:y1p, x0p:x1p]

    # 1d. scale so the major axis (bbox width) = 190px
    s = TARGET_MAJOR / bbox_w
    ch, cw = img_c.shape[:2]
    nw, nh = max(1, int(round(cw * s))), max(1, int(round(ch * s)))
    img_s = cv2.resize(img_c, (nw, nh), interpolation=cv2.INTER_CUBIC)

    # 1e. centre on black canvas (scale down to fit if needed)
    img_s, downscaled = fit_to_canvas(img_s)
    canvas = np.zeros((CANVAS, CANVAS, 3), np.uint8)
    sh, sw = img_s.shape[:2]
    oy, ox = (CANVAS - sh) // 2, (CANVAS - sw) // 2
    canvas[oy:oy + sh, ox:ox + sw] = img_s
    return canvas, downscaled


def find_good_dir(n):
    for pat in GOOD_DIR_CANDIDATES:
        d = DL / f"batch{n}" / pat.format(n=n) / "good"
        if d.is_dir():
            return d
    return None


def step1():
    items = []  # (out_path, label, sample_id, batch, filename)
    total_fail = 0
    for n in BATCHES:
        good = find_good_dir(n)
        if good is None:
            print(f"WARNING: batch {n}: no qc_results_v6 good folder found - skipping")
            continue
        files = sorted(p for p in good.iterdir() if p.suffix.lower() in EXTS)
        out_dir = OUT_IMG_ROOT / f"batch{n}"
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n[Step 1] Batch {n}: {len(files)} images from {good}")
        n_ok = n_fail = n_down = n_skip = 0
        for i, p in enumerate(files, 1):
            m = NAME_RE.match(p.name)
            if not m:
                print(f"  WARNING: cannot parse label from {p.name} - skipping")
                n_skip += 1
                continue
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                print(f"  WARNING: cannot read {p.name} - skipping")
                n_skip += 1
                continue
            try:
                out, down = preprocess(img)
                n_ok += 1
                n_down += down
            except Exception as e:
                print(f"  WARNING: segmentation failed for {p.name} ({e}) - "
                      f"using original resized to {CANVAS}x{CANVAS}")
                out = cv2.resize(img, (CANVAS, CANVAS), interpolation=cv2.INTER_CUBIC)
                n_fail += 1
            out_path = out_dir / (p.stem + ".jpg")
            cv2.imwrite(str(out_path), out, [cv2.IMWRITE_JPEG_QUALITY, JPG_QUALITY])
            items.append((out_path, m.group(3), m.group(2), n, out_path.name))
            if i % 100 == 0 or i == len(files):
                print(f"  {i}/{len(files)} preprocessed")
        total_fail += n_fail
        print(f"  Batch {n} done: ok={n_ok}, fallback={n_fail}, "
              f"downscaled-to-fit={n_down}, skipped={n_skip}")
    print(f"\n[Step 1] Total preprocessed: {len(items)} (fallbacks: {total_fail})")
    return items


# ----------------------------------------------------------------------------
# Step 2: embeddings
# ----------------------------------------------------------------------------
def step2(items):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("WARNING: CUDA not available, running on CPU")
    print(f"\n[Step 2] Loading dinov2_vitl14 on {device}...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").to(device).eval()
    # NO Resize transform - image is already 224x224
    preprocess_t = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    embs, labels, sids, batches, names = [], [], [], [], []
    done = 0
    next_report = 100
    cur_batch = None
    with torch.no_grad():
        for start in range(0, len(items), EMB_BATCH):
            chunk = items[start:start + EMB_BATCH]
            tensors = []
            for path, lab, sid, b, name in chunk:
                if b != cur_batch:
                    cur_batch = b
                    print(f"  -> batch {b}")
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                assert img.shape[:2] == (CANVAS, CANVAS), f"{path} is {img.shape}"
                tensors.append(preprocess_t(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
                labels.append(lab); sids.append(sid); batches.append(b); names.append(name)
            x = torch.stack(tensors).to(device)
            embs.append(model(x).cpu().numpy())  # CLS token
            done += len(chunk)
            while done >= next_report:
                print(f"  {next_report}/{len(items)} images embedded")
                next_report += 100
    print(f"  {done}/{len(items)} images embedded")

    embs = np.concatenate(embs).astype(np.float32)
    np.savez(OUT_NPZ, embeddings=embs, labels=np.array(labels),
             sample_ids=np.array(sids), batches=np.array(batches, dtype=np.int64),
             filenames=np.array(names))
    print(f"Saved embeddings {embs.shape} to {OUT_NPZ}")
    return embs, np.array(labels), np.array(batches)


# ----------------------------------------------------------------------------
# Step 3: comparison
# ----------------------------------------------------------------------------
def load_old_acc():
    try:
        df = pd.read_csv(OLD_RESULTS_CSV, encoding="utf-8-sig")
        return dict(zip(df["Batch"].astype(int), df["Accuracy_mean"].astype(float)))
    except Exception as e:
        print(f"WARNING: could not read {OLD_RESULTS_CSV} ({e}); using hard-coded old values")
        return OLD_ACC_FALLBACK


def step3(X, labels, batches):
    print("\n[Step 3] Logistic regression WT vs HomMut, 5-fold stratified CV per batch")
    old = load_old_acc()
    keep = np.isin(labels, ["WT", "HomMut"])
    X, labels, batches = X[keep], labels[keep], batches[keep]
    y_all = (labels == "HomMut").astype(int)
    rows = []
    for b in BATCHES:
        m = batches == b
        X_b, y = X[m], y_all[m]
        n_wt, n_hom = int((y == 0).sum()), int((y == 1).sum())
        if min(n_wt, n_hom) < 5:
            print(f"  Batch {b}: too few samples (WT={n_wt}, HomMut={n_hom}) - skipping")
            continue
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        accs = []
        for tr, te in skf.split(X_b, y):
            clf = LogisticRegression(max_iter=1000).fit(X_b[tr], y[tr])
            accs.append((clf.predict(X_b[te]) == y[te]).mean())
        new = float(np.mean(accs))
        o = old.get(b, np.nan)
        rows.append({"Batch": b, "n_WT": n_wt, "n_HomMut": n_hom, "Old accuracy": o,
                     "New accuracy": new, "New std": float(np.std(accs, ddof=1)),
                     "Change": new - o})
        print(f"  Batch {b}: n_WT={n_wt}, n_HomMut={n_hom}, acc={new:.3f} ± {np.std(accs, ddof=1):.3f}")

    print(f"\n{'Batch':<5} | {'Old accuracy':<12} | {'New accuracy':<12} | Change")
    print("-" * 46)
    for r in rows:
        print(f"{r['Batch']:<5} | {r['Old accuracy']:<12.3f} | {r['New accuracy']:<12.3f} | {r['Change']:+.3f}")
    if rows:
        df = pd.DataFrame(rows)
        print(f"{'Mean':<5} | {df['Old accuracy'].mean():<12.3f} | "
              f"{df['New accuracy'].mean():<12.3f} | {df['Change'].mean():+.3f}")
        out = DL / "results_logistic_per_batch" / "logistic_per_batch_preprocessed_vs_old.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, encoding="utf-8-sig")
        print(f"\nSaved comparison to {out}")


def main():
    items = step1()
    if not items:
        sys.exit("No images preprocessed.")
    X, labels, batches = step2(items)
    step3(X, labels, batches)


if __name__ == "__main__":
    main()
