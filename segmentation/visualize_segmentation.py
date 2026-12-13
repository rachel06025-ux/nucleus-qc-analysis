#!/usr/bin/env python
"""Save segmentation overlays (contour + fitted ellipse) for all good images in
batches 1-6, plus a 5x10 mosaic of 50 random overlays per batch.

Segmentation reproduces ~/morphology_all_batches.py exactly, using only
OpenCV + numpy: red channel, no blur, Otsu x1 (skimage-style, 256 bins on the
float image), opening with skimage disk(3) footprint, no closing, hole fill,
largest connected component.
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np

DL = Path.home() / "Downloads"
OUT = DL / "segmentation_vis"
BATCHES = [1, 2, 3, 4, 5, 6]
NAME_RE = re.compile(r"^[^_]+_(?P<sample>[^_]+)_(?P<label>WT|HomMut|Het)_")
GENO_BGR = {"WT": (255, 0, 0), "HomMut": (0, 0, 255), "Het": (0, 160, 0)}

OTSU_FACTOR = 1.0
OPENING_RADIUS = 3
MOSAIC_N, MOSAIC_COLS, MOSAIC_ROWS = 50, 5, 10
CELL, TITLE_H = 150, 20
SEED = 42


def disk(r):
    """Same footprint as skimage.morphology.disk(r) (7x7 for r=3)."""
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return (x * x + y * y <= r * r).astype(np.uint8)


KERNEL = disk(OPENING_RADIUS)


def otsu(img, nbins=256):
    """skimage.filters.threshold_otsu for a float image."""
    hist, edges = np.histogram(img.ravel(), bins=nbins, range=(img.min(), img.max()))
    centers = (edges[:-1] + edges[1:]) / 2.0
    hist = hist.astype(float)
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    m1 = np.cumsum(hist * centers) / w1
    m2 = (np.cumsum((hist * centers)[::-1]) / hist[::-1].cumsum())[::-1]
    var = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return centers[np.argmax(var)]


def segment(img_bgr):
    red = img_bgr[:, :, 2].astype(float)
    if red.max() == red.min():
        raise ValueError("flat red channel")
    binary = (red > otsu(red) * OTSU_FACTOR).astype(np.uint8)
    # opening; constant border values match scipy's (erosion: 1, dilation: 0)
    binary = cv2.erode(binary, KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=1)
    binary = cv2.dilate(binary, KERNEL, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    # largest component (8-connectivity), then fill its holes
    n, lab, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        raise ValueError("empty mask")
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    comp = (lab == largest).astype(np.uint8)
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    mask = np.zeros_like(comp)
    cv2.drawContours(mask, [cnt], -1, 1, thickness=cv2.FILLED)
    return mask.astype(bool), cnt


def overlay(img, name):
    vis = img.copy()
    try:
        _, cnt = segment(img)
    except Exception as e:
        print(f"WARNING: segmentation failed for {name}: {e}", file=sys.stderr)
        cnt = None
    if cnt is not None:
        cv2.drawContours(vis, [cnt], -1, (0, 255, 0), 2)
        try:
            hull = cv2.convexHull(cnt)
            if len(hull) < 5:
                raise ValueError("hull too small")
            cv2.ellipse(vis, cv2.fitEllipse(hull), (0, 255, 255), 1)
        except Exception:
            pass  # contour only
    cv2.putText(vis, name, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                (255, 255, 255), 1, cv2.LINE_AA)
    return vis, cnt is not None


def thumb(img):
    h, w = img.shape[:2]
    s = CELL / max(h, w)
    small = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))),
                       interpolation=cv2.INTER_AREA)
    cell = np.zeros((CELL, CELL, 3), np.uint8)
    y0, x0 = (CELL - small.shape[0]) // 2, (CELL - small.shape[1]) // 2
    cell[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return cell


def make_mosaic(items, n, path):
    rng = np.random.default_rng(SEED)
    k = min(MOSAIC_N, len(items))
    pick = [items[i] for i in sorted(rng.choice(len(items), k, replace=False))]
    header = 40
    W = MOSAIC_COLS * CELL
    H = header + MOSAIC_ROWS * (CELL + TITLE_H)
    canvas = np.full((H, W, 3), 255, np.uint8)
    cv2.putText(canvas, f"Batch {n}: {k} random overlays (seed {SEED})", (8, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    for i, (label, vis_path) in enumerate(pick):
        r, c = divmod(i, MOSAIC_COLS)
        x, y = c * CELL, header + r * (CELL + TITLE_H)
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(canvas, label, (x + (CELL - tw) // 2, y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, GENO_BGR[label], 1, cv2.LINE_AA)
        canvas[y + TITLE_H:y + TITLE_H + CELL, x:x + CELL] = thumb(cv2.imread(str(vis_path)))
    cv2.imwrite(str(path), canvas)
    print(f"Saved {path}")


def process_batch(n):
    in_dir = DL / f"batch{n}/qc_results_v6/good"
    files = sorted(in_dir.glob("*.jpg"))
    if not files:
        print(f"WARNING: no images in {in_dir}, skipping batch {n}", file=sys.stderr)
        return
    out_dir = OUT / f"batch{n}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n### Batch {n}: {len(files)} images")
    items, failed = [], 0
    for i, f in enumerate(files, 1):
        img = cv2.imread(str(f))
        if img is None:
            print(f"WARNING: could not read {f.name}", file=sys.stderr)
            failed += 1
            continue
        vis, ok = overlay(img, f.name)
        failed += not ok
        dst = out_dir / f.name
        cv2.imwrite(str(dst), vis)
        m = NAME_RE.match(f.name)
        if m:
            items.append((m["label"], dst))
        if i % 100 == 0:
            print(f"  batch {n}: {i}/{len(files)}")
    print(f"Batch {n}: {len(files) - failed} overlays with contour, {failed} failed")
    if items:
        make_mosaic(items, n, OUT / f"mosaic_b{n}.png")


def main():
    for n in BATCHES:
        process_batch(n)


if __name__ == "__main__":
    main()
