#!/usr/bin/env python
"""Search for the largest fixed ellipse whose crop still hides nucleus shape.

For each ellipse size, crop the preprocessed (rotated, centred) nuclei with the
fixed ellipse, segment the crop with the nucleus pipeline, and compare to the
known ellipse via Dice. A random sample of up to 200 images per batch (seed=42)
is used, the same sample for every size.

Usage:  python ellipse_size_search.py          # original size ladder (similar aspect ratios)
        python ellipse_size_search.py --flat   # flat ellipses only (wider than tall)
"""
import argparse
import os
import re

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.transforms
import numpy as np
import pandas as pd

# Same segmentation pipeline as the earlier ellipse sanity checks
from ellipse_sanity_check import segment

HOME = os.path.expanduser("~")
IN_ROOT = os.path.join(HOME, "Downloads/preprocessed")
OUT_DIR = os.path.join(HOME, "Downloads/results_ellipse_size_search")
OUTPUTS = {  # mode -> (csv, png)
    "default": (os.path.join(OUT_DIR, "size_search_results.csv"), os.path.join(OUT_DIR, "dice_vs_size.png")),
    "flat": (os.path.join(OUT_DIR, "size_search_flat_results.csv"),
             os.path.join(OUT_DIR, "dice_vs_size_flat.png")),
}

BATCHES = range(1, 7)
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
NAME_RE = re.compile(r"^B(\d+)_([^_]+)_(WT|HomMut|Het)_")
CANVAS = 224
CENTER = (112, 112)
N_PER_BATCH = 200
SEED = 42
FAIL_LIMIT = 2.0  # % of images with Dice < 0.99

SIZES = [
    (30, 20), (35, 23), (40, 27), (45, 30),
    (50, 33), (55, 37), (60, 40), (65, 43),
    (70, 47), (75, 50), (80, 53), (90, 60),
]
FLAT_SIZES = [
    (50, 20), (55, 20), (60, 20), (65, 20),
    (50, 25), (55, 25), (60, 25), (65, 25),
    (50, 30), (55, 30), (60, 30),
    (45, 20), (45, 25),
]

# Plot colours: reference categorical palette, slots 1-6 in fixed order (one per batch)
BATCH_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"


def known_mask(a, b):
    m = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    cv2.ellipse(m, CENTER, (a, b), 0, 0, 360, 255, -1)
    return m == 255


def ideal_silhouette(known):
    """What the segmentation returns for a perfectly uniform ellipse. For some sizes the
    3 px opening trims a few one-pixel tips off the rasterised ellipse, so this - not the
    drawn mask - is the 'no shape information' reference for exact matching."""
    c = np.zeros((CANVAS, CANVAS, 3), np.uint8)
    c[known] = 200
    return segment(c)


def dice(known, pred):
    inter = (known & pred).sum()
    denom = known.sum() + pred.sum()
    return 2.0 * inter / denom if denom > 0 else 0.0


def load_sample():
    rng = np.random.default_rng(SEED)
    images = []
    for b in BATCHES:
        d = os.path.join(IN_ROOT, f"batch{b}")
        if not os.path.isdir(d):
            print(f"WARNING: {d} not found - skipping batch {b}")
            continue
        files = sorted(f for f in os.listdir(d)
                       if os.path.splitext(f)[1].lower() in EXTS and NAME_RE.match(f))
        k = min(N_PER_BATCH, len(files))
        chosen = sorted(rng.choice(len(files), size=k, replace=False))
        for i in chosen:
            img = cv2.imread(os.path.join(d, files[i]), cv2.IMREAD_COLOR)
            if img is None or img.shape[:2] != (CANVAS, CANVAS):
                print(f"  WARNING: cannot read {files[i]} or wrong size - skipping")
                continue
            images.append((b, files[i], img))
        note = "" if k == N_PER_BATCH else f" (batch has only {len(files)} images - using all)"
        print(f"  batch {b}: sampled {k} of {len(files)}{note}")
    return images


def summarise(s, extra):
    return {**extra, "n": len(s), "dice_mean": s["dice"].mean(),
            "pct_dice_lt_0.99": 100 * (s["dice"] < 0.99).mean(),
            "pct_dice_lt_0.95": 100 * (s["dice"] < 0.95).mean(),
            "pct_differs_from_ideal": 100 * (s["n_diff"] > 0).mean()}


def plot_flat(res, overall, png_path):
    """Flat set: shapes differ, so areas tie/interleave. Overall % is drawn as one line per
    ellipse height (width grows along each line); batches are unconnected dots."""
    fig, ax = plt.subplots(figsize=(13, 6.5))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(INK_2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

    for b, col in zip(BATCHES, BATCH_COLORS):
        s = res[res["batch"] == str(b)]
        if len(s):
            ax.scatter(s["area_px"], s["pct_dice_lt_0.99"], s=22, color=col, alpha=0.75, lw=0,
                       label=f"Batch {b} (n={int(s['n'].iloc[0])})", zorder=2)

    heights = sorted(overall["height"].unique())
    styles = ["-", "--", ":"]
    markers = ["o", "s", "^"]
    for k, h in enumerate(heights):
        s = overall[overall["height"] == h].sort_values("width")
        ls, mk = styles[k % len(styles)], markers[k % len(markers)]
        ax.plot(s["area_px"], s["pct_dice_lt_0.99"], color=INK, lw=2.4, ls=ls, marker=mk, ms=7,
                label=f"Overall, height {h} px (n={int(s['n'].iloc[0])})", zorder=5)
        # direct labels: widths below the 40/60 px lines, above the 50 px line
        dy = 10 if k == 1 else -16
        for _, r in s.iterrows():
            ax.annotate(f"{r['width']}×{r['height']}", xy=(r["area_px"], r["pct_dice_lt_0.99"]),
                        xytext=(0, dy), textcoords="offset points", ha="center", fontsize=8, color=INK)

    ax.axhline(FAIL_LIMIT, color=INK_2, lw=1, ls=":", zorder=1)
    ax.text(0.5, FAIL_LIMIT, f"{FAIL_LIMIT:.0f}% limit", color=INK_2, va="bottom", ha="center",
            fontsize=9, transform=matplotlib.transforms.blended_transform_factory(ax.transAxes, ax.transData))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.tick_params(colors=INK_2)
    ax.set_xlabel("Ellipse area (π × semi-major × semi-minor, px)   —   point labels: width×height (px)",
                  color=INK)
    ax.set_ylabel("% of images with Dice < 0.99", color=INK)
    ax.set_ylim(bottom=0)
    ax.set_title(f"Fixed-ellipse leak vs ellipse size - flat ellipses (sample of up to {N_PER_BATCH} "
                 f"images per batch, seed={SEED})", color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flat", action="store_true", help="test flat ellipses (wider than tall) only")
    flat = ap.parse_args().flat
    sizes = FLAT_SIZES if flat else SIZES
    CSV_PATH, PNG_PATH = OUTPUTS["flat" if flat else "default"]
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Size set: {'flat (wider than tall)' if flat else 'default'} - {len(sizes)} sizes")
    print(f"Sampling up to {N_PER_BATCH} images per batch (seed={SEED}) from {IN_ROOT}")
    images = load_sample()
    print(f"Total sample: {len(images)} images")

    per_image = []
    for k_size, (a, bax) in enumerate(sizes, 1):
        known = known_mask(a, bax)
        ideal = ideal_silhouette(known)
        print(f"\n[{k_size}/{len(sizes)}] Ellipse {a}x{bax} (semi-axes) = {2 * a}x{2 * bax} px")
        for b in BATCHES:
            batch_imgs = [x for x in images if x[0] == b]
            for _, f, img in batch_imgs:
                canvas = np.zeros_like(img)
                canvas[known] = img[known]
                pred = segment(canvas)
                per_image.append({"semi_major": a, "semi_minor": bax, "batch": b, "filename": f,
                                  "dice": dice(known, pred), "n_diff": int((ideal ^ pred).sum())})
            print(f"  -> batch {b}: {len(batch_imgs)} images")
    pi = pd.DataFrame(per_image)

    rows = []
    for (a, bax), g in pi.groupby(["semi_major", "semi_minor"], sort=False):
        base = {"semi_major": a, "semi_minor": bax, "width": 2 * a, "height": 2 * bax,
                "area_px": np.pi * a * bax}
        rows.append(summarise(g, {**base, "batch": "all"}))
        for b, gb in g.groupby("batch"):
            rows.append(summarise(gb, {**base, "batch": str(b)}))
    res = pd.DataFrame(rows).sort_values(["area_px", "semi_minor"], kind="stable").reset_index(drop=True)
    res.to_csv(CSV_PATH, index=False)

    overall = res[res["batch"] == "all"].reset_index(drop=True)
    print(f"\n{'semi_major':<10} | {'semi_minor':<10} | {'width×height':<12} | {'area(px²)':<9} | {'Dice mean':<9} | "
          f"{'% Dice<0.99':<11} | {'% Dice<0.95':<11} | % differs from ideal")
    for _, r in overall.iterrows():
        print(f"{r['semi_major']:<10} | {r['semi_minor']:<10} | {f'{r.width}×{r.height}':<12} | "
              f"{round(r['area_px']):<9,} | "
              f"{r['dice_mean']:<9.3f} | {r['pct_dice_lt_0.99']:<11.1f} | {r['pct_dice_lt_0.95']:<11.1f} | "
              f"{r['pct_differs_from_ideal']:.1f}")

    over = overall[overall["pct_dice_lt_0.99"] > FAIL_LIMIT]
    first_over = over.iloc[0] if len(over) else None
    ok = overall[overall["pct_dice_lt_0.99"] <= FAIL_LIMIT]  # any size under the limit, largest area wins
    if first_over is not None:
        print(f"\nFailures (Dice<0.99) first exceed {FAIL_LIMIT}% at "
              f"{first_over['semi_major']}x{first_over['semi_minor']} "
              f"({first_over['width']}×{first_over['height']} px): {first_over['pct_dice_lt_0.99']:.1f}%")
    else:
        print(f"\nFailures never exceed {FAIL_LIMIT}% for the tested sizes")
    if len(ok):
        best = ok.iloc[-1]
        print(f"Largest size with <= {FAIL_LIMIT}% failures: {best['semi_major']}x{best['semi_minor']} "
              f"({best['width']}×{best['height']} px, {best['pct_dice_lt_0.99']:.1f}% failures)")

    if flat:
        plot_flat(res, overall, PNG_PATH)
        print(f"\nSaved plot to {PNG_PATH}")
        print(f"Saved results to {CSV_PATH}")
        return

    # ---- Plot ----
    fig, ax = plt.subplots(figsize=(13, 6.5))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(INK_2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for b, col in zip(BATCHES, BATCH_COLORS):
        s = res[res["batch"] == str(b)]
        if len(s):
            ax.plot(s["area_px"], s["pct_dice_lt_0.99"], color=col, lw=1.5, marker="o", ms=4,
                    label=f"Batch {b} (n={int(s['n'].iloc[0])})")
    ax.plot(overall["area_px"], overall["pct_dice_lt_0.99"], color=INK, lw=2.8, marker="o", ms=6,
            label=f"Overall (n={int(overall['n'].iloc[0])})", zorder=5)
    ax.axhline(FAIL_LIMIT, color=INK_2, lw=1, ls=":", zorder=1)
    ax.text(overall["area_px"].iloc[-1], FAIL_LIMIT, f"{FAIL_LIMIT:.0f}% limit", color=INK_2,
            va="bottom", ha="right", fontsize=9)
    if first_over is not None:
        x = first_over["area_px"]
        ax.axvline(x, color=INK, lw=1.2, ls="--", zorder=1)
        ax.annotate(f"first > {FAIL_LIMIT:.0f}%: {first_over['width']}×{first_over['height']} px\n"
                    f"overall {first_over['pct_dice_lt_0.99']:.1f}%",
                    xy=(x, ax.get_ylim()[1] * 0.92), xytext=(8, 0), textcoords="offset points",
                    ha="left", va="top", fontsize=9, color=INK)
    ax.set_xticks(overall["area_px"])
    ax.set_xticklabels([f"{int(round(r.area_px)):,}\n{r.width}×{r.height}" for r in overall.itertuples()],
                       fontsize=7.5, color=INK_2)
    ax.set_xlabel("Ellipse area (π × semi-major × semi-minor, px)   —   tick labels: area / width×height",
                  color=INK)
    ax.tick_params(axis="y", colors=INK_2)
    ax.set_ylabel("% of images with Dice < 0.99", color=INK)
    ax.set_ylim(bottom=0)
    ax.set_title(f"Fixed-ellipse leak vs ellipse size (sample of up to {N_PER_BATCH} images per batch, "
                 f"seed={SEED})", color=INK, fontsize=12, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(PNG_PATH, dpi=150)
    plt.close(fig)

    print(f"\nSaved plot to {PNG_PATH}")
    print(f"Saved results to {CSV_PATH}")


if __name__ == "__main__":
    main()
