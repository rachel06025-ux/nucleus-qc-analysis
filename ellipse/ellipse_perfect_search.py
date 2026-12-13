#!/usr/bin/env python
"""Find the largest fixed ellipse whose crops segment back to (almost) exactly the ellipse.

For every size, each preprocessed nucleus image is cut to the ellipse, saved as a lossless
PNG, read back and segmented with the nucleus pipeline (red channel, no blur, Otsu x1,
3 px opening, hole fill, largest component). The result is compared with the drawn ellipse
(Dice) and with the ideal silhouette (what the pipeline returns for a uniform ellipse).
"""
import os
import re
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# Same segmentation pipeline as the earlier sanity checks
from ellipse_sanity_check import segment

HOME = os.path.expanduser("~")
IN_ROOT = os.path.join(HOME, "Downloads/preprocessed")
CROP_ROOT = os.path.join(HOME, "Downloads/preprocessed_ellipse_perfect")
OUT_DIR = os.path.join(HOME, "Downloads/results_ellipse_perfect")
CSV_PATH = os.path.join(OUT_DIR, "perfect_search_results.csv")
PER_IMAGE_CSV = os.path.join(OUT_DIR, "perfect_search_per_image.csv")
PLOT_PATH = os.path.join(OUT_DIR, "perfect_search.png")

BATCHES = range(1, 7)
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
NAME_RE = re.compile(r"^B\d+_[^_]+_([^_]+)_")
CANVAS = 224
CENTER = (112, 112)
PNG_PARAMS = [cv2.IMWRITE_PNG_COMPRESSION, 0]

PERFECT = 0.9995     # practical "Dice = 1" threshold
NEAR = 0.999
TARGET_PCT = 98.0    # % of images that must reach PERFECT

# (semi_major, semi_minor) in px; the ellipse is 2a wide and 2b tall
SIZES = [
    # very flat
    (60, 10), (55, 10), (50, 10), (45, 10), (40, 10),
    (60, 15), (55, 15), (50, 15), (45, 15), (40, 15),
    (60, 18), (55, 18), (50, 18), (45, 18), (40, 18),
    (60, 20), (55, 20), (50, 20), (45, 20), (40, 20),
    # slightly less flat
    (50, 22), (45, 22), (40, 22),
    (50, 25), (45, 25), (40, 25),
    # circles for comparison
    (20, 20), (25, 25), (30, 30),
]

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e5e5e5", "#c2c2c2"
MINOR_STYLE = {  # semi_minor -> (colour, marker), categorical slots in fixed order
    10: ("#257de0", "o"), 15: ("#f47230", "s"), 18: ("#00b894", "^"),
    20: ("#f2a600", "D"), 22: ("#ee7fac", "v"), 25: ("#008a17", "P"),
}
CIRCLE_STYLE = ("#6a4ce2", "h")


def known_mask(a, b):
    m = np.zeros((CANVAS, CANVAS), dtype=np.uint8)
    cv2.ellipse(m, CENTER, (a, b), 0, 0, 360, 255, -1)
    return m > 0


def ideal_silhouette(known):
    """What the segmentation returns for a perfectly uniform ellipse. For some sizes the
    3 px opening trims a few pixels off the ellipse tips, so Dice = 1 is impossible."""
    c = np.zeros((CANVAS, CANVAS, 3), np.uint8)
    c[known] = 200
    return segment(c)


def dice(known, pred):
    inter = (known & pred).sum()
    denom = known.sum() + pred.sum()
    return 2.0 * inter / denom if denom > 0 else 0.0


def load_images():
    images = []
    for b in BATCHES:
        d = os.path.join(IN_ROOT, f"batch{b}")
        if not os.path.isdir(d):
            print(f"WARNING: {d} not found - skipping batch {b}")
            continue
        n0 = len(images)
        for f in sorted(os.listdir(d)):
            if os.path.splitext(f)[1].lower() not in EXTS:
                continue
            img = cv2.imread(os.path.join(d, f), cv2.IMREAD_COLOR)
            if img is None:
                print(f"  WARNING: cannot read {f}")
                continue
            if img.shape[:2] != (CANVAS, CANVAS):
                print(f"  WARNING: {f} has shape {img.shape[:2]}, expected {CANVAS}x{CANVAS} - skipping")
                continue
            m = NAME_RE.match(f)
            images.append((b, f, m.group(1) if m else "unknown", img))
        print(f"  batch {b}: {len(images) - n0} images")
    return images


def run_size(a, b, images):
    """Crop every image to the ellipse, save as PNG, read it back and segment it."""
    known = known_mask(a, b)
    ideal = ideal_silhouette(known)
    size_dir = os.path.join(CROP_ROOT, f"{2 * a}x{2 * b}")
    records, png_mismatch = [], 0
    for batch in BATCHES:
        os.makedirs(os.path.join(size_dir, f"batch{batch}"), exist_ok=True)
    for batch, f, label, img in images:
        crop = np.zeros_like(img)
        crop[known] = img[known]
        path = os.path.join(size_dir, f"batch{batch}", os.path.splitext(f)[0] + ".png")
        if not cv2.imwrite(path, crop, PNG_PARAMS):
            raise IOError(f"could not write {path}")
        saved = cv2.imread(path, cv2.IMREAD_COLOR)
        png_mismatch += int(not np.array_equal(saved, crop))
        pred = segment(saved)
        records.append({"filename": f, "batch": batch, "label": label,
                        "semi_major": a, "semi_minor": b,
                        "dice_score": dice(known, pred),
                        "identical_to_ideal": bool(np.array_equal(pred, ideal))})
    info = {"mask_pixels": int(known.sum()), "ceiling": dice(known, ideal),
            "tip_px": int(known.sum() - ideal.sum()), "png_mismatch": png_mismatch}
    return records, info


def summarize(df, info):
    rows = []
    for (a, b), g in df.groupby(["semi_major", "semi_minor"], sort=False):
        d = g["dice_score"]
        row = {"semi_major": a, "semi_minor": b, "width": 2 * a, "height": 2 * b,
               "area_px2": np.pi * (a * b), "mask_pixels": info[(a, b)]["mask_pixels"],
               "n_images": len(g),
               "pct_dice_ge_09995": 100 * (d >= PERFECT).mean(),
               "pct_dice_ge_0999": 100 * (d >= NEAR).mean(),
               "dice_mean": d.mean(), "dice_std": d.std(),
               "max_possible_dice": info[(a, b)]["ceiling"],
               "pct_identical_to_ideal": 100 * g["identical_to_ideal"].mean()}
        for bt, gb in g.groupby("batch"):
            row[f"pct_dice_ge_09995_batch{bt}"] = 100 * (gb["dice_score"] >= PERFECT).mean()
        for bt, gb in g.groupby("batch"):
            row[f"pct_identical_batch{bt}"] = 100 * gb["identical_to_ideal"].mean()
        rows.append(row)
    s = pd.DataFrame(rows)
    return s.sort_values(["area_px2", "semi_minor"], ascending=[False, True]).reset_index(drop=True)


def print_table(s):
    hdr = (f"{'semi_major':<10} | {'semi_minor':<10} | {'width×height':<12} | {'area(px²)':<9} | "
           f"{'Dice≥0.9995(%)':<14} | {'Dice≥0.999(%)':<13} | {'Dice mean':<9} | "
           f"{'max possible':<12} | = ideal(%)")
    print("\n" + hdr)
    print("-" * len(hdr))
    for _, r in s.iterrows():
        cap = f"{r.max_possible_dice:.5f}" + ("*" if r.max_possible_dice < PERFECT else "")
        print(f"{int(r.semi_major):<10} | {int(r.semi_minor):<10} | "
              f"{f'{int(r.width)}×{int(r.height)}':<12} | {f'{r.area_px2:,.0f}':<9} | "
              f"{f'{r.pct_dice_ge_09995:.1f}%':<14} | {f'{r.pct_dice_ge_0999:.1f}%':<13} | "
              f"{r.dice_mean:.5f}   | {cap:<12} | {r.pct_identical_to_ideal:.1f}%")
    print("\nmax possible = Dice of a perfectly uniform ellipse after segmentation (the 3 px opening")
    print("trims a few tip pixels for some sizes). * = below 0.9995, so no image can pass.")
    print("= ideal = segmentation is pixel-identical to that uniform-ellipse silhouette (no shape leak).")


def best_sizes(s, col):
    ok = s[s[col] >= TARGET_PCT]
    if ok.empty:
        return None
    return ok[ok["area_px2"] == ok["area_px2"].max()].sort_values(col, ascending=False)


def describe(r, col, batch_prefix):
    n_pass = int(round(r[col] * r.n_images / 100))
    per_batch = " | ".join(f"B{b} {r[f'{batch_prefix}_batch{b}']:.1f}%" for b in BATCHES
                           if f"{batch_prefix}_batch{b}" in r)
    return (f"  semi-axes (a, b) = ({int(r.semi_major)}, {int(r.semi_minor)})  ->  "
            f"{int(r.width)}×{int(r.height)} px ellipse, area {r.area_px2:,.0f} px²\n"
            f"  {r[col]:.1f}% of images ({n_pass:,} / {int(r.n_images):,})\n"
            f"  per batch: {per_batch}")


def plot(s, rec_spec, rec_ideal):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    panels = [("pct_dice_ge_09995", "Dice ≥ 0.9995 vs drawn ellipse", rec_spec),
              ("pct_identical_to_ideal", "Identical to ideal silhouette (no shape leak)", rec_ideal)]
    for ax, (col, title, rec) in zip(axes, panels):
        groups = [(f"b = {b} (height {2 * b} px)", s[(s.semi_minor == b) & (s.semi_major != b)], c, mk)
                  for b, (c, mk) in MINOR_STYLE.items()]
        groups.append(("circles", s[s.semi_major == s.semi_minor], *CIRCLE_STYLE))
        for label, g, color, mk in groups:
            g = g.sort_values("area_px2")
            ax.plot(g.area_px2, g[col], color=color, lw=2, zorder=2)
            impossible = (g.max_possible_dice < PERFECT) & (col == "pct_dice_ge_09995")
            ax.plot(g.area_px2[~impossible], g[col][~impossible], ls="none", marker=mk, ms=7,
                    color=color, mec="white", mew=1.2, zorder=3)
            ax.plot(g.area_px2[impossible], g[col][impossible], ls="none", marker=mk, ms=7,
                    mfc="white", mec=color, mew=1.6, zorder=3)
        ax.axhline(TARGET_PCT, color=INK_2, ls="--", lw=1, zorder=1)
        ax.text(s.area_px2.min(), TARGET_PCT - 1.5, f"{TARGET_PCT:.0f}% target", color=INK_2,
                fontsize=9, va="top")
        if rec is not None:
            r = rec.iloc[0]
            ax.plot(r.area_px2, r[col], ls="none", marker="o", ms=17, mfc="none", mec=INK, mew=1.4,
                    zorder=4)
            ax.annotate(f"largest ≥ {TARGET_PCT:.0f}%:\n{int(r.width)}×{int(r.height)} px",
                        (r.area_px2, r[col]), xytext=(0, -42), textcoords="offset points",
                        ha="center", va="top", fontsize=9, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8))
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("Ellipse area (px², π·a·b)", color=INK)
        ax.set_ylim(-3, 103)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK_2)
    axes[0].set_ylabel("% of images", color=INK)

    handles = [Line2D([], [], color=c, marker=mk, ms=7, mec="white", lw=2, label=f"b = {b} (height {2 * b} px)")
               for b, (c, mk) in MINOR_STYLE.items()]
    handles.append(Line2D([], [], color=CIRCLE_STYLE[0], marker=CIRCLE_STYLE[1], ms=7, mec="white", lw=2,
                          label="circles (r = 20, 25, 30)"))
    handles.append(Line2D([], [], color=INK_2, marker="o", ms=7, mfc="white", mec=INK_2, ls="none",
                          label="hollow: even a uniform\nellipse can't reach 0.9995"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(0.835, 0.5), frameon=False,
               fontsize=9, labelcolor=INK)
    n = int(s.n_images.iloc[0])
    fig.suptitle(f"Ellipse crops that segment back to the ellipse  ·  all {n:,} images, lossless PNG crops",
                 x=0.06, ha="left", fontsize=12, color=INK)
    fig.subplots_adjust(left=0.06, right=0.82, bottom=0.11, top=0.86, wspace=0.08)
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(CROP_ROOT, exist_ok=True)

    print(f"Loading images from {IN_ROOT}")
    images = load_images()
    print(f"Loaded {len(images)} images")

    all_records, info = [], {}
    t_all = time.time()
    for i, (a, b) in enumerate(SIZES, 1):
        t0 = time.time()
        recs, inf = run_size(a, b, images)
        all_records.extend(recs)
        info[(a, b)] = inf
        d = np.array([r["dice_score"] for r in recs])
        same = np.mean([r["identical_to_ideal"] for r in recs])
        print(f"[{i:>2}/{len(SIZES)}] a={a}, b={b} ({2 * a}×{2 * b} px): "
              f"Dice≥0.9995 {100 * (d >= PERFECT).mean():5.1f}% | ≥0.999 {100 * (d >= NEAR).mean():5.1f}% | "
              f"= ideal {100 * same:5.1f}% | mean {d.mean():.5f} | {time.time() - t0:.1f}s")
        if inf["ceiling"] < PERFECT:
            print(f"         note: best possible Dice for this size is {inf['ceiling']:.5f} "
                  f"(opening trims {inf['tip_px']} tip px)")
        if inf["png_mismatch"]:
            print(f"         WARNING: {inf['png_mismatch']} PNG crops differ from the in-memory crop")
    print(f"All sizes done in {time.time() - t_all:.0f}s")

    n_mismatch = sum(v["png_mismatch"] for v in info.values())
    print(f"PNG round trip: {len(all_records) - n_mismatch:,} / {len(all_records):,} saved crops "
          f"identical to the in-memory crop")

    df = pd.DataFrame(all_records)
    df.to_csv(PER_IMAGE_CSV, index=False)
    s = summarize(df, info)
    s.to_csv(CSV_PATH, index=False)

    print_table(s)

    rec_spec = best_sizes(s, "pct_dice_ge_09995")
    rec_ideal = best_sizes(s, "pct_identical_to_ideal")

    print(f"\n=== RECOMMENDATION: largest ellipse with Dice ≥ {PERFECT} for ≥ {TARGET_PCT:.0f}% of images ===")
    if rec_spec is None:
        r = s.sort_values("pct_dice_ge_09995", ascending=False).iloc[0]
        print(f"  No size reaches {TARGET_PCT:.0f}%. Closest:")
        print(describe(r, "pct_dice_ge_09995", "pct_dice_ge_09995"))
    else:
        if len(rec_spec) > 1:
            print(f"  {len(rec_spec)} sizes tie on area; listed best first")
        for _, r in rec_spec.iterrows():
            print(describe(r, "pct_dice_ge_09995", "pct_dice_ge_09995"))

    print(f"\n=== Same search, criterion: segmentation identical to the ideal silhouette ===")
    if rec_ideal is None:
        print(f"  No size reaches {TARGET_PCT:.0f}%")
    else:
        for _, r in rec_ideal.iterrows():
            print(describe(r, "pct_identical_to_ideal", "pct_identical"))

    blocked = s[s.max_possible_dice < PERFECT]
    if len(blocked):
        names = ", ".join(f"{int(r.width)}×{int(r.height)}" for _, r in blocked.iterrows())
        print(f"\n{len(blocked)} sizes can't reach Dice {PERFECT} even for a uniform ellipse: {names}")

    plot(s, rec_spec, rec_ideal)
    print(f"\nSaved summary to   {CSV_PATH}")
    print(f"Saved per-image to {PER_IMAGE_CSV}")
    print(f"Saved plot to      {PLOT_PATH}")
    print(f"Saved PNG crops to {CROP_ROOT}/<width>x<height>/batch<N>/")


if __name__ == "__main__":
    main()
