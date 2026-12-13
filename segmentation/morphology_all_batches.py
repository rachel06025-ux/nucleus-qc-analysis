#!/usr/bin/env python
"""Run nuclear morphology extraction on batches 1-6 with the red-channel
segmentation (Otsu x1, opening r=3, no closing, hole fill, largest component),
plot per-batch and pooled histograms, combine all batches and summarise per
sample (the biological replicate), then regenerate the Excel tables."""
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
import pandas as pd
from scipy import ndimage, stats
from skimage import filters, measure, morphology

sys.path.insert(0, str(Path.home()))
from morphology_batch1 import FEATURES, GENOTYPES, COLORS, NAME_RE  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

DL = Path.home() / "Downloads"
ALL_DIR = DL / "results_morphology_all"
BATCHES = [1, 2, 3, 4, 5, 6]
ALL_BATCHES = BATCHES
VENV_PY = str(Path.home() / ".venvs/qc/bin/python")
TABLES_SCRIPT = Path.home() / "morphology_tables.py"

# Segmentation parameters
GAUSSIAN_SIGMA = 0       # no smoothing
OTSU_FACTOR = 1.0        # threshold = Otsu x 1
OPENING_RADIUS = 3       # px
CLOSING_RADIUS = 0       # no closing


def segment(img_bgr):
    """Red channel -> Otsu x1 -> opening(r=3) -> fill holes -> largest component."""
    red = img_bgr[:, :, 2].astype(float)
    if GAUSSIAN_SIGMA > 0:
        red = ndimage.gaussian_filter(red, GAUSSIAN_SIGMA)
    if red.max() == red.min():
        raise ValueError("flat red channel")
    binary = red > filters.threshold_otsu(red) * OTSU_FACTOR
    if OPENING_RADIUS > 0:
        binary = morphology.binary_opening(binary, morphology.disk(OPENING_RADIUS))
    if CLOSING_RADIUS > 0:
        binary = morphology.binary_closing(binary, morphology.disk(CLOSING_RADIUS))
    binary = ndimage.binary_fill_holes(binary)
    lab = measure.label(binary)
    if lab.max() == 0:
        raise ValueError("empty mask")
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    return lab == sizes.argmax()


def extract(path):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError("could not read image")
    nucleus = segment(img)

    contours, _ = cv2.findContours(nucleus.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("no contour found")
    cnt = max(contours, key=cv2.contourArea)
    if len(cnt) < 5:
        raise ValueError("contour too small")
    nucleus_area = nucleus.sum()
    perimeter = cv2.arcLength(cnt, closed=True)
    if nucleus_area == 0 or perimeter == 0:
        raise ValueError("empty nucleus")

    hull = cv2.convexHull(cnt)
    if len(hull) < 5:
        raise ValueError("hull too small for ellipse fit")
    (cx, cy), (d1, d2), angle = cv2.fitEllipse(hull)
    semi_major, semi_minor = max(d1, d2) / 2.0, min(d1, d2) / 2.0
    if semi_minor <= 0:
        raise ValueError("degenerate ellipse")

    ellipse = np.zeros(nucleus.shape, np.uint8)
    cv2.ellipse(ellipse, ((cx, cy), (d1, d2), angle), 1, thickness=-1)
    ellipse = ellipse.astype(bool)
    ellipse_area = ellipse.sum()
    if ellipse_area == 0:
        raise ValueError("empty ellipse mask")

    props = measure.regionprops(nucleus.astype(np.uint8))[0]
    inter = np.logical_and(nucleus, ellipse).sum()
    invag = np.logical_and(ellipse, ~nucleus)
    depth = ndimage.distance_transform_edt(invag).max() if invag.any() else 0.0

    return {
        "circularity": 4 * np.pi * nucleus_area / perimeter ** 2,
        "solidity": props.solidity,
        "aspect_ratio": semi_minor / semi_major,
        "eccentricity": np.sqrt(1 - (semi_minor / semi_major) ** 2),
        "dice_ellipse_nucleus": 2 * inter / (nucleus_area + ellipse_area),
        "invagination_pct": invag.sum() / ellipse_area * 100,
        "max_invagination_depth_rel": depth / semi_minor * 100,
    }


def anova_summary(df, title):
    print(f"\n=== {title}: mean ± std; one-way ANOVA across genotypes ===")
    for feat in FEATURES:
        print(f"\n{feat}")
        groups = []
        for g in GENOTYPES:
            v = df.loc[df.label == g, feat].dropna()
            if v.empty:
                print(f"  {g:7s} n=   0")
                continue
            groups.append(v)
            print(f"  {g:7s} n={len(v):4d}  {v.mean():.4f} ± {v.std():.4f}")
        groups = [g for g in groups if len(g) > 1]
        if len(groups) < 2:
            print("  ANOVA: not enough genotypes")
            continue
        F, p = stats.f_oneway(*groups)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"  ANOVA: F={F:.3f}, p={p:.3e} {sig}")


def plot_histograms(df, title, path, tag, genotypes=GENOTYPES):
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    axes = axes.ravel()
    for ax, feat in zip(axes, FEATURES):
        vals = df[feat].dropna()
        bins = np.linspace(vals.min(), vals.max(), 31)
        for g in genotypes:
            v = df.loc[df.label == g, feat].dropna()
            if v.empty:
                continue
            ax.hist(v, bins=bins, density=True, alpha=0.5, color=COLORS[g],
                    label=f"{g} (n={len(v)})")
            ax.axvline(v.mean(), color=COLORS[g], linestyle="--", linewidth=1.5)
        ax.set_title(f"{feat} — {tag}")
        ax.set_xlabel(feat)
        ax.set_ylabel("density")
        ax.legend(fontsize=8)
    axes[-1].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def process_batch(n):
    in_dir = DL / f"batch{n}/qc_results_v6/good"
    out_dir = DL / f"batch{n}/results_morphology"
    if not in_dir.is_dir():
        print(f"WARNING: {in_dir} does not exist, skipping batch {n}", file=sys.stderr)
        return
    files = sorted(in_dir.glob("*.jpg"))
    if not files:
        print(f"WARNING: no good images in {in_dir}, skipping batch {n}", file=sys.stderr)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n########## Batch {n}: {len(files)} images in {in_dir}")

    rows, failed = [], 0
    for i, f in enumerate(files, 1):
        m = NAME_RE.match(f.name)
        if not m:
            print(f"WARNING: cannot parse label from {f.name}, skipping", file=sys.stderr)
            failed += 1
        else:
            try:
                feats = extract(f)
                rows.append({"filename": f.name, "label": m["label"],
                             "sample_id": m["sample"], **feats})
            except Exception as e:
                print(f"WARNING: segmentation failed for {f.name}: {e}", file=sys.stderr)
                failed += 1
        if i % 100 == 0:
            print(f"  batch {n}: processed {i}/{len(files)}")
    if not rows:
        print(f"WARNING: no features extracted for batch {n}", file=sys.stderr)
        return

    df = pd.DataFrame(rows, columns=["filename", "label", "sample_id"] + FEATURES)
    csv_path = out_dir / f"morphology_features_b{n}.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")
    plot_histograms(df, f"Batch {n} nuclear morphology per genotype (dashed = mean)",
                    out_dir / f"histograms_b{n}.png", tag=f"batch {n}")
    anova_summary(df, f"Batch {n} (per image)")
    counts = df.label.value_counts()
    geno = ", ".join(f"{g}={counts.get(g, 0)}" for g in GENOTYPES if counts.get(g, 0))
    print(f"\n>>> Batch {n} summary: {len(files)} images, {len(rows)} processed, "
          f"{failed} failed segmentation; per genotype: {geno}")


def load_batch_csv(n):
    d = DL / f"batch{n}/results_morphology"
    for name in (f"morphology_features_b{n}.csv", "morphology_features.csv"):
        p = d / name
        if p.exists():
            return pd.read_csv(p, dtype={"sample_id": str})
    print(f"WARNING: no morphology CSV for batch {n}, excluded from combined", file=sys.stderr)
    return None


def main():
    # Step 1
    for n in BATCHES:
        process_batch(n)

    # Step 2
    ALL_DIR.mkdir(parents=True, exist_ok=True)
    dfs = []
    for n in ALL_BATCHES:
        df = load_batch_csv(n)
        if df is not None:
            df.insert(0, "batch", n)
            dfs.append(df)
    all_df = pd.concat(dfs, ignore_index=True)
    all_path = ALL_DIR / "morphology_features_all_batches.csv"
    all_df.to_csv(all_path, index=False)
    print(f"\nSaved {all_path} ({len(all_df)} images from {len(dfs)} batches)")
    plot_histograms(all_df, "All batches pooled, WT vs HomMut (dashed = mean)",
                    ALL_DIR / "histograms_all_batches.png", tag="all batches",
                    genotypes=["WT", "HomMut"])

    # Step 3: per-sample mean/std over all images, pooled across batches
    g = all_df.groupby(["sample_id", "label"])
    per = g[FEATURES].agg(["mean", "std"])
    per.columns = [f"{f}_{s}" for f, s in per.columns]
    per.insert(0, "n_images", g.size())
    per.insert(1, "batches", g["batch"].apply(lambda b: ",".join(map(str, sorted(b.unique())))))
    per = per.reset_index()
    per["_order"] = per["label"].map({k: i for i, k in enumerate(GENOTYPES)})
    per = per.sort_values(["_order", "sample_id"]).drop(columns="_order")
    per_path = ALL_DIR / "morphology_per_sample.csv"
    per.to_csv(per_path, index=False)
    print(f"Saved {per_path}")

    print("\n=== Per-sample summary (mean ± std across images, all batches pooled) ===")
    show = per[["sample_id", "label", "n_images", "batches"]].copy()
    for f in FEATURES:
        show[f] = [f"{m:.3f}±{s:.3f}" for m, s in zip(per[f"{f}_mean"], per[f"{f}_std"])]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(show.to_string(index=False))

    # Step 4: strip plot of per-sample means
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    axes = axes.ravel()
    for ax, feat in zip(axes, FEATURES):
        for gi, gname in enumerate(GENOTYPES):
            sub = per[per.label == gname]
            if sub.empty:
                continue
            x = gi + rng.uniform(-0.15, 0.15, len(sub))
            ax.errorbar(x, sub[f"{feat}_mean"], yerr=sub[f"{feat}_std"], fmt="o",
                        color=COLORS[gname], ecolor=COLORS[gname], capsize=4,
                        markersize=8, alpha=0.85, label=f"{gname} (n={len(sub)} samples)")
            for xi, (_, r) in zip(x, sub.iterrows()):
                ax.annotate(r["sample_id"], (xi, r[f"{feat}_mean"]), fontsize=7,
                            xytext=(5, 0), textcoords="offset points", va="center")
        ax.set_xticks(range(len(GENOTYPES)))
        ax.set_xticklabels(GENOTYPES)
        ax.set_xlim(-0.6, len(GENOTYPES) - 0.4)
        ax.set_title(feat)
        ax.set_ylabel(f"{feat} (sample mean ± std)")
        ax.legend(fontsize=8)
    axes[-1].axis("off")
    fig.suptitle("Nuclear morphology per sample, all batches pooled (dot = sample mean, bars = ± std across images)")
    fig.tight_layout()
    strip_path = ALL_DIR / "stripplot_per_sample.png"
    fig.savefig(strip_path, dpi=150)
    plt.close(fig)
    print(f"Saved {strip_path}")

    # Step 5: regenerate Excel tables
    print(f"\n########## Running {TABLES_SCRIPT}")
    subprocess.run([VENV_PY, str(TABLES_SCRIPT)], check=True)


if __name__ == "__main__":
    main()
