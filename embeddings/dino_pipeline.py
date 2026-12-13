#!/usr/bin/env python3
"""
DINOv2 embedding pipeline for WT / Het / HomMut nuclei microscopy images.

Usage:  python dino_pipeline.py
Input:  ~/Downloads/final_good/            (scanned recursively for .png/.jpg/.tif/.tiff)
Output: ~/Downloads/final_good/results/    (embeddings.csv + 6 interactive Plotly HTML plots)

Filename example: B01_63180_WT_IMG270.871_27.png  -> group "WT"
"""

# ---------------------------------------------------------------------------
# 1. Setup & dependencies
# ---------------------------------------------------------------------------
import importlib
import subprocess
import sys

# (import name, pip package name)
REQUIRED = [
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("timm", "timm"),
    ("umap", "umap-learn"),
    ("plotly", "plotly"),
    ("sklearn", "scikit-learn"),
    ("PIL", "Pillow"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("tqdm", "tqdm"),
]


def ensure_dependencies():
    missing = []
    for mod, pkg in REQUIRED:
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"Installing missing packages: {', '.join(missing)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])
        importlib.invalidate_caches()
    else:
        print("All dependencies already installed.")


ensure_dependencies()

import os
import pathlib
import warnings
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import torch
import torchvision.transforms as T
import umap
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from tqdm import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

downloads = pathlib.Path.home() / "Downloads"
data_dir = downloads / "final_good"
zip_path = downloads / "final_good.zip"


def unzip_data(zip_path: pathlib.Path, data_dir: pathlib.Path):
    """Extract zip_path so its images end up directly under data_dir.
    If every entry already sits under a top-level 'final_good/' folder, extract
    into the parent so we don't get final_good/final_good/."""
    print(f"Unzipping {zip_path} ...")
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        if bad is not None:
            print(f"  WARNING: corrupted entry in zip: {bad}")
        names = [n for n in zf.namelist() if not n.startswith("__MACOSX/")]
        top = data_dir.name + "/"
        target = data_dir.parent if names and all(n.startswith(top) for n in names) else data_dir
        target.mkdir(parents=True, exist_ok=True)
        zf.extractall(target, members=names)  # extractall strips absolute paths and '..'
    print(f"Extracted {len(names)} entries to {data_dir}")


if not data_dir.exists():
    if zip_path.exists():
        unzip_data(zip_path, data_dir)
    else:
        raise FileNotFoundError(f"Could not find folder at {data_dir} or zip at {zip_path}")
else:
    print(f"Folder {data_dir} already exists — skipping unzip")
print(f"Found data folder: {data_dir}")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
RESULTS_DIR = data_dir / "results"
EXTENSIONS = {".png", ".jpg", ".tif", ".tiff"}
BATCH_SIZE = 32
IMG_SIZE = 224
EMBED_DIM = 768
GROUP_ORDER = ["WT", "Het", "HomMut"]
COLORS = {"WT": "#4A90D9", "Het": "#F5A623", "HomMut": "#E05C5C"}
PAIRS = [("WT", "Het"), ("Het", "HomMut"), ("WT", "HomMut")]

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 2. Image loading
# ---------------------------------------------------------------------------
def parse_label(filename: str):
    """HomMut is checked before Het so a HomMut name never falls through to a
    partial match; WT is checked last."""
    if "HomMut" in filename:
        return "HomMut"
    if "Het" in filename:
        return "Het"
    if "WT" in filename:
        return "WT"
    print(f"  WARNING: no group (WT/Het/HomMut) in '{filename}' — skipping")
    return None


def load_rgb(path: pathlib.Path) -> Image.Image:
    """Open an image and return 8-bit RGB. 16-bit / float microscopy TIFFs are
    min-max scaled to 0-255 (a plain .convert('RGB') would clip them to white)."""
    with Image.open(path) as im:
        im.load()
        if im.mode == "RGB":
            return im.copy()
        if im.mode in ("L", "P", "RGBA", "LA", "CMYK", "1"):
            return im.convert("RGB")
        arr = np.asarray(im).astype(np.float32)  # I;16, I, F, ...
    if arr.ndim == 3:
        arr = arr[..., :3]
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    arr = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
    arr = np.nan_to_num(arr).astype(np.uint8)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.shape[-1] < 3:
        arr = np.concatenate([arr] + [arr[..., :1]] * (3 - arr.shape[-1]), axis=-1)
    return Image.fromarray(arr, mode="RGB")


print("\nLoading images...")
candidates = sorted(
    p for p in data_dir.rglob("*")
    if p.is_file() and p.suffix.lower() in EXTENSIONS and RESULTS_DIR not in p.parents
)
records = []  # (path, label)
for p in candidates:
    label = parse_label(p.name)
    if label is not None:
        records.append((p, label))

print(f"Found {len(candidates)} image files, {len(records)} with a valid group label:")
for g in GROUP_ORDER:
    print(f"  {g:>6}: {sum(1 for _, lbl in records if lbl == g)}")
if not records:
    sys.exit("ERROR: no labelled images found.")

# ---------------------------------------------------------------------------
# 3. DINOv2 feature extraction
# ---------------------------------------------------------------------------
print("\nLoading DINOv2 (dinov2_vitb14) from torch.hub...")
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
model = model.to(device)
model.eval()

transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE), interpolation=T.InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

print("Running DINOv2...")
all_embeddings, all_labels, all_filenames = [], [], []
n_batches = (len(records) + BATCH_SIZE - 1) // BATCH_SIZE
for b in tqdm(range(n_batches), desc="DINOv2 batches", unit="batch"):
    batch_records = records[b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
    tensors, labels, names = [], [], []
    for path, label in batch_records:
        try:
            tensors.append(transform(load_rgb(path)))
            labels.append(label)
            names.append(str(path.relative_to(data_dir)))
        except Exception as e:  # corrupted / unreadable image
            tqdm.write(f"  WARNING: could not read '{path}' ({type(e).__name__}: {e}) — skipping")
    if not tensors:
        continue
    batch = torch.stack(tensors).to(device)
    with torch.no_grad():
        # Final-layer tokens: [CLS, patch_1, ..., patch_256]; take the CLS token (index 0).
        feats = model.forward_features(batch)
        tokens = torch.cat([feats["x_norm_clstoken"].unsqueeze(1), feats["x_norm_patchtokens"]], dim=1)
        cls = tokens[:, 0]  # (batch, 768)
    all_embeddings.append(cls.float().cpu().numpy())
    all_labels.extend(labels)
    all_filenames.extend(names)

if not all_embeddings:
    sys.exit("ERROR: no images could be processed.")

embeddings = np.concatenate(all_embeddings, axis=0)
labels = np.array(all_labels)
filenames = np.array(all_filenames)
assert embeddings.shape == (len(labels), EMBED_DIM), embeddings.shape
print(f"Extracted embeddings: {embeddings.shape}")
present = [g for g in GROUP_ORDER if (labels == g).any()]
for g in GROUP_ORDER:
    print(f"  {g:>6}: {(labels == g).sum()}")

# ---------------------------------------------------------------------------
# 4. Save embeddings
# ---------------------------------------------------------------------------
print("\nSaving embeddings...")
emb_df = pd.DataFrame(embeddings, columns=[f"dim_{i}" for i in range(EMBED_DIM)])
emb_df.insert(0, "label", labels)
emb_df.insert(0, "filename", filenames)
emb_path = RESULTS_DIR / "embeddings.csv"
emb_df.to_csv(emb_path, index=False)
print(f"Saved {emb_path} ({len(emb_df)} rows x {emb_df.shape[1]} columns)")

# ---------------------------------------------------------------------------
# 5. Dimensionality reduction
# ---------------------------------------------------------------------------
n = len(embeddings)
if n < 5:
    sys.exit(f"ERROR: only {n} images — too few for UMAP/t-SNE.")

print("\nComputing PCA...")
pca = PCA(n_components=3)
pca_3d = pca.fit_transform(embeddings)
evr = pca.explained_variance_ratio_ * 100
print(f"  Explained variance: PC1 {evr[0]:.1f}%, PC2 {evr[1]:.1f}%, PC3 {evr[2]:.1f}%")

print("Computing UMAP...")
n_neighbors = 15
if n_neighbors >= n:
    n_neighbors = max(2, n - 1)
    print(f"  NOTE: few samples, using n_neighbors={n_neighbors}")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # UMAP warns that random_state disables parallelism
    umap_3d = umap.UMAP(n_components=3, n_neighbors=n_neighbors, min_dist=0.1,
                        random_state=42).fit_transform(embeddings)

print("Computing t-SNE...")
perplexity = 30
if perplexity >= n:
    perplexity = max(1, (n - 1) // 3)
    print(f"  NOTE: few samples, using perplexity={perplexity}")
tsne_3d = TSNE(n_components=3, perplexity=perplexity, random_state=42,
               init="pca").fit_transform(embeddings)

reductions = {
    "pca": {"name": "PCA", "3d": pca_3d, "2d": pca_3d[:, :2], "axis": "PC"},
    "umap": {"name": "UMAP", "3d": umap_3d, "2d": umap_3d[:, :2], "axis": "UMAP"},
    "tsne": {"name": "t-SNE", "3d": tsne_3d, "2d": tsne_3d[:, :2], "axis": "t-SNE"},
}

# ---------------------------------------------------------------------------
# 6. Interactive Plotly visualizations
# ---------------------------------------------------------------------------
print("\nCreating plots...")


def make_figure(coords: np.ndarray, title: str, axis_prefix: str) -> go.Figure:
    dims = coords.shape[1]
    axis_names = [f"{axis_prefix}{i + 1}" for i in range(dims)]
    fig = go.Figure()
    for g in GROUP_ORDER:  # trace order = legend order: WT -> Het -> HomMut
        mask = labels == g
        if not mask.any():
            continue
        c = coords[mask]
        customdata = np.column_stack([filenames[mask], labels[mask]])
        coord_lines = "<br>".join(
            f"{name}: %{{{ax}:.3f}}" for name, ax in zip(axis_names, ["x", "y", "z"][:dims])
        )
        hover = "<b>%{customdata[0]}</b><br>label: %{customdata[1]}<br>" + coord_lines + "<extra></extra>"
        marker = dict(size=6, opacity=0.8, color=COLORS[g])
        if dims == 2:
            trace = go.Scatter(x=c[:, 0], y=c[:, 1], mode="markers", name=g,
                               marker=marker, customdata=customdata, hovertemplate=hover)
        else:
            trace = go.Scatter3d(x=c[:, 0], y=c[:, 1], z=c[:, 2], mode="markers", name=g,
                                 marker=marker, customdata=customdata, hovertemplate=hover)
        fig.add_trace(trace)
    fig.update_layout(title=title, legend_title_text="Group", legend_traceorder="normal",
                      template="plotly_white", width=950, height=750)
    if dims == 2:
        fig.update_layout(xaxis_title=axis_names[0], yaxis_title=axis_names[1])
    else:
        fig.update_layout(scene=dict(xaxis_title=axis_names[0], yaxis_title=axis_names[1],
                                     zaxis_title=axis_names[2]))
    return fig


for key, r in reductions.items():
    for dim in ("2d", "3d"):
        if key == "pca":
            if dim == "2d":
                title = f"PCA 2D (PC1: {evr[0]:.1f}%, PC2: {evr[1]:.1f}%)"
            else:
                title = f"PCA 3D (PC1: {evr[0]:.1f}%, PC2: {evr[1]:.1f}%, PC3: {evr[2]:.1f}%)"
        else:
            title = f"{r['name']} {dim.upper()}"
        fig = make_figure(r[dim], title, r["axis"])
        out = RESULTS_DIR / f"{key}_{dim}.html"
        pio.write_html(fig, file=str(out), include_plotlyjs="cdn")
        print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# 7. Statistical summary
# ---------------------------------------------------------------------------
def separation_label(score: float) -> str:
    if np.isnan(score):
        return "N/A (need at least 2 groups)"
    if score > 0.5:
        return "Strong separation"
    if score >= 0.2:
        return "Moderate separation"
    return "Weak or no separation"


def het_is_between(cent: dict) -> bool:
    """Het lies 'between' WT and HomMut if its centroid projects onto the interior
    of the WT->HomMut segment and it is closer to each end than the ends are to
    each other."""
    wt, het, hom = cent["WT"], cent["Het"], cent["HomMut"]
    axis = hom - wt
    denom = float(axis @ axis)
    if denom == 0:
        return False
    t = float((het - wt) @ axis) / denom
    d_wh, d_hh, d_wm = (np.linalg.norm(het - wt), np.linalg.norm(hom - het), np.linalg.norm(axis))
    return 0 < t < 1 and d_wh < d_wm and d_hh < d_wm


rows = []
for key in ("pca", "umap", "tsne"):
    r = reductions[key]
    c2 = r["2d"]
    sil = float(silhouette_score(c2, labels)) if len(present) >= 2 else float("nan")
    cent = {g: c2[labels == g].mean(axis=0) for g in present}
    dists = {
        (a, b): float(np.linalg.norm(cent[a] - cent[b])) if a in cent and b in cent else float("nan")
        for a, b in PAIRS
    }
    gradient = (
        all(g in cent for g in GROUP_ORDER)
        and dists[("WT", "HomMut")] > dists[("WT", "Het")] > 0
        and het_is_between(cent)
    )
    rows.append({"name": f"{r['name']} 2D", "sil": sil, "dists": dists, "gradient": gradient})


def fmt(x: float, width: int) -> str:
    return f"{'N/A':^{width}}" if np.isnan(x) else f"{x:^{width}.3f}"


print("\n===== SEPARATION ANALYSIS =====")
print(f"{'Method':<8} | {'Silhouette (3 groups)':^21} | {'WT↔Het':^7} | {'Het↔HomMut':^10} | {'WT↔HomMut':^9}")
print(f"{'-' * 8}-|-{'-' * 21}-|-{'-' * 7}-|-{'-' * 10}-|-{'-' * 9}")
for row in rows:
    d = row["dists"]
    print(f"{row['name']:<8} | {fmt(row['sil'], 21)} | {fmt(d[('WT', 'Het')], 7)} | "
          f"{fmt(d[('Het', 'HomMut')], 10)} | {fmt(d[('WT', 'HomMut')], 9)}")

print("\nInterpretation (silhouette: >0.5 strong, 0.2–0.5 moderate, <0.2 weak):")
for row in rows:
    print(f"  {row['name']:<8} → {separation_label(row['sil'])}")
    if row["gradient"]:
        print(f"  {'':<8}   Gradient pattern detected — consistent with dose-response")
print("Note: centroid distances are in each method's own units and are not comparable across methods.")

# ---------------------------------------------------------------------------
# 8. Final output summary
# ---------------------------------------------------------------------------
print(f"\n===== RESULTS SAVED TO: {RESULTS_DIR}/ =====")
print("embeddings.csv        — raw DINOv2 embeddings (768-dim)")
print("pca_2d.html / pca_3d.html")
print("umap_2d.html / umap_3d.html")
print("tsne_2d.html / tsne_3d.html")
