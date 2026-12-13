#!/usr/bin/env python
"""Classify nucleus images (WT / HomMut / Het) using DinoV2 CLS embeddings + logistic regression."""
import os
import re
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             classification_report, confusion_matrix)

BASE = Path.home() / "Downloads" / "batch1"
IMG_DIR = BASE / "qc_results_v5" / "good"
EMB_FILE = BASE / "embeddings.npz"
RES_DIR = BASE / "results"
RES_DIR.mkdir(parents=True, exist_ok=True)

TAG_RE = re.compile(r"(?:^|_)(WT|HomMut|Het)(?:_|$)")


def label_from_name(name):
    m = TAG_RE.search(Path(name).stem)
    return m.group(1) if m else None


def extract_embeddings():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model dinov2_vitl14 on {device}...")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14").to(device).eval()

    transform = T.Compose([
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    exts = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
    files = sorted(p for p in IMG_DIR.iterdir() if p.suffix.lower() in exts)
    embs, labels, names = [], [], []
    print(f"Extracting embeddings from {len(files)} images...")
    with torch.no_grad():
        for i, p in enumerate(files, 1):
            lab = label_from_name(p.name)
            if lab is None:
                print(f"  skipping (no label): {p.name}")
                continue
            x = transform(Image.open(p).convert("RGB")).unsqueeze(0).to(device)
            cls = model(x)  # forward() returns the normalized CLS token
            embs.append(cls.squeeze(0).cpu().numpy())
            labels.append(lab)
            names.append(p.name)
            if i % 50 == 0 or i == len(files):
                print(f"  {i}/{len(files)} images processed")

    embs = np.stack(embs).astype(np.float32)
    labels = np.array(labels)
    names = np.array(names)
    np.savez(EMB_FILE, embeddings=embs, labels=labels, filenames=names)
    print(f"Saved embeddings {embs.shape} to {EMB_FILE}")
    return embs, labels


def plot_cm(cm, class_names, title, out_path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix to {out_path}")


def run_classification(X, y, class_names, title, cm_path, split_idx=None, return_metrics=False):
    print(f"\nRunning classification: {title}")
    extra = []
    if split_idx is None:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    else:
        tr, te = split_idx
        X_tr, X_te, y_tr, y_te = X[tr], X[te], y[tr], y[te]
        # Flag degenerate grouped splits (classes missing from train or test)
        all_cls, tr_cls, te_cls = set(np.unique(y)), set(np.unique(y_tr)), set(np.unique(y_te))
        if tr_cls != all_cls or te_cls != all_cls:
            extra.append("WARNING: degenerate split - classes missing from train: "
                         f"{sorted(map(str, all_cls - tr_cls)) or 'none'}; "
                         f"missing from test: {sorted(map(str, all_cls - te_cls)) or 'none'}. "
                         "Metrics below are not a meaningful estimate of generalization.")
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)

    labels_order = list(range(len(class_names))) if np.issubdtype(np.asarray(y).dtype, np.integer) else class_names
    metrics = {
        "Accuracy": accuracy_score(y_te, y_pred),
        "F1 (weighted)": f1_score(y_te, y_pred, average="weighted"),
        "Precision (weighted)": precision_score(y_te, y_pred, average="weighted", zero_division=0),
        "Recall (weighted)": recall_score(y_te, y_pred, average="weighted", zero_division=0),
    }
    report = classification_report(y_te, y_pred, labels=labels_order,
                                   target_names=class_names, digits=4, zero_division=0)
    cm = confusion_matrix(y_te, y_pred, labels=labels_order)

    lines = [f"=== {title} ===",
             f"Train size: {len(y_tr)}, Test size: {len(y_te)}"]
    lines += extra
    lines += [f"{k}: {v:.4f}" for k, v in metrics.items()]
    lines += ["", "Classification report:", report,
              "Confusion matrix (rows=true, cols=pred; order: " + ", ".join(class_names) + "):",
              np.array2string(cm), ""]
    text = "\n".join(lines)
    print(text)
    plot_cm(cm, class_names, title, cm_path)
    return (text, metrics) if return_metrics else text


def main():
    if EMB_FILE.exists():
        print(f"Loading cached embeddings from {EMB_FILE}")
        d = np.load(EMB_FILE, allow_pickle=False)
        X, labels, filenames = d["embeddings"], d["labels"], d["filenames"]
    else:
        X, labels = extract_embeddings()
        filenames = np.load(EMB_FILE, allow_pickle=False)["filenames"]

    print(f"Embeddings: {X.shape}; class counts: "
          + ", ".join(f"{c}={int((labels == c).sum())}" for c in ["WT", "HomMut", "Het"]))

    # Step 2: binary
    y_bin = (labels != "WT").astype(int)
    txt_bin, m_bin = run_classification(X, y_bin, ["WT (0)", "Mutant (1)"],
                                        "Binary: WT vs Mutant (HomMut+Het)",
                                        RES_DIR / "confusion_matrix_binary.png", return_metrics=True)

    # Step 3: 3-class
    txt_3, m_3 = run_classification(X, labels, ["WT", "HomMut", "Het"],
                                    "3-class: WT vs HomMut vs Het",
                                    RES_DIR / "confusion_matrix_3class.png", return_metrics=True)

    # Step 5: grouped split by well
    wells = np.array(["_".join(f.split("_")[:2]) for f in filenames])
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, labels, wells))
    well_info = ["Wells (image counts per genotype):"]
    for w in sorted(set(wells)):
        m = wells == w
        counts = ", ".join(f"{c}={int((labels[m] == c).sum())}" for c in ["WT", "HomMut", "Het"]
                           if (labels[m] == c).any())
        well_info.append(f"  {w}: {counts}  [{'TEST' if w in set(wells[te]) else 'train'}]")
    well_info = "\n".join(well_info)
    print("\n" + well_info)

    txt_bin_g, m_bin_g = run_classification(X, y_bin, ["WT (0)", "Mutant (1)"],
                                            "Binary (grouped by well): WT vs Mutant",
                                            RES_DIR / "confusion_matrix_binary_grouped.png",
                                            split_idx=(tr, te), return_metrics=True)
    txt_3_g, m_3_g = run_classification(X, labels, ["WT", "HomMut", "Het"],
                                        "3-class (grouped by well): WT vs HomMut vs Het",
                                        RES_DIR / "confusion_matrix_3class_grouped.png",
                                        split_idx=(tr, te), return_metrics=True)

    # Comparison table
    rows = [("Binary", m_bin, m_bin_g), ("3-class", m_3, m_3_g)]
    hdr = f"{'Task':<8} {'Metric':<22} {'Random split':>13} {'Grouped split':>14} {'Diff':>8}"
    cmp_lines = ["=== Comparison: random split vs grouped-by-well split ===", hdr, "-" * len(hdr)]
    for task, mr, mg in rows:
        for k in mr:
            cmp_lines.append(f"{task:<8} {k:<22} {mr[k]:>13.4f} {mg[k]:>14.4f} {mg[k] - mr[k]:>+8.4f}")
    cmp_text = "\n".join(cmp_lines)

    # Step 4: save summary
    out = RES_DIR / "classification_results.txt"
    with open(out, "w") as f:
        f.write(f"DinoV2 (vitl14) CLS embeddings + LogisticRegression(max_iter=1000)\n")
        f.write(f"Images: {len(labels)} from {IMG_DIR}\n")
        f.write("Split: 80/20 stratified, random_state=42\n\n")
        f.write(txt_bin + "\n" + txt_3)
    # Append grouped split results
    with open(out, "a") as f:
        f.write("\n\n##### Step 5: Grouped split by well "
                "(GroupShuffleSplit, n_splits=1, test_size=0.2, random_state=42) #####\n")
        f.write(well_info + "\n\n" + txt_bin_g + "\n" + txt_3_g + "\n" + cmp_text + "\n")
    print(f"\nSaved summary to {out}")
    print("\n" + cmp_text)


if __name__ == "__main__":
    main()
