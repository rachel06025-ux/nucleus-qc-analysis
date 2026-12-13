#!/usr/bin/env python
"""Harmony batch correction of DinoV2 embeddings, UMAP before/after, then LOSO classification."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import harmonypy
import umap
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

DL = Path.home() / "Downloads"
EMB_FILE = DL / "all_batches_embeddings.npz"
OUT_NPZ = DL / "all_batches_embeddings_harmony.npz"
RES_DIR = DL / "results_harmony"
RES_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = {
    "WT": ["25869", "54795", "63180"],
    "HomMut": ["23037", "98219"],
    "Het": ["98220", "98221"],
}
BASELINES = [
    ("Random split (batch1)", 0.856, 0.853, 0.837, 0.836),
    ("LOSO (no correction)", 0.407, 0.575, 0.288, 0.438),
]
SEED = 42
LOG = []


def log(s=""):
    print(s, flush=True)
    LOG.append(str(s))


# ---------------------------------------------------------------- Step 1
def batch_stats(X, batches, name):
    """Per-batch variance and how far batch centroids sit from the global mean."""
    log(f"\n{name}:")
    log(f"  {'Batch':<6} {'N':>5} {'Total var':>10} {'Centroid dist':>14}")
    gmean = X.mean(0)
    dists = []
    for b in sorted(set(batches.tolist())):
        Xb = X[batches == b]
        d = float(np.linalg.norm(Xb.mean(0) - gmean))
        dists.append(d)
        log(f"  B{b:<5} {len(Xb):>5} {float(Xb.var(0).sum()):>10.2f} {d:>14.3f}")
    total = float(X.var(0).sum())
    log(f"  Overall total variance: {total:.2f}")
    log(f"  Mean batch-centroid distance from global mean: {np.mean(dists):.3f}")
    # Fraction of variance explained by batch (between-batch / total)
    between = sum((batches == b).mean() * np.sum((X[batches == b].mean(0) - gmean) ** 2)
                  for b in set(batches.tolist()))
    log(f"  Fraction of variance explained by batch: {between / total:.4f}")


def run_harmony(X, batches):
    meta = pd.DataFrame({"batch": batches.astype(str)})
    ho = harmonypy.run_harmony(X.astype(np.float64), meta, ["batch"], random_state=SEED)
    Z = np.asarray(ho.Z_corr)
    if Z.shape != X.shape:  # older harmonypy returns (dims, N)
        Z = Z.T
    assert Z.shape == X.shape, (Z.shape, X.shape)
    return Z.astype(np.float32)


# ---------------------------------------------------------------- Step 2
def plot_umap(emb2d, values, title, path, order=None):
    plt.figure(figsize=(8, 6.5))
    cats = order or sorted(set(values.tolist()))
    pal = sns.color_palette("tab10", len(cats))
    for c, col in zip(cats, pal):
        m = values == c
        plt.scatter(emb2d[m, 0], emb2d[m, 1], s=6, alpha=0.6, color=col,
                    label=f"{c} (n={int(m.sum())})")
    plt.legend(markerscale=3, fontsize=9, loc="best")
    plt.title(title)
    plt.xlabel("UMAP1")
    plt.ylabel("UMAP2")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    log(f"  Saved {path}")


# ---------------------------------------------------------------- Step 3
def run_loso(X, labels, sids, batches, class_names, title, cm_path):
    keep_samples = [s for c in class_names for s in SAMPLES[c]]
    keep = np.isin(sids, keep_samples) & np.isin(labels, class_names)
    X, labels, sids, batches = X[keep], labels[keep], sids[keep], batches[keep]
    y = np.array([class_names.index(l) for l in labels])
    k = len(class_names)

    log(f"\n{'=' * 90}\n{title}\n{'=' * 90}")
    log(f"Images: {len(y)}  (" + ", ".join(f"{c}={int((y == i).sum())}" for i, c in enumerate(class_names)) + ")")

    folds, yt_all, yp_all = [], [], []
    for fi, s in enumerate(keep_samples, 1):
        te = sids == s
        tr = ~te
        geno = labels[te][0]
        bstr = ",".join(f"B{b}" for b in sorted(set(batches[te].tolist())))
        log(f"\n[Fold {fi}/{len(keep_samples)}] holding out {s} ({geno}, {bstr}): "
            f"test={int(te.sum())}, train={int(tr.sum())}")
        for ci, c in enumerate(class_names):
            tr_s = sorted(set(sids[tr][y[tr] == ci].tolist()))
            if len(tr_s) <= 1:
                log(f"  WARNING: class {c} has only {len(tr_s)} training sample(s) in this fold "
                    f"({', '.join(tr_s) or 'none'})")
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            clf = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
            if any(issubclass(x.category, ConvergenceWarning) for x in w):
                log("  WARNING: LogisticRegression did not converge in 1000 iterations")
        pred = clf.predict(X[te])
        yt = y[te]
        f = dict(sample=s, genotype=geno, batches=bstr, n_test=int(te.sum()),
                 acc=accuracy_score(yt, pred),
                 f1=f1_score(yt, pred, average="weighted", zero_division=0),
                 pred_counts=", ".join(f"{c}={int((pred == i).sum())}" for i, c in enumerate(class_names)))
        log(f"  acc={f['acc']:.4f}  predicted: {f['pred_counts']}")
        folds.append(f)
        yt_all.append(yt)
        yp_all.append(pred)

    log(f"\nPer-fold results - {title}")
    hdr = f"{'Held out':<9} {'Genotype':<8} {'Batches':<18} {'N test':>6} {'Acc':>7}  Predicted as"
    log(hdr)
    log("-" * (len(hdr) + 25))
    for f in folds:
        log(f"{f['sample']:<9} {f['genotype']:<8} {f['batches']:<18} {f['n_test']:>6} {f['acc']:>7.4f}  {f['pred_counts']}")

    n = np.array([f["n_test"] for f in folds])
    w_acc = float(np.average([f["acc"] for f in folds], weights=n))
    w_f1 = float(np.average([f["f1"] for f in folds], weights=n))
    yt_all, yp_all = np.concatenate(yt_all), np.concatenate(yp_all)
    pooled_f1 = f1_score(yt_all, yp_all, average="weighted", zero_division=0)
    log(f"\nOverall - {title}")
    log(f"  Weighted mean accuracy (by N test): {w_acc:.4f}")
    log(f"  Weighted mean F1 (by N test):       {w_f1:.4f}   (inflated: each fold has one class)")
    log(f"  Pooled F1 weighted:                 {pooled_f1:.4f}")
    log(f"  Chance level:                       {1 / k:.4f}")
    log("\nPooled classification report:")
    log(classification_report(yt_all, yp_all, labels=list(range(k)), target_names=class_names,
                              digits=4, zero_division=0))
    cm = confusion_matrix(yt_all, yp_all, labels=list(range(k)))
    log("Combined confusion matrix (rows=true, cols=pred; " + ", ".join(class_names) + "):")
    log(np.array2string(cm))
    plt.figure(figsize=(1.6 * k + 3, 1.4 * k + 2.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"LOSO + Harmony: {' vs '.join(class_names)}")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=150)
    plt.close()
    log(f"Saved confusion matrix to {cm_path}")
    return dict(acc=w_acc, f1=w_f1, pooled_f1=pooled_f1)


def main():
    d = np.load(EMB_FILE, allow_pickle=False)
    X, labels, sids, batches, fnames = (d["embeddings"], d["labels"], d["sample_ids"],
                                        d["batches"], d["filenames"])
    log(f"Loaded embeddings {X.shape} from {EMB_FILE}")

    log("\n### Step 1 - Harmony batch correction (covariate: batch)")
    Xh = run_harmony(X, batches)
    log(f"Corrected embeddings shape: {Xh.shape}")
    batch_stats(X, batches, "Before Harmony")
    batch_stats(Xh, batches, "After Harmony")
    np.savez(OUT_NPZ, embeddings=X, labels=labels, sample_ids=sids, batches=batches,
             filenames=fnames, embeddings_harmony=Xh)
    log(f"Saved {OUT_NPZ}")

    log("\n### Step 2 - UMAP")
    bstr = np.array([f"B{b}" for b in batches])
    border = [f"B{b}" for b in sorted(set(batches.tolist()))]
    gorder = ["WT", "HomMut", "Het"]
    for name, M in [("original", X), ("harmony", Xh)]:
        log(f"  Running UMAP on {name} embeddings ...")
        e2 = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=SEED).fit_transform(M)
        plot_umap(e2, bstr, f"UMAP {name} - by batch", RES_DIR / f"umap_{name}_by_batch.png", border)
        plot_umap(e2, labels, f"UMAP {name} - by genotype", RES_DIR / f"umap_{name}_by_genotype.png", gorder)

    log("\n### Step 3 - LOSO on Harmony-corrected embeddings")
    r_bin = run_loso(Xh, labels, sids, batches, ["WT", "HomMut"],
                     "Binary LOSO + Harmony: WT (0) vs HomMut (1)",
                     RES_DIR / "confusion_matrix_binary_harmony.png")
    r_tri = run_loso(Xh, labels, sids, batches, ["WT", "HomMut", "Het"],
                     "3-class LOSO + Harmony: WT vs HomMut vs Het",
                     RES_DIR / "confusion_matrix_3class_harmony.png")

    log("\n### Step 4 - Comparison")
    hdr = f"{'Method':<24} {'Binary accuracy':>16} {'Binary F1':>10} {'3-class accuracy':>17} {'3-class F1':>11}"
    log(hdr)
    log("-" * len(hdr))
    for m, a, b, c, e in BASELINES + [("LOSO + Harmony", r_bin["acc"], r_bin["f1"], r_tri["acc"], r_tri["f1"])]:
        log(f"{m:<24} {a:>16.3f} {b:>10.3f} {c:>17.3f} {e:>11.3f}")
    log(f"{'Chance':<24} {0.5:>16.3f} {'':>10} {1 / 3:>17.3f}")
    log(f"Pooled F1 for LOSO + Harmony: binary {r_bin['pooled_f1']:.3f}, 3-class {r_tri['pooled_f1']:.3f} "
        "(LOSO no correction: 0.410 / 0.295)")

    out = RES_DIR / "classification_results_harmony.txt"
    out.write_text("\n".join(LOG) + "\n")
    print(f"\nSaved full results to {out}")


if __name__ == "__main__":
    main()
