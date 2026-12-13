#!/usr/bin/env python
"""Leave-one-sample-out (LOSO) classification on DinoV2 embeddings from all 6 batches."""
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             classification_report, confusion_matrix)

DL = Path.home() / "Downloads"
EMB_FILE = DL / "all_batches_embeddings.npz"
RES_DIR = DL / "results_loso_all"
RES_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = {
    "WT": ["25869", "54795", "63180"],
    "HomMut": ["23037", "98219"],
    "Het": ["98220", "98221"],
}
# Batch-1 random-split baseline (from ~/classification.py)
BASELINE = {"bin_acc": 0.856, "bin_f1": 0.853, "tri_acc": 0.837, "tri_f1": 0.836}

LOG = []


def log(s=""):
    print(s)
    LOG.append(s)


def plot_cm(cm, names, title, path):
    plt.figure(figsize=(1.6 * len(names) + 3, 1.4 * len(names) + 2.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=names, yticklabels=names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    log(f"Saved confusion matrix to {path}")


def run_loso(X, labels, sids, batches, class_names, title, cm_path):
    """class_names order defines integer labels 0..k-1."""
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
        log(f"\n[Fold {fi}/{len(keep_samples)}] holding out sample {s} ({geno}, batches {bstr}): "
            f"test={int(te.sum())}, train={int(tr.sum())}")

        # Warn when a class has only one (or zero) training samples in this fold
        for ci, c in enumerate(class_names):
            n_s = len(set(sids[tr][y[tr] == ci].tolist()))
            if n_s <= 1:
                log(f"  WARNING: class {c} has only {n_s} training sample(s) in this fold "
                    f"({', '.join(sorted(set(sids[tr][y[tr] == ci].tolist()))) or 'none'})")

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            clf = LogisticRegression(max_iter=1000).fit(X[tr], y[tr])
            if any(issubclass(x.category, ConvergenceWarning) for x in w):
                log("  WARNING: LogisticRegression did not converge in 1000 iterations")
        pred = clf.predict(X[te])
        yt = y[te]
        f = dict(sample=s, genotype=geno, batches=bstr, n_test=int(te.sum()), n_train=int(tr.sum()),
                 acc=accuracy_score(yt, pred),
                 f1=f1_score(yt, pred, average="weighted", zero_division=0),
                 prec=precision_score(yt, pred, average="weighted", zero_division=0),
                 rec=recall_score(yt, pred, average="weighted", zero_division=0),
                 pred_counts=", ".join(f"{c}={int((pred == i).sum())}" for i, c in enumerate(class_names)))
        log(f"  acc={f['acc']:.4f}  f1={f['f1']:.4f}  prec={f['prec']:.4f}  rec={f['rec']:.4f}  "
            f"predicted: {f['pred_counts']}")
        folds.append(f)
        yt_all.append(yt)
        yp_all.append(pred)

    hdr = (f"{'Held out':<9} {'Genotype':<8} {'Batches':<18} {'N test':>6} {'N train':>7} "
           f"{'Acc':>7} {'F1(w)':>7} {'Prec(w)':>8} {'Rec(w)':>7}  Predicted as")
    log(f"\nPer-fold results - {title}")
    log(hdr)
    log("-" * (len(hdr) + 20))
    for f in folds:
        log(f"{f['sample']:<9} {f['genotype']:<8} {f['batches']:<18} {f['n_test']:>6} {f['n_train']:>7} "
            f"{f['acc']:>7.4f} {f['f1']:>7.4f} {f['prec']:>8.4f} {f['rec']:>7.4f}  {f['pred_counts']}")
    log("Note: each test fold holds a single genotype, so per-fold accuracy = recall for that sample\n"
        "and per-fold weighted precision is 1.0 whenever any image is correct (not informative).")

    n = np.array([f["n_test"] for f in folds])
    w_acc = float(np.average([f["acc"] for f in folds], weights=n))
    w_f1 = float(np.average([f["f1"] for f in folds], weights=n))
    yt_all, yp_all = np.concatenate(yt_all), np.concatenate(yp_all)
    pooled_f1 = f1_score(yt_all, yp_all, average="weighted", zero_division=0)
    log(f"\nOverall - {title}")
    log(f"  Weighted mean accuracy (by N test): {w_acc:.4f}")
    log(f"  Weighted mean F1 (by N test):       {w_f1:.4f}")
    log(f"  Unweighted mean accuracy:           {np.mean([f['acc'] for f in folds]):.4f}")
    log(f"  Pooled F1 weighted (all held-out predictions together): {pooled_f1:.4f}")
    log(f"  Chance level (uniform guess):       {1 / k:.4f}")
    log("\nPooled classification report:")
    log(classification_report(yt_all, yp_all, labels=list(range(k)), target_names=class_names,
                              digits=4, zero_division=0))
    cm = confusion_matrix(yt_all, yp_all, labels=list(range(k)))
    log("Combined confusion matrix (rows=true, cols=pred; " + ", ".join(class_names) + "):")
    log(np.array2string(cm))
    plot_cm(cm, class_names, f"LOSO all batches: {' vs '.join(class_names)}", cm_path)
    return dict(acc=w_acc, f1=w_f1, pooled_f1=pooled_f1)


def main():
    d = np.load(EMB_FILE, allow_pickle=False)
    X, labels, sids, batches = d["embeddings"], d["labels"], d["sample_ids"], d["batches"]
    log(f"Loaded {X.shape} embeddings from {EMB_FILE}")
    log("Model: LogisticRegression(max_iter=1000) on DinoV2 vitl14 CLS embeddings")

    print("\nTask 1: binary WT vs HomMut ...")
    r_bin = run_loso(X, labels, sids, batches, ["WT", "HomMut"],
                     "Task 1 - Binary LOSO: WT (0) vs HomMut (1)",
                     RES_DIR / "confusion_matrix_binary_loso.png")
    print("\nTask 2: 3-class WT vs HomMut vs Het ...")
    r_tri = run_loso(X, labels, sids, batches, ["WT", "HomMut", "Het"],
                     "Task 2 - 3-class LOSO: WT vs HomMut vs Het",
                     RES_DIR / "confusion_matrix_3class_loso.png")

    hdr = f"{'Method':<30} {'Binary accuracy':>16} {'Binary F1':>10} {'3-class accuracy':>17} {'3-class F1':>11}"
    log(f"\n{'=' * len(hdr)}\nTask 3 - Comparison\n{'=' * len(hdr)}")
    log(hdr)
    log("-" * len(hdr))
    log(f"{'Random split (batch1)':<30} {BASELINE['bin_acc']:>16.3f} {BASELINE['bin_f1']:>10.3f} "
        f"{BASELINE['tri_acc']:>17.3f} {BASELINE['tri_f1']:>11.3f}")
    log(f"{'LOSO all batches':<30} {r_bin['acc']:>16.3f} {r_bin['f1']:>10.3f} "
        f"{r_tri['acc']:>17.3f} {r_tri['f1']:>11.3f}")
    log(f"{'Chance (uniform)':<30} {0.5:>16.3f} {'':>10} {1 / 3:>17.3f} {'':>11}")
    log("LOSO F1 = weighted mean of per-fold weighted F1 (per-fold F1 is inflated because each fold\n"
        f"has one class); pooled F1 instead: binary {r_bin['pooled_f1']:.3f}, 3-class {r_tri['pooled_f1']:.3f}")

    out = RES_DIR / "classification_results_loso_all.txt"
    out.write_text("\n".join(LOG) + "\n")
    print(f"\nSaved full results to {out}")


if __name__ == "__main__":
    main()
