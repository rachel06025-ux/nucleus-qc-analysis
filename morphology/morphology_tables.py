#!/usr/bin/env python
"""WT vs HomMut morphology summary tables across batches."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

OUT_DIR = Path.home() / "Downloads" / "results_morphology_all"
IN_CSV = OUT_DIR / "morphology_features_all_batches.csv"
OUT_XLSX = OUT_DIR / "morphology_tables.xlsx"
OUT_CSV = OUT_DIR / "morphology_summary_table.csv"

FEATURES = [
    "circularity", "solidity", "aspect_ratio", "eccentricity",
    "dice_ellipse_nucleus", "invagination_pct", "max_invagination_depth_rel",
]


def fmt_ms(m, s):
    return f"{m:.3f} ± {s:.3f}"


def main():
    df = pd.read_csv(IN_CSV)
    df = df[df["label"].isin(["WT", "HomMut"])].copy()
    batches = sorted(df["batch"].unique())

    per_feature_tables = {}
    summary_rows = []

    for feat in FEATURES:
        g = df.groupby(["batch", "label"])[feat].agg(["count", "mean", "std"])
        rows = []
        mean_wt, mean_hm, ratios = [], [], []
        for b in batches:
            wt = g.loc[(b, "WT")]
            hm = g.loc[(b, "HomMut")]
            ratio = hm["mean"] / wt["mean"]
            mean_wt.append(wt["mean"])
            mean_hm.append(hm["mean"])
            ratios.append(ratio)
            rows.append({
                "batch": int(b),
                "n_WT": int(wt["count"]),
                "n_HomMut": int(hm["count"]),
                "mean_WT ± std_WT": fmt_ms(wt["mean"], wt["std"]),
                "mean_HomMut ± std_HomMut": fmt_ms(hm["mean"], hm["std"]),
                "ratio_HomMut_WT": round(ratio, 3),
            })
        per_feature_tables[feat] = pd.DataFrame(rows)

        ratios = np.array(ratios)
        n = len(ratios)
        mr = ratios.mean()
        sem = ratios.std(ddof=1) / np.sqrt(n)
        lo, hi = stats.t.interval(0.95, df=n - 1, loc=mr, scale=sem)
        p = stats.ttest_rel(mean_hm, mean_wt).pvalue
        summary_rows.append({
            "feature": feat,
            "mean_ratio_HomMut_WT": mr,
            "CI_low": lo,
            "CI_high": hi,
            "p_raw": p,
        })

    summary = pd.DataFrame(summary_rows)
    summary["p_BH"] = multipletests(summary["p_raw"], method="fdr_bh")[1]

    out = pd.DataFrame({
        "feature": summary["feature"],
        "mean_ratio_HomMut_WT": summary["mean_ratio_HomMut_WT"].map(lambda x: f"{x:.3f}"),
        "95% CI": [f"[{a:.3f}, {b:.3f}]" for a, b in zip(summary["CI_low"], summary["CI_high"])],
        "p_raw": summary["p_raw"].map(lambda x: f"{x:.2e}"),
        "p_BH": summary["p_BH"].map(lambda x: f"{x:.2e}"),
    })

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as xw:
        for feat, t in per_feature_tables.items():
            t.to_excel(xw, sheet_name=feat[:31], index=False)
        out.to_excel(xw, sheet_name="Summary", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) for c in col if c.value is not None)
                ws.column_dimensions[col[0].column_letter].width = width + 2

    out.to_csv(OUT_CSV, index=False)

    print(f"WT vs HomMut, n_batches = {len(batches)} (Het excluded)\n")
    print(out.to_string(index=False))
    print(f"\nSaved: {OUT_XLSX}\nSaved: {OUT_CSV}")


if __name__ == "__main__":
    main()
