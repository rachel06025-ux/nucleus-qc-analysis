#!/usr/bin/env python3
"""QC filter v6 for nucleus crops (v4 + cut-nucleus edge-strip filter).

Usage:
    ~/.venvs/qc/bin/python ~/qc_filter_v6.py [input_dir] [output_dir]
"""
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from openpyxl import Workbook

INPUT_DIR = Path("~/Downloads/batch1/crops").expanduser()
OUTPUT_DIR = Path("~/Downloads/batch1/qc_results_v6").expanduser()

MIN_DIM = 130
NUCLEUS_THRESH = 20
LAP_CONTOUR_MIN = 3.1
LAP_CONTOUR_MAX = 20.0
LAP_NUCLEUS_MIN = 2.5
LAP_CONTOUR_INTERIOR_MIN = 3.3
BLUE_MAX = 50.0
EDGE_STRIP = 5
EDGE_GRAY_THRESH = 20
CUT_MAX = 60.0

COLUMNS = [
    "filename", "width", "height", "min_dimension", "lap_nucleus", "lap_contour",
    "corner_blue_mean", "max_edge_strip", "pass_size", "pass_contour", "pass_interior",
    "pass_background", "pass_cut", "PASS", "fail_reasons",
]

KERNEL = np.ones((3, 3), np.uint8)


def masked_var(values, mask):
    vals = values[mask]
    return float(vals.var()) if vals.size else 0.0


def analyze(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return {"filename": path.name, "PASS": False, "fail_reasons": "unreadable"}, ["unreadable"]

    h, w = img.shape[:2]
    min_dim = min(w, h)
    reasons = []

    # 1. Size
    pass_size = min_dim >= MIN_DIM
    if not pass_size:
        reasons.append(f"too_small({min_dim}px)")

    # 2. Contour sharpness
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    nucleus = (gray > NUCLEUS_THRESH).astype(np.uint8)
    dilated = cv2.dilate(nucleus, KERNEL, iterations=2)
    eroded = cv2.erode(nucleus, KERNEL, iterations=2)
    contour = cv2.subtract(dilated, eroded).astype(bool)
    lap = cv2.Laplacian(gray, cv2.CV_64F)

    lap_contour = masked_var(lap, contour)
    pass_contour = True
    if lap_contour < LAP_CONTOUR_MIN:
        pass_contour = False
        reasons.append(f"blurry_contour({lap_contour:.3f})")
    elif lap_contour > LAP_CONTOUR_MAX:
        pass_contour = False
        reasons.append(f"noisy({lap_contour:.3f})")

    # 3. Interior sharpness (combined)
    lap_nucleus = masked_var(lap, nucleus.astype(bool))
    pass_interior = lap_nucleus >= LAP_NUCLEUS_MIN or lap_contour >= LAP_CONTOUR_INTERIOR_MIN
    if not pass_interior:
        reasons.append(f"blurry_inside({lap_nucleus:.3f})")

    # 4. Blue background (corners)
    blue = img[:, :, 0]
    ch = max(1, int(h * 0.10))
    cw = max(1, int(w * 0.10))
    corners = [
        blue[:ch, :cw], blue[:ch, w - cw:],
        blue[h - ch:, :cw], blue[h - ch:, w - cw:],
    ]
    corner_blue_mean = float(np.concatenate([c.ravel() for c in corners]).mean())
    pass_background = corner_blue_mean <= BLUE_MAX
    if not pass_background:
        reasons.append(f"blue_bg({corner_blue_mean:.1f})")

    # 5. Cut nucleus (edge strips)
    s = EDGE_STRIP
    strips = [gray[:s, :], gray[-s:, :], gray[:, :s], gray[:, -s:]]
    max_edge_strip = max(float((st > EDGE_GRAY_THRESH).mean()) for st in strips) * 100.0
    pass_cut = max_edge_strip <= CUT_MAX
    if not pass_cut:
        reasons.append(f"cut({max_edge_strip:.1f}%)")

    passed = pass_size and pass_contour and pass_interior and pass_background and pass_cut
    row = {
        "filename": path.name, "width": w, "height": h, "min_dimension": min_dim,
        "lap_nucleus": round(lap_nucleus, 4), "lap_contour": round(lap_contour, 4),
        "corner_blue_mean": round(corner_blue_mean, 2),
        "max_edge_strip": round(max_edge_strip, 2),
        "pass_size": pass_size, "pass_contour": pass_contour,
        "pass_interior": pass_interior, "pass_background": pass_background, "pass_cut": pass_cut,
        "PASS": passed, "fail_reasons": "; ".join(reasons),
    }
    return row, reasons


def main():
    in_dir = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else INPUT_DIR
    out_dir = Path(sys.argv[2]).expanduser() if len(sys.argv) > 2 else OUTPUT_DIR

    good_dir, bad_dir = out_dir / "good", out_dir / "bad"
    for d in (good_dir, bad_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)

    files = sorted(p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() == ".jpg")
    total = len(files)
    print(f"Processing {total} images from {in_dir}")

    rows = []
    reason_counts = Counter()
    n_pass = 0
    for i, path in enumerate(files, 1):
        try:
            row, reasons = analyze(path)
        except Exception as e:  # treat any processing failure as unreadable
            print(f"  error on {path.name}: {e}")
            row, reasons = {"filename": path.name, "PASS": False, "fail_reasons": "unreadable"}, ["unreadable"]
        rows.append(row)
        if row["PASS"]:
            n_pass += 1
            shutil.copy2(path, good_dir / path.name)
        else:
            shutil.copy2(path, bad_dir / path.name)
            for r in reasons:
                reason_counts[r.split("(")[0]] += 1
        if i % 100 == 0:
            print(f"  {i}/{total} processed")

    wb = Workbook()
    ws = wb.active
    ws.title = "qc_results_v6"
    ws.append(COLUMNS)
    for row in rows:
        ws.append([row.get(c, "") for c in COLUMNS])
    ws.freeze_panes = "A2"
    xlsx_path = out_dir / "qc_results_v6.xlsx"
    wb.save(xlsx_path)

    print("\n=== QC v6 summary ===")
    print(f"Total:  {total}")
    print(f"Passed: {n_pass}")
    print(f"Failed: {total - n_pass}")
    print("Fail reasons (an image can have several):")
    for reason, n in reason_counts.most_common():
        print(f"  {reason:<16} {n}")
    print(f"\nResults: {xlsx_path}")


if __name__ == "__main__":
    main()
