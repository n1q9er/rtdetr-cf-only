#!/usr/bin/env python3
"""
per_class_analysis.py
=====================
Generate paper-quality figures:
  (a) Per-class ground-truth instance distribution
  (b) Per-class AP comparison: Baseline vs Ours
  (c) Confusion matrix (optional)

Usage:
  # 1) Distribution only (no model needed)
  python per_class_analysis.py --data datasets/chip_defect_clean/data.yaml --dist-only

  # 2) Single model: distribution + per-class AP
  python per_class_analysis.py \
    --data datasets/chip_defect_clean/data.yaml \
    --weights runs/.../weights/best.pt \
    --split test --imgsz 640 --batch 8 --device 0

  # 3) Two-model comparison: Baseline vs Ours
  python per_class_analysis.py \
    --data datasets/chip_defect_clean/data.yaml \
    --weights-baseline runs/.../baseline/weights/best.pt \
    --weights-ours     runs/.../ours/weights/best.pt \
    --split test --imgsz 640 --batch 8 --device 0

  # 4) Manual mode (plot from CSV, no inference)
  python per_class_analysis.py --from-csv results.csv
"""

import argparse
import os
import sys
import csv
import json
from pathlib import Path
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


# ──────────────────────────────────────────────
# 1. Count GT boxes per class from label files
# ──────────────────────────────────────────────
def count_gt_boxes(label_dir, nc):
    """Scan all .txt files under label_dir, count boxes per class"""
    counter = Counter()
    label_dir = Path(label_dir)
    for f in label_dir.glob("*.txt"):
        for line in f.read_text().strip().split("\n"):
            line = line.strip()
            if not line:
                continue
            cls = int(line.split()[0])
            counter[cls] += 1
    return [counter.get(i, 0) for i in range(nc)]


# ──────────────────────────────────────────────
# 2. Run ultralytics validation to get per-class AP
# ──────────────────────────────────────────────
def evaluate_model(weights, data_yaml, split, imgsz, batch, device):
    """
    Returns dict:
      {
        "map50": float,
        "map50_95": float,
        "ap50_per_class": [float, ...],    # length = nc
        "ap50_95_per_class": [float, ...], # length = nc
        "confusion_matrix": np.ndarray or None,
      }
    """
    try:
        from ultralytics import RTDETR, YOLO
    except ImportError:
        print("ERROR: Please install ultralytics: pip install ultralytics")
        sys.exit(1)

    # Try loading as RTDETR, fallback to YOLO
    try:
        model = RTDETR(weights)
    except Exception:
        model = YOLO(weights)

    print(f"\n{'='*60}")
    print(f"  Evaluating model: {weights}")
    print(f"  Dataset:   {data_yaml}")
    print(f"  Split:     {split}  |  imgsz: {imgsz}  |  batch: {batch}")
    print(f"{'='*60}\n")

    results = model.val(
        data=data_yaml,
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
        plots=True,       # auto-generates confusion matrix etc.
        save_json=False,
        verbose=True,
    )

    # ultralytics results object
    # results.box.maps   -> per-class AP50-95  (ndarray)
    # results.box.map50  -> mAP50             (float)
    # results.box.map    -> mAP50-95          (float)
    # results.box.ap50   -> per-class AP50    (ndarray)
    out = {
        "map50": float(results.box.map50),
        "map50_95": float(results.box.map),
    }

    # per-class AP50-95
    if hasattr(results.box, "maps") and results.box.maps is not None:
        out["ap50_95_per_class"] = [float(x) for x in results.box.maps]
    else:
        out["ap50_95_per_class"] = []

    # per-class AP50
    if hasattr(results.box, "ap50") and results.box.ap50 is not None:
        out["ap50_per_class"] = [float(x) for x in results.box.ap50]
    elif hasattr(results.box, "all_ap") and results.box.all_ap is not None:
        # all_ap shape: (nc, 10) — 10 IoU thresholds, col 0 = IoU=0.5
        all_ap = np.array(results.box.all_ap)
        if all_ap.ndim == 2 and all_ap.shape[1] >= 1:
            out["ap50_per_class"] = [float(x) for x in all_ap[:, 0]]
        else:
            out["ap50_per_class"] = out["ap50_95_per_class"]
    else:
        # fallback: use ap50_95
        out["ap50_per_class"] = out["ap50_95_per_class"]

    # Confusion matrix (ultralytics internal)
    out["confusion_matrix"] = None
    if hasattr(results, "confusion_matrix") and results.confusion_matrix is not None:
        cm = results.confusion_matrix
        if hasattr(cm, "matrix"):
            out["confusion_matrix"] = np.array(cm.matrix)

    return out


# ──────────────────────────────────────────────
# 3. Plot
# ──────────────────────────────────────────────
def set_style():
    """Unified paper style"""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
    })


def plot_class_distribution(ax, class_names, gt_counts, title="(a) Ground-Truth Instances per Class"):
    """Bar chart: GT boxes per class"""
    colors = plt.cm.Set2(np.linspace(0, 1, len(class_names)))
    bars = ax.bar(range(len(class_names)), gt_counts, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_ylabel("Number of Instances")
    ax.set_title(title)
    # Label values on top of bars
    for bar, cnt in zip(bars, gt_counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(gt_counts) * 0.01,
                str(cnt), ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, max(gt_counts) * 1.15)


def plot_ap_comparison(ax, class_names, ap_baseline, ap_ours=None,
                       metric_name="AP50-95", title="(b) Per-Class AP: Baseline vs Ours"):
    """Grouped bar chart: Baseline vs Ours per-class AP"""
    x = np.arange(len(class_names))
    width = 0.35 if ap_ours is not None else 0.5

    if ap_ours is not None:
        bars1 = ax.bar(x - width / 2, ap_baseline, width, label="Baseline",
                       color="#4C72B0", edgecolor="black", linewidth=0.5)
        bars2 = ax.bar(x + width / 2, ap_ours, width, label="Ours",
                       color="#DD8452", edgecolor="black", linewidth=0.5)
        all_bars = [(bars1, ap_baseline), (bars2, ap_ours)]
        ax.legend(loc="lower right")
    else:
        bars1 = ax.bar(x, ap_baseline, width, label="Model",
                       color="#4C72B0", edgecolor="black", linewidth=0.5)
        all_bars = [(bars1, ap_baseline)]

    # Label values
    for bars, vals in all_bars:
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_ylabel(metric_name)
    ax.set_title(title)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))


def plot_confusion_matrix(ax, cm, class_names, title="(c) Confusion Matrix (Normalized)"):
    """
    cm: (nc, nc) or (nc+1, nc+1) with background class
    Only show nc×nc part (inter-class confusion)
    """
    nc = len(class_names)
    cm_cls = cm[:nc, :nc].copy()

    # Normalize by row (true class)
    row_sums = cm_cls.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    cm_norm = cm_cls / row_sums

    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(nc))
    ax.set_yticks(range(nc))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    # Write values
    thresh = cm_norm.max() / 2
    for i in range(nc):
        for j in range(nc):
            val = cm_norm[i, j]
            raw = int(cm_cls[i, j])
            color = "white" if val > thresh else "black"
            ax.text(j, i, f"{val:.2f}\n({raw})", ha="center", va="center",
                    fontsize=7, color=color)

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


# ──────────────────────────────────────────────
# 4. CSV read/write (manual mode / save results)
# ──────────────────────────────────────────────
def save_csv(path, class_names, gt_counts, ap_baseline, ap_ours=None):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["class_name", "gt_count", "ap_baseline"]
        if ap_ours is not None:
            header.append("ap_ours")
        w.writerow(header)
        for i in range(len(class_names)):
            row = [class_names[i], gt_counts[i], f"{ap_baseline[i]:.6f}"]
            if ap_ours is not None:
                row.append(f"{ap_ours[i]:.6f}")
            w.writerow(row)
    print(f"  📄 CSV saved: {path}")


def load_csv(path):
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    class_names = [r["class_name"] for r in rows]
    gt_counts = [int(r["gt_count"]) for r in rows]
    ap_baseline = [float(r["ap_baseline"]) for r in rows]
    ap_ours = None
    if "ap_ours" in rows[0]:
        ap_ours = [float(r["ap_ours"]) for r in rows]
    return class_names, gt_counts, ap_baseline, ap_ours


# ──────────────────────────────────────────────
# 5. Read class info & label paths from data.yaml
# ──────────────────────────────────────────────
def parse_data_yaml(yaml_path):
    try:
        import yaml
    except ImportError:
        print("ERROR: pyyaml required: pip install pyyaml")
        sys.exit(1)

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    base_path = cfg.get("path", str(Path(yaml_path).parent))
    nc = cfg["nc"]
    names_raw = cfg["names"]
    if isinstance(names_raw, dict):
        names = [names_raw[i] for i in range(nc)]
    elif isinstance(names_raw, list):
        names = names_raw[:nc]
    else:
        names = [f"class_{i}" for i in range(nc)]

    # Build label directories for each split
    label_dirs = {}
    for split in ["train", "val", "test"]:
        if split in cfg:
            img_rel = cfg[split]
            lbl_rel = img_rel.replace("images", "labels")
            label_dirs[split] = str(Path(base_path) / lbl_rel)

    return base_path, nc, names, label_dirs


# ──────────────────────────────────────────────
# 6. Main workflow
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Per-class AP plot + class distribution + confusion matrix")

    # Dataset
    parser.add_argument("--data", type=str, default=None,
                        help="Path to data.yaml")

    # Model weights
    parser.add_argument("--weights", type=str, default=None,
                        help="Single model weights (lower priority than --weights-baseline/ours)")
    parser.add_argument("--weights-baseline", type=str, default=None,
                        help="Baseline model weights")
    parser.add_argument("--weights-ours", type=str, default=None,
                        help="Improved model weights")

    # Evaluation params
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", type=str, default="0")

    # Mode
    parser.add_argument("--dist-only", action="store_true",
                        help="Only plot class distribution, skip model inference")
    parser.add_argument("--from-csv", type=str, default=None,
                        help="Read data from CSV and plot directly (skip inference)")
    parser.add_argument("--no-confusion", action="store_true",
                        help="Skip confusion matrix")

    # Output
    parser.add_argument("--outdir", type=str, default="figures/per_class_analysis")
    parser.add_argument("--metric", type=str, default="ap50_95",
                        choices=["ap50", "ap50_95"],
                        help="Which AP metric to use for plotting")

    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    set_style()

    # ──── Mode A: Plot from CSV ────
    if args.from_csv:
        print(f"  Loading from CSV: {args.from_csv}")
        class_names, gt_counts, ap_baseline, ap_ours = load_csv(args.from_csv)
        has_ours = ap_ours is not None
        cm_data = None

    # ──── Mode B: Distribution only ────
    elif args.dist_only:
        assert args.data, "--data is required"
        base_path, nc, class_names, label_dirs = parse_data_yaml(args.data)

        # Counting GT boxes for all splits
        total_counts = [0] * nc
        for split_name, lbl_dir in label_dirs.items():
            counts = count_gt_boxes(lbl_dir, nc)
            print(f"  {split_name}: {dict(enumerate(counts))}")
            for i in range(nc):
                total_counts[i] += counts[i]

        gt_counts = total_counts
        ap_baseline = None
        ap_ours = None
        has_ours = False
        cm_data = None

    # ──── Mode C: Run model evaluation ────
    else:
        assert args.data, "--data is required"
        base_path, nc, class_names, label_dirs = parse_data_yaml(args.data)

        # Count GT boxes
        total_counts = [0] * nc
        for split_name, lbl_dir in label_dirs.items():
            counts = count_gt_boxes(lbl_dir, nc)
            for i in range(nc):
                total_counts[i] += counts[i]
        gt_counts = total_counts

        # Determining which models to evaluate
        if args.weights_baseline and args.weights_ours:
            # Two-model comparison
            res_base = evaluate_model(args.weights_baseline, args.data,
                                      args.split, args.imgsz, args.batch, args.device)
            res_ours = evaluate_model(args.weights_ours, args.data,
                                      args.split, args.imgsz, args.batch, args.device)

            key = "ap50_per_class" if args.metric == "ap50" else "ap50_95_per_class"
            ap_baseline = res_base[key]
            ap_ours = res_ours[key]
            has_ours = True
            cm_data = res_ours.get("confusion_matrix")

        elif args.weights_baseline or args.weights:
            # Single model
            w = args.weights_baseline or args.weights
            res = evaluate_model(w, args.data,
                                 args.split, args.imgsz, args.batch, args.device)

            key = "ap50_per_class" if args.metric == "ap50" else "ap50_95_per_class"
            ap_baseline = res[key]
            ap_ours = None
            has_ours = False
            cm_data = res.get("confusion_matrix")

        else:
            print("ERROR: Please specify --weights or --weights-baseline/--weights-ours")
            sys.exit(1)

    # ──────────────────────────────────────────
    # Print summary
    # ──────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Summary")
    print(f"{'='*60}")
    metric_label = "AP50" if args.metric == "ap50" else "AP50-95"
    header = f"  {'Class':<30s} {'GT Count':>8s}"
    if ap_baseline:
        header += f"  {'Baseline':>10s}"
    if has_ours and ap_ours:
        header += f"  {'Ours':>10s}  {'Δ':>8s}"
    print(header)
    print("  " + "-" * 80)

    for i in range(len(class_names)):
        row = f"  {class_names[i]:<30s} {gt_counts[i]:>8d}"
        if ap_baseline:
            row += f"  {ap_baseline[i]:>10.4f}"
        if has_ours and ap_ours:
            delta = ap_ours[i] - ap_baseline[i]
            sign = "+" if delta >= 0 else ""
            row += f"  {ap_ours[i]:>10.4f}  {sign}{delta:>7.4f}"
        print(row)

    if ap_baseline:
        mean_base = np.mean(ap_baseline)
        row = f"\n  {'mAP (mean)':<30s} {'':>8s}  {mean_base:>10.4f}"
        if has_ours and ap_ours:
            mean_ours = np.mean(ap_ours)
            delta = mean_ours - mean_base
            sign = "+" if delta >= 0 else ""
            row += f"  {mean_ours:>10.4f}  {sign}{delta:>7.4f}"
        print(row)

    # ──────────────────────────────────────────
    # Plot
    # ──────────────────────────────────────────
    has_cm = (cm_data is not None) and (not args.no_confusion)
    has_ap = ap_baseline is not None and len(ap_baseline) > 0

    # Determine subplot layout
    if has_ap and has_cm:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
        ax_dist, ax_ap, ax_cm = axes
    elif has_ap:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        ax_dist, ax_ap = axes
        ax_cm = None
    else:
        fig, ax_dist = plt.subplots(1, 1, figsize=(7, 5.5))
        ax_ap = None
        ax_cm = None

    # (a) Class Distribution
    plot_class_distribution(ax_dist, class_names, gt_counts)

    # (b) Per-Class AP
    if ax_ap is not None and has_ap:
        plot_ap_comparison(ax_ap, class_names, ap_baseline, ap_ours,
                           metric_name=metric_label)

    # (c) Confusion Matrix
    if ax_cm is not None and has_cm:
        plot_confusion_matrix(ax_cm, cm_data, class_names)

    plt.tight_layout()

    # Save
    out_png = os.path.join(args.outdir, "per_class_analysis.png")
    out_pdf = os.path.join(args.outdir, "per_class_analysis.pdf")
    fig.savefig(out_png)
    fig.savefig(out_pdf)
    plt.close(fig)
    print(f"\n  📊 Figures saved:")
    print(f"     {out_png}")
    print(f"     {out_pdf}")

    # Save CSV (for --from-csv reuse)
    if ap_baseline:
        csv_path = os.path.join(args.outdir, "per_class_results.csv")
        save_csv(csv_path, class_names, gt_counts, ap_baseline, ap_ours)

    # Save JSON (complete data backup)
    json_data = {
        "class_names": class_names,
        "gt_counts": gt_counts,
        "metric": args.metric,
    }
    if ap_baseline:
        json_data["ap_baseline"] = ap_baseline
    if ap_ours:
        json_data["ap_ours"] = ap_ours
    json_path = os.path.join(args.outdir, "per_class_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=2)
    print(f"  📄 JSON saved: {json_path}")

    print(f"\n{'='*60}")
    print("  Done!")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
