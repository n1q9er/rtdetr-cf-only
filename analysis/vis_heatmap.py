#!/usr/bin/env python3
"""
vis_heatmap.py  —  v4 论文级热力图可视化
特性:
  1. EigenCAM (PCA主成分) 生成高质量热力图
  2. Matplotlib 论文排版，直接可投稿
  3. 多种布局：单图对比 / 多图汇总页
  4. 百分位裁剪 + 高斯平滑 → 聚焦关键区域
  5. 自动对齐 Baseline / Ours 的 hook 层
"""

import os
import sys
import cv2
import torch
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter

import matplotlib
matplotlib.use("Agg")  # 无 GUI 后端
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable

from vis_config import (
    BASELINE_WEIGHTS, OURS_WEIGHTS, TEST_IMAGE_DIR, TEST_LABEL_DIR,
    DIR_HEATMAP, DIR_SUMMARY, CLASS_NAMES,
    CONF_THRESH, IMG_SIZE, SELECTED_IMAGES, MAX_SHOW,
    check_paths,
)

# ========================= 全局样式 =========================
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "figure.dpi": 200,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

# 热力图调色板 (可选: "jet", "inferno", "turbo", "magma", "hot")
CMAP = "jet"

# 热力图透明度
ALPHA = 0.55

# 高斯平滑 sigma（越大越平滑）
SMOOTH_SIGMA = 2.0

# 百分位裁剪（去掉极端值，让热力图对比更鲜明）
CLIP_PERCENTILE_LOW = 2
CLIP_PERCENTILE_HIGH = 98


# ============================================================
# 模型加载
# ============================================================

def load_model(weights_path):
    try:
        from ultralytics import RTDETR
        model = RTDETR(weights_path)
        print(f"  ✅ RT-DETR: {weights_path}")
        return model
    except Exception:
        pass
    try:
        from ultralytics import YOLO
        model = YOLO(weights_path)
        print(f"  ✅ YOLO: {weights_path}")
        return model
    except Exception as e:
        print(f"  ❌ 加载失败: {e}")
        sys.exit(1)


# ============================================================
# EigenCAM 特征热力图提取器
# ============================================================

class EigenCAMExtractor:
    """
    EigenCAM: 对特征图做 PCA，取第一主成分作为激活图
    比简单 channel mean 效果好得多，接近 Grad-CAM 但不需要梯度
    """

    def __init__(self, model_wrapper, target_layers=None, layer_keywords=None):
        self.wrapper = model_wrapper
        self.model   = model_wrapper.model
        self.features = {}
        self.hooks    = []

        # --- 扫描所有 Conv2d ---
        self._all_conv_layers = []
        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                self._all_conv_layers.append((name, module))

        hooked = set()

        # 优先：精确层名
        if target_layers:
            for name, module in self.model.named_modules():
                if name in target_layers and name not in hooked:
                    h = module.register_forward_hook(self._make_hook(name))
                    self.hooks.append(h)
                    hooked.add(name)

        # 其次：关键词匹配
        if not self.hooks:
            if layer_keywords is None:
                layer_keywords = [
                    "ec.conv", "sc.conv",
                    "aifi", "ccfm", "RepC3",
                    "backbone", "neck", "encoder", "fpn", "pan",
                    "layer4", "layer3", "layer2",
                    "sppf", "SPPF", "attention", "cbam",
                    "ELA", "CoordFeat", "cf_ela",
                ]
            for name, module in self.model.named_modules():
                for kw in layer_keywords:
                    if kw.lower() in name.lower() and name not in hooked:
                        h = module.register_forward_hook(self._make_hook(name))
                        self.hooks.append(h)
                        hooked.add(name)
                        break

        # fallback: backbone Conv2d
        if not self.hooks:
            print("  ⚠️ fallback → backbone Conv2d")
            backbone_convs = [
                (n, m) for n, m in self._all_conv_layers
                if n.split(".")[0].isdigit() and int(n.split(".")[0]) <= 12
            ]
            if not backbone_convs:
                backbone_convs = self._all_conv_layers
            for name, module in backbone_convs[-8:]:
                h = module.register_forward_hook(self._make_hook(name))
                self.hooks.append(h)
                hooked.add(name)

        print(f"  📌 已 hook {len(self.hooks)} 个层: {sorted(hooked)}")

    def _make_hook(self, name):
        def hook_fn(module, inp, out):
            if isinstance(out, torch.Tensor) and out.dim() == 4:
                self.features[name] = out.detach().cpu()
            elif isinstance(out, (list, tuple)):
                for o in out:
                    if isinstance(o, torch.Tensor) and o.dim() == 4:
                        self.features[name] = o.detach().cpu()
                        break
        return hook_fn

    @staticmethod
    def _eigen_cam(feat_4d):
        """
        EigenCAM: (1, C, H, W) → (H, W)
        将 C 个通道展平为 (C, H*W) 矩阵，SVD 取第一主成分
        """
        feat = feat_4d.squeeze(0).numpy()  # (C, H, W)
        C, H, W = feat.shape
        reshaped = feat.reshape(C, H * W)   # (C, H*W)

        # 中心化
        mean = reshaped.mean(axis=1, keepdims=True)
        centered = reshaped - mean

        # SVD → 第一主成分
        try:
            U, S, Vt = np.linalg.svd(centered, full_matrices=False)
            # 投影到第一主成分方向
            cam = (U[:, 0:1].T @ centered).reshape(H, W)
        except np.linalg.LinAlgError:
            # SVD 失败，退回 channel mean
            cam = feat.mean(axis=0)

        # 取绝对值 + 归一化
        cam = np.abs(cam)
        return cam

    @staticmethod
    def _normalize_cam(cam, smooth_sigma=SMOOTH_SIGMA,
                       plow=CLIP_PERCENTILE_LOW,
                       phigh=CLIP_PERCENTILE_HIGH):
        """高斯平滑 + 百分位裁剪 + 归一化到 [0,1]"""
        if smooth_sigma > 0:
            cam = gaussian_filter(cam, sigma=smooth_sigma)

        vmin = np.percentile(cam, plow)
        vmax = np.percentile(cam, phigh)
        cam = np.clip(cam, vmin, vmax)

        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.astype(np.float32)

    def extract(self, img_path):
        """推理 + 收集特征"""
        self.features.clear()
        results = self.wrapper.predict(
            source=str(img_path),
            imgsz=IMG_SIZE,
            conf=CONF_THRESH,
            save=False,
            verbose=False,
        )
        return results

    def get_cam(self, target_h, target_w):
        """
        融合所有 hook 到的特征 → 归一化 CAM (H, W)
        """
        if not self.features:
            return None

        # 按空间分辨率排序（低 → 高语义权重）
        sorted_feats = sorted(
            self.features.items(),
            key=lambda x: x[1].shape[2] * x[1].shape[3],
            reverse=True
        )

        fused = np.zeros((target_h, target_w), dtype=np.float64)
        total_w = 0.0

        for idx, (name, feat) in enumerate(sorted_feats):
            cam = self._eigen_cam(feat)
            cam = cv2.resize(cam, (target_w, target_h),
                             interpolation=cv2.INTER_LINEAR)
            weight = (idx + 1) / len(sorted_feats)
            fused += cam * weight
            total_w += weight

        if total_w > 0:
            fused /= total_w

        fused = self._normalize_cam(fused)
        return fused

    def cleanup(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self.features.clear()


# ============================================================
# 读取 YOLO 格式 Ground Truth
# ============================================================

def load_gt_boxes(label_path, img_w, img_h):
    """读取 YOLO 格式标签，返回 [(cls_id, x1, y1, x2, y2), ...]"""
    boxes = []
    if label_path and Path(label_path).exists():
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    cx, cy, bw, bh = map(float, parts[1:5])
                    x1 = int((cx - bw / 2) * img_w)
                    y1 = int((cy - bh / 2) * img_h)
                    x2 = int((cx + bw / 2) * img_w)
                    y2 = int((cy + bh / 2) * img_h)
                    boxes.append((cls_id, x1, y1, x2, y2))
    return boxes


def get_det_boxes(results):
    """从 ultralytics Results 提取检测框"""
    boxes = []
    if results and len(results) > 0:
        r = results[0]
        if r.boxes is not None and len(r.boxes) > 0:
            for box, conf, cls_id in zip(
                r.boxes.xyxy.cpu().numpy(),
                r.boxes.conf.cpu().numpy(),
                r.boxes.cls.cpu().numpy().astype(int)
            ):
                boxes.append((cls_id, conf, *box.astype(int)))
    return boxes


# ============================================================
# 论文级可视化函数
# ============================================================

def plot_single_comparison(img_rgb, cam_bl, cam_ou, gt_boxes,
                           det_bl, det_ou, img_name, save_path):
    """
    单张图的论文级对比布局:
    (a) Input + GT  |  (b) Baseline Heatmap  |  (c) Ours Heatmap
                    |  (d) Baseline Det      |  (e) Ours Det
    """
    h, w = img_rgb.shape[:2]

    fig = plt.figure(figsize=(18, 10))
    gs = gridspec.GridSpec(2, 3, hspace=0.15, wspace=0.08,
                           height_ratios=[1, 1])

    # ---- (a) 原图 + GT ----
    ax_orig = fig.add_subplot(gs[0, 0])
    ax_orig.imshow(img_rgb)
    for (cls_id, x1, y1, x2, y2) in gt_boxes:
        label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"cls{cls_id}"
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                          linewidth=2, edgecolor="lime",
                          facecolor="none", linestyle="--")
        ax_orig.add_patch(rect)
        ax_orig.text(x1, y1 - 4, label, fontsize=8,
                     color="white", fontweight="bold",
                     bbox=dict(facecolor="green", alpha=0.7, pad=1))
    ax_orig.set_title("(a) Input + GT", fontsize=13)
    ax_orig.axis("off")

    # ---- (b) Baseline Heatmap ----
    ax_hbl = fig.add_subplot(gs[0, 1])
    ax_hbl.imshow(img_rgb)
    if cam_bl is not None:
        im_bl = ax_hbl.imshow(cam_bl, cmap=CMAP, alpha=ALPHA,
                               vmin=0, vmax=1)
    ax_hbl.set_title("(b) Baseline Heatmap", fontsize=13)
    ax_hbl.axis("off")

    # ---- (c) Ours Heatmap ----
    ax_hou = fig.add_subplot(gs[0, 2])
    ax_hou.imshow(img_rgb)
    if cam_ou is not None:
        im_ou = ax_hou.imshow(cam_ou, cmap=CMAP, alpha=ALPHA,
                               vmin=0, vmax=1)
    ax_hou.set_title("(c) Ours Heatmap", fontsize=13)
    ax_hou.axis("off")

    # ---- (d) Baseline 检测 ----
    ax_dbl = fig.add_subplot(gs[1, 1])
    ax_dbl.imshow(img_rgb)
    for (cls_id, conf, x1, y1, x2, y2) in det_bl:
        label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"cls{cls_id}"
        txt = f"{label} {conf:.2f}"
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                          linewidth=2, edgecolor="cyan", facecolor="none")
        ax_dbl.add_patch(rect)
        ax_dbl.text(x1, y1 - 4, txt, fontsize=7, color="white",
                    bbox=dict(facecolor="dodgerblue", alpha=0.8, pad=1))
    ax_dbl.set_title("(d) Baseline Detection", fontsize=13)
    ax_dbl.axis("off")

    # ---- (e) Ours 检测 ----
    ax_dou = fig.add_subplot(gs[1, 2])
    ax_dou.imshow(img_rgb)
    for (cls_id, conf, x1, y1, x2, y2) in det_ou:
        label = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"cls{cls_id}"
        txt = f"{label} {conf:.2f}"
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                          linewidth=2, edgecolor="orange", facecolor="none")
        ax_dou.add_patch(rect)
        ax_dou.text(x1, y1 - 4, txt, fontsize=7, color="white",
                    bbox=dict(facecolor="darkorange", alpha=0.8, pad=1))
    ax_dou.set_title("(e) Ours Detection", fontsize=13)
    ax_dou.axis("off")

    # ---- (f) 信息面板 ----
    ax_info = fig.add_subplot(gs[1, 0])
    ax_info.axis("off")
    info_text = (
        f"Image: {img_name}\n"
        f"Size: {w}×{h}\n\n"
        f"GT objects: {len(gt_boxes)}\n"
        f"Baseline det: {len(det_bl)}\n"
        f"Ours det: {len(det_ou)}\n\n"
        f"Heatmap: EigenCAM\n"
        f"Colormap: {CMAP}\n"
        f"α = {ALPHA}"
    )
    ax_info.text(0.1, 0.85, info_text, transform=ax_info.transAxes,
                 fontsize=11, verticalalignment="top",
                 fontfamily="monospace",
                 bbox=dict(boxstyle="round,pad=0.5",
                           facecolor="lightyellow", alpha=0.9))

    # ---- Colorbar ----
    if cam_ou is not None:
        cbar_ax = fig.add_axes([0.92, 0.55, 0.015, 0.35])
        cbar = fig.colorbar(im_ou, cax=cbar_ax)
        cbar.set_label("Activation", fontsize=10)

    fig.savefig(save_path, facecolor="white")
    plt.close(fig)


def plot_heatmap_only_comparison(img_rgb, cam_bl, cam_ou,
                                  img_name, save_path):
    """
    极简三列对比（最适合放论文正文）:
    Input  |  Baseline  |  Ours
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Input
    axes[0].imshow(img_rgb)
    axes[0].set_title("Input", fontsize=14, fontweight="bold")
    axes[0].axis("off")

    # Baseline
    axes[1].imshow(img_rgb)
    if cam_bl is not None:
        axes[1].imshow(cam_bl, cmap=CMAP, alpha=ALPHA, vmin=0, vmax=1)
    axes[1].set_title("Baseline", fontsize=14, fontweight="bold")
    axes[1].axis("off")

    # Ours
    axes[2].imshow(img_rgb)
    if cam_ou is not None:
        im = axes[2].imshow(cam_ou, cmap=CMAP, alpha=ALPHA, vmin=0, vmax=1)
    axes[2].set_title("Ours (SCALE-RTDETR)", fontsize=14, fontweight="bold")
    axes[2].axis("off")

    # Colorbar
    if cam_ou is not None:
        cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.7])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label("Activation Intensity", fontsize=10)

    fig.suptitle(img_name, fontsize=10, color="gray", y=0.02)
    fig.savefig(save_path, facecolor="white")
    plt.close(fig)


def plot_multi_image_grid(all_data, save_path, max_rows=6):
    """
    多图汇总页 (论文 Figure 用):
    每行一张图: Input | Baseline Heatmap | Ours Heatmap
    """
    n = min(len(all_data), max_rows)
    if n == 0:
        return

    fig, axes = plt.subplots(n, 3, figsize=(15, 4.5 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Input", "Baseline", "Ours (SCALE-RTDETR)"]

    for row in range(n):
        item = all_data[row]
        img_rgb = item["img_rgb"]
        cam_bl  = item["cam_bl"]
        cam_ou  = item["cam_ou"]
        name    = item["name"]

        # Input
        axes[row, 0].imshow(img_rgb)
        axes[row, 0].set_ylabel(name, fontsize=9, rotation=0,
                                 labelpad=80, va="center")
        axes[row, 0].axis("off")

        # Baseline
        axes[row, 1].imshow(img_rgb)
        if cam_bl is not None:
            axes[row, 1].imshow(cam_bl, cmap=CMAP, alpha=ALPHA,
                                 vmin=0, vmax=1)
        axes[row, 1].axis("off")

        # Ours
        axes[row, 2].imshow(img_rgb)
        if cam_ou is not None:
            im = axes[row, 2].imshow(cam_ou, cmap=CMAP, alpha=ALPHA,
                                      vmin=0, vmax=1)
        axes[row, 2].axis("off")

    # 列标题只在第一行
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=14, fontweight="bold", pad=10)

    # Colorbar
    cbar_ax = fig.add_axes([0.93, 0.15, 0.012, 0.7])
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax)
    cbar.set_label("Activation Intensity", fontsize=11)

    fig.suptitle("Feature Activation Heatmap Comparison",
                 fontsize=16, fontweight="bold", y=0.98)
    plt.subplots_adjust(hspace=0.08, wspace=0.05)

    fig.savefig(save_path, facecolor="white")
    plt.close(fig)
    print(f"  📊 汇总图已保存: {save_path}")


def plot_pure_heatmap_grid(all_data, save_path, max_rows=6):
    """
    纯热力图对比 (不叠加原图，更直观看激活差异):
    每行: Baseline Heat | Ours Heat | Difference
    """
    n = min(len(all_data), max_rows)
    if n == 0:
        return

    fig, axes = plt.subplots(n, 3, figsize=(14, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["Baseline Activation", "Ours Activation",
                  "Difference (Ours − Baseline)"]

    for row in range(n):
        item = all_data[row]
        cam_bl = item["cam_bl"]
        cam_ou = item["cam_ou"]
        name   = item["name"]

        if cam_bl is None:
            cam_bl = np.zeros((100, 100), dtype=np.float32)
        if cam_ou is None:
            cam_ou = np.zeros((100, 100), dtype=np.float32)

        # 保证尺寸一致
        h = max(cam_bl.shape[0], cam_ou.shape[0])
        w = max(cam_bl.shape[1], cam_ou.shape[1])
        cam_bl_r = cv2.resize(cam_bl, (w, h))
        cam_ou_r = cv2.resize(cam_ou, (w, h))

        # Baseline
        axes[row, 0].imshow(cam_bl_r, cmap=CMAP, vmin=0, vmax=1)
        axes[row, 0].set_ylabel(name, fontsize=9, rotation=0,
                                 labelpad=80, va="center")
        axes[row, 0].axis("off")

        # Ours
        axes[row, 1].imshow(cam_ou_r, cmap=CMAP, vmin=0, vmax=1)
        axes[row, 1].axis("off")

        # Difference (Ours - Baseline)
        diff = cam_ou_r.astype(np.float64) - cam_bl_r.astype(np.float64)
        axes[row, 2].imshow(diff, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
        axes[row, 2].axis("off")

    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=13, fontweight="bold", pad=10)

    # Colorbars
    sm1 = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1))
    sm1.set_array([])
    cbar1_ax = fig.add_axes([0.62, 0.06, 0.015, 0.03])
    # 不加了，太挤

    sm2 = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-0.5, 0.5))
    sm2.set_array([])
    cbar2_ax = fig.add_axes([0.93, 0.15, 0.012, 0.7])
    cbar2 = fig.colorbar(sm2, cax=cbar2_ax)
    cbar2.set_label("Ours − Baseline", fontsize=10)

    fig.suptitle("Activation Difference Analysis",
                 fontsize=16, fontweight="bold", y=0.98)
    plt.subplots_adjust(hspace=0.08, wspace=0.05)

    fig.savefig(save_path, facecolor="white")
    plt.close(fig)
    print(f"  📊 差异图已保存: {save_path}")


# ============================================================
# 主流程
# ============================================================

def main():
    print("=" * 60)
    print("  🔥 vis_heatmap.py  v4 — 论文级热力图可视化")
    print("=" * 60)

    check_paths()
    os.makedirs(DIR_HEATMAP, exist_ok=True)
    os.makedirs(DIR_SUMMARY, exist_ok=True)

    # ---------- 加载模型 ----------
    print("\n📦 加载模型 ...")
    model_bl = load_model(BASELINE_WEIGHTS)
    model_ou = load_model(OURS_WEIGHTS)

    # ---------- 创建 EigenCAM 提取器 ----------
    print("\n🔧 创建 EigenCAM 提取器 ...")
    COMMON_BACKBONE_LAYERS = ["9.ec.conv", "7.ec.conv", "5.ec.conv"]

    print("  [Baseline]")
    extractor_bl = EigenCAMExtractor(model_bl,
                                      target_layers=COMMON_BACKBONE_LAYERS)
    print("  [Ours]")
    extractor_ou = EigenCAMExtractor(model_ou,
                                      target_layers=COMMON_BACKBONE_LAYERS)

    # ---------- 收集图片 ----------
    if SELECTED_IMAGES:
        img_list = [Path(TEST_IMAGE_DIR) / n for n in SELECTED_IMAGES
                    if (Path(TEST_IMAGE_DIR) / n).exists()]
    else:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        img_list = sorted([
            p for p in Path(TEST_IMAGE_DIR).iterdir()
            if p.suffix.lower() in exts
        ])

    if MAX_SHOW and MAX_SHOW > 0:
        img_list = img_list[:MAX_SHOW]

    print(f"\n🖼️  共 {len(img_list)} 张图片\n")

    if not img_list:
        print("❌ 未找到图片")
        extractor_bl.cleanup()
        extractor_ou.cleanup()
        return

    all_data = []  # 汇总页用

    # ---------- 逐图处理 ----------
    for idx, img_path in enumerate(img_list, 1):
        img_name = img_path.name
        stem = img_path.stem
        print(f"{'─' * 50}")
        print(f"  [{idx}/{len(img_list)}] {img_name}")

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            print(f"    ⚠️ 读取失败，跳过")
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_bgr.shape[:2]

        # GT 标签
        label_path = Path(TEST_LABEL_DIR) / f"{stem}.txt"
        gt_boxes = load_gt_boxes(label_path, w, h)

        # Baseline
        print("    ▶ Baseline ...")
        results_bl = extractor_bl.extract(img_path)
        cam_bl = extractor_bl.get_cam(h, w)
        det_bl = get_det_boxes(results_bl)

        # Ours
        print("    ▶ Ours ...")
        results_ou = extractor_ou.extract(img_path)
        cam_ou = extractor_ou.get_cam(h, w)
        det_ou = get_det_boxes(results_ou)

        # ---- 保存单张完整对比 ----
        plot_single_comparison(
            img_rgb, cam_bl, cam_ou, gt_boxes, det_bl, det_ou,
            img_name,
            str(Path(DIR_HEATMAP) / f"{stem}_full_comparison.png")
        )

        # ---- 保存极简三列对比（论文正文用） ----
        plot_heatmap_only_comparison(
            img_rgb, cam_bl, cam_ou, img_name,
            str(Path(DIR_HEATMAP) / f"{stem}_heatmap_3col.png")
        )

        # ---- 单独保存热力图叠加原图 (OpenCV 版，备用) ----
        if cam_bl is not None:
            heat_bl = cv2.applyColorMap((cam_bl * 255).astype(np.uint8),
                                         cv2.COLORMAP_JET)
            overlay_bl = cv2.addWeighted(img_bgr, 1 - ALPHA, heat_bl, ALPHA, 0)
            cv2.imwrite(str(Path(DIR_HEATMAP) / f"{stem}_bl_overlay.jpg"),
                        overlay_bl)
        if cam_ou is not None:
            heat_ou = cv2.applyColorMap((cam_ou * 255).astype(np.uint8),
                                         cv2.COLORMAP_JET)
            overlay_ou = cv2.addWeighted(img_bgr, 1 - ALPHA, heat_ou, ALPHA, 0)
            cv2.imwrite(str(Path(DIR_HEATMAP) / f"{stem}_ou_overlay.jpg"),
                        overlay_ou)

        # 收集用于汇总页
        all_data.append({
            "name": img_name,
            "img_rgb": img_rgb,
            "cam_bl": cam_bl,
            "cam_ou": cam_ou,
        })

        print(f"    💾 已保存")

    # ---------- 汇总页 ----------
    if all_data:
        print(f"\n{'─' * 50}")
        print("  📊 生成汇总页 ...")

        # 热力图叠加对比汇总
        plot_multi_image_grid(
            all_data,
            str(Path(DIR_SUMMARY) / "heatmap_comparison_grid.png"),
            max_rows=min(len(all_data), 8)
        )

        # 纯热力图 + 差异图汇总
        plot_pure_heatmap_grid(
            all_data,
            str(Path(DIR_SUMMARY) / "activation_difference_grid.png"),
            max_rows=min(len(all_data), 8)
        )

    # ---------- 清理 ----------
    extractor_bl.cleanup()
    extractor_ou.cleanup()

    print(f"\n{'=' * 60}")
    print(f"  ✅ 全部完成！")
    print(f"     单图结果 → {DIR_HEATMAP}")
    print(f"     汇总页   → {DIR_SUMMARY}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
