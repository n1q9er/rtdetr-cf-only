"""
vis_detection_compare.py
生成 Ground Truth | Baseline | SCALE-RTDETR 三列对比图
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

# 公共配置
from vis_config import (
    BASELINE_WEIGHTS, OURS_WEIGHTS, TEST_IMAGE_DIR, TEST_LABEL_DIR,
    DIR_COMPARE, DIR_SUMMARY, CLASS_NAMES, CLASS_COLORS_BGR,
    CONF_THRESH, IOU_THRESH, IMG_SIZE, SELECTED_IMAGES, MAX_SHOW,
    check_paths,
)

# ============================================================
# 工具函数
# ============================================================

def load_model(weights_path):
    """自动检测模型类型并加载"""
    try:
        from ultralytics import RTDETR
        model = RTDETR(weights_path)
        print(f"  ✅ 已加载 RT-DETR: {weights_path}")
        return model
    except Exception:
        pass
    try:
        from ultralytics import YOLO
        model = YOLO(weights_path)
        print(f"  ✅ 已加载 YOLO: {weights_path}")
        return model
    except Exception as e:
        print(f"  ❌ 模型加载失败: {e}")
        sys.exit(1)


def run_inference(model, image_path):
    """推理，返回 list of dict: {cls, box:(x1,y1,x2,y2), conf}"""
    results = model.predict(
        image_path, conf=CONF_THRESH, iou=IOU_THRESH,
        imgsz=IMG_SIZE, verbose=False, device=0
    )
    dets = []
    for r in results:
        if r.boxes is not None:
            for box in r.boxes:
                cls_id = int(box.cls.item())
                conf   = float(box.conf.item())
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                dets.append({"cls": cls_id, "box": (x1, y1, x2, y2), "conf": conf})
    return dets


def load_gt_boxes(image_path):
    """加载 YOLO 格式标注，返回 list of dict: {cls, box:(x1,y1,x2,y2), area}"""
    img = cv2.imread(image_path)
    if img is None:
        return [], 0, 0
    h, w = img.shape[:2]

    stem = Path(image_path).stem
    label_path = os.path.join(TEST_LABEL_DIR, stem + ".txt")
    boxes = []
    if os.path.isfile(label_path):
        with open(label_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = int((xc - bw / 2) * w)
                y1 = int((yc - bh / 2) * h)
                x2 = int((xc + bw / 2) * w)
                y2 = int((yc + bh / 2) * h)
                area = bw * bh * w * h
                boxes.append({"cls": cls_id, "box": (x1, y1, x2, y2), "area": area})
    return boxes, w, h


def compute_iou(b1, b2):
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0


def match_dets_to_gt(dets, gt_boxes, iou_thresh=0.5):
    """返回 set of 匹配上的 GT 索引"""
    matched = set()
    for det in dets:
        best_iou, best_gi = 0, -1
        for gi, gt in enumerate(gt_boxes):
            if det["cls"] != gt["cls"]:
                continue
            iou = compute_iou(det["box"], gt["box"])
            if iou > best_iou:
                best_iou = iou
                best_gi = gi
        if best_iou >= iou_thresh and best_gi not in matched:
            matched.add(best_gi)
    return matched


def auto_select_best_images(model_bl, model_ou, top_k=6):
    """
    自动挑选 Ours 比 Baseline 优势最大的样本
    """
    print("  🔍 自动扫描测试集，挑选最佳对比样本...")
    all_imgs = sorted(
        list(Path(TEST_IMAGE_DIR).glob("*.jpg")) +
        list(Path(TEST_IMAGE_DIR).glob("*.png")) +
        list(Path(TEST_IMAGE_DIR).glob("*.bmp"))
    )
    print(f"     共找到 {len(all_imgs)} 张测试图片")

    scores = []
    for idx, img_path in enumerate(all_imgs):
        if (idx + 1) % 50 == 0:
            print(f"     已扫描 {idx+1}/{len(all_imgs)} ...")

        gt_boxes, w, h = load_gt_boxes(str(img_path))
        if len(gt_boxes) == 0:
            continue

        bl_dets = run_inference(model_bl, str(img_path))
        ou_dets = run_inference(model_ou, str(img_path))

        bl_matched = match_dets_to_gt(bl_dets, gt_boxes)
        ou_matched = match_dets_to_gt(ou_dets, gt_boxes)

        # Ours 独有正确检出数
        only_ours = len(ou_matched - bl_matched)
        # Baseline 独有正确检出数（如果有的话扣分）
        only_bl   = len(bl_matched - ou_matched)
        score = only_ours - only_bl

        if score > 0:
            scores.append((score, only_ours, len(gt_boxes), img_path.name))

    scores.sort(key=lambda x: (x[0], x[1]), reverse=True)
    selected = [s[3] for s in scores[:top_k]]

    if len(selected) < top_k:
        # 补充一些 GT 数量多的图
        print(f"     优势样本不足 {top_k} 张，补充 GT 密集样本...")
        used = set(selected)
        for img_path in all_imgs:
            if img_path.name in used:
                continue
            gt_boxes, _, _ = load_gt_boxes(str(img_path))
            if len(gt_boxes) >= 3:
                selected.append(img_path.name)
                used.add(img_path.name)
            if len(selected) >= top_k:
                break

    print(f"     ✅ 已选择 {len(selected)} 张: {selected}")
    return selected


# ============================================================
# 绘图函数
# ============================================================

def draw_boxes_on_image(img, boxes, mode="pred", thickness=2):
    """
    在图片上绘制检测框
    boxes: list of dict {cls, box, conf(optional)}
    mode: "pred" 用彩色框 | "gt" 用白色框
    """
    overlay = img.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        cls_id = b["cls"]
        cls_name = CLASS_NAMES.get(cls_id, str(cls_id))

        if mode == "gt":
            color = (255, 255, 255)
            label = f"GT:{cls_name}"
        else:
            color = CLASS_COLORS_BGR.get(cls_id, (200, 200, 200))
            conf = b.get("conf", 0)
            label = f"{cls_name} {conf:.2f}"

        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, thickness)

        # 标签背景
        (tw, th), baseline = cv2.getTextSize(label, font, 0.50, 1)
        cv2.rectangle(overlay, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        # 标签文字（黑色）
        cv2.putText(overlay, label, (x1 + 2, y1 - 4), font, 0.50,
                    (0, 0, 0), 1, cv2.LINE_AA)

    return overlay


def draw_miss_markers(img, gt_boxes, missed_indices):
    """在漏检位置画红色虚线框 + MISS 标记"""
    for gi in missed_indices:
        gt = gt_boxes[gi]
        x1, y1, x2, y2 = gt["box"]

        # 红色虚线框
        for s in range(x1, x2, 10):
            e = min(s + 5, x2)
            cv2.line(img, (s, y1), (e, y1), (0, 0, 255), 2)
            cv2.line(img, (s, y2), (e, y2), (0, 0, 255), 2)
        for s in range(y1, y2, 10):
            e = min(s + 5, y2)
            cv2.line(img, (x1, s), (x1, e), (0, 0, 255), 2)
            cv2.line(img, (x2, s), (x2, e), (0, 0, 255), 2)

        # MISS 文字
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.putText(img, "MISS", (cx - 22, cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    return img


def draw_new_markers(img, ou_dets, gt_boxes, only_ours_indices):
    """在 Ours 独有的正确检出上画绿色加粗框 + NEW"""
    for gi in only_ours_indices:
        gt = gt_boxes[gi]
        for det in ou_dets:
            if det["cls"] != gt["cls"]:
                continue
            iou = compute_iou(det["box"], gt["box"])
            if iou >= IOU_THRESH:
                x1, y1, x2, y2 = det["box"]
                cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3),
                              (0, 255, 0), 3)
                cv2.putText(img, "NEW", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                            cv2.LINE_AA)
                break
    return img


def add_title_bar(img, title, bg_color=(40, 40, 40), bar_h=48, font_scale=0.80):
    """在图片顶部添加标题栏"""
    bar = np.full((bar_h, img.shape[1], 3), bg_color, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(title, font, font_scale, 2)
    tx = (img.shape[1] - tw) // 2
    ty = bar_h - int((bar_h - th) / 2)
    cv2.putText(bar, title, (tx, ty), font, font_scale,
                (255, 255, 255), 2, cv2.LINE_AA)
    return np.vstack([bar, img])


def resize_to_height(img, target_h=540):
    h, w = img.shape[:2]
    scale = target_h / h
    return cv2.resize(img, (int(w * scale), target_h))


def create_single_compare(image_path, gt_boxes, bl_dets, ou_dets, output_path):
    """生成单张图的三列对比"""
    img = cv2.imread(image_path)
    h, w = img.shape[:2]

    # 匹配分析
    bl_matched = match_dets_to_gt(bl_dets, gt_boxes)
    ou_matched = match_dets_to_gt(ou_dets, gt_boxes)
    only_ours  = ou_matched - bl_matched
    only_bl    = bl_matched - ou_matched
    bl_missed  = set(range(len(gt_boxes))) - bl_matched

    gt_count = len(gt_boxes)

    # --- 列1: GT ---
    gt_draw_list = [{"cls": g["cls"], "box": g["box"]} for g in gt_boxes]
    img_gt = draw_boxes_on_image(img.copy(), gt_draw_list, mode="gt", thickness=2)

    # --- 列2: Baseline ---
    img_bl = draw_boxes_on_image(img.copy(), bl_dets, mode="pred", thickness=2)
    # 标注漏检
    img_bl = draw_miss_markers(img_bl, gt_boxes, bl_missed)

    # --- 列3: Ours ---
    img_ou = draw_boxes_on_image(img.copy(), ou_dets, mode="pred", thickness=2)
    # 标注独有正确检出
    img_ou = draw_new_markers(img_ou, ou_dets, gt_boxes, only_ours)

    # 缩放
    target_h = 540
    img_gt = resize_to_height(img_gt, target_h)
    img_bl = resize_to_height(img_bl, target_h)
    img_ou = resize_to_height(img_ou, target_h)

    # 标题
    img_gt = add_title_bar(img_gt, f"Ground Truth ({gt_count} objects)")
    img_bl = add_title_bar(img_bl,
        f"Baseline ({len(bl_matched)}/{gt_count} detected)", bg_color=(80, 80, 80))
    img_ou = add_title_bar(img_ou,
        f"SCALE-RTDETR ({len(ou_matched)}/{gt_count} detected)", bg_color=(20, 20, 100))

    # 拼接
    sep = np.full((img_gt.shape[0], 4, 3), 180, dtype=np.uint8)
    combined = np.hstack([img_gt, sep, img_bl, sep, img_ou])

    cv2.imwrite(output_path, combined, [cv2.IMWRITE_JPEG_QUALITY, 95])

    return {
        "image": os.path.basename(image_path),
        "gt": gt_count,
        "bl_hit": len(bl_matched),
        "ou_hit": len(ou_matched),
        "only_ours": len(only_ours),
        "only_bl": len(only_bl),
    }


# ============================================================
# 主程序
# ============================================================
if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  📸 检测结果对比图生成")
    print("=" * 60 + "\n")

    if not check_paths():
        sys.exit(1)

    # 加载模型
    print("\n📦 加载模型...")
    model_bl = load_model(BASELINE_WEIGHTS)
    model_ou = load_model(OURS_WEIGHTS)

    # 确定图片列表
    if SELECTED_IMAGES and len(SELECTED_IMAGES) > 0:
        images_to_show = SELECTED_IMAGES
    else:
        images_to_show = auto_select_best_images(model_bl, model_ou, top_k=MAX_SHOW)

    # 生成对比图
    print(f"\n📸 生成 {len(images_to_show)} 张对比图...\n")
    all_stats = []
    for img_name in images_to_show:
        img_path = os.path.join(TEST_IMAGE_DIR, img_name)
        if not os.path.isfile(img_path):
            print(f"  ⚠️ 跳过（文件不存在）: {img_name}")
            continue

        gt_boxes, w, h = load_gt_boxes(img_path)
        bl_dets = run_inference(model_bl, img_path)
        ou_dets = run_inference(model_ou, img_path)

        out_path = os.path.join(DIR_COMPARE, f"compare_{img_name}")
        stats = create_single_compare(img_path, gt_boxes, bl_dets, ou_dets, out_path)
        all_stats.append(stats)

        print(f"  ✅ {img_name}  GT={stats['gt']}  "
              f"Baseline={stats['bl_hit']}/{stats['gt']}  "
              f"Ours={stats['ou_hit']}/{stats['gt']}  "
              f"Ours独有=+{stats['only_ours']}")

    # --- 拼接论文用大图（所有样本纵向拼接） ---
    if all_stats:
        panels = []
        for s in all_stats:
            p = cv2.imread(os.path.join(DIR_COMPARE, f"compare_{s['image']}"))
            if p is not None:
                panels.append(p)

        if panels:
            # 统一宽度
            max_w = max(p.shape[1] for p in panels)
            padded = []
            for p in panels:
                if p.shape[1] < max_w:
                    pad = np.zeros((p.shape[0], max_w - p.shape[1], 3), np.uint8)
                    p = np.hstack([p, pad])
                padded.append(p)

            row_sep = np.full((6, max_w, 3), 220, dtype=np.uint8)
            rows = []
            for p in padded:
                rows.append(p)
                rows.append(row_sep)
            if rows:
                rows.pop()  # 去掉最后一个分隔

            paper_img = np.vstack(rows)
            paper_path = os.path.join(DIR_SUMMARY, "fig_detection_compare.png")
            cv2.imwrite(paper_path, paper_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            print(f"\n  📄 论文用大图: {paper_path}")

    # 打印汇总
    print(f"\n{'=' * 65}")
    print(f"  📊 检测对比汇总")
    print(f"  {'图片':<25} {'GT':>4} {'Baseline':>10} {'Ours':>10} {'优势':>6}")
    print(f"  {'-'*25} {'-'*4} {'-'*10} {'-'*10} {'-'*6}")
    for s in all_stats:
        print(f"  {s['image']:<25} {s['gt']:>4} "
              f"{s['bl_hit']}/{s['gt']:>8} "
              f"{s['ou_hit']}/{s['gt']:>8} "
              f"+{s['only_ours']:>4}")

    print(f"\n✅ 对比图已保存至: {DIR_COMPARE}/")
