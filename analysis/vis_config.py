#!/usr/bin/env python3
"""
vis_config.py  —  chip_defect 数据集配置 (路径已校准)
"""

import os
from pathlib import Path

# ======================== 路径配置 ========================
PROJECT_ROOT = Path("/root/RTDETR-main")

# ★★★ 已校准的权重路径 ★★★
BASELINE_WEIGHTS = str(PROJECT_ROOT / "runs/chip_defect_exp_repeat/rtdetr_l_official_baseline_scratch_s0_e100/weights/best.pt")
OURS_WEIGHTS     = str(PROJECT_ROOT / "runs/chip_formal/rtdetr_l_cf_coord_ela_scratch_e100/weights/best.pt")

# 数据集路径（已验证 ✅）
DATASET_ROOT   = PROJECT_ROOT / "datasets/chip_defect"
TEST_IMAGE_DIR = str(DATASET_ROOT / "images/val")
TEST_LABEL_DIR = str(DATASET_ROOT / "labels/val")

# 输出路径
OUTPUT_ROOT = PROJECT_ROOT / "vis_output_chip"
DIR_HEATMAP = str(OUTPUT_ROOT / "heatmaps")
DIR_SUMMARY = str(OUTPUT_ROOT / "summary")

# ======================== 类别名 ========================
# ★★★ 请确认是否与你 data.yaml 一致，不一致就改 ★★★
# 先运行:  cat /root/RTDETR-main/datasets/chip_defect/data.yaml
# 然后把 names 字段的内容贴到这里
CLASS_NAMES = [
    "scratch",          # 划痕
    "crack",            # 裂纹
    "contamination",    # 污染
    "missing_pad",      # 焊盘缺失
    "short",            # 短路
    "void",             # 空洞
]
# 如果不确定，取消下面三行的注释，自动从 data.yaml 读取：
# import yaml
# with open(DATASET_ROOT / "data.yaml") as f:
#     CLASS_NAMES = yaml.safe_load(f)["names"]

# ======================== 可视化参数 ========================
CONF_THRESH = 0.25
IMG_SIZE    = 640
MAX_SHOW    = 10          # 生成 10 组热力图

SELECTED_IMAGES = []      # 留空 = 自动挑选

# ======================== 路径检查 ========================
def check_paths():
    ok = True
    for name, p in [
        ("BASELINE_WEIGHTS", BASELINE_WEIGHTS),
        ("OURS_WEIGHTS",     OURS_WEIGHTS),
        ("TEST_IMAGE_DIR",   TEST_IMAGE_DIR),
        ("TEST_LABEL_DIR",   TEST_LABEL_DIR),
    ]:
        if not os.path.exists(p):
            print(f"  ❌ {name} 不存在: {p}")
            ok = False
        else:
            print(f"  ✅ {name}: {p}")

    os.makedirs(DIR_HEATMAP, exist_ok=True)
    os.makedirs(DIR_SUMMARY, exist_ok=True)
    print(f"  📁 输出目录: {OUTPUT_ROOT}")

    img_dir = Path(TEST_IMAGE_DIR)
    if img_dir.exists():
        n_imgs = len(list(img_dir.glob("*.jpg")) +
                     list(img_dir.glob("*.png")) +
                     list(img_dir.glob("*.bmp")))
        print(f"  📊 测试集图片数: {n_imgs}")

    return ok
