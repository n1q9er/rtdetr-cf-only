#!/usr/bin/env python3
"""统一 test set 评估脚本 — 对所有 R3 实验 best.pt 用同一协议评估"""
import sys, os
sys.path.insert(0, '/root/RTDETR-main')
os.chdir('/root/RTDETR-main')

import torch
from ultralytics import RTDETR

DATA = 'datasets/chip_defect_v2/data.yaml'
SPLIT = 'test'
IMGSZ = 640
CONF = 0.001
IOU = 0.7
DEVICE = 0
BATCH = 16

experiments = {
    'A (full BL)':     'runs/csi_test/bl_wd5e4_mos5_s42/weights/best.pt',
    'B (full+CCE)':    'runs/csi_test/cce_wd5e4_mos5_s42/weights/best.pt',
    'C1 (noAIFI+BL)':  'runs/r3_encoder_overlap/r3_c1_noAIFI_bl_s42/weights/best.pt',
    'C2 (noAIFI+CCE)': 'runs/r3_encoder_overlap/r3_c2_noAIFI_cce_s42/weights/best.pt',
    'D1 (noCCFM+BL)':  'runs/r3_encoder_overlap/r3_d1_noCCFM_bl_s42/weights/best.pt',
    'D2 (noCCFM+CCE)': 'runs/r3_encoder_overlap/r3_d2_noCCFM_cce_s42/weights/best.pt',
}

print("=" * 70)
print("  R3 Encoder Overlap — 统一 Test Set 评估")
print(f"  协议: split={SPLIT}, conf={CONF}, iou={IOU}, imgsz={IMGSZ}")
print("=" * 70)
print()

results = {}
for label, pt in experiments.items():
    if not os.path.exists(pt):
        print(f"  ❌ {label}: best.pt 不存在 ({pt})")
        results[label] = None
        continue
    
    print(f"  🔄 评估 {label}...", end=' ', flush=True)
    try:
        model = RTDETR(pt)
        # Force feat_enhancer attribute to exist for custom models
        result = model.val(
            data=DATA,
            split=SPLIT,
            imgsz=IMGSZ,
            conf=CONF,
            iou=IOU,
            batch=BATCH,
            device=DEVICE,
            plots=False,
            verbose=False,
        )
        mAP50 = float(result.box.map50)
        mAP75 = float(result.box.map75)
        mAP5095 = float(result.box.map)
        results[label] = (mAP50, mAP75, mAP5095)
        print(f"mAP50={mAP50:.4f}  mAP75={mAP75:.4f}  mAP50-95={mAP5095:.4f}")
    except Exception as e:
        print(f"❌ 错误: {e}")
        results[label] = None
    
    torch.cuda.empty_cache()

print()
print("=" * 70)
print("  R3 结果矩阵 (Test Set mAP50-95)")
print("=" * 70)

# Extract values
def get_map(label):
    r = results.get(label)
    return r[2] if r else None

A_map = get_map('A (full BL)')
B_map = get_map('B (full+CCE)')
C1_map = get_map('C1 (noAIFI+BL)')
C2_map = get_map('C2 (noAIFI+CCE)')
D1_map = get_map('D1 (noCCFM+BL)')
D2_map = get_map('D2 (noCCFM+CCE)')

print(f"\n{'':>12} | {'w/o CCE (BL)':>14} | {'with CCE':>14} | {'CCE gain':>10}")
print("-" * 60)
print(f"{'AIFI+CCFM':>12} | A = {A_map:.5f}      | B = {B_map:.5f}      | {B_map-A_map:+.5f}" if A_map and B_map else "N/A")
print(f"{'noAIFI':>12} | C1 = {C1_map:.5f}     | C2 = {C2_map:.5f}     | {C2_map-C1_map:+.5f}" if C1_map and C2_map else "N/A")
print(f"{'noCCFM':>12} | D1 = {D1_map:.5f}     | D2 = {D2_map:.5f}     | {D2_map-D1_map:+.5f}" if D1_map and D2_map else "N/A")
print()

# Causal analysis
if all(v is not None for v in [A_map, B_map, C1_map, C2_map, D1_map, D2_map]):
    g_full = B_map - A_map
    g_noAIFI = C2_map - C1_map
    g_noCCFM = D2_map - D1_map
    inter_AIFI = g_noAIFI - g_full
    inter_CCFM = g_noCCFM - g_full
    
    print("=" * 70)
    print("  因果分析 (v2)")
    print("=" * 70)
    print(f"  g_full   = B−A   = {g_full:+.5f}   (CCE在完整编码器上的增益)")
    print(f"  g_noAIFI = C2−C1 = {g_noAIFI:+.5f}   (CCE在无AIFI编码器上的增益)")
    print(f"  g_noCCFM = D2−D1 = {g_noCCFM:+.5f}   (CCE在无CCFM编码器上的增益)")
    print()
    print(f"  interaction_AIFI = {inter_AIFI:+.5f}")
    print(f"  interaction_CCFM = {inter_CCFM:+.5f}")
    print()
    
    eps = 0.002
    aifi_loss = A_map - C1_map
    ccfm_loss = A_map - D1_map
    
    print(f"  AIFI loss (w/o CCE): A−C1 = {aifi_loss:+.5f}")
    print(f"  CCFM loss (w/o CCE): A−D1 = {ccfm_loss:+.5f}")
    print()
    
    # Decision
    print("─── 决策建议 ───")
    if abs(inter_AIFI) <= eps:
        print(f"  🟢 AIFI: 正交增强 (|interaction|={abs(inter_AIFI):.5f} ≤ ε)")
    elif inter_AIFI > eps:
        print(f"  🟡 AIFI: 补偿关系 (interaction={inter_AIFI:+.5f} > ε)")
    else:
        print(f"  🔴 AIFI: 依赖关系 (interaction={inter_AIFI:+.5f} < −ε)")
    
    if abs(inter_CCFM) <= eps:
        print(f"  🟢 CCFM: 正交增强")
    elif inter_CCFM > eps:
        print(f"  🟡 CCFM: 补偿关系 (interaction={inter_CCFM:+.5f} > ε)")
    else:
        print(f"  🔴 CCFM: 依赖关系")

print()
print("=" * 70)
print("  评估完成")
print("=" * 70)
