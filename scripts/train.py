#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RT-DETR 训练脚本 - 支持全部 MSFE 模块配置
"""

import argparse
import os
from ultralytics import RTDETR


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='RT-DETR 训练脚本')

    # ════════════════════════════════════════════
    #  基础参数
    # ════════════════════════════════════════════
    parser.add_argument('--model', type=str, default='rtdetr-l',
                        help='模型规格: rtdetr-l, rtdetr-x, 或 .yaml/.pt 路径')
    parser.add_argument('--data', type=str, required=True,
                        help='数据集 YAML 配置文件路径')

    # ════════════════════════════════════════════
    #  训练参数
    # ════════════════════════════════════════════
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--batch', type=int, default=4,
                        help='批次大小')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='输入图像尺寸')
    parser.add_argument('--device', type=str, default='0',
                        help='训练设备 (0, 1, cpu)')
    parser.add_argument('--workers', type=int, default=8,
                        help='数据加载线程数')

    # ════════════════════════════════════════════
    #  保存参数
    # ════════════════════════════════════════════
    parser.add_argument('--project', type=str, default='runs/detect',
                        help='项目保存目录')
    parser.add_argument('--name', type=str, default='exp',
                        help='实验名称')
    parser.add_argument('--exist-ok', action='store_true',
                        help='是否覆盖已存在的项目')

    # ════════════════════════════════════════════
    #  学习率 & 调度器
    # ════════════════════════════════════════════
    parser.add_argument('--lr0', type=float, default=0.0001,
                        help='初始学习率')
    parser.add_argument('--lrf', type=float, default=1.0,
                        help='最终学习率系数')
    parser.add_argument('--patience', type=int, default=50,
                        help='EarlyStopping 耐心值，0 表示关闭')
    parser.add_argument('--cos-lr', action='store_true',
                        help='使用余弦学习率调度器')
    parser.add_argument('--close-mosaic', type=int, default=10,
                        help='最后 N 个 epoch 关闭 mosaic，0 表示不关闭')
    parser.add_argument('--weight-decay', type=float, default=0.0001,
                        help='AdamW weight decay')

    # ════════════════════════════════════════════
    #  预训练 & AMP & Resume
    # ════════════════════════════════════════════
    pretrained_group = parser.add_mutually_exclusive_group()
    pretrained_group.add_argument('--pretrained', dest='pretrained', action='store_true',
                                  help='使用预训练权重')
    pretrained_group.add_argument('--no-pretrained', dest='pretrained', action='store_false',
                                  help='不使用预训练权重')
    parser.set_defaults(pretrained=True)

    parser.add_argument('--resume', action='store_true',
                        help='从上次中断处继续训练')

    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument('--amp', dest='amp', action='store_true',
                           help='使用混合精度训练')
    amp_group.add_argument('--no-amp', dest='amp', action='store_false',
                           help='关闭混合精度训练')
    parser.set_defaults(amp=False)

    parser.add_argument('--seed', type=int, default=0,
                        help='随机种子')

    # ════════════════════════════════════════════════════════════
    #  ★ MSFE 特征增强模块全部参数
    # ════════════════════════════════════════════════════════════

    # ─── feat-mode：所有模式 ───
    parser.add_argument('--feat-mode', type=str, default='official_baseline',
                        choices=[
                            # baseline
                            'official_baseline',
                            # 单模块 (5)
                            'cross_only', 'cf_only', 'ela_only', 'coord_only', 'se_pred',
                            # 双模块 (6)
                            'cross_cf', 'cross_ela', 'cross_coord',
                            'cf_ela_stable', 'cf_ela_balanced',
                            'cf_coord', 'coord_ela',
                            # 三模块 (4)
                            'cf_coord_ela', 'cross_cf_ela', 'cross_cf_ela_cfp4',
                            'cross_cf_coord', 'cross_coord_ela',
                            # 完整 (4)
                            'msfe_full', 'msfe_balanced', 'msfe_full_cf_all', 'msfe_lite',
                            # ★ R3 Rebuttal: 替代精炼策略 + 显式残差 (4)
                            'scale_aware', 'dynamic_scale', 'freq_aware', 'scale_full',
                            # ★ Path A: 并行模式 + 门控 (2)
                            'cross_cf_ela_parallel', 'cross_cf_ela_gated',
                            # ★ CSI 支线: Mamba 跨尺度交互 (1)
                            'csi_cf_ela',
                        ],
                        help='特征增强模式（对应 head.py 中的 FEAT_MODE_MAP）')

    # ─── 执行顺序 ───
    parser.add_argument('--feat-order', type=str, default='cross,cf,coord,ela',
                        help='增强模块执行顺序，例如 cross,cf,coord,ela')

    # ─── CFBlock 参数 ───
    parser.add_argument('--drop-path', type=float, default=0.05,
                        help='DropPath rate (v2 默认 0.05)')
    parser.add_argument('--gamma-init', type=float, default=1e-3,
                        help='所有增强分支 gamma 初始值 (v2 默认 1e-3)')
    parser.add_argument('--inter-channels', type=int, default=64,
                        help='CF attention intermediate channels')

    # ─── ELA 参数 ───
    parser.add_argument('--ela-variant', type=str, default='B',
                        choices=['T', 'B', 'S', 'L'],
                        help='ELA variant')
    share_group = parser.add_mutually_exclusive_group()
    share_group.add_argument('--ela-share-hw', dest='ela_share_hw', action='store_true',
                             help='ELA 的 H/W 分支共享参数')
    share_group.add_argument('--no-ela-share-hw', dest='ela_share_hw', action='store_false',
                             help='ELA 的 H/W 分支不共享参数')
    parser.set_defaults(ela_share_hw=True)

    # ─── CoordGate 参数 ───
    parser.add_argument('--coord-hidden', type=int, default=256,
                        help='CoordGate hidden channels，<=0 表示与输入通道相同')

    # ─── ★ NEW: CrossScaleAttention 参数 ───
    parser.add_argument('--cross-num-heads', type=int, default=4,
                        help='CrossScaleAttention 多头注意力头数')
    cross_spatial_group = parser.add_mutually_exclusive_group()
    cross_spatial_group.add_argument('--cross-use-spatial', dest='cross_use_spatial',
                                     action='store_true',
                                     help='CrossScale 启用空间细节流 (top-down / bottom-up)')
    cross_spatial_group.add_argument('--no-cross-use-spatial', dest='cross_use_spatial',
                                     action='store_false',
                                     help='CrossScale 仅用全局上下文流')
    parser.set_defaults(cross_use_spatial=True)

    cross_bidir_group = parser.add_mutually_exclusive_group()
    cross_bidir_group.add_argument('--cross-bidirectional', dest='cross_bidirectional',
                                    action='store_true',
                                    help='CrossScale 空间流双向 (top-down + bottom-up)')
    cross_bidir_group.add_argument('--no-cross-bidirectional', dest='cross_bidirectional',
                                    action='store_false',
                                    help='CrossScale 空间流仅 top-down')
    parser.set_defaults(cross_bidirectional=True)

    # ─── ★ CSI 支线: Mamba 跨尺度交互参数 ───
    parser.add_argument('--csi-d-state', type=int, default=16,
                        help='CSI Mamba SSM state 维度')
    parser.add_argument('--csi-d-conv', type=int, default=7,
                        help='CSI 1D 卷积核大小 (奇数)')
    parser.add_argument('--csi-expand', type=float, default=2.5,
                        help='CSI GLU 扩展因子')
    parser.add_argument('--csi-bottleneck', type=int, default=None,
                        help='CSI 瓶颈维度 (None=不加瓶颈, 128=轻量版)')

    return parser.parse_args()


def main():
    """主训练函数"""
    args = parse_args()

    # ════════════════════════════════════════════
    #  打印配置
    # ════════════════════════════════════════════
    print("\n" + "=" * 60)
    print("🚀 RT-DETR MSFE 训练配置")
    print("=" * 60)
    print(f"  📦 模型:          {args.model}")
    print(f"  📂 数据集:        {args.data}")
    print(f"  🔢 训练轮数:      {args.epochs}")
    print(f"  📊 批次大小:      {args.batch}")
    print(f"  🖼️  图像尺寸:      {args.imgsz}")
    print(f"  🎮 设备:          GPU {args.device}")
    print(f"  💾 保存路径:      {args.project}/{args.name}")
    print(f"  🌱 随机种子:      {args.seed}")
    print(f"  ⚡ AMP:           {args.amp}")
    print(f"  🔄 Resume:        {args.resume}")
    print(f"  ⏱️  Patience:      {args.patience}")
    print(f"  📈 Cos LR:        {args.cos_lr}")
    print(f"  🎨 Close Mosaic:  {args.close_mosaic}")
    print(f"  ─── MSFE 配置 ───")
    print(f"  🧩 FEAT_MODE:     {args.feat_mode}")
    print(f"  🔀 FEAT_ORDER:    {args.feat_order}")
    print(f"  🧪 drop_path:     {args.drop_path}")
    print(f"  🔥 gamma_init:    {args.gamma_init}")
    print(f"  🧠 inter_ch:      {args.inter_channels}")
    print(f"  📐 ELA:           variant={args.ela_variant}, share_hw={args.ela_share_hw}")
    print(f"  🗺️  CoordGate:     hidden={args.coord_hidden}")
    print(f"  🔗 CrossScale:    heads={args.cross_num_heads}, "
          f"spatial={args.cross_use_spatial}, bidir={args.cross_bidirectional}")
    if args.feat_mode == "csi_cf_ela":
        print(f"  🧬 CSI:           d_state={args.csi_d_state}, d_conv={args.csi_d_conv}, expand={args.csi_expand}")
    print("=" * 60 + "\n")

    # ════════════════════════════════════════════
    #  设置环境变量（head.py 在 import 时读取）
    # ════════════════════════════════════════════
    os.environ["FEAT_MODE"]           = args.feat_mode.strip().lower()
    os.environ["FEAT_ORDER"]          = args.feat_order.strip().lower()
    os.environ["FEAT_DROP_PATH"]      = str(args.drop_path)
    os.environ["FEAT_GAMMA_INIT"]    = str(args.gamma_init)       # ★ v2
    os.environ["FEAT_INTER_CHANNELS"] = str(args.inter_channels)
    os.environ["FEAT_ELA_VARIANT"]    = args.ela_variant.strip().upper()
    os.environ["FEAT_ELA_SHARE_HW"]   = "1" if args.ela_share_hw else "0"
    os.environ["FEAT_COORD_HIDDEN"]   = "" if args.coord_hidden <= 0 else str(args.coord_hidden)
    # ★ NEW: CrossScaleAttention 环境变量
    os.environ["FEAT_CROSS_NUM_HEADS"]     = str(args.cross_num_heads)
    os.environ["FEAT_CROSS_USE_SPATIAL"]    = "1" if args.cross_use_spatial else "0"
    os.environ["FEAT_CROSS_BIDIRECTIONAL"]  = "1" if args.cross_bidirectional else "0"

    # ★ CSI 支线: Mamba 跨尺度交互环境变量
    os.environ["FEAT_CSI_D_STATE"] = str(args.csi_d_state)
    os.environ["FEAT_CSI_D_CONV"]  = str(args.csi_d_conv)
    os.environ["FEAT_CSI_EXPAND"]  = str(args.csi_expand)
    os.environ["FEAT_CSI_BOTTLENECK"] = str(args.csi_bottleneck) if args.csi_bottleneck else ""

    # ★ R3 Rebuttal: 替代精炼模块 env vars
    _alt_map = {
        "scale_aware":   "scale_aware",
        "dynamic_scale": "dynamic_scale",
        "freq_aware":    "freq_aware",
        "scale_full":    None,  # 用 SCALE 自身 + 显式残差
    }
    _mode = args.feat_mode.strip().lower()
    if _mode in _alt_map:
        os.environ["FEAT_ALT_MODULE"] = _alt_map[_mode] or ""
        os.environ["FEAT_RESIDUAL_OUTPUT"] = "1"
    else:
        os.environ["FEAT_ALT_MODULE"] = ""
        os.environ["FEAT_RESIDUAL_OUTPUT"] = "0"

    # ════════════════════════════════════════════
    #  加载模型
    # ════════════════════════════════════════════
    model_arg = str(args.model).strip()

    if model_arg.endswith((".yaml", ".yml")):
        print(f"  🔨 从配置文件创建模型: {model_arg}")
        model = RTDETR(model_arg)
    elif model_arg.endswith(".pt"):
        print(f"  📥 直接加载权重: {model_arg}")
        model = RTDETR(model_arg)
    else:
        weight_file = os.path.join("weights", f"{model_arg}.pt")
        if os.path.exists(weight_file):
            print(f"  📥 加载预训练权重: {weight_file}")
            model = RTDETR(weight_file)
        else:
            yaml_file = f"{model_arg}.yaml"
            print(f"  🔨 从配置文件创建模型: {yaml_file}")
            model = RTDETR(yaml_file)

    # ════════════════════════════════════════════
    #  开始训练
    # ════════════════════════════════════════════
    print(f"\n  🎯 开始训练 — 数据集: {args.data}\n")

    try:
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            workers=args.workers,
            project=args.project,
            name=args.name,
            exist_ok=args.exist_ok,
            pretrained=args.pretrained,
            optimizer='AdamW',
            lr0=args.lr0,
            lrf=args.lrf,
            weight_decay=args.weight_decay,
            warmup_epochs=3,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            box=7.5,
            cls=0.5,
            dfl=1.5,
            resume=args.resume,
            amp=args.amp,
            verbose=True,
            seed=args.seed,
            deterministic=True,
            patience=args.patience,
            cos_lr=args.cos_lr,
            close_mosaic=args.close_mosaic,
        )

        print("\n" + "=" * 60)
        print("  ✅ 训练完成！")
        print("=" * 60)
        print(f"  📊 结果保存在: {args.project}/{args.name}")
        print("=" * 60 + "\n")
        return results

    except Exception as e:
        print("\n" + "=" * 60)
        print(f"  ❌ 训练出错: {e}")
        print("=" * 60 + "\n")
        raise


if __name__ == "__main__":
    main()
