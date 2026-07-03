#!/usr/bin/env python3
"""
eval_test.py — 加载 best.pt 在 test split 上评估, 输出全局 + per-class mAP50-95

用法:
  python eval_test.py --weights runs/.../best.pt --data data.yaml [--device 0] [--batch 16]
"""
import argparse, os, sys

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True, help="best.pt 路径")
    p.add_argument("--data", required=True, help="data.yaml 路径")
    p.add_argument("--device", default="0")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--imgsz", type=int, default=640)
    return p.parse_args()

def main():
    args = parse_args()
    sys.path.insert(0, os.path.dirname(__file__))

    # ─── 从 checkpoint 推断 FEAT_MODE ───
    import yaml
    run_dir = os.path.dirname(os.path.dirname(args.weights))
    yaml_path = os.path.join(run_dir, "args.yaml")
    feat_mode = "official_baseline"
    if os.path.exists(yaml_path):
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)
        feat_mode = cfg.get("feat_mode", "official_baseline") or "official_baseline"

    # 设置环境变量(必须在 import ultralytics 之前)
    os.environ["FEAT_MODE"] = feat_mode.strip().lower()
    os.environ["FEAT_ORDER"] = "cross,cf,ela"
    os.environ["FEAT_DROP_PATH"] = "0.05"
    os.environ["FEAT_GAMMA_INIT"] = "0.001"
    os.environ["FEAT_INTER_CHANNELS"] = "64"
    os.environ["FEAT_ELA_VARIANT"] = "B"
    os.environ["FEAT_ELA_SHARE_HW"] = "1"
    os.environ["FEAT_COORD_HIDDEN"] = "256"
    os.environ["FEAT_CROSS_NUM_HEADS"] = "4"
    os.environ["FEAT_CROSS_USE_SPATIAL"] = "1"
    os.environ["FEAT_CROSS_BIDIRECTIONAL"] = "1"
    os.environ["FEAT_ALT_MODULE"] = ""
    os.environ["FEAT_RESIDUAL_OUTPUT"] = "0"

    # Patch: 向后兼容 alt_module (旧 checkpoint 可能没有此属性)
    from ultralytics.nn.modules.cgcf_rtdetr import RTDETRFeatureEnhancer
    _orig_fwd = RTDETRFeatureEnhancer.forward
    def _patched_fwd(self, feats):
        if not hasattr(self, "alt_module"):
            self.alt_module = None
        if not hasattr(self, "residual_output"):
            self.residual_output = False
        return _orig_fwd(self, feats)
    RTDETRFeatureEnhancer.forward = _patched_fwd

    from ultralytics import RTDETR

    print(f"\n{'='*60}")
    print(f"  📊 Test Eval")
    print(f"  🏋️  weights: {args.weights}")
    print(f"  🧩 feat_mode: {feat_mode}")
    print(f"  📂 data:    {args.data}")
    print(f"{'='*60}\n")

    model = RTDETR(args.weights)
    results = model.val(
        data=args.data,
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        verbose=False,
    )

    # ─── 输出 ───
    class_names = model.names if hasattr(model, "names") else {}
    print(f"\n{'='*60}")
    print(f"  📈 Test Results — {feat_mode}")
    print(f"{'='*60}")
    print(f"  all : mAP50={results.box.map50:.4f}  mAP50-95={results.box.map:.4f}")
    print(f"  {'-'*40}")

    if hasattr(results, "ap_class_index"):
        for i, cls_id in enumerate(results.ap_class_index):
            name = class_names.get(cls_id, f"class_{cls_id}")
            map50 = results.box.ap50[i]
            ap = results.box.ap[i]
            print(f"  {name:<30s}  mAP50={map50:.4f}  mAP50-95={ap:.4f}")

    print(f"{'='*60}\n")

if __name__ == "__main__":
    main()
