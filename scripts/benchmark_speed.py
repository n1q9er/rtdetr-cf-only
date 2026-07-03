"""
统一测速脚本 — 纯推理，排除一切干扰
"""
import torch
import time
import gc
import os

def benchmark(model_path, imgsz=640, warmup=100, repeat=300):
    """纯 forward 测速，带 CUDA 同步"""
    from ultralytics import RTDETR
    
    # 清理 GPU 状态
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    
    model = RTDETR(model_path)
    net = model.model.eval().cuda()
    
    dummy = torch.randn(1, 3, imgsz, imgsz, device='cuda')
    
    # ===== Warmup（让 GPU 达到稳定频率）=====
    with torch.no_grad():
        for _ in range(warmup):
            _ = net(dummy)
    torch.cuda.synchronize()
    
    # ===== 正式测量 =====
    times = []
    with torch.no_grad():
        for _ in range(repeat):
            torch.cuda.synchronize()          # ← 关键！
            t0 = time.perf_counter()
            _ = net(dummy)
            torch.cuda.synchronize()          # ← 关键！
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000)
    
    # 去掉最快/最慢 10% 的 outlier
    times.sort()
    trim = int(len(times) * 0.10)
    times = times[trim:-trim]
    
    avg = sum(times) / len(times)
    std = (sum((t - avg)**2 for t in times) / len(times)) ** 0.5
    fps = 1000.0 / avg
    
    # 释放显存
    del net, model, dummy
    gc.collect()
    torch.cuda.empty_cache()
    
    return avg, std, fps


# ========== 修改为你的实际路径 ==========
MODELS = {
    "baseline":     "/root/RTDETR-main/runs/run_v2/baseline_v2/weights/best.pt",
    "cross":        "/root/RTDETR-main/runs/run_v2/cross_only_v2/weights/best.pt",
    "cf":           "/root/RTDETR-main/runs/run_v2/cf_only_v2/weights/best.pt",
    "ela":          "/root/RTDETR-main/runs/run_v2/ela_only_v2/weights/best.pt",
    "cross-cf":     "/root/RTDETR-main/runs/run_v2/cross_cf_v2/weights/best.pt",
    "cross-ela":    "/root/RTDETR-main/runs/run_v2/cross_ela_v2/weights/best.pt",
    "cf-ela":       "/root/RTDETR-main/runs/run_v2/cf_ela_stable_v2/weights/best.pt",
    "cross-cf-ela": "/root/RTDETR-main/runs/run_v2/cross_cf_ela_v2/weights/best.pt",
}

print("=" * 70)
print(f"{'Model':<16} {'Latency(ms)':>12} {'±Std':>8} {'FPS':>8}")
print("-" * 70)

results = {}
for name, path in MODELS.items():
    if not os.path.exists(path):
        print(f"{name:<16}  FILE NOT FOUND: {path}")
        continue
    try:
        avg, std, fps = benchmark(path)
        results[name] = (avg, std, fps)
        print(f"{name:<16} {avg:>12.2f} {std:>8.2f} {fps:>8.1f}")
    except Exception as e:
        print(f"{name:<16}  ERROR: {e}")

print("=" * 70)

# 输出 CSV
print("\n\nCSV 格式（直接复制）:")
print("Model,Latency_ms,Std_ms,FPS")
for name, (avg, std, fps) in results.items():
    print(f"{name},{avg:.2f},{std:.2f},{fps:.1f}")
