"""快环算力预算：YOLO11n 在 CPU 上各种输入尺寸的端到端延迟。"""
import time
import numpy as np
import torch
from ultralytics import YOLO

torch.set_num_threads(8)  # 快环只用一半核，另一半留给 Laya/系统

model = YOLO("models/yolo11n.pt")

for size in (256, 320, 416, 640):
    # FC 原分辨率 256x240，上采样到 size 是一种常见做法
    img = np.random.randint(0, 255, (240, 256, 3), dtype=np.uint8)
    for _ in range(2):
        model.predict(img, imgsz=size, device="cpu", verbose=False)
    ts = []
    for _ in range(8):
        t0 = time.perf_counter()
        r = model.predict(img, imgsz=size, device="cpu", verbose=False)
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    nb = 0 if r[0].boxes is None else len(r[0].boxes)
    print(f"IMG {size:4d}  median {ts[len(ts)//2]:6.1f} ms  p90 {ts[int(len(ts)*0.9)]:6.1f} ms  boxes={nb}", flush=True)

# 纯前向（去掉预处理/后处理）看算力底
x = torch.randn(1, 3, 320, 320)
m = model.model.eval().float()
with torch.no_grad():
    for _ in range(2):
        m(x)
    t0 = time.perf_counter()
    for _ in range(5):
        m(x)
    fwd = (time.perf_counter() - t0) / 5 * 1000
print(f"FORWARD_ONLY 320 {fwd:.1f} ms", flush=True)
