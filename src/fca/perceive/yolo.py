"""YOLO 检测封装：优先 OpenVINO GPU，其次 CPU。

模型是 COCO 预训练时，FC 画面通常 0 个框；这不是后端问题，是权重问题。M2b
会训练 FC sprite 权重，本封装不需要改。OpenVINO 模型目录由
`yolo export format=openvino imgsz=320` 生成。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from fca.accel import detect
from fca.contracts import Box, Entity

# COCO 类别到跨游戏范畴的弱映射；FC 自定义权重会直接用我们的 6 类名。
_COCO_TO_KIND = {
    "person": "player",
    "bird": "enemy_flyer",
    "cat": "enemy_walker",
    "dog": "enemy_walker",
    "sports ball": "projectile",
    "apple": "item",
    "orange": "item",
    "question_block": "block",
    "item": "item",
    "enemy_walker": "enemy_walker",
    "enemy_koopa": "enemy_koopa",
    "pipe": "pipe",
    "pit": "pit",
    "ground": "ground",
    "goal": "goal",
    "coin": "coin",
}


class YoloDetector:
    def __init__(
        self,
        model_path: str | Path = "models/yolo11n_openvino_model",
        *,
        device: str | None = None,
        imgsz: int = 320,
        conf: float = 0.25,
        verbose: bool = False,
    ) -> None:
        from ultralytics import YOLO

        self.model_path = Path(model_path)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.verbose = verbose
        self.is_openvino = (
            self.model_path.name.endswith("_openvino_model")
            or self.model_path.suffix == ".xml"
            or (self.model_path.is_dir() and (self.model_path / "openvino_model.xml").exists())
        )
        if device is None:
            device = detect().yolo_device if self.is_openvino else "cpu"
        self.device = device
        self.model = YOLO(str(self.model_path))

    def warmup(self, image: np.ndarray | None = None) -> None:
        img = np.zeros((240, 256, 3), dtype=np.uint8) if image is None else image
        self.model.predict(img, imgsz=self.imgsz, conf=self.conf,
                           device=self.device, verbose=False)

    def predict(self, screen: np.ndarray) -> list[Entity]:
        # 内核输出是 RGB；Ultralytics 的 numpy 输入按 BGR 解释（训练图也是 BGR）。
        img = np.asarray(screen)
        if img.ndim == 3 and img.shape[2] == 3:
            img = np.ascontiguousarray(img[:, :, ::-1])
        result = self.model.predict(
            img, imgsz=self.imgsz, conf=self.conf,
            device=self.device, verbose=False,
        )[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        conf = boxes.conf.cpu().numpy()
        cls = boxes.cls.cpu().numpy().astype(int)
        names: dict[int, str] = getattr(result, "names", {}) or {}
        out: list[Entity] = []
        for (x1, y1, x2, y2), c, k in zip(xyxy, conf, cls):
            name = names.get(int(k), str(k))
            out.append(Entity(
                kind=_COCO_TO_KIND.get(name, name),
                box=Box(float(x1), float(y1), float(x2 - x1), float(y2 - y1)),
                conf=float(c),
            ))
        return out

    def benchmark(self, screen: np.ndarray, n: int = 20) -> dict[str, float]:
        self.warmup(screen)
        times = []
        for _ in range(n):
            t = time.perf_counter()
            self.predict(screen)
            times.append((time.perf_counter() - t) * 1000)
        times.sort()
        return {
            "median_ms": times[len(times) // 2],
            "p90_ms": times[min(len(times) - 1, int(len(times) * 0.9))],
            "min_ms": times[0],
            "n": float(n),
        }

    def info(self) -> dict[str, Any]:
        return {
            "model": str(self.model_path),
            "device": self.device,
            "openvino": self.is_openvino,
            "imgsz": self.imgsz,
        }
