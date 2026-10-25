"""加速后端探测与选择。

优先级：
  - YOLO：OpenVINO GPU（Arc iGPU）> OpenVINO NPU > CPU
  - Laya：torch XPU（若安装）> torch CUDA > CPU

OpenVINO 是 YOLO 的主路径：Ultralytics 直接支持 `intel:gpu` / `intel:npu`
设备串。Laya 是 PyTorch 自定义模型，优先用 XPU；没有 XPU 时保持 CPU，绝不
假装 GPU 可用。

环境变量覆盖：
  FCA_YOLO_DEVICE=intel:gpu|cpu|intel:npu
  FCA_LAYA_DEVICE=xpu|cuda|cpu
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


@dataclass
class AccelInfo:
    openvino_devices: list[str] = field(default_factory=list)
    torch_version: str = ""
    torch_cuda: bool = False
    torch_xpu: bool = False
    yolo_device: str = "cpu"
    laya_device: str = "cpu"
    npu_node: bool = False
    notes: list[str] = field(default_factory=list)

    def describe(self) -> str:
        return (
            f"OpenVINO={self.openvino_devices or ['-']} "
            f"torch={self.torch_version or '-'} cuda={self.torch_cuda} xpu={self.torch_xpu} "
            f"yolo={self.yolo_device} laya={self.laya_device} npu_node={self.npu_node}"
        )


@lru_cache(maxsize=1)
def detect() -> AccelInfo:
    info = AccelInfo()
    try:
        import openvino as ov

        info.openvino_devices = list(ov.Core().available_devices)
    except Exception as exc:  # noqa: BLE001 - 探测失败就回退
        info.notes.append(f"openvino 不可用: {type(exc).__name__}: {exc}")

    try:
        import torch

        info.torch_version = torch.__version__
        info.torch_cuda = bool(torch.cuda.is_available())
        try:
            info.torch_xpu = bool(torch.xpu.is_available())
        except Exception:
            info.torch_xpu = False
    except Exception as exc:  # noqa: BLE001
        info.notes.append(f"torch 不可用: {type(exc).__name__}: {exc}")

    info.npu_node = Path("/dev/accel/accel0").exists()
    if info.npu_node and "NPU" not in info.openvino_devices:
        info.notes.append(
            "检测到 /dev/accel/accel0，但 OpenVINO 未列出 NPU；"
            "通常是缺少 libze_intel_npu 或当前用户不在 render 组。"
        )

    env_yolo = os.environ.get("FCA_YOLO_DEVICE", "").strip()
    if env_yolo:
        info.yolo_device = env_yolo
    elif "GPU" in info.openvino_devices:
        info.yolo_device = "intel:gpu"
    elif "NPU" in info.openvino_devices:
        info.yolo_device = "intel:npu"
    else:
        info.yolo_device = "cpu"

    env_laya = os.environ.get("FCA_LAYA_DEVICE", "").strip()
    if env_laya:
        info.laya_device = env_laya
    elif info.torch_xpu:
        info.laya_device = "xpu"
    elif info.torch_cuda:
        info.laya_device = "cuda"
    else:
        info.laya_device = "cpu"

    return info


def reset_cache() -> None:
    detect.cache_clear()


def main() -> int:
    info = detect()
    print(info.describe())
    for note in info.notes:
        print("note:", note)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
