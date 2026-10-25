from pathlib import Path

import numpy as np
import pytest

from fca.accel import detect

ROOT = Path(__file__).resolve().parents[1]
OV_MODEL = ROOT / "models/yolo11n_openvino_model"


def test_detect_backends():
    pytest.importorskip("openvino")
    info = detect()
    assert "CPU" in info.openvino_devices
    if "GPU" in info.openvino_devices:
        assert info.yolo_device in {"intel:gpu", "intel:npu"} or info.yolo_device.startswith("intel:")
    else:
        assert info.yolo_device == "cpu"
    assert info.laya_device in {"xpu", "cuda", "cpu"}


@pytest.mark.skipif(not OV_MODEL.exists(), reason="OpenVINO YOLO 模型不存在")
def test_yolo_openvino_runs():
    pytest.importorskip("ultralytics")
    pytest.importorskip("openvino")
    from fca.perceive.yolo import YoloDetector

    info = detect()
    det = YoloDetector(OV_MODEL, device=info.yolo_device, imgsz=320)
    img = np.zeros((240, 256, 3), dtype=np.uint8)
    assert isinstance(det.predict(img), list)
    stats = det.benchmark(img, n=5)
    assert stats["median_ms"] < 100, stats
