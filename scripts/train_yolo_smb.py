"""训练 SMB sprite YOLO11n，并把 best.pt 导出为 OpenVINO。

默认 3 epochs / CPU；Arc GPU 训练需要 PyTorch XPU 或 IPEX，当前 .venv 只有
CUDA build，所以训练仍走 CPU，推理走 OpenVINO GPU。

用法：
    PYTHONPATH=src .venv/bin/python scripts/train_yolo_smb.py
    PYTHONPATH=src .venv/bin/python scripts/train_yolo_smb.py --epochs 10 --device cpu
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/yolo/dataset.yaml"))
    ap.add_argument("--base", default=str(ROOT / "models/yolo11n.pt"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="smb1")
    ap.add_argument("--target", default="models/fc_smb1.pt")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--no-copy", action="store_true",
                    help="只训练，不覆盖目标权重（用于 smoke）")
    args = ap.parse_args(argv)

    data = Path(args.data)
    if not data.exists():
        raise FileNotFoundError(f"数据集不存在：{data}，先跑 scripts/collect_smb_dataset.py")

    model = YOLO(args.base)
    model.train(
        data=str(data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,
        device=args.device,
        project=str(ROOT / "runs/fc_yolo"),
        name=args.name,
        exist_ok=True,
        pretrained=True,
        plots=False,
        verbose=True,
    )
    save_dir = Path(getattr(model.trainer, "save_dir", ROOT / "runs/fc_yolo" / args.name))
    best = save_dir / "weights/best.pt"
    if not best.exists():
        raise FileNotFoundError(f"训练没有产出 best.pt：{best}")

    print(f"BEST {best}")
    if args.no_copy:
        print("SKIP COPY (--no-copy)")
        return 0

    target = Path(args.target)
    if not target.is_absolute():
        target = ROOT / target
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, target)
    print(f"COPIED {target}")

    if not args.no_export:
        exported = YOLO(str(target)).export(format="openvino", imgsz=args.imgsz)
        print(f"EXPORTED {exported}")

    metrics = getattr(model, "metrics", None)
    if metrics is not None:
        print("METRICS", metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
