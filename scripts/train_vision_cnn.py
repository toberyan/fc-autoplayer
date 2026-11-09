#!/usr/bin/env python3
"""训练小型视觉时序 CNN：最近 stack 帧灰度画面 + 上一实际按键 one-hot → 按键。

    PYTHONPATH=src .venv/bin/python scripts/train_vision_cnn.py \\
        --data data/local_policy/smb_1-1_vision_v2.npz \\
        --out models/fc_smb_vision_cnn.npz --epochs 60

与 ``train_vision_policy.py``（sklearn MLP）的区别：卷积保留空间结构，
同一条示范在闭环里更不容易被“卡在管子前”这类未见状态击穿。

导出 ``.npz`` 直接兼容 ``fca.decide.local_model.LocalPolicy``（arch=cnn，
numpy 前向，运行期不依赖 torch）。训练依赖 torch（.venv），部署不依赖。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.vision import PREPROCESS_VERSION, build_feature  # noqa: E402


def _parse(argv):
    ap = argparse.ArgumentParser(prog="train_vision_cnn.py")
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--out", default="models/fc_smb_vision_cnn.npz")
    ap.add_argument("--stack", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=16,
                    help="第一层通道数；后续为 2x/2x")
    ap.add_argument("--class-weight-power", type=float, default=0.5)
    ap.add_argument("--stack-freeze-p", type=float, default=0.0,
                    help="把整段历史冻结成最后一帧的概率：教模型在画面静止（被挡住）时也能行动")
    ap.add_argument("--allow-legacy", action="store_true",
                    help="接受没有 preprocess 标记的旧数据（帧格式未变时使用）")
    ap.add_argument("--val-frac", type=float, default=0.2,
                    help="按时间取末尾比例做留出；单条轨迹上只作参考")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    return ap.parse_args(argv)


def _build_dataset(paths, stack: int, *, allow_legacy: bool = False,
                   freeze_p: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(int(seed))
    loaded = []
    frame_hw = None
    all_y = []
    for path in paths:
        p = Path(path).expanduser()
        d = np.load(p, allow_pickle=False)
        if "F" not in d or "y" not in d:
            raise SystemExit(f"vision-cnn: {p} 缺 F/y")
        pre = str(d["preprocess"]) if "preprocess" in d else "legacy"
        if pre != PREPROCESS_VERSION and not allow_legacy:
            raise SystemExit(f"vision-cnn: {p} preprocess={pre} != {PREPROCESS_VERSION}"
                             f"（旧数据可加 --allow-legacy）")
        F = np.asarray(d["F"], dtype=np.uint8)
        y = np.asarray(d["y"], dtype=np.int64).reshape(-1)
        if F.ndim != 3 or len(F) != len(y):
            raise SystemExit(f"vision-cnn: {p} 形状不符 {F.shape}/{y.shape}")
        if frame_hw is None:
            frame_hw = F.shape[1:]
        elif F.shape[1:] != tuple(frame_hw):
            raise SystemExit(f"vision-cnn: {p} 帧尺寸不一致 {F.shape[1:]}")
        loaded.append((p, F, y))
        all_y.append(y)
    # 全局动作类别：多个数据源的动作集合必须统一，否则特征维度对不上。
    classes = np.unique(np.concatenate(all_y))
    feats, labels = [], []
    for _p, F, y in loaded:
        for i in range(len(y)):
            frames = F[max(0, i - stack + 1): i + 1]
            if freeze_p > 0 and rng.random() < freeze_p:
                # 冻结历史：stack 帧全相同，模拟“被挡住/相机不动”的真实学生状态。
                frames = np.repeat(frames[-1:], stack, axis=0)
            last = int(y[i - 1]) if i > 0 else 0
            feats.append(build_feature(frames, last, classes, stack))
            labels.append(int(y[i]))
    return np.stack(feats), np.asarray(labels, dtype=np.int64), tuple(frame_hw)


def _export_npz(model, out: Path, *, frame_hw, stack, classes, uses_action_history):
    payload = {
        "arch": np.asarray("cnn"),
        "frame_hw": np.asarray(frame_hw, dtype=np.int32),
        "stack": np.asarray([stack], dtype=np.int32),
        "classes": np.asarray(classes, dtype=np.int64),
        "uses_action_history": np.asarray([int(bool(uses_action_history))],
                                          dtype=np.int32),
        "preprocess": np.asarray(PREPROCESS_VERSION),
    }
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    for name, arr in sd.items():
        payload["p_" + name.replace(".", "_")] = np.asarray(arr, dtype=np.float32)
    payload["input_dim"] = np.asarray(
        [int(np.prod(frame_hw)) * stack
         + (len(classes) if uses_action_history else 0)], dtype=np.int64)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        print(f"vision-cnn: 训练需要 torch（.venv）：{exc}", file=sys.stderr)
        return 2
    torch.set_num_threads(max(1, int(args.threads)))
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    try:
        X, y, frame_hw = _build_dataset(args.data, int(args.stack),
                                       allow_legacy=bool(args.allow_legacy),
                                       freeze_p=float(args.stack_freeze_p),
                                       seed=int(args.seed))
    except SystemExit as exc:
        print(str(exc), file=sys.stderr)
        return 2
    classes = np.unique(y)
    if len(classes) < 2:
        print("vision-cnn: 只有一个类别，无法训练", file=sys.stderr)
        return 2
    stack = int(args.stack)
    base = int(np.prod(frame_hw)) * stack
    if X.shape[1] != base + len(classes):
        print(f"vision-cnn: 特征维度 {X.shape[1]} != {base}+{len(classes)}",
              file=sys.stderr)
        return 2
    xf = X.astype(np.float32) / 255.0
    Xf = torch.from_numpy(xf[:, :base]).reshape(-1, stack, *frame_hw)
    Xa = torch.from_numpy(xf[:, base:])
    cls_index = {int(c): i for i, c in enumerate(classes)}
    Y = torch.from_numpy(np.asarray([cls_index[int(v)] for v in y],
                                    dtype=np.int64))

    n = len(Y)
    n_val = int(n * float(args.val_frac)) if args.val_frac > 0 else 0
    tr = torch.arange(0, n - n_val) if n_val else torch.arange(0, n)
    va = torch.arange(n - n_val, n) if n_val else None

    width = int(args.width)
    n_cls = len(classes)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv0 = nn.Conv2d(stack, width, 5, stride=1, padding=2)
            self.conv1 = nn.Conv2d(width, width * 2, 3, stride=1, padding=1)
            self.conv2 = nn.Conv2d(width * 2, width * 2, 3, stride=1, padding=1)
            # 三次 2x2 maxpool 后的空间尺寸
            h, w = frame_hw[0] // 8, frame_hw[1] // 8
            flat = width * 2 * h * w
            self.fc0 = nn.Linear(flat + n_cls, 128)
            self.fc1 = nn.Linear(128, n_cls)
            self.register_buffer("mean", torch.zeros(1))
            self.register_buffer("std", torch.ones(1))

        def forward(self, frames, action):
            x = F.relu(self.conv0(frames))
            x = F.max_pool2d(x, 2)
            x = F.relu(self.conv1(x))
            x = F.max_pool2d(x, 2)
            x = F.relu(self.conv2(x))
            x = F.max_pool2d(x, 2)
            x = x.flatten(1)
            return self.fc1(F.relu(self.fc0(torch.cat([x, action], dim=1))))

    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr=float(args.lr))
    counts = np.bincount(Y.numpy(), minlength=n_cls).astype(np.float32)
    cw = (counts.sum() / (n_cls * np.maximum(counts, 1.0))) ** float(args.class_weight_power)
    cw_t = torch.from_numpy((cw / cw.mean()).astype(np.float32))
    lossf = nn.CrossEntropyLoss(weight=cw_t)

    print(f"vision-cnn: samples={n} hw={frame_hw} stack={stack} "
          f"classes={classes.tolist()} class_weights={cw.round(3).tolist()}")
    bs = max(1, int(args.batch))
    best = None
    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        perm = tr[torch.randperm(len(tr))]
        total = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            logits = model(Xf[idx], Xa[idx])
            loss = lossf(logits, Y[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            pred = model(Xf[tr], Xa[tr]).argmax(1)
            acc = float((pred == Y[tr]).float().mean())
            line = f"epoch {epoch}: train_loss={total / len(tr):.4f} train_acc={acc:.4f}"
            if va is not None:
                vpred = model(Xf[va], Xa[va]).argmax(1)
                vacc = float((vpred == Y[va]).float().mean())
                line += f" val_acc={vacc:.4f}"
                score = vacc
            else:
                score = acc
            if best is None or score >= best[0]:
                best = (score, {k: v.detach().clone() for k, v in model.state_dict().items()})
            print(line, flush=True)
    if best is not None:
        model.load_state_dict(best[1])

    out = Path(args.out).expanduser()
    _export_npz(model, out, frame_hw=frame_hw, stack=stack, classes=classes,
                uses_action_history=True)
    print(f"saved {out} (best_score={best[0]:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
