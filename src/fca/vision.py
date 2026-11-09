"""纯视觉数据的唯一预处理/历史构建口径。

训练、采集、恢复与部署都调用这里，避免“先拼轨迹再堆帧”的跨轨迹污染。
"""
from __future__ import annotations

import numpy as np

PREPROCESS_VERSION = "blockmean_v1"


def to_gray(screen, frame_hw=(60, 64)) -> np.ndarray:
    """240x256 RGB → frame_hw 灰度，使用空间块面积平均（不是隔点采样）。"""
    a = np.asarray(screen)
    if a.ndim != 3 or a.shape[2] < 3:
        raise ValueError(f"画面形状不符：{a.shape}")
    fh, fw = int(frame_hw[0]), int(frame_hw[1])
    if fh < 1 or fw < 1 or a.shape[0] % fh or a.shape[1] % fw:
        raise ValueError(f"frame_hw {frame_hw} 不能整除画面 {a.shape[:2]}")
    bh, bw = a.shape[0] // fh, a.shape[1] // fw
    g = a.reshape(fh, bh, fw, bw, a.shape[2]).mean(axis=(1, 3, 4))
    return np.clip(g, 0, 255).astype(np.uint8)


def pad_stack(frames, stack: int) -> list[np.ndarray]:
    """取最近 stack 帧；不足时用最早一帧补齐（专家 t=0 的口径）。"""
    out = [np.asarray(f, dtype=np.uint8) for f in frames][-int(stack):]
    if not out:
        raise ValueError("frames 为空")
    while len(out) < int(stack):
        out.insert(0, out[0])
    return out


def action_onehot(last_action: int, classes, *, scale: int = 255) -> np.ndarray:
    v = np.zeros(len(classes), dtype=np.uint8)
    try:
        idx = int(np.where(np.asarray(classes) == int(last_action))[0][0])
    except (IndexError, ValueError):
        return v
    v[idx] = int(scale)
    return v


def build_feature(frames, last_action: int, classes, stack: int, *,
                  with_action: bool = True) -> np.ndarray:
    """最近 stack 帧 + 上一个实际按键 one-hot（255 表示 1，随帧一起 /255）。

    ``with_action=False`` 对应早期只吃画面的权重；模型布局由
    ``LocalPolicy.uses_action_history`` 决定，训练/采集/部署必须一致。
    """
    fs = pad_stack(frames, stack)
    flat = np.concatenate([f.reshape(-1) for f in fs])
    if not with_action:
        return flat.astype(np.uint8)
    return np.concatenate([flat, action_onehot(last_action, classes)]).astype(np.uint8)


def feature_dim(frame_hw, stack: int, n_classes: int, *,
                with_action: bool = True) -> int:
    base = int(frame_hw[0]) * int(frame_hw[1]) * int(stack)
    return base + (int(n_classes) if with_action else 0)
