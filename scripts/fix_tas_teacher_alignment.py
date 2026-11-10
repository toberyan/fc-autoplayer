#!/usr/bin/env python3
"""修正 TAS 教师数据的“状态—动作错位一帧”。

旧导出在 ``emu.frameadvance()`` 前写 RAM，但没有写真实 ``emu.framecount()``；
随后把第 i 行 RAM 与第 i 行 FM2 输入配对。实测（FCEUX bridge + 逐字节对比）：
模拟器实际 frame=f 的 RAM 是旧 ``X[f+1]``，而这一帧应执行旧 ``y[f]``。因此
旧样本 ``(X[i], y[i])`` 实际是“frame=i-1 的状态 + frame=i 的动作”。

本脚本按已验证的映射重建：

    X_new[j] = X_old[j + 1]
    y_new[j] = y_old[j]          # 在模拟器 frame=j 执行、产生 frame=j+1
    prev_action_new[j] = y_new[j - 1]
    frame_new[j] = j             # RAM 状态所在的真实模拟器帧号

同时用关卡 marker 锚点自检（1-1 清关在 frame=1944、1-2 起点 frame=2443、
1-2 清关 frame=4488）；不满足就拒绝写出。

用法：
    .venv/bin/python scripts/fix_tas_teacher_alignment.py \
        --data data/local_policy/smb_world_tas_teacher.npz \
        --out data/local_policy/smb_world_tas_teacher_aligned.npz \
        --range 1-1:200:1944 --range 1-2:2443:4488
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

# 旧数据集中的 marker 跳变行（行号 = 旧数组下标）。
# 旧行 i 的实际状态帧 = i - 1；因此新数据集里这些跳变应落在 frame-1。
ANCHORS = (
    # (旧下标, 旧 marker 跳变, 新 frame, 说明)
    (1945, (0, 1), 1944, "1-1 clear marker 0->1"),
    (2444, (1, 2), 2443, "1-2 start marker 1->2"),
    (4489, (2, 3), 4488, "1-2 clear marker 2->3"),
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=False)
    for key in ("X", "y", "prev_action", "frame", "diag", "marker", "wx"):
        if key not in d:
            raise SystemExit(f"{path}: 缺字段 {key}")
    return {k: np.asarray(d[k]) for k in d.files}


def _check_anchor(marker: np.ndarray, old_i: int, old_pair, new_frame: int,
                  label: str) -> str:
    if old_i >= len(marker):
        raise SystemExit(f"{label}: 旧下标 {old_i} 超出数据长度 {len(marker)}")
    got = (int(marker[old_i - 1]), int(marker[old_i]))
    if got != old_pair:
        raise SystemExit(
            f"{label}: 旧 marker 跳变 {got} != 预期 {old_pair}；"
            "数据不是本脚本假设的错位版本"
        )
    # 修正后：状态行 old_i 变成新下标 old_i-1，即 frame=new_frame。
    return f"{label}: old[{old_i-1}]->old[{old_i}] {old_pair} => new frame {new_frame}"


def _slice(d: dict[str, np.ndarray], lo: int, hi: int) -> dict[str, np.ndarray]:
    """按真实帧号闭区间切片（aligned 数据的 frame == 下标）。"""
    return {k: v[lo:hi + 1] for k, v in d.items()}


def _save(path: Path, d: dict[str, np.ndarray], meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: v for k, v in d.items()}
    for k, v in meta.items():
        if isinstance(v, (dict, list)):
            payload[f"meta_{k}"] = np.asarray(json.dumps(v, ensure_ascii=False))
        else:
            payload[f"meta_{k}"] = np.asarray(v)
    np.savez_compressed(path, **payload)  # pyright: ignore[reportArgumentType]


def _parse_ranges(items) -> list[tuple[str, int, int]]:
    out = []
    for item in items or []:
        try:
            name, lo, hi = item.split(":")
            lo_i, hi_i = int(lo), int(hi)
        except ValueError:
            raise SystemExit(f"--range 格式应为 name:lo:hi，得到 {item!r}")
        if lo_i < 0 or hi_i < lo_i:
            raise SystemExit(f"--range 区间非法：{item!r}")
        out.append((name, lo_i, hi_i))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="修正 TAS 教师状态/动作错位")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state-shift", type=int, default=1,
                    help="真实状态帧 f 对应旧 X[f+shift]（实测为 1）")
    ap.add_argument("--range", action="append", default=[],
                    help="额外输出闭区间子集 name:lo:hi（真实帧号）")
    ap.add_argument("--audit-out", default=None)
    args = ap.parse_args(argv)
    if args.state_shift != 1:
        raise SystemExit("当前数据只验证过 state-shift=1；请先重新做 bridge 对照")

    src = Path(args.data)
    old = _load(src)
    n_old = len(old["y"])
    if len(old["X"]) != n_old:
        raise SystemExit(f"{src}: X/y 长度不符 {len(old['X'])}/{n_old}")
    # 旧数据应满足：prev_action 是 y 的左移（导出脚本的派生方式）。
    if n_old > 1 and not np.array_equal(old["prev_action"][1:], old["y"][:-1]):
        raise SystemExit(f"{src}: prev_action 不是 y 的左移；不是假设的旧格式")

    checks = [_check_anchor(old["marker"], *a) for a in ANCHORS]

    n_new = n_old - 1
    y_new = old["y"][:n_new].astype(np.uint8)
    prev_new = np.zeros(n_new, dtype=np.uint8)
    if n_new > 1:
        prev_new[1:] = y_new[:-1]
    aligned = {
        "X": old["X"][1:].astype(np.uint8),
        "y": y_new,
        "prev_action": prev_new,
        "frame": np.arange(n_new, dtype=np.int32),
        "diag": old["diag"][1:].astype(np.int16),
        "marker": old["marker"][1:].astype(np.int16),
        "wx": old["wx"][1:].astype(np.int32),
    }

    # 逐行证明映射：新 X[j] == 旧 X[j+1]；新 y[j] == 旧 y[j]。
    assert np.array_equal(aligned["X"], old["X"][1:])
    assert np.array_equal(aligned["y"], old["y"][:-1])
    assert np.array_equal(aligned["frame"], np.arange(n_new, dtype=np.int32))
    # 修正后的 marker 状态应落在 frame-1：旧 marker[i] 移到新下标 i-1。
    assert np.array_equal(aligned["marker"], old["marker"][1:])
    for _old_i, pair, new_frame, _label in ANCHORS:
        if int(aligned["marker"][new_frame]) != pair[1]:
            raise SystemExit(
                f"修正后 frame={new_frame} marker="
                f"{int(aligned['marker'][new_frame])} != {pair[1]}"
            )

    meta = {
        "source": str(src),
        "source_sha256": _sha256(src),
        "state_shift": 1,
        "frame_semantics": (
            "frame is the real emulator frame of the RAM state; "
            "y is the input applied on that frame to produce frame+1"
        ),
        "mapping": "X_new[j]=X_old[j+1]; y_new[j]=y_old[j]; frame_new[j]=j",
        "anchors": checks,
        "rows": int(n_new),
    }
    out = Path(args.out)
    _save(out, aligned, meta)
    print(f"aligned {out} rows={n_new} sha256={_sha256(out)}")
    for line in checks:
        print("  " + line)

    ranges = _parse_ranges(args.range)
    for name, lo, hi in ranges:
        if hi >= n_new:
            raise SystemExit(f"子集 {name}: 帧 {hi} 超出 aligned 长度 {n_new}")
        sub = _slice(aligned, lo, hi)
        sub_meta = dict(meta)
        sub_meta["range"] = [lo, hi]
        sub_path = out.with_name(f"{out.stem.rsplit('_aligned', 1)[0]}_{name}_aligned.npz")
        _save(sub_path, sub, sub_meta)
        print(f"subset {sub_path} frames={lo}..{hi} rows={len(sub['y'])}")

    if args.audit_out:
        audit = {
            "source": str(src),
            "out": str(out),
            "source_sha256": meta["source_sha256"],
            "out_sha256": _sha256(out),
            "rows_before": n_old,
            "rows_after": n_new,
            "anchors": checks,
            "subsets": {name: [lo, hi] for name, lo, hi in ranges},
        }
        Path(args.audit_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.audit_out).write_text(
            json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"audit {args.audit_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
