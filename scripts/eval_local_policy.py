#!/usr/bin/env python3
"""本地策略闭环鲁棒性评测：从 boot 开始，在指定帧注入扰动，再看是否仍能一命清关。

    PYTHONPATH=src .venv314/bin/python scripts/eval_local_policy.py \\
        --model models/fc_smb_local_policy.npz --workers 16

    # 固定随机种子的独立扰动集（先落盘，之后可作为留出集复用）
    PYTHONPATH=src .venv314/bin/python scripts/eval_local_policy.py \\
        --model models/fc_smb_local_policy_aug.npz --seed 7 --count 64 \\
        --write-suite data/eval/smb_1-1_holdout_seed7.json

不经过内核/窗口，直接用 nes-py 跑策略；用于比较不同训练数据/模型。
每个 case 输出 ``(帧, 扰动键, 帧数, 清关帧, 掉命, max_wx, level_end)``。
汇总给出通过率和 Wilson 95% 区间；固定 seed 的 case 清单可复现，不能拿同一批
调参后又当留出集。

退出码：0 = 所有 case 都清关；1 = 有失败；2 = 参数/模型/ROM 错误。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import get_context
from typing import Any
from pathlib import Path

# BLAS 线程必须在 numpy 导入前限制；默认 1 线程，显式环境变量优先。
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile                    # noqa: E402
from fca.decide.local_model import LocalPolicy, LocalPolicyError  # noqa: E402
from fca.live import life_dropped                       # noqa: E402
from fca.replay import apply_boot                       # noqa: E402

PROFILE: Any = None
POLICY: Any = None
MAX_FRAMES = 4000

# 排错动作：停、左、左+B、右、A+右、右+B、A+右+B。
PERTURB_ACTIONS = (0x00, 0x40, 0x42, 0x80, 0x81, 0x82, 0x83)
PERTURB_LENGTHS = (1, 2, 3, 6, 12)


def _parse(argv):
    ap = argparse.ArgumentParser(prog="eval_local_policy.py")
    ap.add_argument("--model", default="models/fc_smb_local_policy_aug.npz")
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1))
    ap.add_argument("--frames", type=int, default=4000)
    ap.add_argument("--quick", action="store_true",
                    help="旧口径：只测 1 帧扰动（6 个固定时刻 × 4 个按键）")
    ap.add_argument("--seed", type=int, default=None,
                    help="生成可复现的随机扰动集；与 --suite 互斥")
    ap.add_argument("--count", type=int, default=64,
                    help="--seed 时生成的 case 数")
    ap.add_argument("--suite", default=None,
                    help="读取固定 case 清单 JSON（留出集），格式见 --write-suite")
    ap.add_argument("--write-suite", default=None,
                    help="把本次 case 清单写入 JSON（先固定再评测）")
    ap.add_argument("--rom", default=None)
    return ap.parse_args(argv)


def _legacy_cases(quick: bool):
    out = []
    for pf in (50, 300, 600, 1000, 1400, 1800):
        for bits in (0x00, 0x40, 0x80, 0x81):
            for k in ((1,) if quick else (1, 3, 6)):
                out.append((pf, k, bits))
    return out


def _random_cases(seed: int, count: int):
    """固定种子的随机扰动集：时刻 × 按键 × 持续帧数。

    去重后按帧排序；若 count 比可生成空间大，按实际数量返回。
    这是**可复现的测试集**，不是对任意扰动的统计保证。
    """
    rng = np.random.default_rng(int(seed))
    seen: set[tuple[int, int, int]] = set()
    out: list[tuple[int, int, int]] = []
    limit = max(1, int(count))
    tries = 0
    while len(out) < limit and tries < limit * 50:
        tries += 1
        pf = int(rng.integers(30, 1900))
        bits = int(PERTURB_ACTIONS[int(rng.integers(0, len(PERTURB_ACTIONS)))])
        k = int(PERTURB_LENGTHS[int(rng.integers(0, len(PERTURB_LENGTHS)))])
        key = (pf, k, bits)
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    out.sort()
    return out


def _load_suite(path: str):
    data = json.loads(Path(path).expanduser().read_text())
    if not isinstance(data, list) or not data:
        raise ValueError("suite 必须是非空数组")
    out = []
    for item in data:
        if isinstance(item, dict):
            pf = item["frame"]
            k = item["frames"]
            bits = item["bits"]
        else:
            pf, k, bits = item
        bits = int(bits, 0) if isinstance(bits, str) else int(bits)
        out.append((int(pf), int(k), bits & 0xFF))
    return out


def _write_suite(path: str, cases) -> None:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"frame": int(pf), "frames": int(k), "bits": hex(int(bits) & 0xFF)}
        for pf, k, bits in cases
    ]
    p.write_text(json.dumps(payload, indent=2) + "\n")


def _wilson(ok: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = ok / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _run_one(case):
    pf, k, bits = case
    from nes_py.nes_env import NESEnv

    env = NESEnv(os.path.expanduser(PROFILE.rom), render_mode="rgb_array")
    try:
        env.reset()
        apply_boot(env, PROFILE.boot)
        lives0 = int(env.ram_values([0x075A])[0])
        prev_lives = lives0
        max_wx = 0
        level_end = 0
        death = False
        clear_frame = -1
        prev_bits = 0
        for frame in range(MAX_FRAMES):
            ram = np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)
            act = (int(bits) if pf <= frame < pf + k
                   else int(POLICY.predict(ram, prev_bits)))
            env.step(act)
            prev_bits = int(act) & 0xFF
            rv = env.ram_values([0x03AD, 0x03B8, 0x071C, 0x071A, 0x075A, 0x075F, 0x0760])
            x, _y, sx, pg, lives, l0, l1 = [int(v) for v in rv]
            wx = x + sx + 256 * pg
            max_wx = max(max_wx, wx)
            level_end = ((l0 & 0xFF) << 4) | (l1 & 0x0F)
            if life_dropped(prev_lives, lives):
                death = True
                break
            prev_lives = lives
            if level_end == 1:
                clear_frame = frame + 1
                break
        return (pf, hex(bits), k, clear_frame, death, max_wx, level_end)
    finally:
        env.close()


def _region(frame: int) -> str:
    if frame < 600:
        return "early"
    if frame < 1400:
        return "mid"
    return "late"


def main(argv=None) -> int:
    global PROFILE, POLICY, MAX_FRAMES
    args = _parse(argv)
    try:
        PROFILE = load_profile(args.game)
    except (KeyError, OSError) as exc:
        print(f"eval: {exc}", file=sys.stderr)
        return 2
    try:
        POLICY = LocalPolicy(os.path.expanduser(args.model))
    except LocalPolicyError as exc:
        print(f"eval: {exc}", file=sys.stderr)
        return 2
    if not Path(os.path.expanduser(args.rom or PROFILE.rom)).is_file():
        print(f"eval: ROM 不存在：{args.rom or PROFILE.rom}", file=sys.stderr)
        return 2
    if args.rom:
        PROFILE.rom = args.rom
    MAX_FRAMES = int(args.frames)

    if args.suite and args.seed is not None:
        print("eval: --suite 与 --seed 只能二选一", file=sys.stderr)
        return 2
    try:
        if args.suite:
            cases = _load_suite(args.suite)
            origin = f"suite={args.suite}"
        elif args.seed is not None:
            cases = _random_cases(int(args.seed), int(args.count))
            origin = f"seed={args.seed} count={len(cases)}"
        else:
            cases = _legacy_cases(bool(args.quick))
            origin = f"legacy quick={bool(args.quick)}"
    except (OSError, ValueError, KeyError) as exc:
        print(f"eval: case 清单读取失败：{exc}", file=sys.stderr)
        return 2
    if args.write_suite:
        _write_suite(args.write_suite, cases)

    print(f"eval: model={POLICY.path} cases={len(cases)} workers={args.workers} "
          f"origin={origin}", file=sys.stderr)
    results = []
    with get_context("fork").Pool(min(int(args.workers), len(cases))) as pool:
        for r in pool.imap_unordered(_run_one, cases):
            print(r, flush=True)
            results.append(r)
    ok = sum(1 for r in results if r[3] > 0)
    exact = sum(1 for r in results if r[3] == 2046)
    lo, hi = _wilson(ok, len(cases))
    print(f"SUMMARY {ok}/{len(cases)} clear (exact={exact}) "
          f"wilson95=[{lo:.3f},{hi:.3f}]", flush=True)
    for region in ("early", "mid", "late"):
        sub = [r for r in results if _region(int(r[0])) == region]
        if not sub:
            continue
        passed = sum(1 for r in sub if r[3] > 0)
        print(f"REGION {region} {passed}/{len(sub)}", flush=True)
    return 0 if ok == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
