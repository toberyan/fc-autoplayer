"""多关卡一命 runner。

    python -m fca.runner --game supermario --levels 1-1 --one-life
    python -m fca.runner --game supermario --levels 1-1,1-2

控制器目前是离线 OneLifeSolver：它用内核快照 probe 选择不掉命的动作。
Laya 的实时技能层在 scripts/watch_smb.py；把 Laya 提案接入 runner 时必须
先经过同一套生命/目标守卫，不能让零样本 Laya 直接出帧。

退出码（契约，下游按此判定）：
  0 = 所有请求关卡 cleared=True 且（--one-life 时）one_life=True
  2 = 配置/环境错误（未知关卡、goal_x 未配置、ROM 缺失、内核启动失败）
  1 = 其余一切未清关（含掉命、规划失败、stuck、all candidates dead）
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

from fca.config import load_profile
from fca.kernel.client import KernelError
from fca.levels import LevelRunner, load_levels


def _err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--levels", default="", help="逗号分隔的关卡 id；空=全部")
    ap.add_argument("--max-frames", type=int, default=1700)
    ap.add_argument("--block-frames", type=int, default=45)
    ap.add_argument("--horizon", type=int, default=150)
    ap.add_argument("--one-life", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    # 1. 配置：未知游戏 / 配置读不到 / TOML 坏了
    try:
        profile = load_profile(args.game)
    except (KeyError, OSError, tomllib.TOMLDecodeError) as exc:
        _err(f"配置错误：{exc}")
        return 2

    # 2. ROM 必须存在（内核起不来之前就拦掉）
    rom = Path(profile.rom).expanduser()
    if not rom.is_file():
        _err(f"ROM 不存在：{rom}")
        return 2

    # 3. 关卡配置
    try:
        levels = load_levels(args.game)
    except (KeyError, OSError, tomllib.TOMLDecodeError) as exc:
        _err(f"配置错误：{exc}")
        return 2

    # 4. --levels 解析
    wanted = [x.strip() for x in args.levels.split(",") if x.strip()]
    if wanted:
        missing = set(wanted) - {lv.id for lv in levels}
        if missing:
            _err(f"未知关卡：{sorted(missing)}；可用：{sorted(lv.id for lv in levels)}")
            return 2
        levels = [lv for lv in levels if lv.id in wanted]

    # 5. 关卡可用性：显式请求缺 goal_x 直接拒；未指定则过滤掉并警告
    if wanted:
        for lv in levels:
            if lv.goal_x is None:
                _err(f"关卡 {lv.id} 未配置 goal_x")
                return 2
    else:
        skipped = [lv.id for lv in levels if lv.goal_x is None]
        if skipped:
            levels = [lv for lv in levels if lv.goal_x is not None]
            _err(f"跳过未配置 goal_x 的关卡：{skipped}")
        if not levels:
            _err("没有可运行的关卡（全部缺 goal_x）")
            return 2

    # 6. 参数一致性：commit 点不能超过 probe 视野
    if args.block_frames > args.horizon:
        _err(f"block_frames({args.block_frames}) 必须 <= horizon({args.horizon})")
        return 2

    # 7. 起内核 + 跑关卡；内核启动失败算环境错误
    runner = LevelRunner(
        profile,
        levels,
        max_frames=args.max_frames,
        block_frames=args.block_frames,
        horizon=args.horizon,
        one_life=args.one_life,
        quiet=args.quiet,
    )
    try:
        results = runner.run()
    except KernelError as exc:
        _err(f"内核错误：{exc}")
        return 2

    # 8. 结果仍打 stdout（格式不变），退出码按 cleared/one_life 判定
    print(json.dumps([r.as_dict() for r in results], ensure_ascii=False, indent=2))
    ok = bool(results) and all(
        r.cleared and (not args.one_life or r.one_life) for r in results
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
