"""多关卡一命 runner。

    python -m fca.runner --game supermario --levels 1-1 --one-life
    python -m fca.runner --game supermario --levels 1-1,1-2

控制器目前是离线 OneLifeSolver：它用内核快照 probe 选择不掉命的动作。
Laya 的实时技能层在 scripts/watch_smb.py；把 Laya 提案接入 runner 时必须
先经过同一套生命/目标守卫，不能让零样本 Laya 直接出帧。
"""
from __future__ import annotations

import argparse
import json

from fca.config import load_profile
from fca.levels import LevelRunner, load_levels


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

    profile = load_profile(args.game)
    levels = load_levels(args.game)
    wanted = [x.strip() for x in args.levels.split(",") if x.strip()]
    if wanted:
        levels = [lv for lv in levels if lv.id in wanted]
        missing = set(wanted) - {lv.id for lv in levels}
        if missing:
            raise SystemExit(f"未知关卡：{sorted(missing)}；可用：{[lv.id for lv in load_levels(args.game)]}")

    runner = LevelRunner(
        profile,
        levels,
        max_frames=args.max_frames,
        block_frames=args.block_frames,
        horizon=args.horizon,
        one_life=args.one_life,
        quiet=args.quiet,
    )
    results = runner.run()
    print(json.dumps([r.as_dict() for r in results], ensure_ascii=False, indent=2))
    ok = bool(results) and all(r.cleared and (not args.one_life or r.one_life) for r in results)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
