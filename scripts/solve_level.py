#!/usr/bin/env python3
"""离线整关搜索 CLI：搜出一条能清 1-1 的零死亡动作序列，写成 route JSON。

    PYTHONPATH=src .venv314/bin/python scripts/solve_level.py \\
        --game supermario --level 1-1 --beam 64 --step 2 --max-minutes 15 \\
        --out data/routes/supermario_1-1.json

自带 NESEnv（**不经过** ``fca.kernel.worker`` 的 socket/共享内存），boot 用
``fca.replay.apply_boot`` 与回放共用同一段，因此 route 的 ``boot_frames`` 与回放的
实际帧数不可能分叉。

退出码：0 写出 route；2 搜索失败/超时；1 参数或环境错误（ROM 不存在、关卡未配置）。
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.replay import boot_frames, apply_boot          # noqa: E402
from fca.route import (                                   # noqa: E402
    RouteError, load_level_entry, load_route, rom_md5, save_route,
)
from fca.search import search_level                    # noqa: E402


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _parse(argv):
    ap = argparse.ArgumentParser(prog="solve_level.py", description="整关离线 beam search")
    ap.add_argument("--game", required=True, help="configs/games.toml 的段名")
    ap.add_argument("--level", required=True, help="关卡 id（必须等于 games.toml 的 id）")
    ap.add_argument("--beam", type=int, default=64, help="每层保留节点数")
    ap.add_argument("--step", type=int, default=2, help="每层消耗帧数")
    ap.add_argument("--max-minutes", type=float, default=15.0, help="搜索墙钟预算（分钟）")
    ap.add_argument("--out", required=True, help="route 输出路径")
    ap.add_argument("--max-frames", type=int, default=4000, help="搜索帧上限（防死循环）")
    ap.add_argument("--retry", type=int, default=2, help="尝试次数；第 2 次 beam ×2")
    ap.add_argument("--stall-trigger", type=int, default=20, help="连续多少层不刷新触发助跑宏")
    ap.add_argument("--rewind", type=int, default=60, help="助跑宏回卷帧数")
    ap.add_argument("--no-macro", dest="macro", action="store_false", default=True,
                    help="关闭卡死时的助跑宏注入（诊断用）")
    ap.add_argument("--rom", default=None, help="覆盖 ROM 路径（排查用）")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)

    from fca.config import load_profile

    try:
        profile = load_profile(args.game)
    except (KeyError, OSError) as exc:
        _log(f"solve: 读不到 games 配置：{exc}")
        return 1

    try:
        spec = load_level_entry(args.game, args.level)
    except RouteError as exc:
        _log(f"solve: 关卡未配置：{exc}")
        return 1
    if spec["goal_x"] is None:
        _log(f"solve: 关卡 {spec['id']} 没配置 goal_x，不能搜索")
        return 1
    target_level = spec["target_level"]
    if target_level < 0:
        _log(f"solve: 关卡 {spec['id']} 没配置 target_level，不能判定清关")
        return 1
    goal_x = int(spec["goal_x"])
    level_addr = int(spec["level_addr"])

    rom = args.rom or profile.rom
    if not Path(rom).is_file():
        _log(f"solve: ROM 不存在：{rom}")
        return 1
    try:
        md5 = rom_md5(rom)
    except OSError as exc:
        _log(f"solve: ROM 读取失败：{rom}：{exc}")
        return 1

    try:
        from nes_py.nes_env import NESEnv
    except ImportError as exc:
        _log(f"solve: 需要 nes-py（用 .venv314/bin/python）：{exc}")
        return 1

    boot = list(profile.boot)
    expect_boot = boot_frames(boot)
    budget = max(1.0, float(args.max_minutes) * 60.0)
    started = time.monotonic()

    attempts = max(1, int(args.retry))
    beam = int(args.beam)
    result = None
    for attempt in range(1, attempts + 1):
        remaining = budget - (time.monotonic() - started)
        if remaining <= 1.0 and attempt > 1:
            _log(f"solve: 预算不足，放弃第 {attempt} 次尝试")
            break
        env = None
        try:
            env = NESEnv(rom, render_mode="rgb_array")
            env.reset()
            used = apply_boot(env, boot)
            if used != expect_boot:
                _log(f"solve: boot 帧数异常 {used} != {expect_boot}")
                return 1
            snap = env.dump_state()
            t_try = time.monotonic()
            res = search_level(
                env, snap,
                goal_x=goal_x, target_level=int(target_level),
                beam=beam, step=int(args.step), max_frames=int(args.max_frames),
                deadline=t_try + max(1.0, remaining),
                macro_rewind=bool(args.macro),
                stall_trigger=int(args.stall_trigger),
                rewind=int(args.rewind),
                x_addr=int(profile.player_x_addr), y_addr=int(profile.player_y_addr),
                scroll_x_addr=int(profile.scroll_x_addr),
                scroll_page_addr=int(profile.scroll_page_addr),
                lives_addr=int(profile.lives_addr),
                level_addr=(level_addr if level_addr >= 0 else int(profile.level_addr)),
                progress=lambda layer, bx, bn, el: _log(
                    f"layer={layer} best_x={bx} beam={bn} elapsed={el:.1f}"
                ),
                on_event=_on_event,
            )
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:      # noqa: BLE001 - 关不掉不影响结论
                    pass
        result = res
        _log(f"solve: attempt={attempt} beam={beam} layers={res.layers} "
             f"expanded={res.expanded} end_x={res.end_x} clear={res.level_clear} "
             f"elapsed={res.elapsed_s:.1f}s")
        if res.level_clear:
            break
        used_time = time.monotonic() - t_try
        _log(f"FAIL stuck_x={res.stuck_x} last_best_x={res.last_best_x} "
             f"top5={res.top5}")
        if attempt >= attempts or used_time >= 0.6 * budget:
            break
        beam *= 2
        _log(f"solve: 用 beam={beam} 重试")

    if result is None or not result.level_clear:
        return 2

    route = {
        "game": args.game,
        "level": args.level,
        "rom_md5": md5,
        "boot_frames": expect_boot,
        "segments": [[int(b), int(n)] for b, n in result.segments],
        "total_frames": int(result.total_frames),
        "end_x": int(result.end_x),
        "level_clear": True,
        "lives_start": int(result.lives_start),
        "lives_final": int(result.lives_final),
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }

    # 缺陷 D3：搜索侧的记账值（帧数、路径最远点）与回放实测可能差 1~2 px，
    # 因为两者取值的时刻不同。route 里写的数字必须是**回放能复现的**，
    # 所以在落盘前自己回放一遍，用它覆盖记账值；顺带把「写出的 route 一定能通关」
    # 变成 solve 的内建保证，而不是靠事后手工验收。
    try:
        from fca.replay import replay_route

        env = NESEnv(rom, render_mode="rgb_array")
        try:
            rep = replay_route(env, route, boot)
        finally:
            try:
                env.close()
            except Exception:      # noqa: BLE001 - 关不掉不影响结论
                pass
    except (RouteError, RuntimeError, OSError) as exc:
        _log(f"solve: 落盘前自回放失败：{exc}")
        return 2
    if not rep.level_clear or rep.life_lost:
        _log(f"solve: 落盘前自回放没通关 clear={rep.level_clear} lost={rep.life_lost}")
        return 2
    _log(f"solve: 自回放 clear={rep.level_clear} frames={rep.frames} "
         f"max_x={rep.max_x}（搜索记账 end_x={result.end_x}）")
    route["total_frames"] = int(rep.frames)
    route["end_x"] = int(rep.max_x)
    try:
        save_route(args.out, route)
        load_route(args.out)                     # 写完立刻自校验，不留半成品
    except (RouteError, OSError) as exc:
        _log(f"solve: route 写入/自校验失败：{exc}")
        return 2
    _log(f"ROUTE_OK {args.out} frames={route['total_frames']} "
         f"end_x={route['end_x']} segments={len(route['segments'])}")
    return 0


def _on_event(kind: str, **fields) -> None:
    """search_level 的事件回调（设计与任务书都要求诊断行落在 stderr）。"""
    if kind == "macro":
        _log(f"macro layer={fields['layer']} k={fields['k']} m={fields['m']} "
             f"j={fields['j']} gain={fields['gain']}")
    elif kind == "macro_none":
        _log(f"macro none layer={fields['layer']} tried={fields['tried']} "
             f"stuck_x={fields['stuck_x']}")
    elif kind == "fail":
        _log(f"search fail reason={fields['reason']} stuck_x={fields['stuck_x']} "
             f"layers={fields['layers']} elapsed={fields['elapsed']:.1f}s")


if __name__ == "__main__":
    raise SystemExit(main())
