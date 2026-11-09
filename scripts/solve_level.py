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
import os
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
    segments_frames, trim_segments,
)
from fca.search import DEFAULT_ACTIONS, search_level     # noqa: E402


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _parse(argv):
    ap = argparse.ArgumentParser(prog="solve_level.py", description="整关离线 beam search")
    ap.add_argument("--game", required=True, help="configs/games.toml 的段名")
    ap.add_argument("--level", required=True, help="关卡 id（必须等于 games.toml 的 id）")
    ap.add_argument("--beam", type=int, default=64, help="每层保留节点数")
    ap.add_argument("--step", type=int, default=2, help="每层消耗帧数")
    ap.add_argument("--max-minutes", type=float, default=15.0,
                    help="整个命令墙钟预算（分钟，含起点准备与搜索）")
    ap.add_argument("--out", required=True, help="route 输出路径")
    ap.add_argument("--max-frames", type=int, default=4000, help="搜索帧上限（防死循环）")
    ap.add_argument("--retry", type=int, default=2, help="尝试次数；第 2 次 beam ×2")
    ap.add_argument("--stall-trigger", type=int, default=20, help="连续多少层不刷新触发助跑宏")
    ap.add_argument("--rewind", type=int, default=60, help="助跑宏回卷帧数")
    ap.add_argument("--no-macro", dest="macro", action="store_false", default=True,
                    help="关闭卡死时的助跑宏注入（诊断用）")
    ap.add_argument("--fingerprint", choices=("legacy", "dynamic"), default="legacy",
                    help="状态去重指纹；dynamic 额外保留速度与升降相位")
    ap.add_argument("--death-mode", choices=("y", "lives"), default=None,
                    help="y=当前 y 阈值判死；lives=只以生命减少判死（默认取关卡配置）")
    ap.add_argument("--prefix", default=None,
                    help="先回放的前置 route；默认取 games.toml 的 level.prefix")
    ap.add_argument("--start-marker", type=int, default=None,
                    help="期望的关卡起点 marker；默认取 games.toml 的 start_marker")
    ap.add_argument("--start-x", type=int, default=None)
    ap.add_argument("--start-y", type=int, default=None)
    ap.add_argument("--max-wait", type=int, default=1800,
                    help="等待关卡可操作状态的最大帧数")
    ap.add_argument("--resume-frontier", default=None,
                    help="从失败前沿 route 的状态继续搜索")
    ap.add_argument("--resume-backoff", type=int, default=0,
                    help="续搜前从 frontier 末尾回退的帧数（避开必死末帧）")
    ap.add_argument("--frontier-out", default=None,
                    help="失败时保存前沿 route；默认 <out 去后缀>_frontier.json")
    ap.add_argument("--actions", nargs="+", default=None,
                    help="动作集合（十六进制，如 0x00 0x80 0x20 0xA0）；默认取关卡配置")
    ap.add_argument("--rom", default=None, help="覆盖 ROM 路径（排查用）")
    return ap.parse_args(argv)


def _marker_of(rv) -> int:
    return ((int(rv[5]) & 0xFF) << 4) | (int(rv[6]) & 0x0F)


def _resolve_path(path: str) -> Path:
    p = Path(os.path.expanduser(str(path)))
    if p.is_file():
        return p
    alt = _REPO / p
    return alt if alt.is_file() else p


def _prepare_start(env, profile, spec, args, *, level_addr, expect_boot, rom_md5_value):
    """回放前置 route 并等待到目标关卡起点；返回 (prefix_segments, frames, meta)。"""
    level_addr = int(level_addr)
    addrs = [int(profile.player_x_addr), int(profile.player_y_addr),
             int(profile.scroll_x_addr), int(profile.scroll_page_addr),
             int(profile.lives_addr), level_addr, level_addr + 1]
    prefix_path = args.prefix if args.prefix is not None else spec.get("prefix")
    start_marker = (args.start_marker if args.start_marker is not None
                    else spec.get("start_marker", -1))
    start_x = args.start_x if args.start_x is not None else spec.get("start_x")
    start_y = args.start_y if args.start_y is not None else spec.get("start_y")
    segments: list[list[int]] = []
    prefix_frames = 0

    if prefix_path:
        pre = load_route(str(_resolve_path(prefix_path)))
        if str(pre["game"]) != str(args.game):
            raise RouteError(f"prefix game={pre['game']} != {args.game}")
        if int(pre["boot_frames"]) != int(expect_boot):
            raise RouteError(
                f"prefix boot_frames={pre['boot_frames']} != {expect_boot}")
        if str(pre["rom_md5"]) != str(rom_md5_value):
            raise RouteError("prefix ROM 指纹与当前 ROM 不一致")
        if not bool(pre["level_clear"]):
            raise RouteError("prefix route 不是清关路线")
        lives_addr = int(profile.lives_addr)
        lives0 = int(env.ram_values([lives_addr])[0]) if lives_addr >= 0 else -1
        if lives0 >= 0 and lives0 != int(pre["lives_start"]):
            raise RouteError(
                f"prefix 起点生命 {lives0} != {pre['lives_start']}")
        for bits, count in pre["segments"]:
            for _ in range(int(count)):
                env.step(int(bits) & 0xFF)
                prefix_frames += 1
        if lives_addr >= 0 and int(env.ram_values([lives_addr])[0]) < lives0:
            raise RouteError("prefix 回放掉命")
        segments.extend([[int(b), int(n)] for b, n in pre["segments"]])

    wait = 0
    if start_marker is not None and int(start_marker) >= 0:
        want = int(start_marker)
        for _ in range(max(1, int(args.max_wait))):
            rv = [int(v) for v in env.ram_values(addrs)]
            ok = _marker_of(rv) == want
            if start_x is not None:
                ok = ok and rv[0] == int(start_x)
            if start_y is not None:
                ok = ok and rv[1] == int(start_y)
            if ok:
                break
            env.step(0)
            wait += 1
        else:
            raise TimeoutError(
                f"等待关卡起点 marker={want} x={start_x} y={start_y} 超时")
        if wait:
            segments.append([0, wait])

    rv = [int(v) for v in env.ram_values(addrs)]
    marker = _marker_of(rv)
    if start_marker is not None and int(start_marker) >= 0 and marker != int(start_marker):
        raise RouteError(f"起点 marker={marker} != {start_marker}")
    if start_x is not None and rv[0] != int(start_x):
        raise RouteError(f"起点 x={rv[0]} != {start_x}")
    if start_y is not None and rv[1] != int(start_y):
        raise RouteError(f"起点 y={rv[1]} != {start_y}")
    return segments, prefix_frames + wait, {
        "start_marker": (int(start_marker) if start_marker is not None
                         and int(start_marker) >= 0 else None),
        "start_x": (int(start_x) if start_x is not None else None),
        "start_y": (int(start_y) if start_y is not None else None),
    }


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
    if args.death_mode is None:
        args.death_mode = str(spec.get("death_mode", "y"))
    target_level = spec["target_level"]
    if target_level < 0:
        _log(f"solve: 关卡 {spec['id']} 没配置 target_level，不能判定清关")
        return 1
    if spec["goal_x"] is None:
        # marker-only：goal_x 缺失时只以关卡号变化判成功（1-2 当前就是这样）。
        goal_x = -1
        _log(f"solve: 关卡 {spec['id']} 没配置 goal_x，改用 marker-only 搜索")
    else:
        goal_x = int(spec["goal_x"])
    level_addr = int(spec["level_addr"])
    action_spec = args.actions if args.actions is not None else spec.get("actions")
    if action_spec:
        if isinstance(action_spec, str):
            action_spec = [action_spec]
        actions = tuple(int(str(a), 0) & 0xFF for a in action_spec)
    else:
        actions = DEFAULT_ACTIONS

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
    command_deadline = started + budget

    attempts = max(1, int(args.retry))
    beam = int(args.beam)
    result = None
    prefix_segments: list[list[int]] = []
    prefix_frames = 0
    start_meta: dict = {}
    for attempt in range(1, attempts + 1):
        remaining = command_deadline - time.monotonic()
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
            try:
                prefix_segments, prefix_frames, start_meta = _prepare_start(
                    env, profile, spec, args, level_addr=level_addr,
                    expect_boot=expect_boot, rom_md5_value=md5,
                )
            except (RouteError, TimeoutError) as exc:
                _log(f"solve: 关卡起点准备失败：{exc}")
                return 2
            rv = env.ram_values([int(profile.player_x_addr),
                                 int(profile.player_y_addr),
                                 int(profile.lives_addr)])
            _log(f"solve: start marker={start_meta.get('start_marker')} "
                 f"x={int(rv[0])} y={int(rv[1])} lives={int(rv[2])} "
                 f"prefix_frames={prefix_frames}")
            frontier_segments: list[list[int]] = []
            frontier_frames = 0
            if args.resume_frontier:
                front = load_route(args.resume_frontier)
                if str(front["game"]) != str(args.game) or str(front["level"]) != str(args.level):
                    raise RouteError("frontier 的 game/level 与当前求解不一致")
                if str(front["rom_md5"]) != str(md5):
                    raise RouteError("frontier ROM 指纹不一致")
                for key in ("start_marker", "start_x", "start_y"):
                    if (key in front and start_meta.get(key) is not None
                            and int(front[key]) != int(start_meta[key])):
                        raise RouteError(f"frontier 起点 {key} 不一致")
                lives_addr = int(profile.lives_addr)
                lives0 = int(env.ram_values([lives_addr])[0]) if lives_addr >= 0 else -1
                front_segments = [[int(b), int(n)] for b, n in front["segments"]]
                if args.resume_backoff:
                    keep = max(1, segments_frames(front_segments)
                               - int(args.resume_backoff))
                    front_segments = trim_segments(front_segments, keep)
                    _log(f"solve: resume backoff={args.resume_backoff} "
                         f"keep_frames={segments_frames(front_segments)}")
                for bits, count in front_segments:
                    for _ in range(int(count)):
                        env.step(int(bits) & 0xFF)
                if lives_addr >= 0 and int(env.ram_values([lives_addr])[0]) < lives0:
                    raise RouteError("frontier 回放掉命")
                frontier_segments = front_segments
                frontier_frames = segments_frames(frontier_segments)
                _log(f"solve: resume frontier frames={frontier_frames} "
                     f"end_x={front['end_x']}")
            snap = env.dump_state()
            t_try = time.monotonic()
            res = search_level(
                env, snap,
                goal_x=goal_x, target_level=int(target_level),
                beam=beam, step=int(args.step), max_frames=int(args.max_frames),
                actions=actions,
                deadline=command_deadline,
                macro_rewind=bool(args.macro),
                fingerprint=str(args.fingerprint),
                death_mode=str(args.death_mode),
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
        full_segments = frontier_segments + [
            [int(b), int(n)] for b, n in res.segments
        ]
        _log(f"solve: attempt={attempt} beam={beam} layers={res.layers} "
             f"expanded={res.expanded} end_x={res.end_x} clear={res.level_clear} "
             f"elapsed={res.elapsed_s:.1f}s")
        if res.level_clear:
            break
        used_time = time.monotonic() - t_try
        _log(f"FAIL stuck_x={res.stuck_x} last_best_x={res.last_best_x} "
             f"top5={res.top5}")
        if full_segments:
            frontier_path = Path(args.frontier_out) if args.frontier_out else (
                Path(args.out).with_name(Path(args.out).stem + "_frontier.json"))
            fr = {
                "game": args.game, "level": args.level, "rom_md5": md5,
                "boot_frames": expect_boot,
                "segments": full_segments,
                "total_frames": int(segments_frames(full_segments)),
                "end_x": int(res.stuck_x), "level_clear": False,
                "lives_start": int(res.lives_start),
                "lives_final": int(res.lives_final),
                "created_at": datetime.now(timezone.utc).astimezone().isoformat(
                    timespec="seconds"),
            }
            if prefix_segments:
                fr["prefix_segments"] = [[int(b), int(n)] for b, n in prefix_segments]
                fr["prefix_frames"] = int(prefix_frames)
            for key in ("start_marker", "start_x", "start_y"):
                if start_meta.get(key) is not None:
                    fr[key] = int(start_meta[key])
            try:
                save_route(frontier_path, fr)
                _log(f"solve: frontier saved {frontier_path} "
                     f"frames={fr['total_frames']} end_x={fr['end_x']}")
            except (RouteError, OSError) as exc:
                _log(f"solve: frontier 保存失败：{exc}")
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
        "segments": full_segments,
        "total_frames": int(segments_frames(full_segments)),
        "end_x": int(result.end_x),
        "level_clear": True,
        "lives_start": int(result.lives_start),
        "lives_final": int(result.lives_final),
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    if prefix_segments:
        route["prefix_segments"] = [[int(b), int(n)] for b, n in prefix_segments]
        route["prefix_frames"] = int(prefix_frames)
    for key in ("start_marker", "start_x", "start_y"):
        if start_meta.get(key) is not None:
            route[key] = int(start_meta[key])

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
        _log(f"macro layer={fields['layer']} k={fields['k']} "
             f"w={fields.get('w', 0)} m={fields['m']} "
             f"j={fields['j']} gain={fields['gain']}")
    elif kind == "macro_none":
        _log(f"macro none layer={fields['layer']} tried={fields['tried']} "
             f"stuck_x={fields['stuck_x']}")
    elif kind == "fail":
        _log(f"search fail reason={fields['reason']} stuck_x={fields['stuck_x']} "
             f"layers={fields['layers']} elapsed={fields['elapsed']:.1f}s")


if __name__ == "__main__":
    raise SystemExit(main())
