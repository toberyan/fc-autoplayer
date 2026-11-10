"""route 回放器：把一条离线搜出来的 ``segments`` 逐帧重放到真 NES 上并判定清关。

    python -m fca.replay --game supermario --route data/routes/supermario_1-1.json

契约（设计 §5.5）：

* 末尾**最后一行** stdout 是单行 JSON：
  ``{"level_clear":true,"life_lost":false,"frames":1200,"end_x":2984,"max_x":2984}``
* 进度只写 stderr（每 100 帧一行），不 sleep、不渲染窗口；
* 退出码：0 清关且未掉命；1 回放完成但没清关/掉命；2 route 缺失或格式错 / ROM 不在 /
  ``boot_frames`` 与 ``configs/games.toml`` 不符；
* ``--hash-out``：逐帧画面 sha256 一行一个，用于确定性校验（同一 route 两次必须
  逐字节相同）；路径不可写时**在回放开跑前**以退出码 2 报出，不会把已经通关的
  结果改写成失败。
* 清关口径 = ``(($075F) << 4) | ($0760 & 0x0F) == target_level``。**两个字节都要看**：
  SMB 1-1 实测 ``$075F`` 全程为 0，真正跳变的是 ``$0760``（末帧 0→1），只盯 ``$075F``
  会把通关误判成没通。

回放逻辑不直接依赖 ``nes-py``：``replay_route()`` 只用 env 的 5 个方法
（``reset/step/dump_state/load_state/ram_values``），所以 ``tests/`` 里可以用
``FakeEnv`` 在无 ROM 的 3.12 环境下守住这些契约。
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

from fca.route import (
    RouteError,
    level_marker_matches,
    load_route,
    resolve_target_level,
    segments_frames,
)

# SMB 的 RAM 地址（与 configs/games.toml 一致；回放侧只需要这几个）
X_ADDR = 0x03AD
Y_ADDR = 0x03B8
SCROLL_X_ADDR = 0x071C
SCROLL_PAGE_ADDR = 0x071A
LIVES_ADDR = 0x075A
LEVEL_ADDR = 0x075F


@dataclass
class ReplayReport:
    level_clear: bool
    life_lost: bool
    frames: int
    end_x: int
    max_x: int
    level_id_end: int

    def line(self) -> str:
        """固定键序的单行 JSON（stdout 末行，机器可读）。"""
        return (
            '{"level_clear":%s,"life_lost":%s,"frames":%d,"end_x":%d,'
            '"max_x":%d}' % (
                "true" if self.level_clear else "false",
                "true" if self.life_lost else "false",
                int(self.frames), int(self.end_x), int(self.max_x),
            )
        )


def _marker(l0: int, l1: int) -> int:
    return ((int(l0) & 0xFF) << 4) | (int(l1) & 0x0F)


def boot_frames(boot_steps) -> int:
    """boot 序列消耗的帧数 = sum(wait + frames)，与执行口径同一个函数。"""
    return sum(int(getattr(s, "wait", 0)) + int(getattr(s, "frames", 0)) for s in boot_steps)


def apply_boot(env, boot_steps) -> int:
    """按 BootStep 序列走到 gameplay：先 wait 帧零输入，再按住 bits 共 frames 帧。

    搜索与回放**共用**本函数，boot 口径不可能分叉。返回值 = 消耗帧数
    （= ``sum(wait+frames)``，1-1 实测 90+3+180 = 273）。
    """
    used = 0
    for step in boot_steps:
        for _ in range(int(getattr(step, "wait", 0))):
            env.step(0)
            used += 1
        bits = int(getattr(step, "bits", 0)) & 0xFF
        for _ in range(int(getattr(step, "frames", 0))):
            env.step(bits)
            used += 1
    return used


def _obs_hash(obs) -> str:
    data = obs.tobytes() if hasattr(obs, "tobytes") else bytes(obs)
    return hashlib.sha256(data).hexdigest()


def replay_route(
    env,
    route: dict,
    boot_steps,
    *,
    hash_out: list | None = None,
    record: list | None = None,
    do_reset: bool = True,
    progress=None,
    target_level: int | None = None,
) -> ReplayReport:
    """reset → apply_boot → 按 ``segments`` 逐帧 ``step(bits)``，判定清关/掉命。

    * ``record`` 给了 list 时，每帧追加 ``(frame_id, $03AD, $03B8, $071C, $075A, $075F)``；
    * ``hash_out`` 给了 list 时，每帧追加画面的 sha256（十六进制）；
    * ``progress(frame_id, x)` 每 100 帧回调一次（调用方写到 stderr）；
    * ``do_reset=False`` 时不调 ``env.reset()``（给 FakeEnv 用：它只有游标，没有 reset）。

    ``level_clear`` 用 ``fca.route.level_marker_matches`` 判（唯一口径）；
    ``life_lost`` 锁存逐帧生命下降，包括先加命再掉命。
    """
    addrs = [X_ADDR, Y_ADDR, SCROLL_X_ADDR, SCROLL_PAGE_ADDR, LIVES_ADDR, LEVEL_ADDR,
             LEVEL_ADDR + 1]
    if do_reset:
        env.reset()
    used_boot = apply_boot(env, boot_steps)
    expect_boot = int(route["boot_frames"])
    if used_boot != expect_boot:
        raise RouteError(f"boot 帧数不符：配置 {used_boot} != route {expect_boot}")

    if target_level is None:
        target_level = resolve_target_level(str(route["game"]), str(route["level"]))
    target_level = int(target_level)
    if target_level < 0:
        raise RouteError(
            f"configs/games.toml 里 {route['game']}/{route['level']} 没有 target_level"
        )

    # 可选前置 route：例如 1-2 路线先回放 1-1，再等待到 1-2 可操作。
    prefix = route.get("prefix_segments") or []
    for seg in prefix:
        bits = int(seg[0]) & 0xFF
        for _ in range(int(seg[1])):
            env.step(bits)

    rv = env.ram_values(addrs)
    start_marker = _marker(rv[5], rv[6])
    lives_start = int(rv[4])
    route_lives_start = int(route["lives_start"])
    if lives_start != route_lives_start:
        raise RouteError(
            f"起点后生命 {lives_start} != route lives_start {route_lives_start}"
        )
    if "start_marker" in route and start_marker != int(route["start_marker"]):
        raise RouteError(
            f"起点 marker={start_marker} != route start_marker "
            f"{route['start_marker']}"
        )
    if "start_x" in route and int(rv[0]) != int(route["start_x"]):
        raise RouteError(f"起点 x={int(rv[0])} != route start_x {route['start_x']}")
    if "start_y" in route and int(rv[1]) != int(route["start_y"]):
        raise RouteError(f"起点 y={int(rv[1])} != route start_y {route['start_y']}")

    frame_id = 0
    max_x = 0
    world = int(rv[0]) + int(rv[2]) + 256 * int(rv[3])
    previous_lives = lives_start
    life_lost = False
    for seg in route["segments"]:
        bits = int(seg[0]) & 0xFF
        for _ in range(int(seg[1])):
            obs, _reward, _terminated, _truncated, _info = env.step(bits)
            rv = env.ram_values(addrs)
            actual_lives = int(rv[4])
            life_lost |= actual_lives < previous_lives
            previous_lives = actual_lives
            x = int(rv[0])
            y = int(rv[1])
            world = x + int(rv[2]) + 256 * int(rv[3])
            frame_id += 1
            if world > max_x:
                max_x = world
            if record is not None:
                record.append((frame_id, x, y, int(rv[2]), int(rv[4]), int(rv[5])))
            if hash_out is not None:
                hash_out.append(_obs_hash(obs))
            if progress is not None and frame_id % 100 == 0:
                progress(frame_id, world)

    rv = env.ram_values(addrs)
    level_id_end = _marker(rv[5], rv[6])
    lives_final = int(rv[4])
    return ReplayReport(
        level_clear=level_marker_matches(level_id_end, target_level, start_marker),
        life_lost=life_lost or lives_final < route_lives_start,
        frames=frame_id,
        end_x=int(world),
        max_x=int(max_x),
        level_id_end=int(level_id_end),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m fca.replay", description="逐帧回放 route")
    ap.add_argument("--route", required=True, help="route JSON 路径")
    ap.add_argument("--game", default=None, help="games.toml 段名（缺省取 route['game']）")
    ap.add_argument("--hash-out", default=None, help="逐帧画面 sha256 写到这个文件")
    ap.add_argument("--rom", default=None, help="覆盖 ROM 路径（排查/负例用）")
    args = ap.parse_args(argv)

    try:
        route = load_route(args.route)
    except RouteError as exc:
        print(f"replay: {exc}", file=sys.stderr)
        return 2

    game = args.game or str(route["game"])
    try:
        from fca.config import load_profile

        profile = load_profile(game)
    except (KeyError, OSError) as exc:
        print(f"replay: 读不到 games 配置：{exc}", file=sys.stderr)
        return 2

    rom = args.rom or profile.rom
    if not Path(rom).is_file():
        print(f"replay: ROM 不存在：{rom}", file=sys.stderr)
        return 2

    boot = list(profile.boot)
    if boot_frames(boot) != int(route["boot_frames"]):
        print(
            f"replay: boot_frames 不符：games.toml {boot_frames(boot)} != route "
            f"{route['boot_frames']}",
            file=sys.stderr,
        )
        return 2

    # --hash-out 在开跑前就打开：路径不可写属于调用参数错误，必须在花 30 秒回放之前
    # 以 exit 2 报出来，否则清关成功会被一个侧信道 IO 错误改写成失败（缺陷 D1）。
    hash_fp = None
    if args.hash_out:
        try:
            Path(args.hash_out).parent.mkdir(parents=True, exist_ok=True)
            hash_fp = open(args.hash_out, "w", encoding="utf-8")
        except OSError as exc:
            print(f"replay: --hash-out 不可写：{args.hash_out}：{exc}", file=sys.stderr)
            return 2

    try:
        from nes_py.nes_env import NESEnv
    except ImportError as exc:            # .venv（3.12）里没有 nes-py
        if hash_fp is not None:
            hash_fp.close()
        print(f"replay: 需要 nes-py（用 .venv314/bin/python）：{exc}", file=sys.stderr)
        return 2

    hashes: list[str] = []
    env = None
    try:
        try:
            env = NESEnv(rom, render_mode="rgb_array")
        except Exception as exc:          # noqa: BLE001 - ROM 解析失败属调用方输入问题
            print(f"replay: ROM 无法解析：{rom}：{exc}", file=sys.stderr)
            return 2
        report = replay_route(
            env, route, boot, hash_out=hashes,
            progress=lambda n, x: print(f"frame={n} x={x}", file=sys.stderr, flush=True),
        )
    except RouteError as exc:
        print(f"replay: {exc}", file=sys.stderr)
        return 2
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:       # noqa: BLE001 - 关闭失败不该盖住结论
                pass

    if hash_fp is not None:
        try:
            for h in hashes:
                hash_fp.write(h + "\n")
        finally:
            hash_fp.close()

    if report.frames != int(route["total_frames"]):
        print(
            f"replay: 回放 {report.frames} 帧 != route total_frames "
            f"{route['total_frames']}",
            file=sys.stderr,
        )
    # route 的 level_clear 只是历史自报值；清关必须由本次回放的 marker 变化决定。
    # 自报 true 而实测 false 时显式报错，防止“局部到达 goal_x”被当成整关完成。
    if bool(route["level_clear"]) != bool(report.level_clear):
        print(
            f"replay: route 自报 level_clear={str(bool(route['level_clear'])).lower()}"
            f" 与实测 {str(bool(report.level_clear)).lower()} 不符；以实测为准",
            file=sys.stderr,
        )

    print(report.line(), flush=True)
    ok = report.level_clear and not report.life_lost
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
