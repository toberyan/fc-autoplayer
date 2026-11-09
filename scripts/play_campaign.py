#!/usr/bin/env python3
"""跨关卡实时会话：同一个内核里逐关加载本地模型，生命跨关继承。

    PYTHONPATH=src .venv/bin/python scripts/play_campaign.py \\
        --manifest configs/campaigns/supermario.json \\
        --render --scale 3 --hold 8

manifest 每关：``id / model / target_level / start_marker / start_x / start_y``。
``target_level`` 是该关清关后的关卡号；``start_marker`` 是下一关开始时的关卡号。
1-1 的 target=1，1-2 的 start_marker=2；1-2 的 target=3（1-3 开始）。

与 ``play_local.py`` 的区别：不重启内核、不重跑 boot；1-1 清关后继续用 0 输入
等待 1-2 真正可操作，再切换 1-2 模型。任一关掉命/超时即停止。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

# BLAS 线程必须在 numpy 导入前限制；默认 1 线程，显式环境变量优先。
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

from fca.config import load_profile                   # noqa: E402
from fca.decide.local_model import LocalPolicy, LocalPolicyError  # noqa: E402
from fca.kernel.client import KernelClient            # noqa: E402
from fca.live import (                                # noqa: E402
    SEND_FALLBACK, SEND_STALE, boot_paused, level_marker, life_dropped,
    model_boot, send_bits, world_x,
)


def _parse(argv):
    ap = argparse.ArgumentParser(prog="play_campaign.py")
    ap.add_argument("--manifest", default="configs/campaigns/supermario.json")
    ap.add_argument("--game", default=None)
    ap.add_argument("--max-frames", type=int, default=4000,
                    help="每关最多控制帧数")
    ap.add_argument("--max-wait", type=int, default=1800,
                    help="关卡切换最多等待帧数")
    ap.add_argument("--boot-model", default=None,
                    help="启动/过场模型；设置后所有非游玩按键由模型产生")
    ap.add_argument("--intro-frames", type=int, default=180)
    ap.add_argument("--sync", choices=("plan", "send"), default="plan")
    ap.add_argument("--strict", action="store_true",
                    help="严格时序口径：任何 stale 都判 campaign 无效")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--hold", type=float, default=0.0)
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def _load_manifest(path: str, game: str | None):
    p = Path(path).expanduser()
    if not p.is_file():
        raise ValueError(f"manifest 不存在：{p}")
    data = json.loads(p.read_text())
    g = game or data.get("game")
    levels = data.get("levels")
    if not g or not isinstance(levels, list) or not levels:
        raise ValueError(f"manifest 缺 game/levels：{p}")
    out = []
    for i, item in enumerate(levels):
        if not isinstance(item, dict):
            raise ValueError(f"levels[{i}] 不是对象")
        out.append({
            "id": str(item.get("id", f"level-{i}")),
            "model": str(item["model"]),
            "target_level": int(item["target_level"]),
            "start_marker": int(item.get("start_marker", -1)),
            "start_x": (None if item.get("start_x") is None else int(item["start_x"])),
            "start_y": (None if item.get("start_y") is None else int(item["start_y"])),
        })
    return g, out


def _wait_start(k: KernelClient, profile, spec, max_wait: int, prev_lives: int,
                wait_policy=None):
    """等待下一关真正可操作；切换期间按键由 wait_policy（或 0）产生。"""
    for _ in range(max(1, int(max_wait))):
        pkt = k.latest_frame(timeout=1.0)
        lives = int(pkt.ram[profile.lives_addr]) if profile.lives_addr >= 0 else -1
        if life_dropped(prev_lives, lives):
            return pkt, lives, True
        if lives >= 0:
            prev_lives = lives
        marker = level_marker(pkt.ram, profile)
        x = int(pkt.ram[profile.player_x_addr]) if profile.player_x_addr >= 0 else -1
        y = int(pkt.ram[profile.player_y_addr]) if profile.player_y_addr >= 0 else -1
        ok = marker == spec["start_marker"]
        if spec["start_x"] is not None:
            ok = ok and x == spec["start_x"]
        if spec["start_y"] is not None:
            ok = ok and y == spec["start_y"]
        if ok:
            return pkt, prev_lives, False
        bits = int(wait_policy.predict(pkt.ram)) if wait_policy is not None else 0
        k.send(bits, ttl=1, macro="wait_level")
    raise TimeoutError(f"等待 {spec['id']} 开始超时（marker={spec['start_marker']}）")


def main(argv=None) -> int:
    args = _parse(argv)
    if args.strict and args.sync != "plan":
        print("campaign: --strict 只能与 --sync plan 一起用", file=sys.stderr)
        return 2
    try:
        game, specs = _load_manifest(args.manifest, args.game)
        profile = load_profile(game)
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"campaign: {exc}", file=sys.stderr)
        return 2
    if not Path(os.path.expanduser(profile.rom)).is_file():
        print(f"campaign: ROM 不存在：{profile.rom}", file=sys.stderr)
        return 2
    policies: dict[str, LocalPolicy] = {}
    for spec in specs:
        try:
            policies[spec["model"]] = LocalPolicy(spec["model"])
        except LocalPolicyError as exc:
            print(f"campaign: {exc}", file=sys.stderr)
            return 2
        if not args.quiet:
            print(f"campaign: level={spec['id']} {policies[spec['model']].info()}",
                  file=sys.stderr)
    boot_policy = None
    if args.boot_model:
        try:
            boot_policy = LocalPolicy(args.boot_model)
        except LocalPolicyError as exc:
            print(f"campaign: boot model: {exc}", file=sys.stderr)
            return 2

    viewer: subprocess.Popen | None = None
    k = KernelClient(profile.rom, realtime=True, max_frames=0, autostart=False)
    levels_out = []
    frames_total = 0
    max_x = 0
    end_x = 0
    lives0 = -1
    life_lost = False
    campaign_clear = False
    stale = 0
    stale_sent = 0
    skipped = 0
    protocol_violation = False
    try:
        k.start()
        if boot_policy is not None:
            boot_info = model_boot(k, profile, boot_policy,
                                   intro_frames=args.intro_frames,
                                   max_frames=400, strict=args.strict)
            pkt = k.latest_frame(timeout=2.0, new_only=False)
            if not args.quiet:
                print(f"campaign: model boot {boot_info} frame={pkt.frame_id}",
                      file=sys.stderr)
        else:
            boot_frame = boot_paused(k, profile)
            pkt = k.latest_frame(timeout=2.0)
            if pkt.frame_id != boot_frame:
                print("campaign: boot 帧不一致", file=sys.stderr)
                return 2
        if args.render:
            viewer = subprocess.Popen(
                [sys.executable, str(_REPO / "scripts" / "frame_viewer.py"),
                 "--shm", k.shm_name, "--scale", str(args.scale)],
                env=dict(os.environ),
            )
        lives0 = int(pkt.ram[profile.lives_addr]) if profile.lives_addr >= 0 else -1
        prev_lives = lives0

        for idx, spec in enumerate(specs):
            if idx > 0:
                try:
                    pkt, prev_lives, died = _wait_start(
                        k, profile, spec, args.max_wait, prev_lives,
                        wait_policy=boot_policy)
                except TimeoutError as exc:
                    print(f"campaign: {exc}", file=sys.stderr)
                    break
                if died:
                    life_lost = True
                    if not args.quiet:
                        print(f"LIFE_LOST during wait for {spec['id']}",
                              file=sys.stderr)
                    break
            policy = policies[spec["model"]]
            level_frames = 0
            level_clear = False
            level_max_x = 0
            level_end_x = 0
            prev_bits = 0
            while level_frames < args.max_frames:
                bits = policy.predict(pkt.ram, prev_bits)
                sent_frame = pkt.frame_id
                status = send_bits(k, bits, sent_frame, sync=args.sync)
                if status == SEND_STALE:
                    stale += 1
                    if args.strict:
                        protocol_violation = True
                        if not args.quiet:
                            print(f"campaign: PROTOCOL_VIOLATION {spec['id']} "
                                  f"frame={sent_frame}", file=sys.stderr)
                        break
                    try:
                        fresh = k.latest_frame(timeout=0.5)
                    except TimeoutError:
                        fresh = pkt
                    if fresh.frame_id != pkt.frame_id:
                        pkt = fresh
                        sent_frame = pkt.frame_id
                        bits = policy.predict(pkt.ram, prev_bits)
                        status = send_bits(k, bits, sent_frame,
                                           sync=args.sync, on_stale="send")
                    else:
                        k.send(bits, ttl=1, macro="local")
                        status = SEND_FALLBACK
                if status == SEND_FALLBACK:
                    stale_sent += 1
                prev_bits = int(bits) & 0xFF
                level_frames += 1
                frames_total += 1
                try:
                    next_pkt = k.latest_frame(timeout=1.0)
                except TimeoutError:
                    break
                if next_pkt.frame_id > sent_frame + 1:
                    skipped += next_pkt.frame_id - sent_frame - 1
                pkt = next_pkt
                wx = world_x(pkt.ram, profile)
                level_end_x = wx
                level_max_x = max(level_max_x, wx)
                max_x = max(max_x, wx)
                end_x = wx
                lives = (int(pkt.ram[profile.lives_addr])
                         if profile.lives_addr >= 0 else -1)
                if life_dropped(prev_lives, lives):
                    life_lost = True
                    if not args.quiet:
                        print(f"LIFE_LOST {prev_lives}->{lives} at {spec['id']} "
                              f"frame={level_frames} wx={wx}", file=sys.stderr)
                    break
                if lives >= 0:
                    prev_lives = lives
                if level_marker(pkt.ram, profile) == spec["target_level"]:
                    level_clear = True
                    break
            levels_out.append({
                "id": spec["id"],
                "clear": bool(level_clear),
                "frames": int(level_frames),
                "end_x": int(level_end_x),
                "max_x": int(level_max_x),
            })
            if protocol_violation or life_lost or not level_clear:
                break
        campaign_clear = (len(levels_out) == len(specs)
                          and all(x["clear"] for x in levels_out)
                          and not life_lost
                          and not protocol_violation)
    finally:
        if viewer is not None:
            if args.hold > 0:
                time.sleep(float(args.hold))
            try:
                viewer.terminate()
                viewer.wait(timeout=2.0)
            except Exception:
                try:
                    viewer.kill()
                except Exception:
                    pass
        k.close()

    lives_final = (int(pkt.ram[profile.lives_addr])
                   if profile.lives_addr >= 0 else -1)
    result = {
        "campaign_clear": bool(campaign_clear),
        "life_lost": bool(life_lost),
        "frames": int(frames_total),
        "end_x": int(end_x),
        "max_x": int(max_x),
        "lives_start": int(lives0),
        "lives_final": int(lives_final),
        "stale": int(stale),
        "stale_sent": int(stale_sent),
        "skipped": int(skipped),
        "protocol_violation": bool(protocol_violation),
        "strict": bool(args.strict),
        "levels": levels_out,
    }
    print(json.dumps(result, separators=(",", ":")), flush=True)
    return 0 if campaign_clear else 1


if __name__ == "__main__":
    raise SystemExit(main())
