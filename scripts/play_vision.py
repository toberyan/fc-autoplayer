#!/usr/bin/env python3
"""纯视觉实时玩家：内核 60 Hz + 连续画面 → 本地 MLP → 按键。

    PYTHONPATH=src .venv/bin/python scripts/play_vision.py \\
        --game supermario --model models/fc_smb_vision_policy.npz \\
        --max-frames 2200 --render --scale 3

控制输入只有最近 stack 帧灰度画面；RAM 仅用于关卡/生命验收，不进入模型。
退出码同 ``play_local.py``。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

# BLAS 线程必须在 numpy 导入前限制；默认 1 线程，显式环境变量优先。
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile                   # noqa: E402
from fca.decide.local_model import LocalPolicy, LocalPolicyError  # noqa: E402
from fca.kernel.client import KernelClient  # noqa: E402
from fca.live import (
    SEND_FALLBACK,
    SEND_OK,
    SEND_STALE,
    boot_paused,
    life_dropped,
    level_marker,
    send_bits,
    world_x,
)
from fca.vision import PREPROCESS_VERSION, build_feature, to_gray
from fca.route import level_marker_matches             # noqa: E402


def _parse(argv):
    ap = argparse.ArgumentParser(prog="play_local.py", description="本地模型实时玩 FC")
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--model", default="models/fc_smb_vision_policy.npz")
    ap.add_argument("--max-frames", type=int, default=4000,
                    help="boot 后最多发多少个控制帧")
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--sync", choices=("plan", "send"), default="plan",
                    help="plan=带 expect_frame_id 的逐帧原子执行；send=直接写 bits")
    ap.add_argument("--strict", action="store_true",
                    help="严格时序口径：任何 stale 都判本次评测无效（退出码 1）")
    ap.add_argument("--render", action="store_true", help="打开实时窗口（需要 GLX）")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--delay", type=float, default=0.0, help="开演前倒计时秒数")
    ap.add_argument("--hold", type=float, default=0.0,
                    help="结束后保留窗口多少秒（看清升旗/结算）")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)




def main(argv=None) -> int:
    args = _parse(argv)
    if args.strict and args.sync != "plan":
        print("play_local: --strict 只能与 --sync plan 一起用", file=sys.stderr)
        return 2
    try:
        profile = load_profile(args.game)
    except (KeyError, OSError) as exc:
        print(f"play_local: 读不到配置：{exc}", file=sys.stderr)
        return 2
    try:
        policy = LocalPolicy(os.path.expanduser(args.model))
    except LocalPolicyError as exc:
        print(f"play_local: {exc}", file=sys.stderr)
        return 2
    if not Path(os.path.expanduser(profile.rom)).is_file():
        print(f"play_local: ROM 不存在：{profile.rom}", file=sys.stderr)
        return 2

    if not args.quiet:
        print(f"vision policy {policy.info()}", file=sys.stderr)
    if not policy.visual or policy.stack < 1:
        print("play_vision: 模型缺 frame_hw/stack，不能用纯视觉入口", file=sys.stderr)
        return 2

    viewer: subprocess.Popen | None = None
    if args.delay > 0:
        time.sleep(float(args.delay))

    k = KernelClient(profile.rom, realtime=True, max_frames=0, autostart=False)
    frames = 0
    max_x = 0
    end_x = 0
    lives0 = -1
    life_lost = False
    clear = False
    stale = 0
    stale_sent = 0
    protocol_violation = False
    skipped = 0
    frame_gaps = 0
    missing_frames = 0
    last_gray = None
    infer_ms: list[float] = []
    ack_ms: list[float] = []
    try:
        k.start()
        boot_frame = boot_paused(k, profile)
        boot_pkt = k.latest_frame(timeout=2.0)
        if boot_pkt.frame_id != boot_frame:
            print(f"play_local: boot 帧不一致 {boot_pkt.frame_id} != {boot_frame}",
                  file=sys.stderr)
            return 2
        if args.render:
            viewer = subprocess.Popen(
                [sys.executable, str(_REPO / "scripts" / "frame_viewer.py"),
                 "--shm", k.shm_name, "--scale", str(args.scale)],
                env=dict(os.environ),
            )
        lives0 = int(boot_pkt.ram[profile.lives_addr]) if profile.lives_addr >= 0 else -1
        prev_lives = lives0
        start_marker = level_marker(boot_pkt.ram, profile)
        t_start = time.perf_counter()
        pkt = boot_pkt
        frame_buffer: deque = deque(maxlen=int(policy.stack))
        action_hist: deque = deque(maxlen=int(policy.stack))

        while frames < args.max_frames:
            if args.max_seconds and time.perf_counter() - t_start > args.max_seconds:
                break
            t0 = time.perf_counter()
            if pkt.screen is None or tuple(pkt.screen.shape) != (240, 256, 3):
                missing_frames += 1
                if args.strict:
                    protocol_violation = True
                    break
                if last_gray is None:
                    break
                g = last_gray
            else:
                g = to_gray(pkt.screen, policy.frame_hw)
                last_gray = g
            frame_buffer.append(g)
            last_action = int(action_hist[-1]) if action_hist else 0
            feat = build_feature(list(frame_buffer), last_action,
                                 policy.classes, int(policy.stack),
                                 with_action=policy.uses_action_history)
            bits = policy.predict(feat)
            infer_ms.append((time.perf_counter() - t0) * 1000.0)
            sent_frame = pkt.frame_id
            observed_at = pkt.timestamp

            status = send_bits(k, bits, sent_frame, sync=args.sync)
            if status == SEND_STALE:
                stale += 1
                if args.strict:
                    # 严格口径：观察-动作绑定失败即本次评测无效；不许用旧动作兜底。
                    protocol_violation = True
                    if not args.quiet:
                        print(f"PROTOCOL_VIOLATION stale frame={sent_frame}",
                              file=sys.stderr)
                    break
                # 重新观察 → 重新推理 → 再提交一次（动作绑定到新帧）。
                try:
                    fresh = k.latest_frame(timeout=0.5)
                except TimeoutError:
                    fresh = pkt
                if fresh.frame_id != pkt.frame_id:
                    pkt = fresh
                    sent_frame = pkt.frame_id
                    observed_at = pkt.timestamp
                    t_infer = time.perf_counter()
                    g = to_gray(pkt.screen, policy.frame_hw)
                    frame_buffer.append(g)
                    last_action = int(action_hist[-1]) if action_hist else 0
                    feat = build_feature(list(frame_buffer), last_action,
                                         policy.classes, int(policy.stack),
                                         with_action=policy.uses_action_history)
                    bits = policy.predict(feat)
                    infer_ms.append((time.perf_counter() - t_infer) * 1000.0)
                    status = send_bits(k, bits, sent_frame, sync=args.sync,
                                       on_stale="send")
                else:
                    # 内核没有前进（暂停或调度停滞）：显式兜底，保住闭环；
                    # 这是“未绑定观察帧”的动作，单独计数。
                    k.send(bits, ttl=1, macro="local")
                    status = SEND_FALLBACK
            ack_ms.append((time.time() - observed_at) * 1000.0)
            if status == SEND_FALLBACK:
                stale_sent += 1
            if status in (SEND_OK, SEND_FALLBACK):
                action_hist.append(int(bits) & 0xFF)

            frames += 1
            try:
                pkt = k.latest_frame(timeout=1.0)
            except TimeoutError:
                break
            if pkt.frame_id > sent_frame + 1:
                skipped += pkt.frame_id - sent_frame - 1
                frame_gaps += 1
                if args.strict:
                    protocol_violation = True
                    if not args.quiet:
                        print(f"PROTOCOL_VIOLATION frame_gap {sent_frame}->"
                              f"{pkt.frame_id}", file=sys.stderr)
                    break

            ram = pkt.ram
            wx = world_x(ram, profile)
            end_x = wx
            if wx > max_x:
                max_x = wx
            lives = int(ram[profile.lives_addr]) if profile.lives_addr >= 0 else -1

            if life_dropped(prev_lives, lives):
                life_lost = True
                if not args.quiet:
                    print(f"LIFE_LOST {prev_lives}->{lives} at frame={frames} wx={wx}",
                          file=sys.stderr)
                break
            if lives >= 0:
                prev_lives = lives
            marker = level_marker(ram, profile)
            if profile.target_level >= 0 and level_marker_matches(
                    marker, profile.target_level, start_marker):
                clear = True
                break

            if not args.quiet and frames % 100 == 0:
                p = np.asarray(infer_ms[-100:])
                print(f"frame={frames} wx={wx} max={max_x} "
                      f"infer_p50={np.median(p):.2f}ms p99={np.percentile(p, 99):.2f}ms "
                      f"stale={stale} skipped={skipped}", file=sys.stderr, flush=True)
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

    p = np.asarray(infer_ms) if infer_ms else np.zeros(1)
    a = np.asarray(ack_ms) if ack_ms else np.zeros(1)
    lives_final = (int(pkt.ram[profile.lives_addr])
                   if profile.lives_addr >= 0 else -1)
    level_id_end = level_marker(pkt.ram, profile)
    result = {
        "level_clear": bool(clear),
        "life_lost": bool(life_lost),
        "frames": int(frames),
        "game_frames": int(pkt.frame_id - boot_frame),
        "end_x": int(end_x),
        "max_x": int(max_x),
        "lives_start": int(lives0),
        "lives_final": int(lives_final),
        "level_id_end": int(level_id_end),
        "infer_p50_ms": round(float(np.median(p)), 3),
        "infer_p99_ms": round(float(np.percentile(p, 99)), 3),
        "ack_p50_ms": round(float(np.median(a)), 3),
        "ack_p99_ms": round(float(np.percentile(a, 99)), 3),
        "stale": int(stale),
        "stale_sent": int(stale_sent),
        "protocol_violation": bool(protocol_violation),
        "skipped": int(skipped),
        "frame_gaps": int(frame_gaps),
        "missing_frames": int(missing_frames),
        "sync": args.sync,
        "strict": bool(args.strict),
        "model": str(policy.path),
        "vision": True,
        "frame_hw": list(policy.frame_hw),
        "stack": int(policy.stack),
        "preprocess": PREPROCESS_VERSION,
    }
    print(json.dumps(result, separators=(",", ":")), flush=True)
    ok = clear and not life_lost and not protocol_violation
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
