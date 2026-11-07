"""nes-py 内核子进程。

必须用 .venv314（Python >=3.13）启动：

    PYTHONPATH=src .venv314/bin/python -m fca.kernel.worker \
        --rom <rom> --shm <name> --socket <path>

主控通过 Unix socket 发命令，通过共享内存读画面/RAM。内核线程不碰 torch、
不碰文件 IO；唯一可能阻塞的是 socket.accept（启动时）和视频解码（nes-py 内部）。
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import time
import traceback
from collections import deque
from multiprocessing import shared_memory

import numpy as np

from fca.kernel.protocol import (
    decode_lines,
    encode_stats,
    frame_view,
    ram_view,
    read_header,
    write_header,
)


def _publish(buf, index: int, obs: np.ndarray, ram: np.ndarray,
             frame_id: int, episode: int, done: bool) -> int:
    """写入一帧，返回新的槽位号。seqlock 写序：奇 → 数据 → 偶。"""
    seq = read_header(buf)[0]
    next_index = 1 - index
    write_header(buf, seq + 1, frame_id, episode, done, next_index)
    frame_view(buf, next_index)[:] = obs
    ram_view(buf)[:] = ram
    write_header(buf, seq + 2, frame_id, episode, done, next_index)
    return next_index


def _probe(
    env,
    snap,
    candidates: list[list[list[int]]],
    horizon: int,
    x_addr: int,
    y_addr: int,
    scroll_x_addr: int = -1,
    scroll_page_addr: int = -1,
    lives_addr: int = -1,
) -> list[dict]:
    """从当前快照试候选动作序列，返回每条轨迹的 RAM 玩家位置。

    不推进真实游戏：每个候选前 load_state(snap)，全部结束后再 restore。
    这是 3.5.2 的 MPC 最小实现，候选由快环给，内核只负责回放和测坐标。
    """
    use_scroll = scroll_x_addr >= 0 and scroll_page_addr >= 0
    use_lives = lives_addr >= 0
    addrs = [x_addr, y_addr]
    if use_scroll:
        addrs += [scroll_x_addr, scroll_page_addr]
    if use_lives:
        addrs.append(lives_addr)
    initial_lives = (
        int(env.ram_values([lives_addr])[0]) if use_lives else -1
    )
    results: list[dict] = []
    try:
        for ci, segments in enumerate(candidates):
            env.load_state(snap)
            x = y = 0
            max_x = -1
            max_world_x = -1
            min_lives = 255
            done = False
            n = 0
            rv = np.zeros(len(addrs), dtype=np.uint8)
            for seg in segments:
                bits, frames = int(seg[0]) & 0xFF, int(seg[1])
                for _ in range(max(0, frames)):
                    if n >= horizon:
                        break
                    _, _, terminated, truncated, _ = env.step(bits)
                    n += 1
                    rv = np.asarray(env.ram_values(addrs), dtype=np.uint8)
                    x, y = int(rv[0]), int(rv[1])
                    world = x + (int(rv[2]) + 256 * int(rv[3]) if use_scroll else 0)
                    max_x = max(max_x, x)
                    max_world_x = max(max_world_x, world)
                    if use_lives:
                        min_lives = min(min_lives, int(rv[-1]))
                    if terminated or truncated:
                        done = True
                        break
                if done or n >= horizon:
                    break
            world = x + (int(rv[2]) + 256 * int(rv[3]) if use_scroll else 0)
            results.append({
                "candidate": ci, "x": x, "y": y, "max_x": max_x,
                "world_x": world, "max_world_x": max_world_x,
                "lives": int(rv[-1]) if use_lives else -1,
                "min_lives": int(min_lives) if use_lives else -1,
                "lost_life": bool(use_lives and min_lives < initial_lives),
                "done": done, "frames": n,
            })
    finally:
        env.load_state(snap)
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", required=True)
    ap.add_argument("--shm", required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--realtime", action="store_true", default=True)
    ap.add_argument("--no-realtime", dest="realtime", action="store_false")
    ap.add_argument("--publish-every", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--stats-every", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    os.environ.setdefault("PYTHONHASHSEED", str(args.seed))
    np.random.seed(args.seed)

    try:
        # Python 3.14 支持 track=False：子进程只 attach，不该在退出时尝试 unlink
        # 父进程创建的对象，否则会打印 “leaked shared_memory objects”。
        shm = shared_memory.SharedMemory(name=args.shm, track=False)
    except TypeError:  # Python 3.12/3.13
        shm = shared_memory.SharedMemory(name=args.shm)
    buf = shm.buf
    slot = 0
    conn: socket.socket | None = None
    srv: socket.socket | None = None
    env = None

    try:
        from nes_py.nes_env import NESEnv

        env = NESEnv(os.path.expanduser(args.rom), render_mode="rgb_array")
        obs, _ = env.reset()
        obs = np.asarray(obs, dtype=np.uint8)
        ram = np.asarray(env.ram_values(range(0x0000, 0x0800)), dtype=np.uint8)

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(args.socket)
        srv.listen(1)
        srv.settimeout(15.0)
        conn, _ = srv.accept()
        conn.setblocking(False)

        frame_id = 0
        episode = 0
        bits = 0
        ttl = 0
        started = False
        paused = False
        recv_buf = b""
        last_step_ms = 0.0
        next_stats = time.perf_counter() + args.stats_every
        deadline = time.perf_counter()
        last_cmd = ""
        plan_segments: deque[tuple[int, int]] = deque()
        plan_frames = 0

        while True:
            if args.max_frames and frame_id >= args.max_frames:
                break

            # 1. 非阻塞收命令
            if conn is not None:
                try:
                    chunk = conn.recv(65536)
                    if chunk == b"":
                        break
                    recv_buf += chunk
                    messages, recv_buf = decode_lines(recv_buf)
                    for msg in messages:
                        if msg.get("cmd") == "quit":
                            raise SystemExit(0)
                        if msg.get("cmd") == "start":
                            started = True
                            deadline = time.perf_counter()
                            continue
                        if msg.get("cmd") == "reset":
                            obs, _ = env.reset()
                            obs = np.asarray(obs, dtype=np.uint8)
                            episode += 1
                            bits = ttl = 0
                            plan_segments.clear()
                            plan_frames = 0
                            paused = False
                            continue
                        if msg.get("cmd") == "plan":
                            pid = int(msg.get("id", 0))
                            expect = msg.get("expect_frame_id")
                            if expect is not None and int(expect) != frame_id:
                                if conn is not None:
                                    conn.send(encode_stats(
                                        event="plan_ack", id=pid, frame_id=frame_id,
                                        error=f"stale plan: expected frame {expect}, now {frame_id}",
                                    ))
                                continue
                            segments = [
                                (int(seg[0]) & 0xFF, int(seg[1]))
                                for seg in msg.get("segments", [])
                                if int(seg[1]) > 0
                            ]
                            plan_segments = deque(segments)
                            if plan_segments:
                                bits, plan_frames = plan_segments.popleft()
                                ttl = 0
                            else:
                                bits, plan_frames = 0, 0
                            last_cmd = "plan"
                            paused = False
                            if conn is not None:
                                conn.send(encode_stats(
                                    event="plan_ack", id=pid, frame_id=frame_id,
                                    frames=sum(n for _, n in segments),
                                ))
                            continue
                        if msg.get("cmd") == "probe":
                            pid = int(msg.get("id", 0))
                            # 搜索期间固定快照：不推进游戏，直到 plan/ack 或 quit。
                            paused = True
                            try:
                                res = _probe(
                                    env, env.dump_state(),
                                    msg.get("candidates", []),
                                    int(msg.get("horizon", 30)),
                                    int(msg.get("x_addr", 0x03AD)),
                                    int(msg.get("y_addr", 0x03B8)),
                                    int(msg.get("scroll_x_addr", -1)),
                                    int(msg.get("scroll_page_addr", -1)),
                                    int(msg.get("lives_addr", -1)),
                                )
                                if conn is not None:
                                    conn.send(encode_stats(event="probe", id=pid,
                                                           frame_id=frame_id, results=res))
                            except Exception as exc:  # noqa: BLE001
                                if conn is not None:
                                    conn.send(encode_stats(event="probe", id=pid,
                                                           frame_id=frame_id, error=repr(exc)))
                            continue
                        if "bits" in msg:
                            bits = int(msg["bits"]) & 0xFF
                            ttl = max(0, int(msg.get("ttl", 1)))
                            last_cmd = str(msg.get("macro", ""))
                except BlockingIOError:
                    pass
                except (BrokenPipeError, ConnectionResetError):
                    break

            if not started:
                time.sleep(0.001)
                continue
            if paused:
                time.sleep(0.001)
                continue

            # 2. 锁步一步
            t0 = time.perf_counter()
            obs, _reward, terminated, truncated, _info = env.step(bits)
            last_step_ms = (time.perf_counter() - t0) * 1000.0
            obs = np.asarray(obs, dtype=np.uint8)
            frame_id += 1
            done = bool(terminated or truncated)

            if frame_id % max(1, args.publish_every) == 0 or done:
                ram = np.asarray(env.ram_values(range(0x0000, 0x0800)), dtype=np.uint8)
                slot = _publish(buf, slot, obs, ram, frame_id, episode, done)

            if done:
                obs, _ = env.reset()
                obs = np.asarray(obs, dtype=np.uint8)
                episode += 1
                bits = ttl = 0
                plan_segments.clear()
                plan_frames = 0

            if plan_frames > 0:
                plan_frames -= 1
                if plan_frames == 0:
                    if plan_segments:
                        bits, plan_frames = plan_segments.popleft()
                    else:
                        bits = 0
            elif ttl > 0:
                ttl -= 1
                if ttl == 0:
                    bits = 0

            # 3. 实时节拍
            now = time.perf_counter()
            if args.realtime:
                deadline += 1.0 / 60.0
                if deadline > now:
                    time.sleep(deadline - now)
                else:
                    deadline = now  # 落后就重置，不累积补帧

            # 4. 统计
            if conn is not None and now >= next_stats:
                try:
                    conn.send(encode_stats(
                        event="stats", frame_id=frame_id, episode=episode,
                        bits=bits, ttl=ttl, step_ms=round(last_step_ms, 3),
                        macro=last_cmd,
                    ))
                except (BlockingIOError, BrokenPipeError, ConnectionResetError):
                    pass
                next_stats = now + args.stats_every

        if conn is not None:
            try:
                conn.send(encode_stats(event="exit", frame_id=frame_id, episode=episode))
            except OSError:
                pass
        return 0

    except SystemExit:
        return 0
    except BaseException as exc:  # noqa: BLE001 - 子进程要把错误送回主控
        tb = traceback.format_exc()
        print(tb, file=sys.stderr, flush=True)
        if conn is not None:
            try:
                conn.send(encode_stats(event="error", error=repr(exc), traceback=tb[-2000:]))
            except OSError:
                pass
        return 1
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        if srv is not None:
            try:
                srv.close()
            except OSError:
                pass
        try:
            os.unlink(args.socket)
        except OSError:
            pass
        try:
            shm.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
