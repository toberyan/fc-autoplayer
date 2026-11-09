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


# ---------- probe 前缀死亡判定常量（契约见 docs/diagnosis-why-never-perfect.md） ----------
FALL_Y = 240            # y >= 240 视为掉出画面
FALL_STREAK = 3         # 连续 y>=FALL_Y 的帧数阈值
WRAP_DROP = 120         # y_prev - y_cur > 120 视为 uint8 回绕（实测 255 -> 4）
RESPAWN_X = 8           # 回到起点时的 x 阈值
RESPAWN_MAX_X = 100     # 必须先越过这个 x 才算“回去过”
DEFAULT_COMMIT_FRAMES = 80


def _death_reason(
    *,
    x: int,
    y: int,
    y_prev: int | None,
    world_scroll: int,
    max_x: int,
    lives: int,
    initial_lives: int,
    use_lives: bool,
    fall_streak: int,
) -> str:
    """命中返回 'life' | 'fell' | 'respawn'，否返回 ''。判据顺序 life -> fell -> respawn。

    三条硬事实（任一命中即判死）：
      L1 生命值 $075A 比 probe 开始时**减少**（奖励生命 2→3 不是死亡）；
      L2 y >= FALL_Y 连续 >= FALL_STREAK 帧，或相邻两帧 y 出现 uint8 回绕式骤降；
      L3 此前越过 RESPAWN_MAX_X、当前 x <= RESPAWN_X 且合成滚动量为 0（回到关卡起点）。
    """
    if use_lives and int(lives) < int(initial_lives):
        return "life"
    if int(y) >= FALL_Y and int(fall_streak) >= FALL_STREAK:
        return "fell"
    if y_prev is not None and int(y_prev) - int(y) > WRAP_DROP:
        return "fell"
    if int(max_x) > RESPAWN_MAX_X and int(x) <= RESPAWN_X and int(world_scroll) == 0:
        return "respawn"
    return ""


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
    commit_frames: int = DEFAULT_COMMIT_FRAMES,
) -> list[dict]:
    """从当前快照试候选动作序列，返回每条轨迹的 RAM 玩家位置与判决。

    不推进真实游戏：每个候选前 load_state(snap)，全部结束后再 restore。
    与旧版的最大区别：逐帧判死（L1/L2/L3），命中即停止该候选剩余步进，
    同时记下 dead/dead_frame/dead_reason 与第 commit 帧的坐标（x_commit 等），
    让“被排序的量”与“被执行的量”是同一个点。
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
    horizon = max(1, int(horizon))
    commit = min(max(1, int(commit_frames)), horizon)
    results: list[dict] = []
    try:
        for ci, segments in enumerate(candidates):
            env.load_state(snap)
            x = y = 0
            max_x = -1
            max_world_x = -1
            min_lives = 255
            cur_lives = initial_lives
            done = False
            n = 0
            y_prev: int | None = None
            fall_streak = 0
            dead = False
            dead_frame = -1
            dead_reason = ""
            world = 0
            world_scroll = 0
            cx = cy = 0
            cog = False
            last_cog = False
            have_commit = False
            last_good = (0, 0, False)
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
                    world_scroll = (
                        int(rv[2]) + 256 * int(rv[3]) if use_scroll else 0
                    )
                    world = x + world_scroll
                    if use_lives:
                        cur_lives = int(rv[-1])
                        min_lives = min(min_lives, cur_lives)
                    max_x = max(max_x, x)
                    max_world_x = max(max_world_x, world)
                    dy = (y - y_prev) if y_prev is not None else 0
                    last_cog = (dy == 0 and y < FALL_Y)     # A3：纵向位移代理
                    if y >= FALL_Y:
                        fall_streak += 1
                    else:
                        fall_streak = 0
                    reason = _death_reason(
                        x=x, y=y, y_prev=y_prev, world_scroll=world_scroll,
                        max_x=max_x, lives=cur_lives, initial_lives=initial_lives,
                        use_lives=use_lives, fall_streak=fall_streak,
                    )
                    if reason:
                        dead, dead_frame, dead_reason = True, n - 1, reason
                        if not have_commit:
                            cx, cy, cog = last_good       # 死亡前最后一帧
                        break
                    last_good = (world, y, last_cog)
                    if not have_commit and n == commit:
                        cx, cy, cog = world, y, last_cog
                        have_commit = True
                    y_prev = y
                    if terminated or truncated:
                        done = True
                        break
                if dead or done or n >= horizon:
                    break
            if not dead and not have_commit and n > 0:
                # 候选总帧数 < commit：取最后一帧
                cx, cy, cog = world, y, last_cog
            results.append({
                "candidate": ci, "x": x, "y": y, "max_x": max_x,
                "world_x": world, "max_world_x": max_world_x,
                "lives": cur_lives if use_lives else -1,
                "min_lives": int(min_lives) if use_lives else -1,
                "lost_life": bool(use_lives and min_lives < initial_lives),
                "done": done, "frames": n,
                "dead": dead, "dead_frame": dead_frame, "dead_reason": dead_reason,
                "x_commit": int(cx), "y_commit": int(cy),
                "on_ground_commit": bool(cog),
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
        plan_pause_at_end = False       # plan 跑完后是否原子暂停（C1）
        plan_pid = 0
        plan_seg_total = 0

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
                            plan_pause_at_end = False
                            paused = False
                            continue
                        if msg.get("cmd") == "plan":
                            pid = int(msg.get("id", 0))
                            expect = msg.get("expect_frame_id")
                            if expect is not None and int(expect) != frame_id:
                                plan_pause_at_end = False       # 不许残留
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
                            plan_pid = pid
                            plan_seg_total = len(segments)
                            plan_pause_at_end = bool(msg.get("pause_at_end", False))
                            if plan_segments:
                                bits, plan_frames = plan_segments.popleft()
                                ttl = 0
                            else:
                                bits, plan_frames = 0, 0
                            last_cmd = "plan"
                            if conn is not None:
                                conn.send(encode_stats(
                                    event="plan_ack", id=pid, frame_id=frame_id,
                                    frames=sum(n for _, n in segments),
                                ))
                            if not segments and plan_pause_at_end:
                                # 队列为空时主循环走不到“计划跑完”分支，必须当场收尾。
                                # 顺序：先发 plan_done（该帧已发布），再置 paused。
                                try:
                                    if conn is not None:
                                        conn.send(encode_stats(
                                            event="plan_done", id=pid,
                                            frame_id=frame_id, segments=0,
                                        ))
                                except OSError:
                                    pass
                                paused = True
                                continue
                            paused = False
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
                                    int(msg.get("commit_frames", DEFAULT_COMMIT_FRAMES)),
                                )
                                if conn is not None:
                                    conn.send(encode_stats(event="probe", id=pid,
                                                           frame_id=frame_id, results=res))
                            except Exception as exc:  # noqa: BLE001
                                if conn is not None:
                                    conn.send(encode_stats(event="probe", id=pid,
                                                           frame_id=frame_id, error=repr(exc)))
                            continue
                        if msg.get("cmd") == "search":
                            pid = int(msg.get("id", 0))
                            # 搜索期间不推进游戏：先停，再清残留计划队列（防止搜完
                            # 被旧 plan 带跑），然后在内核进程内做 beam search。
                            paused = True
                            plan_segments.clear()
                            plan_frames = 0
                            bits = 0
                            plan_pause_at_end = False
                            try:
                                from fca.search import WindowSearch  # 函数内 import，破循环依赖

                                params: dict = {}
                                for key in ("horizon", "commit", "beam", "step"):
                                    if msg.get(key) is not None:
                                        params[key] = int(msg[key])
                                if msg.get("actions") is not None:
                                    params["actions"] = tuple(
                                        int(a) for a in msg["actions"]
                                    )
                                for key in ("x_addr", "y_addr", "scroll_x_addr",
                                            "scroll_page_addr", "lives_addr"):
                                    if msg.get(key) is not None:
                                        params[key] = int(msg[key])
                                snap = env.dump_state()
                                res = WindowSearch(env, **params).run(snap)
                                reply = encode_stats(
                                    event="search", id=pid, frame_id=frame_id,
                                    result={
                                        "segments": [list(s) for s in res.segments],
                                        "x_commit": int(res.x_commit),
                                        "alive": bool(res.alive),
                                        "dead_frame": int(res.dead_frame),
                                        "expanded": int(res.expanded),
                                        "elapsed_s": round(float(res.elapsed_s), 3),
                                    },
                                )
                            except Exception as exc:  # noqa: BLE001
                                reply = encode_stats(event="search", id=pid,
                                                     frame_id=frame_id, error=repr(exc))
                            try:
                                if conn is not None:
                                    conn.send(reply)
                            except OSError:
                                pass          # 宁可主控超时，也不许内核继续跑帧
                            last_cmd = "search"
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
                plan_pause_at_end = False

            if plan_frames > 0:
                plan_frames -= 1
                if plan_frames == 0:
                    if plan_segments:
                        bits, plan_frames = plan_segments.popleft()
                    else:
                        bits = 0
                        if plan_pause_at_end:
                            # 必须在 paused 之前发：主控拿到 frame_id 时该帧已发布
                            try:
                                if conn is not None:
                                    conn.send(encode_stats(
                                        event="plan_done", id=plan_pid,
                                        frame_id=frame_id,
                                        segments=plan_seg_total,
                                    ))
                            except OSError:
                                pass
                            plan_pause_at_end = False
                            paused = True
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
