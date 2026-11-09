"""内核客户端：启动 .venv314 子进程，读写共享内存/Unix socket。"""
from __future__ import annotations

import os
import queue
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from multiprocessing import shared_memory
from pathlib import Path

from fca.contracts import FramePacket, GameProfile
from fca.kernel.protocol import (
    SHM_SIZE,
    decode_lines,
    frame_view,
    ram_view,
    read_header,
)

_REPO = Path(__file__).resolve().parents[3]


class KernelError(RuntimeError):
    pass


def _probe_payload(
    pid: int,
    candidates,
    *,
    horizon: int,
    x_addr: int,
    y_addr: int,
    scroll_x_addr: int,
    scroll_page_addr: int,
    lives_addr: int,
    commit_frames: int,
) -> dict:
    """生成 probe 命令。commit_frames 是“第几帧采 x_commit”，内核据此排序。"""
    return {
        "cmd": "probe", "id": int(pid), "candidates": candidates,
        "horizon": int(horizon), "x_addr": int(x_addr), "y_addr": int(y_addr),
        "scroll_x_addr": int(scroll_x_addr),
        "scroll_page_addr": int(scroll_page_addr),
        "lives_addr": int(lives_addr),
        "commit_frames": int(commit_frames),
    }


class KernelClient:
    """一个 ROM 一个内核进程。`with KernelClient(rom) as k:`。"""

    def __init__(
        self,
        rom: str,
        *,
        realtime: bool = True,
        publish_every: int = 1,
        max_frames: int = 0,
        kernel_python: str | None = None,
        startup_timeout: float = 20.0,
        autostart: bool = True,
    ) -> None:
        self.rom = str(Path(os.path.expanduser(rom)).resolve())
        if not Path(self.rom).is_file():
            raise FileNotFoundError(self.rom)
        self.realtime = realtime
        self.publish_every = max(1, int(publish_every))
        self.max_frames = int(max_frames)
        self._tmpdir = Path(tempfile.mkdtemp(prefix="fca-kernel-"))
        self._sock_path = self._tmpdir / "kernel.sock"
        self._shm_name = f"fca_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        try:
            self._shm = shared_memory.SharedMemory(
                create=True, size=SHM_SIZE, name=self._shm_name, track=False)
        except TypeError:      # Python 3.12 没有 track 参数
            self._shm = shared_memory.SharedMemory(
                create=True, size=SHM_SIZE, name=self._shm_name)
        self._buf = self._shm.buf
        self._last_frame_id = -1
        self._last_packet: FramePacket | None = None
        self._stats: deque[dict] = deque(maxlen=120)
        self._error: str | None = None
        self._log: deque[str] = deque(maxlen=200)
        self._closed = False
        self._lock = threading.Lock()
        self._probes: dict[int, queue.Queue] = {}
        self._probe_id = 0
        self._probe_lock = threading.Lock()
        self._plans: dict[int, queue.Queue] = {}
        self._plan_id = 0
        self._plan_lock = threading.Lock()
        self._searches: dict[int, queue.Queue] = {}
        self._search_id = 0
        self._search_lock = threading.Lock()
        self.last_probe_frame = -1
        self.last_plan_frame = -1
        self.last_search_frame = -1

        py = kernel_python or os.environ.get("FCA_KERNEL_PYTHON") or str(_REPO / ".venv314/bin/python")
        if not Path(py).is_file():
            raise KernelError(
                f"找不到内核 Python：{py}。先按 README 创建 .venv314，或设置 FCA_KERNEL_PYTHON。"
            )
        env = dict(os.environ)
        env["PYTHONPATH"] = str(_REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
        cmd = [
            py, "-m", "fca.kernel.worker",
            "--rom", self.rom,
            "--shm", self._shm_name,
            "--socket", str(self._sock_path),
            "--publish-every", str(self.publish_every),
            "--max-frames", str(self.max_frames),
            "--seed", "0",
        ]
        if not self.realtime:
            cmd.append("--no-realtime")
        self._proc = subprocess.Popen(
            cmd,
            cwd=str(_REPO),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        self._drain = threading.Thread(target=self._drain_stdout, daemon=True)
        self._drain.start()

        self._sock: socket.socket | None = None
        deadline = time.time() + startup_timeout
        while time.time() < deadline:
            if self._sock_path.exists():
                s: socket.socket | None = None
                try:
                    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    s.connect(str(self._sock_path))
                    self._sock = s
                    break
                except OSError:
                    if s is not None:
                        s.close()
            if self._proc.poll() is not None:
                raise KernelError(f"内核进程提前退出：\n{self.log_tail()}")
            time.sleep(0.02)
        if self._sock is None:
            self.close()
            raise KernelError(f"连接内核超时：\n{self.log_tail()}")

        self._reader = threading.Thread(target=self._read_stats, daemon=True)
        self._reader.start()
        self._started = False
        if autostart:
            self.start()

    def start(self) -> None:
        """放行内核。预加载 Laya/YOLO 时用 autostart=False，避免游戏时间被吃掉。"""
        if self._started:
            return
        self._send_raw({"cmd": "start"})
        self._started = True

    # ---------- 内部线程 ----------
    def _drain_stdout(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            self._log.append(line)
            if "Traceback" in line or "Error" in line:
                self._error = line

    def _read_stats(self) -> None:
        buf = b""
        assert self._sock is not None
        while not self._closed:
            try:
                chunk = self._sock.recv(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            buf += chunk
            msgs, buf = decode_lines(buf)
            for msg in msgs:
                if msg.get("event") == "probe":
                    with self._probe_lock:
                        q = self._probes.pop(int(msg.get("id", -1)), None)
                    if q is not None:
                        q.put(msg)
                    continue
                if msg.get("event") in ("plan_ack", "plan_done"):
                    with self._plan_lock:
                        q = self._plans.get(int(msg.get("id", -1)))
                    if q is not None:
                        try:
                            q.put_nowait(msg)
                        except queue.Full:
                            pass
                    else:
                        self._stats.append(msg)
                    continue
                if msg.get("event") == "search":
                    with self._search_lock:
                        q = self._searches.get(int(msg.get("id", -1)))
                    if q is not None:
                        try:
                            q.put_nowait(msg)
                        except queue.Full:
                            pass
                    continue
                if msg.get("event") == "error":
                    self._error = str(msg.get("error"))
                    self._log.append(str(msg.get("traceback", ""))[-1000:])
                else:
                    self._stats.append(msg)

    def _send_raw(self, payload: dict) -> None:
        if self._sock is None:
            raise KernelError("内核未连接")
        import json
        data = json.dumps(payload, separators=(",", ":")).encode() + b"\n"
        try:
            self._sock.sendall(data)
        except OSError as exc:
            raise KernelError(f"发送内核命令失败：{exc}") from exc

    # ---------- 公共 API ----------
    def send(self, bits: int, ttl: int = 6, macro: str = "") -> None:
        self._send_raw({"bits": int(bits) & 0xFF, "ttl": int(ttl), "macro": macro})

    def resume(self, expect_frame_id: int, timeout: float = 0.5) -> dict | None:
        """解除 probe/search 留下的暂停：空 plan 绑定当前帧后恢复推进。

        ``probe`` 在内核侧把 ``paused`` 置真，只有下一条合法 ``plan``（或 quit）
        才会解除。若主控只用 ``send`` 送键，内核会一直停住——这是“探测后停滞”
        的根因。``expect_frame_id`` 用观察到的帧号；帧已推进时 plan ack 会报错，
        调用方按“内核已在跑”处理即可。
        """
        return self.plan([], expect_frame_id=int(expect_frame_id),
                         timeout=timeout)

    def latest_frame(self, timeout: float = 2.0, new_only: bool = True) -> FramePacket:
        deadline = time.time() + timeout
        while time.time() < deadline:
            seq1, frame_id, episode, done, index = read_header(self._buf)
            if seq1 & 1:
                time.sleep(0.001)
                continue
            screen = frame_view(self._buf, index).copy()
            ram = ram_view(self._buf).copy()
            seq2, frame_id2, episode2, done2, index2 = read_header(self._buf)
            if seq1 == seq2 and frame_id == frame_id2 and index == index2:
                if new_only and frame_id == self._last_frame_id:
                    time.sleep(0.001)
                    continue
                pkt = FramePacket(
                    frame_id=int(frame_id), episode=int(episode2), done=bool(done2),
                    screen=screen, ram=ram, timestamp=time.time(),
                )
                self._last_frame_id = pkt.frame_id
                self._last_packet = pkt
                return pkt
            time.sleep(0.001)
        raise TimeoutError(f"等待内核帧超时（{timeout}s），最后帧 {self._last_frame_id}")

    def plan(self, segments: list[list[int]], *,
             expect_frame_id: int | None = None,
             pause_at_end: bool = False,
             timeout: float = 2.0) -> dict | None:
        """让内核逐帧执行动作段；可绑定 probe/search 快照的帧号。

        expect_frame_id 不为 None 时等待内核 ack；帧不匹配会抛 KernelError。
        pause_at_end 为真时继续等 ``plan_done``，返回该事件（含真实 frame_id）：
        返回时内核已停在该帧，后续 ``latest_frame(new_only=False)`` 读到的帧号
        必须与它相同。
        """
        if expect_frame_id is None and not pause_at_end:
            self._send_raw({"cmd": "plan", "id": 0, "segments": segments,
                            "expect_frame_id": None, "pause_at_end": False})
            return None
        with self._plan_lock:
            self._plan_id += 1
            pid = self._plan_id
            q: queue.Queue = queue.Queue(maxsize=16)
            self._plans[pid] = q
        try:
            self._send_raw({
                "cmd": "plan", "id": pid, "segments": segments,
                "expect_frame_id": expect_frame_id,
                "pause_at_end": bool(pause_at_end),
            })
            deadline = time.time() + timeout
            ack: dict | None = None
            done: dict | None = None
            while True:
                need_ack = expect_frame_id is not None and ack is None
                need_done = bool(pause_at_end) and done is None
                if not need_ack and not need_done:
                    break
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise TimeoutError(self._plan_timeout_msg(pid, need_ack,
                                                              need_done, timeout))
                try:
                    msg = q.get(timeout=remaining)
                except queue.Empty as exc:
                    raise TimeoutError(self._plan_timeout_msg(pid, need_ack,
                                                              need_done, timeout)) from exc
                if msg.get("event") == "plan_done":
                    done = msg
                    continue
                if msg.get("error"):
                    raise KernelError(f"内核拒绝 plan：{msg['error']}")
                ack = msg
        finally:
            with self._plan_lock:
                self._plans.pop(pid, None)
        if pause_at_end:
            assert done is not None
            self.last_plan_frame = int(done.get("frame_id", -1))
            return done
        return ack

    @staticmethod
    def _plan_timeout_msg(pid: int, need_ack: bool, need_done: bool,
                          timeout: float) -> str:
        what = "ack" if need_ack and not need_done else (
            "plan_done" if need_done and not need_ack else "ack+plan_done")
        return f"内核 plan {what} 超时（{timeout}s, id={pid}）"

    def search(self, *, horizon: int = 150, commit: int = 60, beam: int = 16,
               step: int = 2, timeout: float = 30.0) -> dict:
        """让内核在快照上做窗口内 beam search，返回结果字典（含 segments）。

        参数校验放在第一条语句（不碰任何属性），非法一律 ValueError，不静默夹紧。
        """
        horizon = int(horizon)
        commit = int(commit)
        beam = int(beam)
        step = int(step)
        if horizon < 1:
            raise ValueError(f"horizon 必须 >= 1，得到 {horizon}")
        if not 1 <= commit <= horizon:
            raise ValueError(
                f"commit 必须满足 1 <= commit <= horizon({horizon})，得到 {commit}"
            )
        if beam < 1:
            raise ValueError(f"beam 必须 >= 1，得到 {beam}")
        if step < 1:
            raise ValueError(f"step 必须 >= 1，得到 {step}")
        with self._search_lock:
            self._search_id += 1
            sid = self._search_id
            q: queue.Queue = queue.Queue(maxsize=1)
            self._searches[sid] = q
        try:
            self._send_raw({"cmd": "search", "id": sid, "horizon": horizon,
                            "commit": commit, "beam": beam, "step": step})
            try:
                msg = q.get(timeout=timeout)
            except queue.Empty as exc:
                raise TimeoutError(f"内核 search 超时（{timeout}s）") from exc
        finally:
            with self._search_lock:
                self._searches.pop(sid, None)
        if msg.get("error"):
            raise KernelError(f"内核 search 失败：{msg['error']}")
        self.last_search_frame = int(msg.get("frame_id", -1))
        return dict(msg.get("result") or {})

    def probe(
        self,
        candidates: list[list[list[int]]],
        *,
        x_addr: int = -1,
        y_addr: int = -1,
        scroll_x_addr: int = -1,
        scroll_page_addr: int = -1,
        lives_addr: int = -1,
        horizon: int = 30,
        commit_frames: int = 0,
        timeout: float = 3.0,
    ) -> list[dict]:
        """让内核在快照上回放候选动作，返回每条轨迹的玩家坐标与死亡判决。

        commit_frames 指定“采 x_commit 的那一帧”；0 表示与 horizon 同长（默认，
        与旧行为一致）。越界时在起任何线程/子进程之前抛 ValueError。
        """
        horizon = int(horizon)
        commit_frames = int(commit_frames)
        if commit_frames == 0:
            commit_frames = horizon
        if not (1 <= commit_frames <= horizon):
            raise ValueError(
                f"commit_frames 必须满足 0 或 1 <= commit_frames <= horizon({horizon})，"
                f"得到 {commit_frames}"
            )
        with self._probe_lock:
            self._probe_id += 1
            pid = self._probe_id
            q: queue.Queue = queue.Queue(maxsize=1)
            self._probes[pid] = q
        try:
            self._send_raw(_probe_payload(
                pid, candidates,
                horizon=horizon, x_addr=x_addr, y_addr=y_addr,
                scroll_x_addr=scroll_x_addr, scroll_page_addr=scroll_page_addr,
                lives_addr=lives_addr, commit_frames=commit_frames,
            ))
            try:
                msg = q.get(timeout=timeout)
            except queue.Empty as exc:
                raise TimeoutError(f"内核 probe 超时（{timeout}s）") from exc
        finally:
            with self._probe_lock:
                self._probes.pop(pid, None)
        if "error" in msg:
            raise KernelError(f"内核 probe 失败：{msg['error']}")
        self.last_probe_frame = int(msg.get("frame_id", -1))
        return list(msg.get("results", []))

    def wait_frames(self, n: int, timeout: float = 10.0) -> FramePacket:
        if n <= 0:
            if self._last_packet is None:
                return self.latest_frame(timeout=timeout)
            return self._last_packet
        target = self._last_frame_id + int(n)
        deadline = time.time() + timeout
        while time.time() < deadline:
            pkt = self.latest_frame(timeout=max(0.01, deadline - time.time()))
            if pkt.frame_id >= target:
                return pkt
        raise TimeoutError(f"等待 {n} 帧超时，最后帧 {self._last_frame_id}")

    @property
    def shm_name(self) -> str:
        """共享内存段名；独立 viewer 进程可 attach 读帧。"""
        return self._shm_name

    @property
    def stats(self) -> dict:
        return dict(self._stats[-1]) if self._stats else {}

    @property
    def error(self) -> str | None:
        return self._error

    def log_tail(self, n: int = 20) -> str:
        return "\n".join(list(self._log)[-n:])

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._sock is not None and self._proc.poll() is None:
                try:
                    self._send_raw({"cmd": "quit"})
                except KernelError:
                    pass
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
            if self._proc.poll() is None:
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
        finally:
            try:
                self._shm.close()
                self._shm.unlink()
            except Exception:
                pass
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    def __enter__(self) -> "KernelClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def run_boot(client: KernelClient, profile: GameProfile, timeout: float = 20.0) -> None:
    """按 GameProfile 的启动序列走到 gameplay。

    每一步先等 wait 帧，再按住 bits 共 frames 帧，最后显式松键。启动序列是
    每游戏配置的一部分，不能假设 ROM 一 reset 就在游戏里。
    """
    for step in profile.boot:
        if step.wait:
            client.wait_frames(step.wait, timeout=timeout)
        if step.frames:
            client.send(step.bits, ttl=step.frames, macro="boot")
            client.wait_frames(step.frames, timeout=timeout)
            client.send(0, ttl=1, macro="boot_release")
    # 让启动序列最后一帧落地
    client.wait_frames(1, timeout=timeout)
