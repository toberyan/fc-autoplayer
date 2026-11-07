"""慢环线程：取最新 state → Laya → 仲裁 → PolicyStore。

快环只读 PolicyStore，绝不等待慢环。submit() 是 non-blocking；慢环落后时
直接丢掉旧 state，只保留最新一份。
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import replace
from typing import Callable

from fca.contracts import Policy
from fca.decide.policy import PolicyStore, arbitrate

UpdateHook = Callable[[Policy, object, str], None]


class SlowLoop:
    def __init__(
        self,
        client,
        store: PolicyStore | None = None,
        *,
        on_update: UpdateHook | None = None,
        min_interval: float = 0.0,
    ) -> None:
        self.client = client
        self.store = store or PolicyStore()
        self.on_update = on_update
        self.min_interval = max(0.0, float(min_interval))
        self._q: queue.Queue[tuple[int, str, tuple[str, ...], int]] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.predictions = 0
        self.errors = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="fca-slow", daemon=True)
        self._thread.start()

    def submit(self, state: str, frame_id: int = 0,
               extras: tuple[str, ...] = ()) -> None:
        item = (int(frame_id), str(state), tuple(extras), self.store.revision)
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(item)
            except queue.Full:
                pass

    def _run(self) -> None:
        last = 0.0
        while not self._stop.is_set():
            try:
                frame_id, state, extras, rev = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            wait = self.min_interval - (time.perf_counter() - last)
            if wait > 0:
                self._stop.wait(wait)
            if self._stop.is_set():
                break
            try:
                answer = self.client.predict(state, extras)
            except Exception as exc:  # noqa: BLE001 - 慢环故障不能拖垮快环
                self.errors += 1
                cleared = Policy(
                    source="rules", needs_review=True, updated_at=time.time(),
                    observed_frame=frame_id, expires_frame=frame_id,
                )
                if self.store.set_if_revision(cleared, rev) and self.on_update:
                    self.on_update(cleared, exc, state)
                last = time.perf_counter()
                continue

            policy = arbitrate(answer, self.store.get())
            policy = replace(policy, updated_at=time.time(),
                             observed_frame=frame_id, expires_frame=frame_id + 30)
            if not self.store.set_if_revision(policy, rev):
                # 期间发生了掉命/重开/切关，丢弃旧答案。
                continue
            self.predictions += 1
            last = time.perf_counter()
            if self.on_update:
                self.on_update(policy, answer, state)

    def stop(self, timeout: float = 1.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None


ACTION_TARGET = {
    "run_right": "advance_right",
    "run_up_jump": "advance_right",
    "jump_now": "advance_right",
    "jump": "advance_right",
    "back": "retreat",
    "wait": "hold_position",
    "shoot": "advance_right",
    "duck": "hold_position",
    "stomp": "advance_right",
    "collect": "advance_right",
}
ACTION_JUMP = {
    "run_up_jump": "run_up_jump",
    "jump_now": "jump_now",
    "jump": "jump_now",
    "back": "back_up",
    "wait": "wait",
    "duck": "wait",
    "stomp": "jump_now",
    "collect": "jump_now",
}


class ActionLoop:
    """Laya 单问动作，约 3 Hz；快环每帧读取并立即执行。"""

    def __init__(self, client, store: PolicyStore | None = None,
                 on_update: UpdateHook | None = None,
                 ttl_frames: int = 30) -> None:
        self.client = client
        self.store = store or PolicyStore()
        self.on_update = on_update
        self.ttl_frames = max(1, int(ttl_frames))
        self._q: queue.Queue[tuple[int, str, int]] = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.predictions = 0
        self.errors = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="fca-action", daemon=True)
        self._thread.start()

    def submit(self, state: str, frame_id: int = 0) -> None:
        item = (int(frame_id), str(state), self.store.revision)
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(item)
            except queue.Full:
                pass

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                frame_id, state, rev = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                answer = self.client.predict_action(state)
            except Exception as exc:  # noqa: BLE001
                self.errors += 1
                cleared = Policy(
                    source="rules", needs_review=True,
                    observed_frame=frame_id, expires_frame=frame_id,
                    updated_at=time.time(),
                )
                if self.store.set_if_revision(cleared, rev) and self.on_update:
                    self.on_update(cleared, exc, state)
                continue
            prev = self.store.get()
            action = answer.action
            ok = (answer.action_conf >= 0.10 and answer.action_p >= 0.30
                  and action in ACTION_TARGET)
            policy = Policy(
                target=ACTION_TARGET.get(action, prev.target) if ok else prev.target,
                risk=prev.risk,
                jump_plan=ACTION_JUMP.get(action, "auto") if ok else "auto",
                action=action if ok else "",
                action_p=answer.action_p,
                action_conf=answer.action_conf,
                source="laya" if ok else "rules",
                needs_review=not ok,
                observed_frame=frame_id,
                expires_frame=frame_id + self.ttl_frames,
                updated_at=time.time(),
            )
            if not self.store.set_if_revision(policy, rev):
                continue
            self.predictions += 1
            if self.on_update:
                self.on_update(policy, answer, state)

    def stop(self, timeout: float = 1.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
