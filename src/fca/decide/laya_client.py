"""Laya 慢环客户端：只在慢环线程里调用，不碰快环。

问题集只保留 2 个常驻问题（intent + risk），实测 0.52~0.60 s/次。
事件问题（use_item/take_pipe/stuck_fix）留到后面按触发条件追加。
"""
from __future__ import annotations

import os
from typing import Any

from fca.accel import detect
from fca.decide.policy import LayaAnswer

QUESTIONS: dict[str, dict[str, Any]] = {
    "intent": {
        "type": "choice",
        "instructions": "What should the player try to accomplish in the next second?",
        "criteria": ["advance_right", "advance_left", "hold_position",
                     "retreat", "explore_vertical"],
    },
    "risk": {
        "type": "choice",
        "instructions": "Given the threats on screen, how aggressively should the player move?",
        "criteria": ["rush", "normal", "cautious", "defensive"],
    },
    "jump_plan": {
        "type": "choice",
        "instructions": "A gap or wall is ahead. How should the player time the jump?",
        "criteria": ["run_up_jump", "jump_now", "back_up", "wait"],
    },
    "action": {
        "type": "choice",
        "instructions": ("Given the detected targets, what should the player do right now? "
                         "Prefer jump/stomp before a pipe or enemy, collect for a coin/item, "
                         "and advance when the goal is ahead."),
        "criteria": ["run_right", "run_up_jump", "jump_now", "jump",
                     "back", "wait", "shoot", "duck", "stomp", "collect"],
    },
}


class LayaClient:
    def __init__(self, device: str | None = None, model_id: str = "convaiinnovations/laya") -> None:
        self.device = device or detect().laya_device
        self.model_id = model_id
        self._agent: Any = None
        self.last_predict_ms: float = 0.0

    @property
    def loaded(self) -> bool:
        return self._agent is not None

    def load(self) -> None:
        if self._agent is not None:
            return
        import torch

        # Laya 默认会用满 16 线程，和快环/YOLO 抢 CPU。给慢环留 6 线程。
        try:
            torch.set_num_threads(int(os.environ.get("FCA_LAYA_THREADS", "6")))
            torch.set_num_interop_threads(1)
        except (RuntimeError, ValueError):
            pass
        # 模型缓存完整时不要再让 Hub 做在线校验：本机实测这一步可能卡 60 s+。
        # 首次下载仍需联网；用户可用 HF_HUB_OFFLINE=0 强制在线。
        from pathlib import Path
        hub = Path(os.environ.get(
            "HF_HUB_CACHE",
            Path(os.environ.get("HF_HOME", "~/.cache/huggingface")).expanduser() / "hub",
        ))
        cache = hub / ("models--" + self.model_id.replace("/", "--"))
        if cache.is_dir():
            os.environ.setdefault("HF_HUB_OFFLINE", "1")

        import laya  # 延迟导入，避免 fast loop 进程无 torch 时被拖慢

        try:
            self._agent = laya.load(self.model_id, device=self.device)
        except Exception:
            if self.device == "cpu":
                raise
            # XPU/CUDA 不可用时不要让主循环崩；回退 CPU。
            self.device = "cpu"
            self._agent = laya.load(self.model_id, device="cpu")

    def predict(self, state: str, extras: tuple[str, ...] = ()) -> LayaAnswer:
        if self._agent is None:
            self.load()
        import time

        questions = {
            name: QUESTIONS[name] for name in ("intent", "risk")
        }
        for name in extras:
            if name in QUESTIONS:
                questions[name] = QUESTIONS[name]
        t = time.perf_counter()
        result = self._agent.predict(state, questions)
        self.last_predict_ms = (time.perf_counter() - t) * 1000
        return LayaAnswer.from_result(result)

    def predict_action(self, state: str) -> LayaAnswer:
        """单问动作，约 0.33 s，适合 3 Hz 的“Laya 直接出动作”。"""
        if self._agent is None:
            self.load()
        import time

        t = time.perf_counter()
        result = self._agent.predict(state, {"action": QUESTIONS["action"]})
        self.last_predict_ms = (time.perf_counter() - t) * 1000
        return LayaAnswer.from_result(result)
