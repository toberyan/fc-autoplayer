"""Laya 答案 → Policy 的仲裁，以及线程安全的 PolicyStore。

关键约束（全部来自实测）：
  - 用校准 confidence 做门控，不只看 max prob；
  - p_max 0.30~0.55 采用但 risk 降一档；
  - confidence < 0.10 视为“不知道”，保留上一份 policy；
  - risk 也要单独门控，否则同一局面换措辞会在 rush/defensive 之间跳。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, replace
from typing import Any

from fca.contracts import Policy

RISK_ORDER = ("rush", "normal", "cautious", "defensive")


@dataclass
class LayaAnswer:
    intent: str = "advance_right"
    intent_p: float = 0.0
    intent_conf: float = 0.0
    risk: str = "normal"
    risk_p: float = 0.0
    risk_conf: float = 0.0
    jump_plan: str = "auto"
    jump_p: float = 0.0
    jump_conf: float = 0.0
    action: str = ""
    action_p: float = 0.0
    action_conf: float = 0.0
    raw: dict[str, Any] | None = None

    @classmethod
    def from_result(cls, result: dict[str, Any]) -> "LayaAnswer":
        answers = result.get("answers", {})

        def pick(name: str, fallback: str) -> tuple[str, float, float]:
            item = answers.get(name) or {}
            choice = str(item.get("choice", fallback))
            p = float(item.get("answer_confidence", 0.0))
            conf = float(item.get("confidence", 0.0))
            return choice, p, conf

        intent, ip, ic = pick("intent", "advance_right")
        risk, rp, rc = pick("risk", "normal")
        jump, jp, jc = pick("jump_plan", "auto")
        action, ap, ac = pick("action", "")
        return cls(intent, ip, ic, risk, rp, rc, jump, jp, jc,
                   action, ap, ac, result)


def more_conservative(risk: str) -> str:
    try:
        i = RISK_ORDER.index(risk)
    except ValueError:
        return "cautious"
    return RISK_ORDER[min(len(RISK_ORDER) - 1, i + 1)]


def arbitrate(
    answer: LayaAnswer,
    previous: Policy | None = None,
) -> Policy:
    prev = previous or Policy()
    base = replace(
        prev,
        intent_p=answer.intent_p,
        intent_conf=answer.intent_conf,
        risk_p=answer.risk_p,
        risk_conf=answer.risk_conf,
        jump_p=answer.jump_p,
        jump_conf=answer.jump_conf,
        updated_at=0.0,
    )

    # 校准置信度太低：模型自己说不知道，保持上一份 policy。
    if answer.intent_conf < 0.10 or answer.intent_p < 0.30:
        return replace(
            base,
            source="rules",
            needs_review=True,
            target=prev.target,
            risk=prev.risk,
            jump_plan="auto",
        )

    target = answer.intent
    risk = answer.risk if (answer.risk_conf >= 0.10 and answer.risk_p >= 0.30) else prev.risk

    # 中间档：采用目标，但风险降一档，并标记待复核。
    needs_review = False
    if answer.intent_p < 0.55:
        risk = more_conservative(risk)
        needs_review = True

    jump_plan = "auto"
    if (answer.jump_plan != "auto" and answer.jump_conf >= 0.10
            and answer.jump_p >= 0.30):
        jump_plan = answer.jump_plan

    return replace(
        base,
        target=target,
        risk=risk if risk in RISK_ORDER else "normal",
        jump_plan=jump_plan,
        source="laya",
        needs_review=needs_review,
    )


class PolicyStore:
    """快环每 tick 读、慢环偶尔写；读返回副本，避免并发下看到半个 Policy。"""

    def __init__(self, initial: Policy | None = None) -> None:
        self._lock = threading.RLock()
        self._policy = initial or Policy()
        self._revision = 0

    def get(self) -> Policy:
        with self._lock:
            return replace(self._policy)

    def set(self, policy: Policy) -> None:
        with self._lock:
            self._policy = replace(policy)
            self._revision += 1

    def set_if_revision(self, policy: Policy, expected: int) -> bool:
        """只有自提交状态以来没有发生 clear/reset 时才写入。"""
        with self._lock:
            if self._revision != int(expected):
                return False
            self._policy = replace(policy)
            self._revision += 1
            return True

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def clear(self, *, needs_review: bool = True) -> None:
        """撤销旧策略，回到明确的规则默认值。"""
        self.set(Policy(source="rules", needs_review=needs_review))

    @property
    def target(self) -> str:
        with self._lock:
            return self._policy.target

    @property
    def risk(self) -> str:
        with self._lock:
            return self._policy.risk
