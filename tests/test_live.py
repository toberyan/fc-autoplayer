"""``fca.live`` 共享口径的单测：坐标、关卡号、逐帧按键 fallback。"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fca.kernel.client import KernelError
from fca.live import (
    SEND_FALLBACK,
    life_dropped,
    SEND_OK,
    SEND_STALE,
    level_marker,
    model_boot,
    send_bits,
    world_x,
)


def _profile():
    return SimpleNamespace(
        player_x_addr=0x03AD,
        player_y_addr=0x03B8,
        scroll_x_addr=0x071C,
        scroll_page_addr=0x071A,
        lives_addr=0x075A,
        level_addr=0x075F,
    )


def test_world_x_combines_screen_and_scroll():
    ram = np.zeros(0x0800, dtype=np.uint8)
    ram[0x03AD] = 100
    ram[0x071C] = 40
    ram[0x071A] = 2
    assert world_x(ram, _profile()) == 100 + 40 + 512


def test_level_marker_is_world_shifted_by_four():
    ram = np.zeros(0x0800, dtype=np.uint8)
    ram[0x075F] = 0
    ram[0x0760] = 2
    assert level_marker(ram, _profile()) == 2


class _FakeKernel:
    def __init__(self, plan_error=None):
        self.plan_error = plan_error
        self.plans = []
        self.sent = []

    def plan(self, segments, **kw):
        self.plans.append((segments, kw))
        if self.plan_error is not None:
            raise self.plan_error
        return {"event": "plan_ack"}

    def send(self, bits, ttl, macro=""):
        self.sent.append((bits, ttl, macro))


def test_send_bits_plan_ack():
    k = _FakeKernel()
    assert send_bits(k, 0x82, 10, sync="plan") == SEND_OK
    assert k.plans == [([[0x82, 1]], {"expect_frame_id": 10, "timeout": 0.5})]
    assert k.sent == []


@pytest.mark.parametrize("exc", [KernelError("stale"), TimeoutError("late")])
def test_send_bits_stale_drops_by_default(exc):
    k = _FakeKernel(plan_error=exc)
    assert send_bits(k, 0x83, 11, sync="plan") == SEND_STALE
    assert k.sent == []


@pytest.mark.parametrize("exc", [KernelError("stale"), TimeoutError("late")])
def test_send_bits_stale_opt_in_fallback(exc):
    k = _FakeKernel(plan_error=exc)
    assert send_bits(k, 0x83, 11, sync="plan", on_stale="send") == SEND_FALLBACK
    assert k.sent == [(0x83, 1, "local")]


def test_send_bits_send_mode():
    k = _FakeKernel(plan_error=KernelError("should not plan"))
    assert send_bits(k, 0x80, 12, sync="send") == SEND_FALLBACK
    assert k.sent == [(0x80, 1, "local")]


@pytest.mark.parametrize("prev,cur,expected", [
    (2, 1, True), (2, 3, False), (3, 2, True), (2, 2, False), (-1, 2, False),
])
def test_life_dropped_catches_reward_then_loss(prev, cur, expected):
    assert life_dropped(prev, cur) is expected


def test_two_to_three_to_two_is_a_life_loss():
    lives = [2, 3, 2]
    prev = lives[0]
    lost = False
    for cur in lives[1:]:
        lost = lost or life_dropped(prev, cur)
        prev = cur
    assert lost is True


class _BootKernel:
    """按帧推进的假内核：$0770 前 2 帧为 0（标题），之后为 1。"""

    def __init__(self):
        self.frame = 0
        self.plans = []

    def latest_frame(self, timeout=1.0, new_only=True):
        self.frame += 1
        ram = np.zeros(0x0800, dtype=np.uint8)
        ram[0x0770] = 0 if self.frame <= 2 else 1
        return SimpleNamespace(frame_id=self.frame, ram=ram)

    def plan(self, segments, **kw):
        self.plans.append((segments, kw))
        self.frame += sum(int(n) for _, n in segments)
        return {"event": "plan_done", "frame_id": self.frame}


class _TitlePolicy:
    """标题态（$0770==0）输出 Start，其余输出 0。"""

    def predict(self, ram, prev_bits=0):
        return 0x08 if int(ram[0x0770]) == 0 else 0


def test_model_boot_presses_start_then_pauses_for_intro():
    k = _BootKernel()
    info = model_boot(k, SimpleNamespace(), _TitlePolicy(), intro_frames=3)
    assert info["start_frame"] == 1
    assert info["switch_frame"] == 4
    assert info["switch_frame"] == k.frame
    segs, kw = k.plans[-1]
    assert segs == [[0x08, 2], [0, 1]]
    assert kw["expect_frame_id"] == 1 and kw["pause_at_end"] is True


def test_model_boot_fails_without_start():
    class _NeverStart:
        def predict(self, ram, prev_bits=0):
            return 0

    with pytest.raises(KernelError):
        model_boot(_BootKernel(), SimpleNamespace(), _NeverStart(),
                   intro_frames=3, max_frames=4)
