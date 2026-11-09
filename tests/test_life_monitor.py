"""一命判定：奖励生命后的掉命不能在 campaign 等待阶段漏报。"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from fca.live import life_dropped
from scripts.play_campaign import _wait_start


class _Pkt:
    def __init__(self, lives: int, marker: int = 2):
        self.ram = np.zeros(0x800, dtype=np.uint8)
        self.ram[0x075A] = lives
        self.ram[0x075F] = 0
        self.ram[0x0760] = marker
        self.ram[0x03AD] = 40
        self.ram[0x03B8] = 176


class _K:
    def __init__(self):
        self.seq = [_Pkt(2, marker=0), _Pkt(3, marker=0), _Pkt(2, marker=2)]
        self.sent = 0

    def latest_frame(self, timeout=1.0):
        return self.seq.pop(0)

    def send(self, bits, ttl, macro=""):
        self.sent += 1


PROFILE = SimpleNamespace(
    lives_addr=0x075A, player_x_addr=0x03AD, player_y_addr=0x03B8,
    level_addr=0x075F,
)
SPEC = {"id": "1-2", "start_marker": 2, "start_x": 40, "start_y": 176}


def test_life_dropped_helper():
    assert life_dropped(2, 1) and not life_dropped(2, 3)
    assert life_dropped(3, 2) and not life_dropped(2, 2)


def test_wait_start_flags_reward_then_loss():
    pkt, lives, died = _wait_start(_K(), PROFILE, SPEC, 5, 2)
    assert died is True
    assert lives == 2
