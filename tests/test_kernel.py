import hashlib
from pathlib import Path

import pytest

from fca.act.buttons import Button, pack
from fca.config import load_profile
from fca.kernel.client import KernelClient, run_boot
from fca.perceive.oam import OamPerception

ROOT = Path(__file__).resolve().parents[1]
KERNEL_PY = ROOT / ".venv314/bin/python"
PROFILE = load_profile("supermario")
ROM = Path(PROFILE.rom)

pytestmark = pytest.mark.skipif(
    not ROM.exists() or not KERNEL_PY.exists(),
    reason="需要 SMB ROM 和 .venv314 内核环境",
)


def test_boot_and_player_moves_right():
    with KernelClient(PROFILE.rom, realtime=True, max_frames=500) as k:
        run_boot(k, PROFILE)
        pkt = k.latest_frame()
        assert pkt.screen.shape == (240, 256, 3)
        assert pkt.ram.shape == (2048,)
        assert pkt.screen.mean() > 50

        percep = OamPerception(
            ground_y=PROFILE.ground_y,
            player_start=PROFILE.player_start,
            player_min_height=PROFILE.player_min_height,
            player_ram_addr=(PROFILE.player_x_addr, PROFILE.player_y_addr),
            player_size=(PROFILE.player_w, PROFILE.player_h),
        )
        pf = percep.update(pkt.ram, pkt.screen, pkt.frame_id)
        assert pf.player is not None
        x0 = pf.player.box.x
        assert x0 < 80

        k.send(1 << 7, ttl=45, macro="run_right")
        pkt2 = k.wait_frames(30)
        pf2 = percep.update(pkt2.ram, pkt2.screen, pkt2.frame_id)
        assert pf2.player is not None
        assert pf2.player.box.x > x0 + 4
        assert int(pkt2.ram[0x03AD]) > 0


def test_mpc_probe_restores_state():
    with KernelClient(PROFILE.rom, realtime=True, max_frames=500) as k:
        run_boot(k, PROFILE)
        a = pack(Button.A)
        r = pack(Button.RIGHT)
        left = pack(Button.LEFT)
        results = k.probe(
            [
                [[a | r, 18], [r, 12]],
                [[left, 12], [a | r, 18], [r, 12]],
                [[r, 30]],
            ],
            x_addr=PROFILE.player_x_addr,
            y_addr=PROFILE.player_y_addr,
            lives_addr=PROFILE.lives_addr,
            horizon=30,
            timeout=5.0,
        )
        assert len(results) == 3
        for item in results:
            assert {"candidate", "x", "y", "max_x", "done", "frames",
                    "lost_life", "min_lives"} <= set(item)
            assert item["frames"] <= 30
        # probe 会暂停内核；plan 必须绑定快照帧号并恢复推进
        frame = k.last_probe_frame
        assert frame >= 0
        k.plan([[pack(Button.RIGHT), 1]], expect_frame_id=frame, timeout=3.0)
        pkt = k.latest_frame(timeout=2.0)
        assert pkt.screen.shape == (240, 256, 3)
        assert pkt.ram.shape == (2048,)


def test_stale_plan_is_rejected():
    with KernelClient(PROFILE.rom, realtime=True, max_frames=500) as k:
        run_boot(k, PROFILE)
        k.probe([[[pack(Button.RIGHT), 4]]], x_addr=PROFILE.player_x_addr,
                y_addr=PROFILE.player_y_addr, lives_addr=PROFILE.lives_addr,
                horizon=4, timeout=5.0)
        frame = k.last_probe_frame
        assert frame >= 0
        with pytest.raises(Exception):
            k.plan([[pack(Button.RIGHT), 1]], expect_frame_id=frame - 1, timeout=3.0)
        ack = k.plan([[pack(Button.RIGHT), 1]], expect_frame_id=frame, timeout=3.0)
        assert ack is not None and ack["frame_id"] == frame


def test_replay_is_bit_identical():
    hashes = []
    for _ in range(2):
        with KernelClient(PROFILE.rom, realtime=True, max_frames=120) as k:
            pkt = k.wait_frames(120)
            h = hashlib.sha1()
            h.update(pkt.screen.tobytes())
            h.update(pkt.ram.tobytes())
            hashes.append(h.hexdigest())
    assert hashes[0] == hashes[1]
