"""C1/C3 内核级用例：search 不推进游戏、plan(pause_at_end=True) 原子收尾。

需要 SMB ROM 与 .venv314（与 tests/test_kernel.py 同样的 skipif 风格）。
"""
from pathlib import Path

import pytest

from fca.config import load_profile
from fca.kernel.client import KernelClient, KernelError, run_boot

ROOT = Path(__file__).resolve().parents[1]
KERNEL_PY = ROOT / ".venv314/bin/python"
PROFILE = load_profile("supermario")
ROM = Path(PROFILE.rom)

pytestmark = pytest.mark.skipif(
    not ROM.exists() or not KERNEL_PY.exists(),
    reason="需要 SMB ROM 和 .venv314 内核环境",
)


def test_search_does_not_advance_game():
    with KernelClient(PROFILE.rom, realtime=True, max_frames=0) as k:
        run_boot(k, PROFILE)
        r = k.search(commit=30, horizon=60, beam=4, step=2)
        f_search = k.last_search_frame
        assert f_search >= 0
        # 搜索结束后内核仍停在同一帧（search 自己不许 step）
        assert k.latest_frame(timeout=1.0, new_only=False).frame_id == f_search
        assert r["alive"] in (True, False)
        total = sum(int(f) for _, f in r["segments"])
        assert (total == 30) if r["alive"] else (total < 30)
        assert 0.0 < float(r["elapsed_s"]) < 20.0
        assert int(r["expanded"]) > 0


def test_plan_pause_at_end_is_atomic():
    with KernelClient(PROFILE.rom, realtime=True, max_frames=0) as k:
        run_boot(k, PROFILE)
        r = k.search(commit=30, horizon=60, beam=4, step=2)
        frames = sum(int(f) for _, f in r["segments"])
        ack = k.plan(r["segments"], expect_frame_id=k.last_search_frame,
                     pause_at_end=True, timeout=20.0)
        assert ack is not None
        assert ack["event"] == "plan_done"
        assert int(ack["frame_id"]) == k.last_search_frame + frames
        # 连续 3 次读帧号都不变 ⇒ 返回时内核已经停在该帧
        for _ in range(3):
            assert k.latest_frame(timeout=1.0, new_only=False).frame_id == ack["frame_id"]


def test_search_param_error_returns_kernel_error():
    with KernelClient(PROFILE.rom, realtime=True, max_frames=0) as k:
        run_boot(k, PROFILE)
        with pytest.raises((ValueError, KernelError)):
            k.search(commit=5000, horizon=150)
        with pytest.raises((ValueError, KernelError)):
            k.search(beam=0)
        # 内核必须仍然可用：空 plan 恢复推进后还能读到新帧
        k.plan([], expect_frame_id=None)
        pkt = k.wait_frames(2, timeout=5.0)
        assert pkt.screen.shape == (240, 256, 3)
