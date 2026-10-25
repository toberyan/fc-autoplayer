from pathlib import Path

import pytest

from fca.config import load_profile
from fca.loop import DualLoop

ROOT = Path(__file__).resolve().parents[1]
KERNEL_PY = ROOT / ".venv314/bin/python"
PROFILE = load_profile("supermario")
ROM = Path(PROFILE.rom)

pytestmark = pytest.mark.skipif(
    not ROM.exists() or not KERNEL_PY.exists(),
    reason="需要 SMB ROM 和 .venv314 内核环境",
)


def test_dual_loop_rules_only():
    stats = DualLoop(PROFILE, use_laya=False, quiet=True).run(max_frames=30)
    assert stats["processed"] == 30
    assert stats["policy"].source == "rules"
    assert stats["policy"].target == "advance_right"
    assert stats["fast_p50_ms"] < 40
