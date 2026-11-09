"""CLI 契约：strict 只能与 plan 同步一起用（不启动内核/ROM）。"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *args],
        capture_output=True, text=True, env=env, timeout=30,
    )


def test_campaign_rejects_strict_send_before_booting():
    p = _run("play_campaign.py", "--manifest",
             str(ROOT / "configs/campaigns/supermario.json"),
             "--strict", "--sync", "send")
    assert p.returncode == 2
    assert "strict" in p.stderr and "plan" in p.stderr


def test_play_local_rejects_strict_send_before_booting():
    p = _run("play_local.py", "--strict", "--sync", "send")
    assert p.returncode == 2
    assert "strict" in p.stderr and "plan" in p.stderr


def test_train_reports_query_stats(tmp_path):
    import numpy as np

    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (40, 0x800), dtype=np.uint8)
    y = np.asarray([0x82, 0x83] * 20, dtype=np.uint8)
    q = np.zeros(40, dtype=np.uint8)
    q[[0, 10, 20]] = 1
    src = tmp_path / "tiny.npz"
    np.savez(src, X=x, y=y, query=q)
    p = _run("train_local_policy.py", "--data", str(src),
             "--max-iter", "2", "--out", str(tmp_path / "m.npz"))
    assert p.returncode == 0, p.stderr
    assert "query_n=3" in p.stdout


def test_train_history_requires_prev_action(tmp_path):
    import numpy as np
    rng = np.random.default_rng(0)
    x = rng.integers(0, 256, (40, 0x800), dtype=np.uint8)
    y = np.asarray([0x82, 0x83] * 20, dtype=np.uint8)
    src = tmp_path / "tiny.npz"
    np.savez(src, X=x, y=y)
    p = _run("train_local_policy.py", "--data", str(src),
             "--action-history", "--max-iter", "2",
             "--out", str(tmp_path / "m.npz"))
    assert p.returncode == 2
    assert "prev_action" in p.stderr
    p2 = _run("train_local_policy.py", "--data", str(src),
              "--action-history", "--allow-derived-history",
              "--max-iter", "2", "--out", str(tmp_path / "m2.npz"))
    assert p2.returncode == 0, p2.stderr
