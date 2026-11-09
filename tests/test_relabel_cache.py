"""重标注缓存身份：模型/ROM/搜索配置变化必须换 tag，查询态哈希必须可校验。"""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "relabel_recovery", ROOT / "scripts" / "relabel_recovery.py")
assert _spec is not None and _spec.loader is not None
relabel = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(relabel)


def _args(model: Path, **kw):
    base = dict(model=str(model), prefix=None, game="supermario", level="1-1",
                start_marker=-1, start_x=None, start_y=None, goal_x=2900,
                target_level=1, beam=64, step=2, max_frames=4000, stride=1,
                fingerprint="legacy", query="deviation", backoff=30,
                rollout_frames=4000, expert_route=None, actions=None)
    base.update(kw)
    return SimpleNamespace(**base)


def _rom(path: Path, payload: bytes) -> Path:
    # iNES 头 16 字节 + payload；rom_md5 只哈希 payload。
    path.write_bytes(b"NES\x1a" + b"\x00" * 12 + payload)
    return path


def test_run_tag_changes_with_model_and_search_config(tmp_path):
    m1 = tmp_path / "m1.npz"
    m2 = tmp_path / "m2.npz"
    m1.write_bytes(b"model-one")
    m2.write_bytes(b"model-two")
    rom = _rom(tmp_path / "a.nes", b"payload-a")
    t1 = relabel._run_tag(_args(m1), str(rom))
    t2 = relabel._run_tag(_args(m2), str(rom))
    t3 = relabel._run_tag(_args(m1, beam=32), str(rom))
    t4 = relabel._run_tag(_args(m1), str(_rom(tmp_path / "b.nes", b"payload-b")))
    t5 = relabel._run_tag(_args(m1, actions=(0x00, 0x80, 0x04)), str(rom))
    assert len({t1, t2, t3, t4, t5}) == 5
    assert t1.startswith("m")


def test_ram_sha_distinguishes_query_state():
    a = np.zeros(0x800, dtype=np.uint8)
    b = a.copy()
    b[0x03AD] = 1
    assert relabel._ram_sha(a) != relabel._ram_sha(b)
    assert relabel._ram_sha(a) == relabel._ram_sha(a.copy())


def test_part_roundtrip_keeps_identity(tmp_path):
    rec = {
        "ok": False,
        "case": {"frame": 50, "frames": 1, "bits": 0x80},
        "X0": np.zeros((1, 0x800), dtype=np.uint8),
        "diag0": np.zeros((1, 7), dtype=np.int16),
        "reason": "verify_failed",
        "stuck_x": 3266,
        "search_s": 12.5,
        "segments": np.asarray([[0x82, 10]], dtype=np.int32),
        "run_tag": "mc1-r1-gsupermario",
        "query_sha": "abc123",
        "max_seconds": 300.0,
    }
    p = tmp_path / "part.npz"
    relabel._save_part(p, rec)
    out = relabel._load_part(p)
    assert out["run_tag"] == "mc1-r1-gsupermario"
    assert out["query_sha"] == "abc123"
    assert out["max_seconds"] == 300.0
    assert out["reason"] == "verify_failed"
    assert out["case"] == {"frame": 50, "frames": 1, "bits": 0x80}
