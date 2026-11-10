"""route 契约 + 回放判定 + 哈希确定性的单测（不 import nes-py、不读 ROM）。

用 ``tests/fake_env.py`` 的按帧脚本环境，挡住三类回归：

1. ``load_route`` 的六条校验（键集合 / segment 形状 / 帧数一致 / boot_frames）；
2. 回放的清关与掉命判定（口径唯一来源 ``fca.route.level_marker_matches``）；
3. 同一 route 回放两次的 sha256 列表必须逐字节相同（任务书 C3 的唯一证据）。
"""
from __future__ import annotations

import hashlib
import json

import pytest

from fca.contracts import BootStep
from fca.replay import ReplayReport, apply_boot, boot_frames, replay_route
from fca.route import (
    ROUTE_KEYS,
    RouteError,
    level_marker_matches,
    load_route,
    rom_md5,
    save_route,
    segments_frames,
    trim_segments,
)
from tests.fake_env import FakeEnv


# ---------- 工具 ----------

def _route(**over):
    d = {
        "game": "fakegame",
        "level": "1-1",
        "rom_md5": "0" * 32,
        "boot_frames": 2,
        "segments": [[0x82, 3]],
        "total_frames": 3,
        "end_x": 48,
        "level_clear": True,
        "lives_start": 2,
        "lives_final": 2,
        "created_at": "2026-11-07T21:40:00+08:00",
    }
    d.update(over)
    return d


def _script(n=40, *, clear_at=6, lives_from=None):
    """x 每帧 +2；第 clear_at 帧起 $0760 变 1（关卡号变化）。"""
    out = []
    for i in range(n):
        f = {"x": 40 + 2 * i, "y": 176, "scroll": 0, "lives": 2, "level0": 0}
        f["level1"] = 1 if i >= clear_at else 0
        if lives_from is not None and i >= lives_from:
            f["lives"] = 1
        out.append(f)
    return out


class BitsEnv(FakeEnv):
    """只有按右（0x82）才前进的环境：用来证明“回放真的在按 route 的 bits 走”。"""

    def step(self, bits):
        self.steps += 1
        if int(bits) == 0x82:
            self.cursor += 1
        import numpy as np

        obs = np.full(self._screen_shape, self.cursor & 0xFF, dtype=np.uint8)
        return obs, 0.0, False, False, {}


BOOT = [BootStep(wait=2, bits=0, frames=0)]


# ---------- route 契约 ----------

def test_route_keys_and_segments_frames():
    assert len(ROUTE_KEYS) == 11
    assert segments_frames([[0x82, 3], [0x00, 2]]) == 5


def test_rom_md5_skips_ines_header(tmp_path):
    rom = tmp_path / "fake.nes"
    header = b"NES\x1a" + bytes(12)          # 16 B iNES 头，无 trainer
    body = b"payload-bytes"
    rom.write_bytes(header + body)
    assert rom_md5(str(rom)) == hashlib.md5(body).hexdigest()


def test_rom_md5_skips_trainer(tmp_path):
    rom = tmp_path / "trainer.nes"
    header = bytearray(16)
    header[0:4] = b"NES\x1a"
    header[7] = 0x04                        # 有 trainer
    body = b"real-rom"
    rom.write_bytes(bytes(header) + b"T" * 512 + body)
    assert rom_md5(str(rom)) == hashlib.md5(body).hexdigest()


def test_save_then_load_roundtrip_keeps_key_order(tmp_path):
    p = tmp_path / "r.json"
    saved = save_route(str(p), _route())
    assert list(saved) == list(ROUTE_KEYS)
    text = p.read_text(encoding="utf-8")
    assert text.index('"game"') < text.index('"level"') < text.index('"created_at"')
    assert load_route(str(p))["segments"] == [[0x82, 3]]


def test_load_route_missing_file(tmp_path):
    with pytest.raises(RouteError):
        load_route(str(tmp_path / "nope.json"))


def test_load_route_bad_json(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(RouteError):
        load_route(str(p))


def test_load_route_missing_key(tmp_path):
    d = _route()
    d.pop("end_x")
    p = tmp_path / "r.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(RouteError):
        load_route(str(p))


def test_load_route_extra_key(tmp_path):
    d = _route()
    d["target_level"] = 1                   # route 的键集合固定，多键必须报错
    p = tmp_path / "r.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(RouteError):
        load_route(str(p))


@pytest.mark.parametrize("seg,total", [
    ([[0x82, 0]], 0), ([[0x100, 3]], 3), ([[0x82]], 1), ([["x", 3]], 3),
    ([[0x82, 3, 4]], 3),
])
def test_load_route_bad_segment_shape(tmp_path, seg, total):
    d = _route(segments=seg, total_frames=total)
    p = tmp_path / "r.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(RouteError):
        load_route(str(p))


def test_load_route_total_frames_mismatch(tmp_path):
    d = _route(total_frames=99)
    p = tmp_path / "r.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(RouteError):
        load_route(str(p))


def test_load_route_negative_boot(tmp_path):
    d = _route(boot_frames=-1)
    p = tmp_path / "r.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(RouteError):
        load_route(str(p))


# ---------- 关卡号判定 ----------

def test_level_marker_matches():
    assert level_marker_matches(1, 1, 0) is True            # 复合编码
    assert level_marker_matches(0x10, 1, 0) is True         # 世界字节自增编码
    assert level_marker_matches(0, 1, 0) is False           # 启动原值
    assert level_marker_matches(2, 1, 0) is False
    assert level_marker_matches(1, -1, 0) is False
    assert level_marker_matches(5, 1, 5) is False           # 等于启动值不算


# ---------- boot ----------

def test_apply_boot_counts_frames():
    steps = [BootStep(wait=3, bits=0, frames=0), BootStep(wait=0, bits=0x08, frames=2)]
    assert boot_frames(steps) == 5
    env = FakeEnv(_script())
    assert apply_boot(env, steps) == 5
    assert env.steps == 5


# ---------- 回放判定 ----------

def test_replay_clears_level():
    env = FakeEnv(_script(clear_at=6))
    report = replay_route(env, _route(segments=[[0x82, 6]], total_frames=6,
                                      end_x=50), BOOT, do_reset=False, target_level=1)
    assert isinstance(report, ReplayReport)
    assert report.frames == 6
    assert report.level_clear is True
    assert report.life_lost is False
    assert json.loads(report.line()) == {
        "level_clear": True, "life_lost": False, "frames": 6,
        "end_x": 54, "max_x": report.max_x,
    }


def test_replay_detects_missing_clear():
    env = FakeEnv(_script(clear_at=20))
    report = replay_route(env, _route(segments=[[0x82, 6]], total_frames=6),
                          BOOT, do_reset=False, target_level=1)
    assert report.level_clear is False


def test_declared_clear_true_cannot_override_measured_false():
    """route 自报 level_clear=true 只是历史字段；清关以 marker 实测为准。"""
    env = FakeEnv(_script(clear_at=20))
    route = _route(segments=[[0x82, 6]], total_frames=6)
    assert route["level_clear"] is True
    report = replay_route(env, route, BOOT, do_reset=False, target_level=1)
    assert report.level_clear is False


def test_replay_detects_life_lost():
    env = FakeEnv(_script(clear_at=6, lives_from=4))
    report = replay_route(env, _route(segments=[[0x82, 6]], total_frames=6),
                          BOOT, do_reset=False, target_level=1)
    assert report.life_lost is True


def test_replay_reports_actual_end_position_instead_of_route_metadata():
    env = FakeEnv(_script())
    report = replay_route(env, _route(segments=[[0x82, 6]], total_frames=6,
                                      end_x=9999), BOOT, do_reset=False, target_level=1)
    assert report.end_x == 54


def test_replay_latches_death_after_bonus_life_even_if_final_lives_equal_start():
    script = _script()
    script[4]["lives"] = 3
    script[5]["lives"] = 3
    env = FakeEnv(script)
    report = replay_route(env, _route(segments=[[0x82, 6]], total_frames=6),
                          BOOT, do_reset=False, target_level=1)
    assert report.life_lost is True


def test_replay_rejects_boot_mismatch():
    env = FakeEnv(_script())
    with pytest.raises(RouteError):
        replay_route(env, _route(boot_frames=99), BOOT, do_reset=False, target_level=1)


def test_replay_records_ram_trace():
    env = FakeEnv(_script(clear_at=6))
    rec: list = []
    replay_route(env, _route(segments=[[0x82, 6]], total_frames=6), BOOT,
                 record=rec, do_reset=False, target_level=1)
    assert len(rec) == 6
    assert rec[0][0] == 1 and rec[-1][0] == 6
    assert rec[-1][1] == 54                  # $03AD（boot 2 帧 + 6 帧 → 脚本第 8 帧）


# ---------- 篡改负例 + 确定性 ----------

def test_tampered_bits_does_not_clear():
    """把 bits 改掉（不再按右）后回放必须不清关——证明回放真的按序列走。"""
    env = FakeEnv(_script(clear_at=6))
    good = replay_route(env, _route(segments=[[0x82, 6]], total_frames=6), BOOT,
                        do_reset=False, target_level=1)
    assert good.level_clear is True
    bad_env = BitsEnv(_script(clear_at=6))
    bad = replay_route(bad_env, _route(segments=[[0x00, 6]], total_frames=6), BOOT,
                       do_reset=False, target_level=1)
    assert bad.level_clear is False


def test_replay_is_byte_deterministic():
    """同一 route 回放两次，--hash-out 的两份 sha256 列表必须逐字节相同。"""
    route = _route(segments=[[0x82, 6], [0x00, 2]], total_frames=8)
    h1: list[str] = []
    h2: list[str] = []
    replay_route(BitsEnv(_script(clear_at=6)), route, BOOT, hash_out=h1, do_reset=False, target_level=1)
    replay_route(BitsEnv(_script(clear_at=6)), route, BOOT, hash_out=h2, do_reset=False, target_level=1)
    assert h1 == h2
    assert len(h1) == route["total_frames"] == 8


# ---------- CLI 退出码口径（缺陷 D1/D2） ----------

def test_main_hash_out_unwritable_is_exit_2_before_run(tmp_path, monkeypatch, capsys):
    """--hash-out 指向目录（写不进去）时必须在开跑前 exit 2，而不是把通关改写成失败。"""
    from types import SimpleNamespace

    from fca import config as cfgmod
    from fca import replay as replay_mod
    from fca.route import save_route

    rom = tmp_path / "rom.nes"
    rom.write_bytes(b"\x00" * 16)
    monkeypatch.setattr(
        cfgmod, "load_profile",
        lambda *a, **k: SimpleNamespace(rom=str(rom), boot=BOOT),
    )
    rp = tmp_path / "route.json"
    save_route(rp, _route())
    before = replay_mod.main(["--route", str(rp), "--hash-out", str(tmp_path)])
    err = capsys.readouterr().err
    assert before == 2
    assert "hash-out" in err


def test_main_hash_out_writable_creates_parent(tmp_path, monkeypatch):
    """可写路径的父目录会自动建（这条只验参数处理，环境缺失时仍应是 2 而不是崩）。"""
    from types import SimpleNamespace

    from fca import config as cfgmod
    from fca import replay as replay_mod
    from fca.route import save_route

    rom = tmp_path / "rom.nes"
    rom.write_bytes(b"\x00" * 16)
    monkeypatch.setattr(
        cfgmod, "load_profile",
        lambda *a, **k: SimpleNamespace(rom=str(rom), boot=BOOT),
    )
    rp = tmp_path / "route.json"
    save_route(rp, _route())
    out = tmp_path / "deep" / "h.txt"
    rc = replay_mod.main(["--route", str(rp), "--hash-out", str(out)])
    # .venv 里没有 nes-py：应当在建好父目录之后以 2 退出，且不是 traceback
    assert rc == 2
    assert out.parent.is_dir()


def test_prefix_route_starts_at_expected_marker_and_clears():
    script = [
        {"x": 40, "y": 176, "scroll": 0, "lives": 2, "level0": 0, "level1": 0},
        {"x": 40, "y": 176, "scroll": 0, "lives": 2, "level0": 0, "level1": 2},
        {"x": 42, "y": 176, "scroll": 0, "lives": 2, "level0": 0, "level1": 3},
        {"x": 44, "y": 176, "scroll": 0, "lives": 2, "level0": 0, "level1": 3},
    ]
    env = FakeEnv(script)
    route = _route(
        level="1-2", boot_frames=0, prefix_segments=[[0, 2]], prefix_frames=2,
        start_marker=2, start_x=40, start_y=176,
        segments=[[0, 2]], total_frames=2, end_x=44,
    )
    rep = replay_route(env, route, [], do_reset=False, target_level=3)
    assert rep.level_clear is True
    assert rep.frames == 2


def test_prefix_route_rejects_wrong_start_marker():
    script = [
        {"x": 40, "y": 176, "scroll": 0, "lives": 2, "level0": 0, "level1": 0},
        {"x": 40, "y": 176, "scroll": 0, "lives": 2, "level0": 0, "level1": 2},
    ]
    env = FakeEnv(script)
    route = _route(
        level="1-2", boot_frames=0, prefix_segments=[[0, 2]], prefix_frames=2,
        start_marker=0, segments=[[0, 1]], total_frames=1,
    )
    with pytest.raises(RouteError, match="start_marker"):
        replay_route(env, route, [], do_reset=False, target_level=3)


def test_validate_route_rejects_bad_prefix_frames():
    route = _route(prefix_segments=[[0, 2]], prefix_frames=3)
    with pytest.raises(RouteError, match="prefix"):
        save_route("/tmp/does-not-matter.json", route)


def test_level_entry_12_exposes_start_contract():
    from fca.route import load_level_entry

    e = load_level_entry("supermario", "1-2")
    assert e["start_marker"] == 2
    assert e["start_x"] == 40 and e["start_y"] == 176
    assert str(e["prefix"]).endswith("supermario_1-1.json")
    e11 = load_level_entry("supermario", "1-1")
    assert e11["start_marker"] == 0
    assert e11["prefix"] is None


def test_trim_segments_keeps_exact_prefix():
    segs = [[0x80, 5], [0x83, 7], [0x00, 3]]
    assert trim_segments(segs, 0) == []
    assert trim_segments(segs, 5) == [[0x80, 5]]
    assert trim_segments(segs, 8) == [[0x80, 5], [0x83, 3]]
    assert trim_segments(segs, 100) == segs
    assert segments_frames(trim_segments(segs, 8)) == 8
