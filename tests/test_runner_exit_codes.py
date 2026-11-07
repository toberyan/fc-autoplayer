"""C5：runner 三段退出码 0 / 1 / 2。全部 monkeypatch，不启内核、不碰 ROM。"""
import pytest

import fca.runner as runner_mod
from fca.runner import main


def _write_config(tmp_path, *, rom: str, levels: str) -> str:
    cfg = tmp_path / "games.toml"
    cfg.write_text(
        f'[fake]\n'
        f'name = "Fake Game"\n'
        f'rom = "{rom}"\n'
        f'player_x_addr = 0x03AD\n'
        f'player_y_addr = 0x03B8\n'
        f'scroll_x_addr = 0x071C\n'
        f'scroll_page_addr = 0x071A\n'
        f'lives_addr = 0x075A\n'
        f'\n' + levels,
        encoding="utf-8",
    )
    return str(cfg)


LEVEL_WITH_GOAL = (
    '[[fake.levels]]\nid = "1-1"\nlevel = "1-1"\ngoal = "flag"\ngoal_x = 100\n'
)
LEVEL_NO_GOAL = (
    '[[fake.levels]]\nid = "1-2"\nlevel = "1-2"\ngoal = "flag"\n'
)


@pytest.fixture()
def rom(tmp_path):
    p = tmp_path / "fake.nes"
    p.write_bytes(b"NES\x1a")
    return str(p)


@pytest.fixture()
def games(tmp_path, rom, monkeypatch):
    cfg = _write_config(tmp_path, rom=rom, levels=LEVEL_WITH_GOAL + LEVEL_NO_GOAL)
    monkeypatch.setenv("FCA_GAMES", cfg)
    return cfg


# ---------- 退出码 2：配置 / 环境 ----------

def test_level_without_goal_x_returns_2(games, capsys):
    assert main(["--game", "fake", "--levels", "1-2", "--one-life"]) == 2
    out, err = capsys.readouterr()
    assert out == ""                       # 状态无效不打印 JSON
    assert "未配置 goal_x" in err
    assert "Traceback" not in err


def test_unknown_level_returns_2(games, capsys):
    assert main(["--game", "fake", "--levels", "1-99"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "未知关卡" in err
    assert "Traceback" not in err


def test_unknown_game_returns_2(games, capsys):
    assert main(["--game", "nosuchgame", "--levels", "1-1"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "配置错误" in err


def test_missing_config_returns_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FCA_GAMES", str(tmp_path / "nope.toml"))
    assert main(["--game", "fake", "--levels", "1-1"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "配置错误" in err
    assert "Traceback" not in err


def test_missing_rom_returns_2(tmp_path, monkeypatch, capsys):
    cfg = _write_config(tmp_path, rom=str(tmp_path / "nope.nes"),
                        levels=LEVEL_WITH_GOAL)
    monkeypatch.setenv("FCA_GAMES", cfg)
    assert main(["--game", "fake", "--levels", "1-1"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "ROM 不存在" in err
    assert "Traceback" not in err


def test_default_run_without_any_goal_x_returns_2(tmp_path, monkeypatch, capsys):
    cfg = _write_config(tmp_path, rom=str(tmp_path / "fake.nes"),
                        levels=LEVEL_NO_GOAL)
    (tmp_path / "fake.nes").write_bytes(b"NES\x1a")
    monkeypatch.setenv("FCA_GAMES", cfg)
    assert main(["--game", "fake"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "未配置 goal_x" in err


def test_block_frames_over_horizon_returns_2(games, capsys):
    assert main(["--game", "fake", "--levels", "1-1",
                 "--block-frames", "200", "--horizon", "150"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "block_frames" in err


def test_kernel_error_returns_2(games, monkeypatch, capsys):
    class _Boom:
        def __init__(self, *a, **kw):
            pass

        def run(self):
            from fca.kernel.client import KernelError
            raise KernelError("内核进程提前退出")

    monkeypatch.setattr(runner_mod, "LevelRunner", _Boom)
    assert main(["--game", "fake", "--levels", "1-1"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "内核错误" in err
    assert "Traceback" not in err


# ---------- 退出码 1 / 0：真的跑（用假 LevelRunner 替掉内核） ----------

class _Outcome:
    def __init__(self, *args, **kw) -> None:
        self.cleared = bool(kw.get("cleared", False))
        self.one_life = bool(kw.get("one_life", False))
        self.id = str(kw.get("id", "1-1"))

    def as_dict(self) -> dict:
        return {"id": self.id, "cleared": self.cleared, "one_life": self.one_life,
                "failure": "" if self.cleared else "all candidates dead at wx=1552",
                "life_lost": not self.one_life,
                "planning_failed": not self.cleared}


def _fake_runner(**kw):
    class _R:
        def __init__(self, *a, **kw2):
            pass

        def run(self):
            return [_Outcome(**kw)]

    return _R


def test_unfinished_returns_1_and_prints_json(games, monkeypatch, capsys):
    monkeypatch.setattr(runner_mod, "LevelRunner",
                        _fake_runner(cleared=False, one_life=False))
    assert main(["--game", "fake", "--levels", "1-1", "--one-life"]) == 1
    out, err = capsys.readouterr()
    assert '"cleared"' in out and '"one_life"' in out
    assert err == ""


def test_cleared_without_one_life_returns_1(games, monkeypatch, capsys):
    monkeypatch.setattr(runner_mod, "LevelRunner",
                        _fake_runner(cleared=True, one_life=False))
    assert main(["--game", "fake", "--levels", "1-1", "--one-life"]) == 1


def test_cleared_one_life_returns_0(games, monkeypatch, capsys):
    monkeypatch.setattr(runner_mod, "LevelRunner",
                        _fake_runner(cleared=True, one_life=True))
    assert main(["--game", "fake", "--levels", "1-1", "--one-life"]) == 0
    out, _err = capsys.readouterr()
    assert '"cleared": true' in out


def test_cleared_ignores_one_life_flag_when_not_requested(games, monkeypatch):
    monkeypatch.setattr(runner_mod, "LevelRunner",
                        _fake_runner(cleared=True, one_life=False))
    assert main(["--game", "fake", "--levels", "1-1"]) == 0
