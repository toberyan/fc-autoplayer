"""C2/C5.1：窗口内确定性 beam search 的纯逻辑用例（不碰 ROM、不起内核）。

帧下标口径见 tests/fake_env.py：script[i] 就是第 i 帧，dead_frame 也是 0-based。
"""
from pathlib import Path

import pytest

import fca.search as search_mod
from fca.search import DEFAULT_ACTIONS, WindowSearch
from fca.solver import search_failure

from fake_env import (
    LIVES_ADDR,
    SCROLL_PAGE_ADDR,
    SCROLL_X_ADDR,
    X_ADDR,
    Y_ADDR,
    FakeEnv,
)

COMMIT = 60
STEP = 2


def _flat(n=200, *, x0=40, dx=2, y=176, lives=3) -> list[dict]:
    """平地直走脚本：world x 每帧 +dx，屏幕 x 按 $03AD 的 uint8 语义回绕并抬高 scroll。

    D1 之后搜索展开到 horizon=150，world x 会超过 255：若只写 x 而不加 scroll，
    FakeEnv 的 ``& 0xFF`` 会把 x 回绕成 0，直接命中 worker 的 respawn 判据（假死亡）。
    真实内核里 $071C/$071A 就是按 256 进位的，所以这里照实写。
    """
    out = []
    for i in range(n):
        world = x0 + dx * i
        sx = world & 0xFF
        out.append({"x": sx, "y": y, "scroll": world - sx, "lives": lives})
    return out


def _search(env, **kw) -> "search_mod.SearchResult":
    params = dict(commit=COMMIT, horizon=150, beam=16, step=STEP,
                  x_addr=X_ADDR, y_addr=Y_ADDR, scroll_x_addr=SCROLL_X_ADDR,
                  scroll_page_addr=SCROLL_PAGE_ADDR, lives_addr=LIVES_ADDR)
    params.update(kw)
    return WindowSearch(env, **params).run(env.dump_state())


def _total(segments) -> int:
    return sum(int(f) for _, f in segments)


class _GoombaEnv(FakeEnv):
    """不按 A 就从第 20 帧起撞上栗宝宝（模拟 wx=696 的失败形态）。

    脚本里不写 lives，让 $075A 落到 ``lives_state``，这样“撞死”能通过
    L1 生命值判据被看见；load_state 会把 lives_state 一起复原。
    """

    def __init__(self, script, *, hit_at=20) -> None:
        super().__init__(script)
        self.hit_at = int(hit_at)

    def step(self, bits):
        out = super().step(bits)
        if self.cursor >= self.hit_at and not (int(bits) & 0x01):
            self.lives_state = 2
        return out


def _no_lives_script(n=200) -> list[dict]:
    """同 _flat，但不写 lives 键：$075A 落到 lives_state，撞死只能靠 L1 生命值判据看见。"""
    out = []
    for i in range(n):
        world = 40 + 2 * i
        sx = world & 0xFF
        out.append({"x": sx, "y": 176, "scroll": world - sx})
    return out


# ---------- 平地直走 ----------

def test_flat_run_advances():
    env = FakeEnv(_flat())
    sr = _search(env)
    assert sr.alive is True
    assert sr.dead_frame == -1
    assert sr.x_commit == 158            # 第 60 帧执行完读 script[59] = 40 + 2*59
    assert _total(sr.segments) == COMMIT
    assert sr.expanded > 0
    assert sr.elapsed_s >= 0.0


# ---------- step 中间死亡 ----------

def test_death_midstep_detected():
    script = _flat()
    script[25]["lives"] = 2              # 第 25 帧（0-based）掉命
    sr = _search(FakeEnv(script))
    assert sr.alive is False
    assert sr.dead_frame == 25
    # 死在 step=2 那一层的第 2 帧，证明没有只看 step 末尾
    assert (sr.dead_frame % STEP) == 1


def test_dead_result_segments_not_full():
    script = _flat()
    script[25]["lives"] = 2
    sr = _search(FakeEnv(script))
    assert sr.alive is False
    assert _total(sr.segments) < COMMIT   # 死路径不是 commit 长
    assert _total(sr.segments) == 26


# ---------- beam 宽度 ----------

@pytest.mark.parametrize("beam", [1, 16])
def test_beam1_and_beam16_both_valid(beam):
    sr = _search(FakeEnv(_flat()), beam=beam)
    assert sr.alive is True
    assert _total(sr.segments) == COMMIT
    assert sr.expanded > 0


# ---------- 段合并 ----------

def test_segments_merged():
    sr = _search(FakeEnv(_flat()))
    segs = sr.segments
    assert segs, "segments 不能为空"
    for i in range(1, len(segs)):
        assert segs[i][0] != segs[i - 1][0], f"相邻段 bits 重复：{segs}"
    for bits, frames in segs:
        assert 0 <= int(bits) <= 0xFF
        assert int(frames) > 0
    assert _total(segs) == COMMIT


# ---------- 快照复原 ----------

def test_snapshot_restored():
    env = FakeEnv(_flat())               # 平地无死亡：每个子节点都跑满
    before = env.dump_state()
    sr = _search(env)
    assert env.dump_state() == before
    assert env.steps == sr.expanded * STEP


def test_snapshot_restored_after_death():
    script = _flat()
    script[25]["lives"] = 2
    env = FakeEnv(script)
    before = env.dump_state()
    sr = _search(env)
    assert sr.alive is False
    assert env.dump_state() == before     # 死路径也必须复原


# ---------- 参数校验 ----------

def test_param_validation():
    env = FakeEnv(_flat())
    with pytest.raises(ValueError):
        WindowSearch(env, commit=151, horizon=150)
    with pytest.raises(ValueError):
        WindowSearch(env, beam=0)
    with pytest.raises(ValueError):
        WindowSearch(env, step=0)
    with pytest.raises(ValueError):
        WindowSearch(env, horizon=0)
    with pytest.raises(ValueError):
        WindowSearch(env, commit=0, horizon=150)
    with pytest.raises(ValueError):
        WindowSearch(env, actions=())
    with pytest.raises(ValueError):
        WindowSearch(env, actions=(256,))
    # 不夹紧：非法值必须抛，不许偷偷改成合法值
    ok = WindowSearch(env, commit=150, horizon=150)
    assert ok.commit == 150


# ---------- 负向：只许直冲必死 ----------

def test_negative_walk_only_actions_die(monkeypatch):
    # 不传 actions：验证默认参数在「调用时」解析模块全局
    monkeypatch.setattr(search_mod, "DEFAULT_ACTIONS", (0x80,))
    sr = _search(_GoombaEnv(_no_lives_script()))
    assert sr.alive is False
    assert sr.dead_frame >= 0
    why = search_failure(sr.x_commit, sr.dead_frame)
    assert "all candidates dead" in why
    assert "dead" in why


def test_full_actions_survive_goomba():
    sr = _search(_GoombaEnv(_no_lives_script()))
    assert sr.alive is True
    assert _total(sr.segments) == COMMIT
    assert sr.x_commit > 40


def test_explicit_actions_override():
    sr = _search(_GoombaEnv(_no_lives_script()), actions=DEFAULT_ACTIONS)
    assert sr.alive is True


# ---------- 纯逻辑门 ----------

def test_no_cv2_import():
    text = Path(search_mod.__file__).read_text(encoding="utf-8")
    assert "import cv2" not in text
    assert "socket" not in text
    assert "open(" not in text
    assert "fca.kernel.worker" in text      # 判死必须复用 worker，不许复制
