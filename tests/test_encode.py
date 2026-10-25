"""L2 编码器的回归测试。

直接当脚本跑（`python tests/test_encode.py`），不依赖 pytest。
本机禁止内联 `python -c`，所以自测一律走脚本文件。
"""
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fca.encode import (  # noqa: E402
    CHAR_BUDGET,
    TOKEN_BUDGET,
    Entity,
    PlayerState,
    WorldState,
    encode,
    encode_checked,
)


def _ws(**kw: Any) -> WorldState:
    base: dict[str, Any] = dict(
        game="supermario", level="1-1", lives=3, elapsed_s=42,
        goal="flag right",
        player=PlayerState(form="small", on_ground=True, facing="right", vx=1.5),
        entities=[
            Entity("hazard", dx=32, dy=16, w=32, h=16),
            Entity("enemy_walker", dx=16, dy=0, vx=-0.5),
            Entity("enemy_walker", dx=80, dy=0, vx=0),
            Entity("item", dx=16, dy=-32, w=8, h=8),
            Entity("projectile", dx=-24, dy=-8, vx=2.0),
        ],
        run_ahead_t=3, hole_ahead_t=2,
        recent_actions=["right"] * 5 + ["jump_ok"],
        deaths=1,
    )
    base.update(kw)
    return WorldState(**base)


def _line(text: str, prefix: str) -> str:
    for ln in text.splitlines():
        if ln.startswith(prefix):
            return ln
    return ""


def test_budget_respected():
    text, tokens = encode_checked(_ws())
    assert len(text) <= CHAR_BUDGET, f"{len(text)} > {CHAR_BUDGET}"
    assert tokens <= TOKEN_BUDGET, f"{tokens} > {TOKEN_BUDGET}"


def test_entities_capped():
    """实体不能无限塞：超过上限就丢，并留一行摘要。"""
    text = encode(_ws(), max_entities=3)
    assert "ALSO" in text, "丢弃的实体必须留摘要，不能静默消失"
    near = _line(text, "NEAR")
    assert near.count("|") == 2, f"NEAR 行应为 3 个实体，实际: {near}"
    assert len(text) <= CHAR_BUDGET


def test_near_empty_world():
    """没有实体时不能崩，也不能出现空的 NEAR 行。"""
    text, _ = encode_checked(_ws(entities=[]))
    assert "NEAR" not in text
    assert len(text) > 0


def test_ground_line_structured():
    """结构化地面字段优先于自然语言 note。"""
    ws = _ws(run_ahead_t=3, hole_ahead_t=2, ground_note="这句不该出现")
    text = encode(ws)
    assert "run 3t then gap 2t" in text
    assert "这句不该出现" not in text


def test_degenerate_shrinks():
    """超长历史时逐级砍实体而不是抛错。"""
    ws = _ws(recent_actions=[f"act{i}" for i in range(20)])
    text, _ = encode_checked(ws)
    assert len(text) <= CHAR_BUDGET


def test_laya_style_format():
    """2026-10-25 A/B 选出的格式：自然短语 + 通用标签 + 不塞 ALSO。"""
    ws = _ws(player_desc="small mario")
    text = encode(ws, style="laya")
    assert text.startswith("GOAL flag right | LEVEL 1-1 | LIVES 3 | T 00:42")
    assert "PLAYER small mario, on ground, facing right, speed fast" in text
    assert "GROUND gap 2 tiles wide ahead" in text
    assert "NEAR" in text and "ALSO" not in text
    assert "RECENT right x5, jump_ok" in text
    assert len(text) <= CHAR_BUDGET
    checked, _ = encode_checked(ws, style="laya", max_entities=2)
    assert len(checked) <= CHAR_BUDGET
    # 2 实体时应该留“身前的 walker”，而不是身后的 shot；2t 内的坑排第一
    assert "walker ahead 1t closing" in checked
    assert "shot" not in checked
    assert "DEATHS" not in checked
    assert checked.index("hazard ahead 2t") < checked.index("walker ahead 1t")


def test_relative_motion_not_player_relative_bug():
    """玩家向右 1.5、敌人向左 -0.5，相对接近速度应为 2.0。"""
    ws = _ws(
        entities=[Entity("enemy_walker", dx=16, dy=0, vx=-0.5)],
        recent_actions=[],
    )
    text = encode(ws, style="laya")
    assert "walker ahead 1t closing" in text


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                fails += 1
                print(f"FAIL {name}: {e}")
    print(f"\nL2 编码器自测: {fails} 失败")
    sys.exit(1 if fails else 0)
