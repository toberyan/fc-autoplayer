"""Laya state 格式 A/B：确认编码器输出到底有没有被模型理解。

用法：
    export LD_LIBRARY_PATH=~/miniforge3/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH
    export HF_ENDPOINT=https://hf-mirror.com
    PYTHONPATH=src .venv/bin/python scripts/calibrate_encoder.py

输出同时打印：
  - p_max = answer_confidence（最高项概率）
  - conf  = confidence（校准后的置信度）
两者不能混用；旧文档把 0.848 写成“置信度”就是指标混用。
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import laya  # noqa: E402

from fca.encode.state import Entity, PlayerState, WorldState, encode_checked  # noqa: E402

QUESTIONS = {
    "intent": {
        "type": "choice",
        "instructions": "What should the player try to accomplish in the next second?",
        "criteria": ["advance_right", "advance_left", "hold_position",
                     "retreat", "explore_vertical"],
    },
    "risk": {
        "type": "choice",
        "instructions": "Given the threats on screen, how aggressively should the player move?",
        "criteria": ["rush", "normal", "cautious", "defensive"],
    },
}

DOC_202 = """GOAL flag right | LEVEL 1-1 | LIVES 3 | T 00:42
PLAYER small mario, on ground, facing right, speed fast
GROUND gap 2 tiles wide ahead
NEAR pit ahead 2t | goomba ahead 1t closing
RECENT right x5, jump_ok"""

DOC_202_GENERIC = DOC_202.replace("pit", "hazard").replace("goomba", "walker")

DOC_417 = """GOAL reach the flag at the right edge | LEVEL 1-1 | LIVES 3 | T 00:42
PLAYER small mario, on ground, facing right, speed fast
GROUND continuous ahead 3 tiles, then a gap 2 tiles wide
NEAR (by priority)
  pit      ahead, 2t, below, static
  goomba   ahead, 1t, level, closing
  koopa    ahead, 5t, level, static
  coin     ahead, 1t, above, static
RECENT right, right, right, right, right, jump_ok
DEATHS this level: 1"""


def _sample_ws() -> WorldState:
    return WorldState(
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
        player_desc="small mario",
    )


def current_encoder_state() -> str:
    text, _ = encode_checked(_sample_ws())
    return text


def current_encoder_laya() -> str:
    # laya 格式固定只保留 2 个实体：第 3 个会稀释判断
    text, _ = encode_checked(_sample_ws(), style="laya", max_entities=2)
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args(argv)

    variants = {
        "current_encode": current_encoder_state(),
        "current_laya": current_encoder_laya(),
        "doc_202": DOC_202,
        "doc_202_generic": DOC_202_GENERIC,
        "doc_417": DOC_417,
    }

    t0 = time.perf_counter()
    agent = laya.load("convaiinnovations/laya", device="cpu")
    print(f"LOAD_MS {(time.perf_counter() - t0) * 1000:.0f}")

    for name, state in variants.items():
        latencies = []
        last = None
        for _ in range(max(1, args.repeats)):
            t = time.perf_counter()
            last = agent.predict(state, QUESTIONS)
            latencies.append((time.perf_counter() - t) * 1000)
        latencies.sort()
        it = last["answers"]["intent"]
        rk = last["answers"]["risk"]
        print(
            f"{name:16s} chars={len(state):3d} "
            f"median={latencies[len(latencies) // 2]:6.0f}ms "
            f"intent={it['choice']:14s} p_max={it['answer_confidence']:.3f} "
            f"conf={it['confidence']:.3f} "
            f"risk={rk['choice']:10s} risk_p={rk['answer_confidence']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
