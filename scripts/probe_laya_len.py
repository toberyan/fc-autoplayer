"""Laya 的长度-延迟标定：决定慢环的 token 预算。

也打印 tokenizer 对 state 的实际 token 数（设计里的 512 上限是编码器侧的，
决策头另有 head_max_len 192 的限制）。
"""
import os, time, json
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import laya

FULL = """GOAL reach the flag at the right edge | LEVEL 1-1 | LIVES 3 | T 00:42
PLAYER small mario, on ground, facing right, speed fast
GROUND continuous ahead 3 tiles, then a gap 2 tiles wide
NEAR (by priority)
  pit      ahead, 2t, below, static
  goomba   ahead, 1t, level, closing
  koopa    ahead, 5t, level, static
  coin     ahead, 1t, above, static
RECENT right, right, right, right, right, jump_ok
DEATHS this level: 1"""

MID = """GOAL flag right | LEVEL 1-1 | LIVES 3 | T 00:42
PLAYER small mario, on ground, facing right, speed fast
GROUND gap 2 tiles wide ahead
NEAR pit ahead 2t | goomba ahead 1t closing
RECENT right x5, jump_ok"""

SHORT = """GOAL flag right | LIVES 3
PLAYER on ground, facing right, fast
NEAR pit ahead 2t | goomba ahead 1t closing"""

Q = {
    "intent": {
        "type": "choice",
        "instructions": "What should the player try to accomplish in the next second?",
        "criteria": ["advance_right", "advance_left", "hold_position",
                     "retreat", "explore_vertical"],
    },
    "risk": {
        "type": "choice",
        "instructions": "How aggressively should the player move given the threats?",
        "criteria": ["rush", "normal", "cautious", "defensive"],
    },
}

t0 = time.time()
agent = laya.load("convaiinnovations/laya")
print(f"LOAD_MS {(time.time()-t0)*1000:.0f}", flush=True)

# tokenizer 实测
try:
    tok = agent.tokenizer if hasattr(agent, "tokenizer") else None
    if tok is not None:
        for name, s in (("full", FULL), ("mid", MID), ("short", SHORT)):
            n = len(tok(s)["input_ids"])
            print(f"TOKENS {name} chars={len(s)} tokens={n}", flush=True)
    else:
        print("NO_TOKENIZER_ATTR", [a for a in dir(agent) if "tok" in a.lower()], flush=True)
except Exception as e:
    print("TOK_ERR", type(e).__name__, str(e)[:100], flush=True)

for name, s in (("short", SHORT), ("mid", MID), ("full", FULL)):
    lat = []
    for _ in range(3):
        t = time.perf_counter()
        r = agent.predict(s, Q)
        lat.append((time.perf_counter() - t) * 1000)
    lat.sort()
    a = r["answers"]["intent"]
    print(f"LAT {name} chars={len(s)} median={lat[1]:.0f}ms min={lat[0]:.0f} "
          f"choice={a['choice']} p={a['answer_confidence']:.3f}", flush=True)

print("DONE", flush=True)
