import os, time, json
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import laya

# 与 docs/system-design.md 3.4 节气一致：问战术，不问按键
STATE = """GOAL reach the flag at the right edge | LEVEL 1-1 | LIVES 3 | T 00:42
PLAYER small mario, on ground, facing right, speed fast
GROUND continuous ahead 3 tiles, then a gap 2 tiles wide
NEAR (by priority)
  pit      ahead, 2t, below, static
  goomba   ahead, 1t, level, closing
  koopa    ahead, 5t, level, static
  coin     ahead, 1t, above, static
RECENT right, right, right, right, right, jump_ok
DEATHS this level: 1"""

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
    "use_item": {
        "type": "noul",
        "instructions": "Should the player use the special item or ability now?",
    },
    "take_pipe": {
        "type": "noul",
        "instructions": "Should the player enter the pipe or door visible nearby?",
    },
    "stuck_fix": {
        "type": "choice",
        "instructions": "The player has not advanced for 3 seconds. What should be tried?",
        "criteria": ["jump_in_place", "back_up_then_jump",
                     "change_direction", "wait", "reset_level"],
    },
}

t0 = time.time()
agent = laya.load("convaiinnovations/laya")
print(f"LOAD_MS {(time.time()-t0)*1000:.0f}", flush=True)
print("STATE_CHARS", len(STATE), flush=True)

lat = []
for i in range(5):
    t = time.time()
    r = agent.predict(STATE, QUESTIONS)
    ms = (time.time() - t) * 1000
    lat.append(ms)
    print(f"PREDICT_{i}_MS {ms:.0f}", flush=True)
    if i == 0:
        print("RAW_KEYS", list(r.keys()), flush=True)
        print("ANSWERS", json.dumps(r.get("answers"), ensure_ascii=False, default=str)[:600], flush=True)

lat.sort()
print("MEDIAN_MS", round(lat[len(lat)//2]), flush=True)
print("MIN_MS", round(lat[0]), flush=True)
