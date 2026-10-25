"""Laya 延迟的第二个决定因素：问题数量。

发现：延迟不只看 state 长度，每个问题是一次独立的 192-token 编码。
本脚本固定 state，扫 1/2/3/5 个问题，给出 linear model。
"""
import os, time
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
import laya

STATE = """GOAL reach the flag at the right edge | LEVEL 1-1 | LIVES 3 | T 00:42
PLAYER small mario, on ground, facing right, speed fast
GROUND continuous ahead 3 tiles, then a gap 2 tiles wide
NEAR pit ahead 2t below | goomba ahead 1t level closing | coin ahead 1t above
RECENT right x5, jump_ok"""

Q = {
 "intent": {"type": "choice", "instructions": "What should the player try to accomplish in the next second?",
            "criteria": ["advance_right", "advance_left", "hold_position", "retreat", "explore_vertical"]},
 "risk":   {"type": "choice", "instructions": "How aggressively should the player move given the threats?",
            "criteria": ["rush", "normal", "cautious", "defensive"]},
 "use_item": {"type": "noul", "instructions": "Should the player use the special item now?"},
 "take_pipe": {"type": "noul", "instructions": "Should the player enter the pipe nearby?"},
 "stuck_fix": {"type": "choice", "instructions": "The player has not advanced for 3 seconds. What now?",
               "criteria": ["jump_in_place", "back_up_then_jump", "change_direction", "wait", "reset_level"]},
}
ORDER = ["intent", "risk", "use_item", "take_pipe", "stuck_fix"]

agent = laya.load("convaiinnovations/laya")
print("LOADED", flush=True)

for k in (1, 2, 3, 5):
    q = {name: Q[name] for name in ORDER[:k]}
    lat = []
    for _ in range(3):
        t = time.perf_counter()
        r = agent.predict(STATE, q)
        lat.append((time.perf_counter() - t) * 1000)
    lat.sort()
    it = r["answers"]["intent"]
    print(f"NQ {k} median={lat[1]:.0f}ms min={lat[0]:.0f} "
          f"intent={it['choice']} p={it['answer_confidence']:.3f} conf={it['confidence']:.3f}", flush=True)

print("DONE", flush=True)
