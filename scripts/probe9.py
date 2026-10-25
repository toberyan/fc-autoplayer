"""nes-py 9.0.1 在本机的关键指标：帧率、动作空间、RAM 可读性、快照能力。

挑一个 mapper 4 (MMC3) 的 ROM——8.2.1 跑不了这类，正是升级的理由。
"""
import json, os, time
import numpy as np
from nes_py.nes_env import NESEnv

ROOT = os.path.expanduser("~/Documents/FC游戏/roms")
rows = json.load(open(os.path.expanduser("~/workspace/fc-autoplayer/data/rom_survey_9x.json"), encoding="utf-8"))
mmc3 = [r for r in rows if r["status"] == "runnable" and r.get("mapper") == 4]
rom = os.path.join(ROOT, mmc3[0]["path"])
print("ROM", os.path.basename(rom), "mapper", mmc3[0]["mapper"], flush=True)

env = NESEnv(rom, render_mode="rgb_array")
obs, _ = env.reset()
print("ACTION_SPACE", env.action_space, flush=True)
print("OBS", env.observation_space.shape, obs.shape, obs.dtype, flush=True)

env.reset()
for _ in range(10):
    env.step(0)
n = 600
t0 = time.perf_counter()
for i in range(n):
    obs, rew, term, trunc, info = env.step(0)
    if term or trunc:
        env.reset()
dt = (time.perf_counter() - t0) / n * 1000
print(f"FRAME_MS {dt:.3f}  sim_fps {1000/dt:.0f}", flush=True)

# RAM
try:
    rv = env.ram_values()
    print("RAM_VALUES len", len(rv), "sample", np.asarray(rv)[:8].tolist(), flush=True)
except Exception as e:
    print("RAM_VALUES_ERR", type(e).__name__, str(e)[:80], flush=True)

# OAM 影子表（$0200-$02FF）
try:
    oam = np.asarray(env.ram_values(range(0x200, 0x300)))
    print("OAM_PAGE200 nonzero_first_byte", int((oam[::4] > 0).sum()), "of 64 sprites", flush=True)
except Exception as e:
    print("OAM_ERR", type(e).__name__, str(e)[:80], flush=True)

# 快照能力
for attr in ("snapshot", "restore", "dump_state", "load_state", "save_state"):
    print("  API", attr, hasattr(env, attr), flush=True)

# 帧内容
try:
    frame = env.render()
    arr = np.asarray(frame)
    print("FRAME", arr.shape, arr.dtype, "min/max", int(arr.min()), int(arr.max()), flush=True)
except Exception as e:
    print("RENDER_ERR", type(e).__name__, str(e)[:80], flush=True)

env.close()
