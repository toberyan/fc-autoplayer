"""找出真正能 reset+step 的 ROM，并测帧率 / RAM / OAM。"""
import glob, os, time, sys
import numpy as np
import warnings
warnings.filterwarnings("ignore")

ROOT = os.path.expanduser("~/Documents/FC游戏/roms")
roms = sorted(glob.glob(os.path.join(ROOT, "**", "*.nes"), recursive=True))
from nes_py.nes_env import NESEnv

runnable = []
for p in roms:
    try:
        env = NESEnv(p)
        env.reset()
        for _ in range(5):
            env.step(np.zeros(8, dtype=np.uint8))
        runnable.append(p)
        env.close()
    except Exception:
        pass
print(f"RUNNABLE {len(runnable)}/{len(roms)}", flush=True)
for p in runnable[:12]:
    print("  OK", os.path.relpath(p, ROOT), flush=True)
if not runnable:
    sys.exit(0)

rom = runnable[0]
print("PROBE_ROM", os.path.basename(rom), flush=True)
env = NESEnv(rom)
env.reset()
acts = env.action_space
n = 1200
t0 = time.time()
for _ in range(n):
    obs, rew, done, info = env.step(acts.sample())
    if done:
        env.reset()
dt = (time.time() - t0) / n * 1000
print(f"FRAME_MS {dt:.3f} -> sim_fps {1000/dt:.0f}", flush=True)

for attr in ("_ram", "ram", "ram_values", "dump_state", "load_state", "_screen"):
    print("  API", attr, hasattr(env, attr), flush=True)
ram = None
for attr in ("_ram", "ram"):
    v = getattr(env, attr, None)
    if v is not None:
        ram = np.asarray(v).ravel()
        print("RAM_ATTR", attr, "len", len(ram), flush=True)
        break
if ram is not None and len(ram) >= 0x300:
    oam = ram[0x200:0x300].reshape(64, 4)
    print("OAM_PAGE200_sample", oam[:6].tolist(), flush=True)
    print("  nonzero_y", int((oam[:, 0] > 0).sum()), "of 64", flush=True)
if hasattr(env, "dump_state"):
    env.reset()
    hold = np.zeros(8, dtype=np.uint8); hold[1] = 1
    for _ in range(30):
        env.step(hold)
    snap = env.dump_state()
    f1 = np.asarray(env.render(mode="rgb_array")).copy()
    env.load_state(snap)
    for _ in range(30):
        env.step(hold)
    f2 = np.asarray(env.render(mode="rgb_array")).copy()
    print("SNAPSHOT_DETERMINISTIC", bool(np.array_equal(f1, f2)), flush=True)
    print("FRAME_SHAPE", f1.shape, flush=True)
env.close()
