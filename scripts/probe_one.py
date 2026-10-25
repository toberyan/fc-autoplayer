import os, sys, time, numpy as np
from nes_py.nes_env import NESEnv

rom = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Documents/FC游戏/roms/Bobl.nes")
print("ROM", os.path.basename(rom), flush=True)
env = NESEnv(rom)
print("CONSTRUCT_OK  action_space=", env.action_space, flush=True)
obs = env.reset()
print("RESET_OK obs", obs.shape, obs.dtype, "min/max", obs.min(), obs.max(), flush=True)
for a in ("_ram", "ram", "ram_values", "dump_state", "load_state", "_screen", "screen"):
    print("  API", a, hasattr(env, a), flush=True)

acts = env.action_space
n = 600
t0 = time.time()
for i in range(n):
    a = acts.sample()
    obs, rew, done, info = env.step(a)
    if done:
        env.reset()
print(f"FRAME_MS {(time.time()-t0)/n*1000:.3f}", flush=True)

ram = None
for attr in ("_ram", "ram"):
    v = getattr(env, attr, None)
    if v is not None:
        ram = np.asarray(v).ravel(); print("RAM_ATTR", attr, "len", len(ram), flush=True); break
if ram is not None and len(ram) >= 0x300:
    oam = ram[0x200:0x300].reshape(64, 4)
    print("OAM_PAGE200", oam[:8].tolist(), flush=True)
    print("  nonzero", (oam[:, 0] > 0).sum(), "y", oam[:, 0].min(), oam[:, 0].max(), flush=True)

if hasattr(env, "dump_state"):
    env.reset()
    hold = np.array([0, 0, 1, 0, 0, 0, 0, 0], dtype=np.uint8)
    for _ in range(30):
        env.step(hold)
    snap = env.dump_state()
    f1 = env.render(mode="rgb_array")
    env.load_state(snap)
    for _ in range(30):
        env.step(hold)
    f2 = env.render(mode="rgb_array")
    print("SNAPSHOT_DETERMINISTIC", np.array_equal(np.asarray(f1), np.asarray(f2)), flush=True)
env.close()
print("DONE", flush=True)
