"""M1 探测：nes-py 8.2.1 能否加载 ROM、帧率、RAM/OAM 访问、快照。"""
import glob, os, time, sys
import numpy as np

ROOT = os.path.expanduser("~/Documents/FC游戏/roms")
roms = sorted(glob.glob(os.path.join(ROOT, "**", "*.nes"), recursive=True))
print(f"TOTAL_ROMS {len(roms)}", flush=True)

from nes_py.nes_env import NESEnv

ok, bad = [], []
t0 = time.time()
for p in roms:
    try:
        env = NESEnv(p)
        env.close()
        ok.append(p)
    except Exception as e:
        bad.append((p, type(e).__name__ + ": " + str(e)[:80]))
print(f"LOADABLE {len(ok)}  FAILED {len(bad)}  ({(time.time()-t0):.1f}s)", flush=True)

from collections import Counter
reasons = Counter(r.split(":")[1].strip()[:40] for _, r in bad)
for k, v in reasons.most_common(6):
    print(f"  FAIL_REASON {v:4d}  {k}", flush=True)

if not ok:
    sys.exit("no loadable rom")

# 选一个非合集的 homebrew ROM 做性能 / API 探测
cand = [p for p in ok if "262合一" not in p]
rom = sorted(cand, key=lambda x: os.path.getsize(x))[2] if len(cand) > 3 else ok[0]
print("PROBE_ROM", os.path.basename(rom), flush=True)

env = NESEnv(rom)
obs = env.reset()
print("OBS", obs.shape, obs.dtype, flush=True)
print("ACTION_SPACE", env.action_space, flush=True)

# RAM / OAM / snapshot 能力
for attr in ("_ram", "ram", "ram_values", "dump_state", "load_state", "_ppu", "screen", "_screen"):
    print(f"  API {attr}: {hasattr(env, attr)}", flush=True)

acts = env.action_space
n = 600
t0 = time.time()
for i in range(n):
    a = acts.sample() if hasattr(acts, "sample") else np.zeros(8, dtype=np.uint8)
    obs, rew, done, info = env.step(a)
    if done:
        env.reset()
dt = (time.time() - t0) / n * 1000
print(f"FRAME_MS {dt:.3f}  -> max_sim_fps {1000/dt:.0f}", flush=True)

# $0200-$02FF 是否像 OAM 影子表（64 项 x 4 字节：y, tile, attr, x）
ram = None
for attr in ("_ram", "ram"):
    v = getattr(env, attr, None)
    if v is not None:
        ram = np.asarray(v).ravel()
        print(f"RAM_ATTR {attr} len={len(ram)}", flush=True)
        break
if ram is not None and len(ram) >= 0x300:
    oam = ram[0x200:0x300].reshape(64, 4)
    ys = oam[:, 0]
    xs = oam[:, 3]
    tiles = oam[:, 1]
    print(f"OAM_PAGE200 nonzero_y {(ys > 0).sum()}/64  y_range {ys.min()}-{ys.max()}  "
          f"x_max {xs.max()}  distinct_tiles {len(set(tiles[ys > 0].tolist()))}", flush=True)
    print("  sample", oam[:6].tolist(), flush=True)
else:
    print("NO_RAM_ACCESS", flush=True)

# 快照确定性
if hasattr(env, "dump_state"):
    try:
        env.reset()
        for _ in range(30):
            obs, *_ = env.step(np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.uint8))
        snap = env.dump_state()
        f1 = env.render(mode="rgb_array") if hasattr(env, "render") else obs
        env.load_state(snap)
        for _ in range(30):
            obs, *_ = env.step(np.array([0, 1, 0, 0, 0, 0, 0, 0], dtype=np.uint8))
        f2 = env.render(mode="rgb_array") if hasattr(env, "render") else obs
        a1, a2 = np.asarray(f1), np.asarray(f2)
        print(f"SNAPSHOT_DETERMINISTIC {a1.shape == a2.shape and np.array_equal(a1, a2)}", flush=True)
    except Exception as e:
        print("SNAPSHOT_ERR", type(e).__name__, str(e)[:120], flush=True)
else:
    print("NO_SNAPSHOT_API", flush=True)

env.close()
