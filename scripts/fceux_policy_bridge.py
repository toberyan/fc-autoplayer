#!/usr/bin/env python3
"""FCEUX ↔ Python 模型闭环桥。

在同一个 FCEUX 进程里：
  1. 播放 TAS 到 ``--start-frame``；
  2. 内存 savestate + ``movie.stop()`` + 恢复状态；
  3. 每帧把 2KB RAM 写入 FIFO，等待 Python 模型返回 1 字节按键；
  4. ``joypad.set`` 后推进一帧。

只用于参考 ROM/FCEUX 上的学生闭环；正式入口仍要求模型自己完成启动。
"""
from __future__ import annotations

import argparse
import json
import os
import select
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.decide.local_model import LocalPolicy, LocalPolicyError  # noqa: E402
from fca.route import rom_md5  # noqa: E402

BRIDGE_LUA = r'''
emu.speedmode("maximum")
local start = tonumber(START_FRAME)
while emu.framecount() < start do emu.frameadvance() end
local state = savestate.create()
savestate.save(state)
movie.stop()
savestate.load(state)
local ramout = io.open(RAM_FIFO, "wb")
local actin = io.open(ACTION_FIFO, "rb")
local names = {"A","B","select","start","up","down","left","right"}
local vals = {1,2,4,8,16,32,64,128}
while true do
  local ram = memory.readbyterange(0, 0x800)
  ramout:write(ram); ramout:flush()
  local c = actin:read(1)
  if not c then break end
  local bits = string.byte(c)
  local t = {}
  for i=1,8 do t[names[i]] = (math.floor(bits / vals[i]) % 2) == 1 end
  joypad.set(1, t)
  emu.frameadvance()
end
os.exit()
'''


def _read_exact(f, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise EOFError("FCEUX FIFO 关闭")
        buf.extend(chunk)
    return bytes(buf)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fceux", default=os.environ.get(
        "FCEUX", "/tmp/fceux_portable/usr/games/fceux"))
    ap.add_argument("--lua-lib", default="/tmp/lua51/usr/lib/x86_64-linux-gnu")
    ap.add_argument("--rom", default="data/roms_reference/smb_world.nes")
    ap.add_argument("--movie", default="/tmp/happylee_mars608-smb-warpless.fm2")
    ap.add_argument("--model", required=True)
    ap.add_argument("--start-frame", type=int, default=200)
    ap.add_argument("--max-frames", type=int, default=2400)
    ap.add_argument("--target-level", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    policy = LocalPolicy(args.model)
    try:
        current_rom_md5 = rom_md5(args.rom)
        provenance = policy.check_rom(current_rom_md5)
    except (OSError, LocalPolicyError) as exc:
        print(f"bridge: provenance 校验失败：{exc}", file=sys.stderr)
        return 2
    tmp = Path(tempfile.mkdtemp(prefix="fceux-bridge-"))
    ram_fifo = tmp / "ram.fifo"
    action_fifo = tmp / "action.fifo"
    os.mkfifo(ram_fifo)
    os.mkfifo(action_fifo)
    lua = tmp / "bridge.lua"
    lua.write_text(
        "START_FRAME=%d\nRAM_FIFO=%r\nACTION_FIFO=%r\n%s" % (
            int(args.start_frame), str(ram_fifo), str(action_fifo), BRIDGE_LUA),
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = args.lua_lib + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    env["SDL_VIDEODRIVER"] = "dummy"
    proc = subprocess.Popen(
        [args.fceux, "--sound", "0", "--playmov", args.movie,
         "--loadlua", str(lua), args.rom],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
    )
    result = {"clear": False, "life_lost": False, "frames": 0,
              "max_wx": 0, "end_wx": 0, "model": args.model,
              "start_frame": int(args.start_frame), "stale": 0,
              "rom_md5": current_rom_md5,
              "model_rom_md5": policy.rom_md5,
              "provenance": provenance, "error": ""}
    try:
        with open(ram_fifo, "rb", buffering=0) as rf, \
                open(action_fifo, "wb", buffering=0) as af:
            lives0 = -1
            for i in range(int(args.max_frames)):
                ram = _read_exact(rf, 0x800)
                import numpy as np
                arr = np.frombuffer(ram, dtype=np.uint8)
                x, y, sx, pg, lives = (int(arr[0x03AD]), int(arr[0x03B8]),
                                       int(arr[0x071C]), int(arr[0x071A]),
                                       int(arr[0x075A]))
                marker = ((int(arr[0x075F]) & 0xFF) << 4) | (int(arr[0x0760]) & 0x0F)
                wx = x + sx + 256 * pg
                result["max_wx"] = max(result["max_wx"], wx)
                result["end_wx"] = wx
                result["frames"] = i
                if lives0 < 0:
                    lives0 = lives
                if lives > 0 and lives < lives0:
                    result["life_lost"] = True
                    break
                if i and marker == int(args.target_level):
                    result["clear"] = True
                    break
                bits = int(policy.predict(arr)) & 0xFF
                af.write(bytes([bits]))
            else:
                result["error"] = "max_frames"
    except (EOFError, BrokenPipeError, OSError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False) + "\n",
                                  encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0 if result["clear"] and not result["life_lost"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
