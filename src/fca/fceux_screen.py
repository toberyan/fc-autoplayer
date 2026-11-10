"""FCEUX pixel/input transport. No RAM, savestates or mid-session resets.

Movie support is explicitly restricted to offline example capture. Normal play
starts a new process from power-on without loading any movie or state.
"""
from __future__ import annotations

import os
from pathlib import Path
import select
import subprocess
import tempfile
import time

import numpy as np


SCREEN_BYTES = 11 + 240 * 256 * 4
LUA = r'''
emu.speedmode("maximum")
local pixels = assert(io.open(PIXEL_FIFO, "wb"))
local actions = assert(io.open(ACTION_FIFO, "rb"))
local names = {"A","B","select","start","up","down","left","right"}
local vals = {1,2,4,8,16,32,64,128}
while true do
  pixels:write(string.format("%08d", emu.framecount()))
  pixels:write(gui.gdscreenshot(true)); pixels:flush()
  local c = actions:read(1)
  if not c then break end
  if not OFFLINE_CAPTURE then
    local bits = string.byte(c)
    local keys = {}
    for i=1,8 do keys[names[i]] = (math.floor(bits / vals[i]) % 2) == 1 end
    joypad.set(1, keys)
  end
  emu.frameadvance()
end
os.exit()
'''


class FceuxScreenEnv:
    def __init__(self, rom, *, executable=None, lua_lib=None, offline_movie=None,
                 visible=False):
        root = Path(__file__).resolve().parents[2]
        executable = executable or os.environ.get(
            "FCA_FCEUX", str(root / ".cache/runtime/fceux/usr/games/fceux"))
        lua_lib = lua_lib or os.environ.get(
            "FCA_FCEUX_LUA_LIB", str(root / ".cache/runtime/lua51/usr/lib/x86_64-linux-gnu"))
        if not Path(executable).is_file():
            raise FileNotFoundError(f"FCEUX executable missing: {executable}; set FCA_FCEUX")
        if visible and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise RuntimeError("visible play requires a desktop session (DISPLAY or WAYLAND_DISPLAY)")
        self.visible = bool(visible)
        self.offline_capture = offline_movie is not None
        self.directory = Path(tempfile.mkdtemp(prefix="fca-screen-"))
        pixels = self.directory / "pixels.fifo"
        actions = self.directory / "actions.fifo"
        os.mkfifo(pixels)
        os.mkfifo(actions)
        lua = self.directory / "screen.lua"
        lua.write_text(f"PIXEL_FIFO={str(pixels)!r}\nACTION_FIFO={str(actions)!r}\n"
                       f"OFFLINE_CAPTURE={'true' if self.offline_capture else 'false'}\n" + LUA)
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = str(lua_lib) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        if visible:
            env.pop("SDL_VIDEODRIVER", None)
            env["QT_QPA_PLATFORM"] = "xcb" if env.get("DISPLAY") else "wayland"
        else:
            env["SDL_VIDEODRIVER"] = "dummy"
            env["QT_QPA_PLATFORM"] = "offscreen"
        command = [str(executable), "--no-config", "1", "--sound", "0", "--pal", "0",
                   "--newppu", "0", "--frameskip", "0", "--loadstate", "10",
                   "--savestate", "10", "--periodicsaves", "0", "--loadlua", str(lua)]
        if visible:
            command += ["--xscale", "3", "--yscale", "3"]
        if offline_movie is not None:
            command += ["--playmov", str(Path(offline_movie).resolve())]
        command.append(str(Path(rom).resolve()))
        self.command = command
        self.log = open(self.directory / "emulator.log", "wb")
        self.proc = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        self.rf = os.open(pixels, os.O_RDONLY | os.O_NONBLOCK)
        self.af = None
        self._reset = False
        self.frame_id = -1
        end = time.monotonic() + 15
        try:
            while self.af is None:
                if self.proc.poll() is not None or time.monotonic() >= end:
                    raise RuntimeError(f"FCEUX failed to start; see {self.directory}/emulator.log")
                try:
                    self.af = os.open(actions, os.O_WRONLY | os.O_NONBLOCK)
                except OSError:
                    time.sleep(0.01)
            self.initial = self._read_screen()
        except BaseException:
            self.close()
            raise

    def _read_exact(self, length):
        data = bytearray()
        end = time.monotonic() + 10
        while len(data) < length:
            if self.proc.poll() is not None or time.monotonic() >= end:
                raise EOFError(f"FCEUX screen stream ended; see {self.directory}/emulator.log")
            ready, _, _ = select.select([self.rf], [], [], 0.1)
            if ready:
                chunk = os.read(self.rf, length - len(data))
                if chunk:
                    data.extend(chunk)
        return data

    def _read_screen(self):
        self.frame_id = int(self._read_exact(8))
        raw = self._read_exact(SCREEN_BYTES)
        # GD truecolor: 11-byte header followed by alpha/R/G/B pixels.
        return np.frombuffer(raw, np.uint8, offset=11).reshape(240, 256, 4)[:, :, 1:].copy()

    def reset(self):
        if self._reset:
            raise RuntimeError("mid-session reset is forbidden")
        self._reset = True
        return self.initial, {}

    def step(self, bits):
        os.write(self.af, bytes([int(bits) & 255]))
        return self._read_screen(), 0.0, False, False, {}

    def close(self):
        for name in ("af", "rf"):
            fd = getattr(self, name, None)
            if fd is not None:
                os.close(fd)
                setattr(self, name, None)
        if getattr(self, "proc", None) is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        if getattr(self, "log", None) is not None:
            self.log.close()
