"""修复 iNES header 尾部非零的 ROM（9.x 会严格拒收）。

iNES 规范要求 header 第 11~15 字节为 0；很多老 dump 用这些字节塞厂商信息，
8.x 不校验所以能跑，9.x 直接 ValueError。清零这 5 个字节不改动 PRG/CHR 数据，
是安全的。写到 data/roms_fixed/，不碰原始文件。
"""
import json, os, shutil, sys

SRC = os.path.expanduser("~/Documents/FC游戏/roms")
DST = os.path.expanduser("~/workspace/fc-autoplayer/data/roms_fixed")
SURVEY = os.path.expanduser("~/workspace/fc-autoplayer/data/rom_survey_9x.json")

rows = json.load(open(SURVEY, encoding="utf-8"))
bad = [r["path"] for r in rows if r["status"] != "runnable"]
print(f"to_fix {len(bad)}")

fixed = 0
for rel in bad:
    src = os.path.join(SRC, rel)
    with open(src, "rb") as f:
        data = bytearray(f.read())
    if len(data) < 16 or data[:4] != b"NES\x1a":
        continue
    if data[11:16] == b"\x00" * 5:
        continue
    data[11:16] = b"\x00" * 5
    dst = os.path.join(DST, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "wb") as f:
        f.write(data)
    fixed += 1

print(f"FIXED {fixed} -> {DST}")
