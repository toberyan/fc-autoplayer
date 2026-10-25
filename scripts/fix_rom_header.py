"""修复 iNES 1.0 header 尾部非零的 ROM（9.x 会严格拒收）。

iNES 1.0 规范要求 header 第 11~15 字节为 0；很多老 dump 用这些字节塞厂商
信息，8.x 不校验所以能跑，9.x 直接 ValueError。清零这 5 个字节不改动
PRG/CHR 数据，是安全的。

**NES 2.0 不适用**：byte 7 的 0x0C 位为 0x08 时，byte 12~15 是 TV system /
mapper / submapper 等扩展字段，清零会把 PAL 游戏伪装成 NTSC。脚本只处理
iNES 1.0；NES 2.0 的坏头必须按规范改具体字段，不能一清了之。
"""
from __future__ import annotations

import json
import os

SRC = os.path.expanduser("~/Documents/FC游戏/roms")
DST = os.path.expanduser("~/workspace/fc-autoplayer/data/roms_fixed")
SURVEY = os.path.expanduser("~/workspace/fc-autoplayer/data/rom_survey_9x.json")


def is_nes2(header: bytes | bytearray) -> bool:
    """iNES header byte 7 bits 2-3 == 0b10 表示 NES 2.0。"""
    return (header[7] & 0x0C) == 0x08


def main() -> int:
    rows = json.load(open(SURVEY, encoding="utf-8"))
    bad = [r["path"] for r in rows if r["status"] != "runnable"]
    print(f"to_fix {len(bad)}")

    fixed = 0
    skipped_nes2 = 0
    for rel in bad:
        src = os.path.join(SRC, rel)
        with open(src, "rb") as f:
            data = bytearray(f.read())
        if len(data) < 16 or data[:4] != b"NES\x1a":
            continue
        if is_nes2(data):
            skipped_nes2 += 1
            print(f"  SKIP NES2.0 (extended header is not padding): {rel}")
            continue
        if data[11:16] == b"\x00" * 5:
            continue
        data[11:16] = b"\x00" * 5
        dst = os.path.join(DST, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(data)
        fixed += 1
        print(f"  FIXED {rel}")

    print(f"FIXED {fixed}  SKIPPED_NES2 {skipped_nes2}  -> {DST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
