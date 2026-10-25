"""内核进程与主控之间的共享内存/套接字协议。

布局（x86_64，单写者/多读者 seqlock）：

    offset 0                    32B header:
        seq: u64       写入前 +1（奇数），写完后 +1（偶数）
        frame_id: u64  模拟器帧号
        episode: u32   第几局
        done: u8       本帧是否结束
        index: u8      当前使用哪个画面槽（0/1）
        pad: 10B
    32                          2 × 240×256×3 frame slots
    ...                         0x800 bytes RAM（CPU $0000-$07FF）

写者先写 seq 奇数，再写槽位/RAM，最后写 seq 偶数。读者读 seq、拷贝、再读 seq；
两次一致才算有效。双槽保证读者不会读到正在写的槽。
"""
from __future__ import annotations

import json
import struct

import numpy as np

FRAME_H, FRAME_W, FRAME_C = 240, 256, 3
FRAME_SIZE = FRAME_H * FRAME_W * FRAME_C
SLOT_COUNT = 2
RAM_SIZE = 0x800

HEADER = struct.Struct("<QQIBB10x")
HEADER_SIZE = HEADER.size
RAM_OFFSET = HEADER_SIZE + SLOT_COUNT * FRAME_SIZE
SHM_SIZE = RAM_OFFSET + RAM_SIZE

assert HEADER_SIZE == 32, HEADER_SIZE


def frame_view(buf, index: int) -> np.ndarray:
    """返回共享内存里第 index 个画面槽的 ndarray 视图（不拷贝）。"""
    return np.ndarray(
        (FRAME_H, FRAME_W, FRAME_C),
        dtype=np.uint8,
        buffer=buf,
        offset=HEADER_SIZE + index * FRAME_SIZE,
    )


def ram_view(buf) -> np.ndarray:
    return np.ndarray((RAM_SIZE,), dtype=np.uint8, buffer=buf, offset=RAM_OFFSET)


def read_header(buf) -> tuple[int, int, int, bool, int]:
    return HEADER.unpack_from(buf, 0)


def write_header(
    buf, seq: int, frame_id: int, episode: int, done: bool, index: int
) -> None:
    HEADER.pack_into(buf, 0, int(seq), int(frame_id), int(episode), int(bool(done)), int(index))


def encode_command(bits: int, ttl: int, macro: str = "") -> bytes:
    return (
        json.dumps({"bits": int(bits), "ttl": int(ttl), "macro": str(macro)},
                   separators=(",", ":")).encode("utf-8") + b"\n"
    )


def encode_stats(**kwargs) -> bytes:
    return json.dumps(kwargs, separators=(",", ":")).encode("utf-8") + b"\n"


def decode_lines(buffer: bytes) -> tuple[list[dict], bytes]:
    """从字节缓冲里拆出完整 JSON 行，返回 (消息列表, 剩余缓冲)。"""
    messages: list[dict] = []
    while b"\n" in buffer:
        line, buffer = buffer.split(b"\n", 1)
        line = line.strip()
        if not line:
            continue
        try:
            messages.append(json.loads(line.decode("utf-8")))
        except json.JSONDecodeError:
            continue
    return messages, buffer
