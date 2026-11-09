"""FM2 输入导入回归：按钮字符必须先转位掩码，不能直接 OR 位序号。

历史缺陷：``bits |= int(Button.A)`` 让 A 变成 0、Down 变成 5、Right 变成 7，
整份 TAS 被译成错误按键。这里用 FCEUX 的 8 字符顺序 R L D U T S B A 锁死口径。
"""
from __future__ import annotations

import pytest

from fca.act.buttons import pack
from fca.fm2 import parse_fm2


def _write(tmp_path, *lines: str):
    p = tmp_path / "demo.fm2"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_fm2_single_buttons_map_to_masks(tmp_path):
    line = "|0|RLDUTSBA|........|"
    assert parse_fm2(_write(tmp_path, line)) == [0xFF]
    assert pack("right", "left", "down", "up", "start", "select", "B", "A") == 0xFF


@pytest.mark.parametrize("char,bits", [
    ("R", 0x80), ("L", 0x40), ("D", 0x20), ("U", 0x10),
    ("T", 0x08), ("S", 0x04), ("B", 0x02), ("A", 0x01),
])
def test_fm2_each_button(tmp_path, char, bits):
    field = "." * "RLDUTSBA".index(char) + char + "." * (7 - "RLDUTSBA".index(char))
    assert parse_fm2(_write(tmp_path, f"|1|{field}|........|")) == [bits]


def test_fm2_ignores_non_input_lines(tmp_path):
    p = _write(
        tmp_path,
        "version 3",
        "|0|R.......|........|",
        "|1|........|........|",
    )
    assert parse_fm2(p) == [0x80, 0x00]
