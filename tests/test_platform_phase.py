"""平台相位指纹：OAM 必须按 NES 的真实布局 (y, tile, attr, x) 解码。

旧测试把 x 写进第二个字节，掩盖了“横移 40 px 键不变”的缺陷；这里全部使用
独立来源的真实四字节布局。
"""
from __future__ import annotations

import numpy as np

from fca.platform_phase import oam_phase, oam_sprites, screen_phase


def _ram_with_sprites(sprites) -> np.ndarray:
    ram = np.zeros(0x0800, dtype=np.uint8)
    # 玩家 RAM 完全相同
    ram[0x03AD] = 120
    ram[0x03B8] = 96
    ram[0x075A] = 2
    for i, (y, tile, attr, x) in enumerate(sprites):
        base = 0x200 + i * 4
        ram[base] = y
        ram[base + 1] = tile
        ram[base + 2] = attr
        ram[base + 3] = x
    return ram


def test_oam_x_move_changes_phase():
    a = _ram_with_sprites([(120, 90, 0, 100)])
    b = _ram_with_sprites([(120, 90, 0, 140)])
    assert oam_sprites(a)[0] == (120, 100, 90, 0)
    assert oam_phase(a) != oam_phase(b), "x 从 100 移到 140 必须改变相位键"


def test_oam_y_move_and_tile_change_change_phase():
    a = _ram_with_sprites([(120, 90, 0, 100)])
    b = _ram_with_sprites([(160, 90, 0, 100)])
    c = _ram_with_sprites([(120, 91, 0, 100)])
    assert oam_phase(a) != oam_phase(b)
    assert oam_phase(a) != oam_phase(c)


def test_oam_hidden_sprite_ignored():
    a = _ram_with_sprites([(240, 90, 0, 100)])
    b = _ram_with_sprites([])
    assert oam_phase(a) == oam_phase(b)


def test_screen_phase_tracks_platform_position():
    frame_a = np.zeros((240, 256, 3), dtype=np.uint8)
    frame_b = frame_a.copy()
    # 同一玩家位置，平台（亮块）在不同行
    frame_a[150:160, 100:140, :] = 200
    frame_b[100:110, 100:140, :] = 200
    assert screen_phase(frame_a) != screen_phase(frame_b)
    assert screen_phase(frame_a) == screen_phase(frame_a.copy())


def test_foot_support_uses_foot_row_not_top():
    from fca.platform_phase import foot_support
    frame = np.zeros((240, 256, 3), dtype=np.uint8)
    # 绿色平台顶在 y=208
    frame[208:214, 40:80, 0] = 0
    frame[208:214, 40:80, 1] = 168
    frame[208:214, 40:80, 2] = 0
    # 玩家 y=176 + height 32 = 208 -> 支撑
    assert foot_support(frame, 48, 176) is True
    # 同一个 y 但平台在 220 -> 不支撑
    frame2 = np.zeros_like(frame)
    frame2[220:226, 40:80, 1] = 168
    assert foot_support(frame2, 48, 176) is False


def test_foot_support_accepts_orange_moving_platform():
    from fca.platform_phase import foot_support, support_id
    frame = np.zeros((240, 256, 3), dtype=np.uint8)
    frame[208:214, 40:80, 0] = 220
    frame[208:214, 40:80, 1] = 90
    frame[208:214, 40:80, 2] = 10
    assert foot_support(frame, 48, 176) is True
    assert support_id(frame, 48, 176, 1000)[0] == "orange"


def _blank_frame() -> np.ndarray:
    frame = np.zeros((240, 256, 3), dtype=np.uint8)
    frame[:, :] = (104, 136, 252)          # SMB 天空蓝
    return frame


def test_foot_support_ignores_own_pixels_above_foot():
    """马里奥自己的橙色/棕色像素在脚上方，不能算平台。"""
    from fca.platform_phase import foot_support
    frame = _blank_frame()
    # 1-2 f698 假支撑的实际形态：脚底 155，橙色角色像素在 153-154。
    frame[148:155, 168:184] = (248, 56, 0)
    assert foot_support(frame, 168, 123) is False


def test_foot_support_rejects_green_hill_inside_platform_band():
    """连续绿色山丘没有顶面边界，不是可站立平台。"""
    from fca.platform_phase import foot_support
    frame = _blank_frame()
    frame[150:170, 160:192] = (184, 248, 24)
    assert foot_support(frame, 168, 123) is False


def test_foot_support_requires_platform_body_below_top():
    """只有一行颜色、下一行是空的，不算平台。"""
    from fca.platform_phase import foot_support
    frame = _blank_frame()
    frame[155, 160:192] = (240, 208, 176)
    assert foot_support(frame, 168, 123) is False


def test_foot_support_grounded_flag_is_authoritative():
    """模拟器 $001D 接地状态优先于像素；空中不再被自身像素欺骗。"""
    from fca.platform_phase import foot_support
    frame = _blank_frame()
    frame[200:206, 40:80] = (240, 208, 176)
    assert foot_support(frame, 48, 176, grounded=True) is True
    assert foot_support(frame, 48, 176, grounded=False) is False
    assert foot_support(_blank_frame(), 48, 176, grounded=True) is True


def test_support_id_airborne_is_none_and_identity_is_3_tuple():
    from fca.platform_phase import support_id
    frame = _blank_frame()
    frame[208:214, 40:80] = (240, 208, 176)
    assert support_id(frame, 48, 176, 1000, grounded=False) == ("none", -1, -1)
    sid = support_id(frame, 48, 176, 1000, grounded=True)
    assert len(sid) == 3 and sid[0] == "tan"
