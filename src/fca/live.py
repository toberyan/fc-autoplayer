"""实时会话的共享小工具：boot、RAM 坐标、关卡号、逐帧按键。

`play_local.py` 和 `play_campaign.py` 共用这些口径，避免“单关”和“跨关”
两份实现漂移。这里只依赖 KernelClient / GameProfile，不依赖模型。
"""
from __future__ import annotations

from typing import Any

from fca.kernel.client import KernelClient, KernelError
from fca.replay import boot_frames


def life_dropped(prev: int, cur: int) -> bool:
    """生命是否发生“减少”事件（用于一命判定）。

    不能只看 ``cur < lives_at_start``：奖励生命会让 2→3→2 的掉命漏报。
    逐帧比较相邻生命值，任何一次减少都锁存为掉命。
    """
    return prev >= 0 and cur >= 0 and cur < prev


def boot_paused(k: KernelClient, profile) -> int:
    """原子执行 boot 序列并在最后一帧暂停，返回该帧号。

    先用空 plan + pause_at_end 把内核停在已知帧；再把 wait/start 序列编码成
    一个 plan 原子执行。模型看到的第一帧与训练数据的第 0 帧严格对齐。
    """
    done = None
    for _ in range(20):
        pkt = k.latest_frame(timeout=1.0)
        try:
            done = k.plan([], expect_frame_id=pkt.frame_id, pause_at_end=True,
                          timeout=1.0)
            break
        except (KernelError, TimeoutError):
            continue
    if done is None:
        raise KernelError("boot: 无法把内核停在已知帧")
    assert done is not None
    segments: list[list[int]] = []
    for step in profile.boot:
        if int(getattr(step, "wait", 0)) > 0:
            segments.append([0, int(step.wait)])
        if int(getattr(step, "frames", 0)) > 0:
            segments.append([int(step.bits) & 0xFF, int(step.frames)])
    total = boot_frames(profile.boot)
    if total <= 0:
        return int(done["frame_id"])
    finished = k.plan(segments, expect_frame_id=int(done["frame_id"]),
                      pause_at_end=True, timeout=max(5.0, total / 30.0))
    return int(finished["frame_id"])


def model_boot(
    k: KernelClient,
    profile,
    policy,
    *,
    intro_frames: int = 180,
    max_frames: int = 400,
    strict: bool = False,
) -> dict:
    """用本地模型完成启动，返回 Start 帧与切换帧。

    模型第一次给出非零按键视为 Start。此时把 ``[Start,2] + [0,intro-2]``
    作为一个原子 plan 绑定到该观察帧并 ``pause_at_end``：Start 来自模型，
    过场保持 0 也是模型在标题/过场态给出的动作。内核因此一定停在
    ``start_frame + intro_frames``，关卡策略的起点与训练数据对齐，不再受
    per-frame 调度延迟影响。

    Start plan 若 stale（内核已前进），模型在标题态会再次预测 Start；重试即可。
    ``strict`` 只约束正式游玩帧，不把 boot 调度抖动判成无效会话。
    """
    start_frame = -1
    stale = 0
    last_frame = -1
    prev_bits = 0
    intro = max(1, int(intro_frames))
    for _ in range(int(max_frames) * 3):
        pkt = k.latest_frame(timeout=1.0)
        if pkt.frame_id <= last_frame:
            continue
        last_frame = pkt.frame_id
        bits = int(policy.predict(pkt.ram, prev_bits)) & 0xFF
        if bits:
            start_frame = pkt.frame_id
            segs = [[bits, min(2, intro)]]
            if intro > 2:
                segs.append([0, intro - 2])
            try:
                done = k.plan(segs, expect_frame_id=pkt.frame_id,
                              pause_at_end=True,
                              timeout=max(2.0, intro / 30.0))
            except (KernelError, TimeoutError):
                stale += 1
                continue
            return {
                "start_frame": int(start_frame),
                "switch_frame": int(done["frame_id"]),
                "stale": int(stale),
            }
        status = send_bits(k, 0, pkt.frame_id, sync="plan", on_stale="drop")
        if status == SEND_STALE:
            stale += 1
            continue
        prev_bits = 0
        if pkt.frame_id >= int(max_frames):
            raise KernelError(
                f"boot: {max_frames} 帧内模型没有给出 Start"
            )
    raise KernelError("boot: 模型没有给出 Start")


def world_x(ram, profile) -> int:
    """玩家 world x = 屏幕 x + 合成滚动量；地址未配置时返回 0。"""
    if profile.player_x_addr < 0:
        return 0
    wx = int(ram[profile.player_x_addr])
    if profile.scroll_x_addr >= 0 and profile.scroll_page_addr >= 0:
        wx += int(ram[profile.scroll_x_addr]) + 256 * int(ram[profile.scroll_page_addr])
    return wx


def level_marker(ram, profile) -> int:
    """SMB 关卡号复合编码：($075F << 4) | ($0760 & 0x0F)。"""
    addr = profile.level_addr
    if addr < 0:
        return -1
    return ((int(ram[addr]) & 0xFF) << 4) | (int(ram[addr + 1]) & 0x0F)


SEND_OK = "ok"            # plan ack：bits 绑定在观察到的 frame_id 上原子执行
SEND_STALE = "stale"      # 帧已推进；未发送任何按键，调用方必须重新观察/推理
SEND_FALLBACK = "sent"    # 显式走了 send 兜底（不保证绑定观察帧，必须计入违约）


def send_bits(k: Any, bits: int, frame_id: int, *, sync: str = "plan",
              on_stale: str = "drop") -> str:
    """把一帧按键送到内核，返回 ``SEND_OK`` / ``SEND_STALE`` / ``SEND_FALLBACK``。

    ``sync="plan"`` 用 ``expect_frame_id`` 做硬锁步：帧不匹配时**不发送**
    观察时算出的动作（旧动作可能作用在完全不同的状态上）。调用方应重新
    ``latest_frame`` + 重新推理后重试。

    ``on_stale="send"`` 保留旧兜底语义（写 bits + ttl=1），只用于显式接受
    “动作可能晚一帧”的非严格模式；返回值是 ``SEND_FALLBACK``，调用方必须
    单独统计，不能当成正常执行。
    """
    bits = int(bits) & 0xFF
    if sync == "plan":
        try:
            k.plan([[bits, 1]], expect_frame_id=int(frame_id), timeout=0.5)
            return SEND_OK
        except (KernelError, TimeoutError):
            if on_stale == "send":
                k.send(bits, ttl=1, macro="local")
                return SEND_FALLBACK
            return SEND_STALE
    k.send(bits, ttl=1, macro="local")
    return SEND_FALLBACK
