"""用 OAM/RAM 自动标注 SMB 帧，产出 YOLO 数据集。

标签只有两类：
  0 player       —— 来自 SMB RAM $03AD/$03B8，16×32
  1 enemy_walker —— 来自 OAM 聚类，排除玩家、HUD、过大的合并簇

坑/道具/飞行敌人还没标：坑来自背景，OAM 标不了；这些留给 tile/分割通道。
这不是“完整 6 类”，但足够训练第一版 player/enemy 检测器，验证数据闭环。

用法：
    PYTHONPATH=src .venv/bin/python scripts/collect_smb_dataset.py --frames 900
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from fca.config import load_profile
from fca.decide.rules import RuleController
from fca.kernel.client import KernelClient, run_boot
from fca.perceive.labels import CLASS_NAMES, labels_for_frame
from fca.perceive.oam import OamPerception

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--frames", type=int, default=900, help="快环帧数（30 Hz）")
    ap.add_argument("--every", type=int, default=2, help="每 N 帧存一张")
    ap.add_argument("--out", default=str(ROOT / "data/yolo11"))
    args = ap.parse_args(argv)

    profile = load_profile(args.game)
    out = Path(args.out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    controller = RuleController(
        use_wall_jump=profile.wall_jump, advance_bits=profile.advance_bits or None
    )
    scroll = (
        (profile.scroll_x_addr, profile.scroll_page_addr)
        if profile.scroll_x_addr >= 0 and profile.scroll_page_addr >= 0 else None
    )
    percep = OamPerception(
        ground_y=profile.ground_y,
        player_start=profile.player_start,
        player_min_height=profile.player_min_height,
        player_ram_addr=(profile.player_x_addr, profile.player_y_addr),
        player_size=(profile.player_w, profile.player_h),
        scroll_addr=scroll,
    )

    saved = 0
    t0 = time.perf_counter()
    with KernelClient(profile.rom, realtime=True, max_frames=0) as k:
        run_boot(k, profile)
        next_tick = time.perf_counter()
        for i in range(args.frames):
            pkt = k.latest_frame(timeout=0.5)
            pf = percep.update(pkt.ram, pkt.screen, pkt.frame_id)
            decision = controller.step(pf)
            k.send(decision.command.bits, ttl=decision.command.ttl, macro=decision.reason)

            if i % args.every == 0:
                lines = labels_for_frame(
                    pkt.ram, pkt.screen, profile, scroll_x=pf.scroll_x
                )
                split = "val" if saved % 5 == 0 else "train"
                stem = f"smb_{saved:06d}"
                cv2.imwrite(
                    str(out / "images" / split / f"{stem}.jpg"),
                    cv2.cvtColor(pkt.screen, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 95],
                )
                (out / "labels" / split / f"{stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
                )
                saved += 1

            next_tick += 1 / 30
            now = time.perf_counter()
            if next_tick > now:
                time.sleep(next_tick - now)
            else:
                next_tick = now

    yaml = out / "dataset.yaml"
    names = "\n".join(f"  {i}: {name}" for i, name in CLASS_NAMES.items())
    yaml.write_text(
        f"path: {out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"names:\n{names}\n",
        encoding="utf-8",
    )
    print(f"saved={saved} elapsed={time.perf_counter() - t0:.1f}s dataset={yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
