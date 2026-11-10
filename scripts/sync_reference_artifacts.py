#!/usr/bin/env python3
"""把 `data/routes/reference_chain.json` 同步成配置与 campaign manifest。

单一事实源是 chain（由 ``scripts/tas_chain.py`` 逐关写出）：每关的
``start_marker/start_x/start_y``、``target_marker``、segments 都来自真实回放。
本脚本只做派生，不改 chain：

1. ``configs/games_reference.toml`` 的 ``[[supermario_reference.levels]]`` 段：
   第一个该表头之前的内容原样保留，之后整段重写；
2. ``configs/campaigns/reference_32.json``：只列已有模型文件的关卡
   （``--all-levels`` 可列全部，缺模型时 campaign 会显式失败）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from tas_chain import LEVELS  # noqa: E402  (scripts/ 同目录)

LEVELS_HEADER = "[[supermario_reference.levels]]"

ACTIONS = ('["0x00", "0x01", "0x02", "0x03", "0x80", "0x82", "0x81", "0x83", '
           '"0x40", "0x42", "0x41", "0x43", "0x20", "0xA0", "0x60"]')


def _blocks(chain: dict, prev_route: dict[str, str]) -> str:
    out: list[str] = []
    for idx, lv in enumerate(LEVELS):
        info = chain.get("levels", {}).get(lv["id"])
        if not info:
            continue
        lines = [
            LEVELS_HEADER,
            f'id = "{lv["id"]}"',
            f'level = "{lv["id"]}"',
            'death_mode = "lives"',
            'goal = "flag right"',
            "level_addr = 0x075F",
            f"expected_level = {int(info['play_marker'])}",
            f"target_level = {int(info['target_marker'])}",
            f"start_marker = {int(info['start_marker'])}",
            f"start_x = {int(info['start_x'])}",
            f"start_y = {int(info['start_y'])}",
        ]
        if idx > 0:
            lines.append(f'prefix = "{prev_route[lv["id"]]}"')
        lines.append(f"actions = {ACTIONS}")
        out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="sync_reference_artifacts.py")
    ap.add_argument("--chain", default="data/routes/reference_chain.json")
    ap.add_argument("--config", default="configs/games_reference.toml")
    ap.add_argument("--campaign", default="configs/campaigns/reference_32.json")
    ap.add_argument("--model-pattern", default="models/reference_{id}_normal.npz")
    ap.add_argument("--all-levels", action="store_true")
    args = ap.parse_args(argv)

    chain = json.loads(Path(args.chain).read_text(encoding="utf-8"))
    done = [lv for lv in LEVELS if chain.get("levels", {}).get(lv["id"], {}).get("clear")]
    if not done:
        print("sync: chain 里没有已清关的关卡", file=sys.stderr)
        return 2

    done_ids = {d["id"] for d in done}
    prev_route: dict[str, str] = {}
    last = None
    for lv in LEVELS:
        prev_route[lv["id"]] = (f"data/routes/reference_{last}.json"
                                if last is not None else "")
        if lv["id"] in done_ids:
            last = lv["id"]

    cfg_path = Path(args.config)
    text = cfg_path.read_text(encoding="utf-8")
    cut = text.find(LEVELS_HEADER)
    header = text[:cut].rstrip() + "\n\n" if cut >= 0 else text.rstrip() + "\n\n"
    cfg_path.write_text(header + _blocks(chain, prev_route), encoding="utf-8")
    print(f"sync: {cfg_path} levels={len(done)}/{len(LEVELS)}")

    levels = []
    for lv in done:
        info = chain["levels"][lv["id"]]
        model = args.model_pattern.format(id=lv["id"])
        if not args.all_levels and not Path(model).is_file():
            continue
        levels.append({
            "id": lv["id"],
            "model": model,
            "target_level": int(info["target_marker"]),
            "start_marker": int(info["start_marker"]),
            "start_x": int(info["start_x"]),
            "start_y": int(info["start_y"]),
        })
    manifest = {
        "game": chain.get("game", "supermario_reference"),
        "levels": levels,
    }
    out = Path(args.campaign)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"sync: {out} levels={len(levels)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
