#!/usr/bin/env python3
"""生成 32 关 campaign manifest（模型缺失时 campaign 会明确报错，不会伪装成功）。

    PYTHONPATH=src .venv/bin/python scripts/gen_campaign.py \\
        --game supermario --out configs/campaigns/supermario_32.json \\
        --model-pattern 'models/smb/{id}.npz'

输出每关的 ``id/model/target_level/start_marker/start_x/start_y``。起点坐标
默认 40/176（SMB 各关标准起点）；若某关不同，需在后续标定后手工覆盖。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.games.smb import smb_levels  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario", choices=("supermario",))
    ap.add_argument("--out", default="configs/campaigns/supermario_32.json")
    ap.add_argument("--model-pattern", default="models/smb/{id}.npz")
    ap.add_argument("--start-x", type=int, default=40)
    ap.add_argument("--start-y", type=int, default=176)
    args = ap.parse_args(argv)
    levels = []
    for lv in smb_levels():
        levels.append({
            "id": lv.id,
            "model": args.model_pattern.format(id=lv.id),
            "target_level": lv.target_marker,
            "start_marker": lv.start_marker,
            "start_x": int(args.start_x),
            "start_y": int(args.start_y),
        })
    out = {
        "game": args.game,
        "levels": levels,
        "note": "32 关规范序列；模型/路线缺失时 campaign 会失败，不能当通关证据",
    }
    p = Path(args.out).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                 encoding="utf-8")
    print(f"wrote {p} levels={len(levels)} "
          f"first={levels[0]['id']}@{levels[0]['start_marker']} "
          f"last={levels[-1]['id']}@{levels[-1]['start_marker']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
