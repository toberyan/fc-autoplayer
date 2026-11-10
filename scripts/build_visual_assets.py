#!/usr/bin/env python3
"""Build labelled SMB HUD glyphs and the full ending detector from captured images.

The labels below refer to visible text in the HappyLee/Mars608 warpless capture.
Emulator frame IDs are used only to locate offline annotation examples. Runtime
controllers receive neither movie frame IDs nor RAM.
"""
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from fca.smb_screen_monitor import SmbScreenMonitor
from fca.visual_session import VisualEvents


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--screens", required=True)
    ap.add_argument("--out-dir", default="data/local_policy")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(args.screens, allow_pickle=False) as images:
        def glyph(key, x):
            return np.all(images[str(key)][24:32, x:x+8] >= 220, axis=2)
        # 0: score; 1..4: world label; 5/8: coins; 6/7/9: timer.
        labelled = [(200, 24), (100, 152), (2000, 168), (4500, 168),
                    (6300, 168), (1900, 112), (8200, 224), ("final", 224),
                    (7500, 112), (8200, 216)]
        digits = np.stack([glyph(key, x) for key, x in labelled])
        word = np.all(images["100"][80:88, 88:128] >= 220, axis=2)
        monitor = SmbScreenMonitor(digits, word)
        for key in images.files:
            monitor.observe(images[key])
        if not monitor.can_complete:
            raise ValueError(f"annotation audit failed: {monitor.levels_seen}/{monitor.error}")
        events = VisualEvents({"play": images["200"], "complete": images["final"]},
                              threshold=0.05,
                              regions={"play": (192, 224, 24, 56),
                                       "complete": (76, 176, 16, 240)})
        if (events.classify(images["final"]) != "complete"
                or events.classify(images["7800"]) == "complete"
                or events.classify(images["67100"]) == "complete"):
            raise ValueError("ending detector confused the ending with a castle scene")
        np.savez_compressed(out/"reference_smb_screen_font.npz", digits=digits,
                            world_word=word)
        np.savez_compressed(out/"reference_fceux_32_events.npz",
                            labels=np.asarray(events.labels),
                            screens=np.stack([images["200"], images["final"]]),
                            regions=np.asarray(events.regions), threshold=np.asarray(0.05),
                            scope=np.asarray("all 32 levels; requires YOUR QUEST IS OVER and full ending text"))
    print(f"saved visual assets in {out}; audited {len(monitor.levels_seen)} ordered introductions")


if __name__ == "__main__":
    main()
