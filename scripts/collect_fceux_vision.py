#!/usr/bin/env python3
"""Offline movie -> screen-before-action pairs from the deployment emulator.

This captures examples only. Its output and movie playback are not play results.
"""
import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from fca.fceux_screen import FceuxScreenEnv
from fca.fm2 import parse_fm2
from fca.vision import PREPROCESS_VERSION, to_gray
from fca.visual_session import thumbnail


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--movie", required=True)
    ap.add_argument("--rom", default="data/roms_reference/smb_world.nes")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--tail-frames", type=int, default=0,
                    help="zero-input frames after the last movie input, for ending screens")
    args = ap.parse_args()
    actions = parse_fm2(args.movie)
    actions.extend([0] * max(0, args.tail_frames))
    limit = min(len(actions), args.max_frames or len(actions))
    env = FceuxScreenEnv(args.rom, offline_movie=args.movie)
    frames, rgb, labels, ids = [], [], [], []
    snapshots = {}
    start = time.perf_counter()
    try:
        screen, _ = env.reset()
        while env.frame_id < limit:
            index = env.frame_id
            frames.append(to_gray(screen))
            rgb.append(thumbnail(screen))
            labels.append(actions[index])
            ids.append(index)
            if index % 100 == 0:
                snapshots[str(index)] = screen.copy()
            screen, *_ = env.step(0)  # Movie supplies inputs only during offline capture.
            if len(ids) % 3000 == 0:
                print(f"captured={len(ids)} frame={index} fps={len(ids)/(time.perf_counter()-start):.1f}", flush=True)
        snapshots["final"] = screen.copy()
    finally:
        env.close()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, F=np.asarray(frames), rgb=np.asarray(rgb), y=np.asarray(labels, np.uint8),
                        frame_ids=np.asarray(ids), preprocess=np.asarray(PREPROCESS_VERSION),
                        backend=np.asarray("fceux-2.6.5-oldppu"),
                        frame_semantics=np.asarray("screen before action; y=FM2[actual_frame_id]"),
                        offline_capture=np.asarray(True))
    np.savez_compressed(path.with_name(path.stem+"_screens.npz"), **snapshots)
    print(f"saved {path}: samples={len(ids)} seconds={time.perf_counter()-start:.2f}")


if __name__ == "__main__":
    main()
