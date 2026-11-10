#!/usr/bin/env python3
"""Strict screen-only attempt from the title, without savestates or RAM reads."""
from pathlib import Path
import argparse
import json
import os
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from fca.config import load_profile
from fca.decide.local_model import LocalPolicy
from fca.visual_session import VisualController, VisualEvents, run_session
from fca.visual_memory import VisualMemory, VisualMemoryController


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game", default="supermario_reference")
    ap.add_argument("--model", required=True)
    ap.add_argument("--policy", choices=("network", "memory"), default="network")
    ap.add_argument("--backend", choices=("nes-py", "fceux"), default="nes-py")
    ap.add_argument("--show", action="store_true", help="open the FCEUX game window")
    ap.add_argument("--match-threshold", type=float, default=2.0)
    ap.add_argument("--smb-font", help="visible HUD/introduction glyphs; require all 32 levels")
    ap.add_argument("--events", required=True, help="labelled screenshot templates npz")
    ap.add_argument("--max-frames", type=int, default=6000)
    ap.add_argument("--no-realtime", action="store_true", help="development evaluation only")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.smb_font and args.policy != "memory":
        ap.error("--smb-font currently requires --policy memory")
    if args.show and args.backend != "fceux":
        ap.error("--show requires --backend fceux")
    profile = load_profile(args.game)
    events = VisualEvents.load(args.events)
    if args.policy == "memory":
        policy = VisualMemory.load(args.model, threshold=args.match_threshold)
        from fca.smb_screen_monitor import SmbScreenMonitor
        monitor = SmbScreenMonitor.load(args.smb_font) if args.smb_font else None
        controller = VisualMemoryController(policy, events, monitor=monitor)
    else:
        policy = LocalPolicy(args.model)
        controller = VisualController(policy, events)
    if args.backend == "fceux":
        from fca.fceux_screen import FceuxScreenEnv
        env = FceuxScreenEnv(os.path.expanduser(profile.rom), visible=args.show)
    else:
        from nes_py.nes_env import NESEnv
        env = NESEnv(os.path.expanduser(profile.rom), render_mode="rgb_array")
    print(f"{'Windowed' if args.show else 'Headless'} play: "
          f"{'unpaced development mode' if args.no_realtime else '60 FPS'}; "
          f"results: {args.out}; Ctrl+C to stop", file=sys.stderr, flush=True)
    try:
        report, recording = run_session(
            env, controller, max_frames=args.max_frames,
            realtime=not args.no_realtime,
            progress=lambda n, event: print(f"screen frame={n} event={event} "
                                           f"level={controller.monitor.current if getattr(controller, 'monitor', None) else '?'}",
                                           file=sys.stderr, flush=True))
    finally:
        env.close()
    if args.policy == "memory":
        recording["matches"] = np.asarray(controller.trace)
        report["last_visual_match"] = int(policy.index)
        report["visual_distance_max"] = float(np.max(recording["matches"][:, 1]))
        report["unknown_frames_total"] = int(np.sum(recording["matches"][:, 2] == 0))
        if monitor is not None:
            report.update(levels_seen=monitor.levels_seen, levels_cleared=monitor.levels_cleared,
                          introductions=monitor.introductions, visual_death=monitor.death,
                          visual_level_error=monitor.error)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), **recording)
    from fca.route import rom_md5
    report.update(model=args.model, game=args.game, events_file=args.events,
                  rom_payload_md5=rom_md5(profile.rom),
                  policy=args.policy, backend=args.backend, movie_loaded=False,
                  visible=args.show)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if report["clear"] and report["realtime_compliant"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Stopped; game window closed.", file=sys.stderr)
        raise SystemExit(130)
    except (EOFError, BrokenPipeError) as exc:
        print(f"Game connection closed: {exc}", file=sys.stderr)
        raise SystemExit(1)
