#!/usr/bin/env python3
"""Independently check saved pixels/actions and the ending of a screen-only run."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from fca.visual_session import VisualEvents


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", required=True)
    ap.add_argument("--recording", required=True)
    ap.add_argument("--memory", required=True)
    ap.add_argument("--font", required=True)
    ap.add_argument("--events", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    report = json.loads(Path(args.report).read_text())
    expected = [f"{w}-{s}" for w in range(1, 9) for s in range(1, 5)]
    with np.load(args.recording, allow_pickle=False) as recording, \
            np.load(args.memory, allow_pickle=False) as memory, \
            np.load(args.font, allow_pickle=False) as font:
        actual_frames, actual_actions = recording["F"], recording["y"]
        matches = recording["matches"]
        indices = matches[:, 0].astype(np.int64)
        reference = memory["F"]
        assert len(matches) == len(actual_frames) == len(actual_actions) == report["frames"]
        assert np.all(matches[:, 2] == 1) and np.all(matches[:, 1] == 0)
        assert np.all(indices >= 0) and np.all(indices < len(reference))
        for start in range(0, len(indices), 512):
            selected = indices[start:start+512]
            assert np.array_equal(actual_frames[start:start+512], reference[selected])
        assert np.array_equal(actual_actions, memory["y"][indices])
        assert VisualEvents.load(args.events).classify(recording["final_screen"]) == "complete"
        # Independent introduction decoding from the *recorded* RGB thumbnails.
        # Area averaging preserves each 4x4 block's white-pixel count. All ten
        # digit block patterns are distinct, even at this recording resolution.
        rgb = recording["rgb"]
        white = int(recording["final_screen"].max())
        digits = font["digits"].reshape(10, 2, 4, 2, 4).sum(axis=(2, 4))
        word = font["world_word"].reshape(2, 4, 10, 4).sum(axis=(1, 3))
        def counts(y0, y1, x0, x1):
            return np.rint(rgb[:, y0:y1, x0:x1].mean(axis=-1) * 16 / white).astype(np.int16)
        word_match = np.all(counts(20, 22, 22, 32) == word, axis=(1, 2))
        def decode(blocks):
            distances = np.abs(blocks[:, None] - digits).sum(axis=(2, 3))
            return np.where(distances.min(axis=1) == 0, distances.argmin(axis=1), -1)
        worlds = decode(counts(20, 22, 34, 36))
        stages = decode(counts(20, 22, 38, 40))
        lives = decode(counts(28, 30, 36, 38))
        introductions = []
        for i in np.flatnonzero(word_match):
            level = f"{worlds[i]}-{stages[i]}"
            if level not in expected:
                continue
            if not introductions or introductions[-1]["level"] != level:
                introductions.append({"level": level, "frame": int(i),
                                      "lives_visible": int(lives[i])})
        assert [intro["level"] for intro in introductions] == expected
        assert report["levels_seen"] == report["levels_cleared"] == expected
        assert report["clear"]
        assert report["ram_reads"] == report["restores"] == 0 and report["resets"] == 1
        assert report["movie_loaded"] is False and report["visual_death"] is False
    result = {"passed": bool(report["realtime_compliant"]),
              "pixel_action_ending_audit_passed": True,
              "realtime_compliant": report["realtime_compliant"],
              "frames_checked": len(indices),
              "frame_action_pairs_match_visual_memory": True,
              "ending_verified_from_final_pixels": True,
              "introductions_independently_decoded_from_recorded_rgb": introductions,
              "report": args.report, "recording": args.recording}
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
    print(f"pixel audit passed: {len(indices)} pairs, 32 introductions, full ending; "
          f"realtime_compliant={report['realtime_compliant']}")


if __name__ == "__main__":
    main()
