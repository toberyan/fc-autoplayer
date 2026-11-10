"""Continuous screen-only play. No RAM, savestates, movie playback or mid-run reset.

The event templates are labelled screenshots, not emulator markers. Unknown screens
never count as completion. This small baseline makes visual session boundaries
testable separately from the action policy.
"""
from __future__ import annotations

from collections import deque
import time

import numpy as np

from fca.vision import PREPROCESS_VERSION, build_feature, to_gray


def thumbnail(screen):
    image = np.asarray(screen, dtype=np.uint8)
    if image.shape != (240, 256, 3):
        raise ValueError(f"expected RGB 240x256, got {image.shape}")
    return image.reshape(60, 4, 64, 4, 3).mean(axis=(1, 3)).astype(np.uint8)


class VisualEvents:
    def __init__(self, templates: dict, threshold: float = 0.5, regions=None,
                 scope="unspecified"):
        if not templates:
            raise ValueError("labelled event screenshots are required")
        self.labels = list(templates)
        self.images = np.stack([thumbnail(templates[k]) for k in self.labels])
        self.threshold = float(threshold)
        self.scope = str(scope)
        self.regions = [tuple((regions or {}).get(k, (0, 240, 0, 256)))
                        for k in self.labels]
        for y0, y1, x0, x1 in self.regions:
            if not (0 <= y0 < y1 <= 240 and 0 <= x0 < x1 <= 256
                    and all(v % 4 == 0 for v in (y0, y1, x0, x1))):
                raise ValueError("event region must have valid four-pixel boundaries")
        for i, label in enumerate(self.labels):
            y0, y1, x0, x1 = self.regions[i]
            crop = np.s_[y0 // 4:y1 // 4, x0 // 4:x1 // 4]
            for j in range(i):
                if (self.regions[i] == self.regions[j]
                        and np.array_equal(self.images[i][crop], self.images[j][crop])):
                    raise ValueError(f"conflicting event screenshots: {label}/{self.labels[j]}")

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(dict(zip(data["labels"].tolist(), data["screens"])),
                       float(data["threshold"]) if "threshold" in data else 0.5,
                       dict(zip(data["labels"].tolist(), data["regions"]))
                       if "regions" in data else None,
                       str(data["scope"]) if "scope" in data else "unspecified")

    def classify(self, screen):
        return self.classify_thumbnail(thumbnail(screen))

    def classify_thumbnail(self, small_image):
        actual = np.asarray(small_image, dtype=np.int16)
        if actual.shape != (60, 64, 3):
            raise ValueError("expected RGB 60x64 thumbnail")
        distances = []
        for reference, (y0, y1, x0, x1) in zip(self.images, self.regions):
            crop = np.s_[y0 // 4:y1 // 4, x0 // 4:x1 // 4]
            distances.append(float(np.abs(reference[crop].astype(np.int16)
                                          - actual[crop]).mean()))
        index = int(np.argmin(distances))
        return self.labels[index] if distances[index] <= self.threshold else "unknown"


class VisualController:
    def __init__(self, policy, events: VisualEvents):
        if not policy.visual:
            raise ValueError("screen-only session rejects RAM policies")
        self.policy = policy
        self.events = events
        self.frames = deque(maxlen=policy.stack)
        self.previous_action = 0
        self.started = False
        self.start_pressed = False
        self.outcome = "running"
        self.last_event = "unknown"

    def act(self, screen):
        if self.outcome != "running":
            return 0
        event = self.events.classify(screen)
        self.last_event = event
        if event in ("complete", "death") and self.started:
            self.outcome = event
            return 0
        if event == "title":
            if not self.start_pressed:
                self.start_pressed = True
                return 8
            return 0
        if event == "play":
            self.started = True
        if not self.started:
            return 0
        self.frames.append(to_gray(screen, self.policy.frame_hw))
        features = build_feature(self.frames, self.previous_action, self.policy.classes,
                                 self.policy.stack,
                                 with_action=self.policy.uses_action_history)
        return int(self.policy.predict(features)) & 0xFF

    def acknowledge(self, bits):
        self.previous_action = int(bits) & 0xFF


def run_session(env, controller, *, max_frames=6000, realtime=True, progress=None):
    """One reset at session creation; thereafter only pixels and step(bits).

    The game is never paused to accommodate inference. Record missed wall-clock
    deadlines, rather than silently slowing the emulator and claiming real time.
    """
    if getattr(env, "offline_capture", False):
        raise ValueError("formal screen sessions reject movie playback sources")
    if max_frames < 1:
        raise ValueError("max_frames must be positive")
    screen, _ = env.reset()
    samples, actions, times, events, timings, rgb, work = [], [], [], [], [], [], []
    start = time.perf_counter()
    deadline = start
    missed = 0
    period = 1.0 / 60.0
    for frame in range(int(max_frames)):
        t0 = time.perf_counter()
        bits = controller.act(screen)
        timings.append((time.perf_counter() - t0) * 1000)
        if controller.outcome != "running":
            break
        if hasattr(controller, "current_gray"):
            samples.append(controller.current_gray)
            rgb.append(controller.current_thumbnail)
        else:
            samples.append(to_gray(screen, controller.policy.frame_hw))
            rgb.append(thumbnail(screen))
        actions.append(bits)
        events.append(controller.last_event)
        times.append(t0 - start)
        screen, _, terminated, truncated, _ = env.step(bits)
        controller.acknowledge(bits)
        work.append((time.perf_counter() - t0) * 1000)
        if realtime:
            deadline += period
            remaining = deadline - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            elif remaining < -0.001:
                missed += 1
        if progress and (frame + 1) % 300 == 0:
            progress(frame + 1, controller.last_event)
        if terminated or truncated:
            controller.outcome = "environment_ended_unclassified"
            break
    else:
        controller.outcome = "frame_budget"
    seconds = time.perf_counter() - start
    report = {
        "outcome": controller.outcome, "frames": len(actions),
        "seconds": round(seconds, 3),
        "fps": round(len(actions) / max(seconds, 1e-9), 3),
        "policy_p99_ms": round(float(np.percentile(timings, 99)), 3),
        "work_p99_ms": round(float(np.percentile(work, 99)), 3) if work else 0.0,
        "frame_interval_p99_ms": round(float(np.percentile(np.diff(times)*1000, 99)), 3)
        if len(times) > 1 else 0.0,
        "missed_deadlines": missed, "realtime": bool(realtime),
        "ram_reads": 0, "restores": 0, "resets": 1,
        "started_from_title": controller.start_pressed,
        "gameplay_seen": controller.started,
        "clear": controller.outcome == "complete",
        "goal_scope": controller.events.scope,
    }
    # Soft real time: 60 Hz on average and p99 processing (including screenshot
    # transport) within one frame. Keep every missed deadline visible as well.
    report["realtime_compliant"] = bool(
        realtime and abs(report["fps"] - 60.0) <= 0.5
        and report["work_p99_ms"] <= 1000/60)
    report["strict_deadline_compliant"] = bool(realtime and missed == 0)
    recording = {"F": np.asarray(samples, dtype=np.uint8),
                 "rgb": np.asarray(rgb, dtype=np.uint8),
                 "y": np.asarray(actions, dtype=np.uint8),
                 "timestamps": np.asarray(times, dtype=np.float64),
                 "work_ms": np.asarray(work, dtype=np.float64),
                 "events": np.asarray(events),
                 "final_screen": np.asarray(screen, dtype=np.uint8).copy(),
                 "preprocess": np.asarray(PREPROCESS_VERSION),
                 "traj_id": np.asarray("continuous-screen-session")}
    return report, recording
