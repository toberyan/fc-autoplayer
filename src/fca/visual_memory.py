"""Image-conditioned demonstration retrieval, with temporal continuity.

This baseline stores labelled visual examples, rather than fitting a classifier.
Every action still requires a matching current image. The previous match resolves
identical frames (e.g. an introduction card); it is not an emulator frame counter.
Unknown images release all buttons. This is a narrow demonstration follower, not
a general solution for recovering from unseen states.
"""
from __future__ import annotations

import numpy as np
from types import SimpleNamespace

from fca.vision import to_gray
from fca.visual_session import thumbnail


class VisualMemory:
    def __init__(self, frames, actions, *, threshold=2.0, window=32):
        self.frames = np.asarray(frames, dtype=np.uint8)
        self.actions = np.asarray(actions, dtype=np.uint8)
        if (self.frames.ndim != 3 or len(self.frames) != len(self.actions)
                or not len(self.frames)):
            raise ValueError("aligned nonempty F/y visual examples are required")
        self.threshold = float(threshold)
        self.window = int(window)
        self.index = -1
        self.matched = False
        self.distance = float("inf")
        self.path = None

    @classmethod
    def load(cls, path, **kwargs):
        with np.load(path, allow_pickle=False) as data:
            model = cls(data["F"], data["y"], **kwargs)
        model.path = str(path)
        return model

    def predict_frame(self, frame):
        actual = np.asarray(frame, dtype=np.int16)
        if actual.shape != self.frames.shape[1:]:
            raise ValueError("visual frame dimensions differ from the demonstration")
        expected = min(self.index + 1, len(self.frames) - 1)
        lo = max(0, expected - self.window)
        hi = min(len(self.frames), expected + self.window + 1)
        distances = np.abs(self.frames[lo:hi].astype(np.int16) - actual).mean(axis=(1, 2))
        minimum = float(distances.min())
        candidates = np.flatnonzero(distances <= minimum + 1e-8) + lo
        selected = int(candidates[np.argmin(np.abs(candidates - expected))])
        self.distance = minimum
        self.matched = minimum <= self.threshold
        if not self.matched:
            return 0
        self.index = selected
        return int(self.actions[selected])


class VisualMemoryController:
    """Run a visual memory from power-on, including visually matched startup."""
    def __init__(self, memory, events, *, unknown_limit=120, monitor=None):
        self.memory = memory
        self.policy = SimpleNamespace(frame_hw=memory.frames.shape[1:])
        self.events = events
        self.outcome = "running"
        self.last_event = "unknown"
        self.started = False
        self.start_pressed = False
        self.unknown_frames = 0
        self.unknown_limit = int(unknown_limit)
        self.trace = []
        self.monitor = monitor

    def act(self, screen):
        self.current_gray = to_gray(screen, self.policy.frame_hw)
        self.current_thumbnail = thumbnail(screen)
        self.last_event = self.events.classify_thumbnail(self.current_thumbnail)
        if self.outcome != "running":
            return 0
        if self.monitor is not None:
            self.monitor.observe(screen)
            if self.monitor.death or self.monitor.error:
                self.outcome = "death" if self.monitor.death else self.monitor.error
                return 0
        if self.last_event == "play":
            self.started = True
        if self.started and self.last_event in ("complete", "death"):
            self.outcome = ("unexpected_completion" if self.last_event == "complete"
                            and self.monitor is not None and not self.monitor.can_complete
                            else self.last_event)
            if self.outcome == "complete" and self.monitor is not None:
                self.monitor.levels_cleared.append(self.monitor.levels_seen[-1])
            return 0
        action = self.memory.predict_frame(self.current_gray)
        self.trace.append((self.memory.index, self.memory.distance, self.memory.matched))
        self.unknown_frames = 0 if self.memory.matched else self.unknown_frames + 1
        if self.unknown_frames >= self.unknown_limit:
            self.outcome = "unrecognised_screen"
        self.start_pressed |= bool(action & 8)
        return action

    def acknowledge(self, bits):
        pass
