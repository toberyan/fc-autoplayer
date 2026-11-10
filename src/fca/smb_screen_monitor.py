"""Read SMB world/level and introduction cards from visible 8x8 font glyphs."""
from __future__ import annotations

import numpy as np


class SmbScreenMonitor:
    def __init__(self, digits, world_word, *, expected=None):
        self.digits = np.asarray(digits, bool)
        self.world_word = np.asarray(world_word, bool)
        if self.digits.shape != (10, 8, 8) or self.world_word.shape != (8, 40):
            raise ValueError("labelled 8x8 digit and WORLD glyphs are required")
        if len(np.unique(self.digits.reshape(10, -1), axis=0)) != 10:
            raise ValueError("digit templates must be distinct")
        self.expected = expected or [f"{w}-{s}" for w in range(1, 9) for s in range(1, 5)]
        self.levels_seen = []
        self.levels_cleared = []
        self.introductions = []
        self.current = "unknown"
        self.last_intro = None
        self.gameplay_after_intro = False
        self.intro_active = False
        self.death = False
        self.error = ""

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(data["digits"], data["world_word"])

    def _digit(self, mask):
        matches = np.flatnonzero(np.all(self.digits == mask, axis=(1, 2)))
        return int(matches[0]) if len(matches) == 1 else None

    def observe(self, screen):
        image = np.asarray(screen)
        hud = np.all(image[24:32, 152:176, :3] >= 220, axis=2)
        world = self._digit(hud[:, :8])
        stage = self._digit(hud[:, 16:24])
        if world not in range(1, 9) or stage not in range(1, 5):
            return
        level = f"{world}-{stage}"
        self.current = level
        card = np.all(image[80:88, 88:160, :3] >= 220, axis=2)
        intro = (np.array_equal(card[:, :40], self.world_word)
                 and self._digit(card[:, 48:56]) == world
                 and self._digit(card[:, 64:72]) == stage)
        if not intro:
            self.intro_active = False
            if self.last_intro == level:
                self.gameplay_after_intro = True
            return
        if self.intro_active and self.last_intro == level:
            return
        self.intro_active = True
        if self.last_intro == level and self.gameplay_after_intro:
            self.death = True
            return
        if self.last_intro == level:
            return
        index = len(self.levels_seen)
        expected = self.expected[index] if index < len(self.expected) else "ending"
        if level != expected:
            self.error = f"unexpected_level:{level}:expected:{expected}"
            return
        if self.levels_seen:
            self.levels_cleared.append(self.levels_seen[-1])
        self.levels_seen.append(level)
        self.last_intro = level
        self.gameplay_after_intro = False
        self.introductions.append({"level": level,
                                   "lives_visible": self._digit(np.all(
                                       image[112:120, 144:152, :3] >= 220, axis=2))})

    @property
    def can_complete(self):
        return self.levels_seen == self.expected and not self.error and not self.death
