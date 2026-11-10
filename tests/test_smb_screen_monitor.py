import numpy as np

from fca.smb_screen_monitor import SmbScreenMonitor


DIGITS = np.zeros((10, 8, 8), bool)
for number in range(10):
    DIGITS[number].flat[:number+1] = True
WORD = np.ones((8, 40), bool)


def image(world, level, *, intro=True, lives=3):
    out = np.zeros((240, 256, 3), np.uint8)
    def put(y, x, mask):
        out[y:y+mask.shape[0], x:x+mask.shape[1]] = mask[:, :, None] * 255
    put(24, 152, DIGITS[world])
    put(24, 168, DIGITS[level])
    if intro:
        put(80, 88, WORD)
        put(80, 136, DIGITS[world])
        put(80, 152, DIGITS[level])
        put(112, 144, DIGITS[lives])
    return out


def test_campaign_requires_every_introduction_in_order():
    monitor = SmbScreenMonitor(DIGITS, WORD, expected=["1-1", "1-2", "1-3"])
    monitor.observe(image(1, 1))
    monitor.observe(image(1, 1, intro=False))
    monitor.observe(image(1, 2))
    assert monitor.levels_cleared == ["1-1"]
    assert not monitor.can_complete
    monitor.observe(image(1, 3))
    assert monitor.can_complete


def test_skipped_level_is_an_error_even_if_ending_later_appears():
    monitor = SmbScreenMonitor(DIGITS, WORD, expected=["1-1", "1-2", "1-3"])
    monitor.observe(image(1, 1))
    monitor.observe(image(1, 1, intro=False))
    monitor.observe(image(1, 3))
    assert monitor.error == "unexpected_level:1-3:expected:1-2"
    assert not monitor.can_complete


def test_repeated_introduction_after_gameplay_latches_death():
    monitor = SmbScreenMonitor(DIGITS, WORD, expected=["1-1", "1-2"])
    monitor.observe(image(1, 1))
    monitor.observe(image(1, 1))  # One card displayed for many frames.
    assert not monitor.death
    monitor.observe(image(1, 1, intro=False))
    monitor.observe(image(1, 1, lives=2))
    assert monitor.death
    assert monitor.levels_seen == ["1-1"]
