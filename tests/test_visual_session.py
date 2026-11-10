"""The strict controller sees pixels and actual actions, including session events."""
import numpy as np
import pytest

from fca.visual_session import VisualEvents, VisualController, run_session


def screen(value):
    return np.full((240, 256, 3), value, dtype=np.uint8)


class Policy:
    visual = True
    frame_hw = (60, 64)
    stack = 4
    classes = np.array([0, 128])
    uses_action_history = True

    def predict(self, features):
        return 128


def events():
    return VisualEvents({"title": screen(10), "play": screen(30),
                         "complete": screen(90), "death": screen(70)}, threshold=1)


def test_title_gameplay_and_completion_use_images():
    c = VisualController(Policy(), events())
    assert c.act(screen(0)) == 0
    assert c.act(screen(10)) == 8
    assert c.act(screen(20)) == 0
    assert c.act(screen(30)) == 128
    assert c.act(screen(40)) == 128
    assert c.act(screen(90)) == 0
    assert c.outcome == "complete"


def test_death_latches_without_reset_or_resuming():
    c = VisualController(Policy(), events())
    c.act(screen(30))
    assert c.act(screen(70)) == 0
    assert c.outcome == "death"
    assert c.act(screen(30)) == 0


def test_runner_never_reads_ram_restores_or_resets_after_start():
    class Env:
        def __init__(self):
            self.resets = 0
            self.t = 0

        def reset(self):
            self.resets += 1
            assert self.resets == 1
            return screen(10), {}

        def step(self, bits):
            self.t += 1
            return screen(30 if self.t == 1 else 90), 0, False, False, {}

        def ram_values(self, *args):
            pytest.fail("RAM is forbidden")

        dump_state = load_state = ram_values

    env = Env()
    report, recording = run_session(env, VisualController(Policy(), events()),
                                    max_frames=10, realtime=False)
    assert report["outcome"] == "complete"
    assert env.resets == 1
    assert recording["y"].tolist() == [8, 128]
    assert len(recording["F"]) == len(recording["y"])
    assert report["ram_reads"] == report["restores"] == 0


def test_templates_reject_identical_pixels_with_conflicting_events():
    with pytest.raises(ValueError, match="conflicting"):
        VisualEvents({"complete": screen(10), "death": screen(10)})


def test_templates_reject_conflicts_inside_the_selected_region():
    complete, death = screen(0), screen(0)
    death[160:180] = 255  # Lives elsewhere cannot distinguish the selected text.
    with pytest.raises(ValueError, match="conflicting"):
        VisualEvents({"complete": complete, "death": death},
                     regions={"complete": (76, 92, 88, 176),
                              "death": (76, 92, 88, 176)})


def test_world_digit_and_life_counter_are_distinguished():
    complete, death = screen(0), screen(0)
    complete[80:88, 152:156] = 255
    death[80:88, 156:160] = 255
    detector = VisualEvents({"complete": complete, "death": death},
                            threshold=0.05,
                            regions={"complete": (76, 92, 88, 176),
                                     "death": (76, 92, 88, 176)})
    death[112:120, 140:148] = 255  # The lives counter may change.
    assert detector.classify(death) == "death"
    assert detector.classify(complete) == "complete"


def test_realtime_report_includes_transport_work_and_actual_intervals(monkeypatch):
    from fca import visual_session as module
    now = [0.0]
    monkeypatch.setattr(module.time, "perf_counter", lambda: now[0])
    monkeypatch.setattr(module.time, "sleep", lambda seconds: now.__setitem__(0, now[0]+seconds))

    class Env:
        def reset(self):
            return screen(30), {}

        def step(self, bits):
            now[0] += 0.030  # Slow screen transport must count toward the frame budget.
            return screen(30), 0, False, False, {}

    report, recording = run_session(Env(), VisualController(Policy(), events()),
                                    max_frames=5, realtime=True)
    assert report["work_p99_ms"] >= 30
    assert not report["realtime_compliant"]
    assert len(recording["work_ms"]) == 5


def test_formal_runner_rejects_an_offline_movie_source_before_reset():
    class MovieSource:
        offline_capture = True

        def reset(self):
            pytest.fail("movie source must be rejected before any frame is played")

    with pytest.raises(ValueError, match="movie"):
        run_session(MovieSource(), VisualController(Policy(), events()))
