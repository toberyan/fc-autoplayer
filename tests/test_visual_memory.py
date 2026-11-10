import numpy as np
from types import SimpleNamespace

from fca.visual_memory import VisualMemory, VisualMemoryController
from fca.visual_session import VisualEvents, run_session


def memory():
    frames = np.stack([np.full((60, 64), v, np.uint8) for v in (0, 20, 40)])
    return VisualMemory(frames, np.array([0, 128, 131]), threshold=2)


def test_action_follows_observed_image_instead_of_elapsed_calls():
    m = memory()
    assert m.predict_frame(np.full((60, 64), 40, np.uint8)) == 131
    assert m.predict_frame(np.full((60, 64), 20, np.uint8)) == 128


def test_unrecognised_image_releases_buttons_and_does_not_advance():
    m = memory()
    m.predict_frame(np.full((60, 64), 20, np.uint8))
    index = m.index
    assert m.predict_frame(np.full((60, 64), 255, np.uint8)) == 0
    assert m.index == index
    assert not m.matched


def test_ties_prefer_continuity_but_mismatching_pixels_cannot_be_skipped():
    frames = np.zeros((4, 60, 64), np.uint8)
    frames[3] = 100
    m = VisualMemory(frames, np.array([0, 0, 128, 131]), threshold=1)
    assert [m.predict_frame(frames[0]) for _ in range(3)] == [0, 0, 128]
    assert m.predict_frame(frames[0]) != 131


def test_memory_controller_reuses_preprocessing_for_recording():
    frame = np.full((240, 256, 3), 20, np.uint8)
    m = memory()
    detector = VisualEvents({"play": frame})
    controller = VisualMemoryController(m, detector)
    env = SimpleNamespace(reset=lambda: (frame, {}),
                          step=lambda bits: (frame, 0, False, False, {}))
    report, recording = run_session(env, controller, max_frames=1, realtime=False)
    assert np.array_equal(controller.current_gray, recording["F"][0])
    assert np.array_equal(controller.current_thumbnail, recording["rgb"][0])
    assert report["frames"] == 1
