import threading
import time

from fca.decide.policy import LayaAnswer, PolicyStore
from fca.decide.slow_loop import ActionLoop


class FakeActionClient:
    def predict_action(self, state: str) -> LayaAnswer:
        return LayaAnswer(action="jump_now", action_p=0.90, action_conf=0.80)


class LowActionClient:
    def predict_action(self, state: str) -> LayaAnswer:
        return LayaAnswer(action="jump_now", action_p=0.20, action_conf=0.05)


def _wait(pred, timeout=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_action_loop_sets_action_and_jump_plan():
    store = PolicyStore()
    event = threading.Event()
    loop = ActionLoop(FakeActionClient(), store, on_update=lambda *_: event.set())
    loop.start()
    try:
        loop.submit("state", 1)
        assert event.wait(2.0)
        p = store.get()
        assert p.action == "jump_now"
        assert p.target == "advance_right"
        assert p.jump_plan == "jump_now"
        assert p.source == "laya"
    finally:
        loop.stop()


def test_low_action_confidence_falls_back():
    store = PolicyStore()
    loop = ActionLoop(LowActionClient(), store)
    loop.start()
    try:
        loop.submit("state", 1)
        assert _wait(lambda: store.get().needs_review)
        p = store.get()
        assert p.action == ""
        assert p.source == "rules"
        assert p.jump_plan == "auto"
    finally:
        loop.stop()
