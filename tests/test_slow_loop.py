import threading
import time

from fca.decide.policy import LayaAnswer, PolicyStore
from fca.decide.slow_loop import SlowLoop


class FakeClient:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def predict(self, state: str, extras=()) -> LayaAnswer:
        self.seen.append(state)
        return LayaAnswer("advance_right", 0.90, 0.80, "rush", 0.60, 0.50)


class BoomClient:
    def predict(self, state: str, extras=()) -> LayaAnswer:
        raise RuntimeError("boom")


def _wait(pred, timeout=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_slow_loop_updates_store_without_blocking():
    client = FakeClient()
    store = PolicyStore()
    event = threading.Event()
    loop = SlowLoop(client, store, on_update=lambda *_: event.set())
    loop.start()
    try:
        loop.submit("state-1", frame_id=1)
        assert event.wait(2.0)
        p = store.get()
        assert p.source == "laya"
        assert p.target == "advance_right"
        assert p.risk == "rush"
        assert client.seen == ["state-1"]
    finally:
        loop.stop()


def test_slow_loop_error_falls_back_to_rules():
    store = PolicyStore()
    loop = SlowLoop(BoomClient(), store)
    loop.start()
    try:
        loop.submit("state-err", frame_id=1)
        assert _wait(lambda: store.get().needs_review)
        assert store.get().source == "rules"
        assert loop.errors == 1
    finally:
        loop.stop()
