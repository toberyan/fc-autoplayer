import threading
import time

from fca.contracts import Policy
from fca.decide.policy import LayaAnswer, PolicyStore
from fca.decide.slow_loop import ActionLoop


class BlockingClient:
    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def predict_action(self, state: str) -> LayaAnswer:
        self.started.set()
        self.release.wait(2.0)
        return LayaAnswer(action="back", action_p=0.9, action_conf=0.9)


def test_clear_drops_inflight_answer():
    store = PolicyStore()
    client = BlockingClient()
    loop = ActionLoop(client, store, ttl_frames=30)
    loop.start()
    try:
        loop.submit("state", 7)
        assert client.started.wait(2.0)
        store.clear()
        client.release.set()
        time.sleep(0.2)
        p = store.get()
        assert p.action == ""
        assert p.target == "advance_right"
        assert p.source == "rules"
    finally:
        loop.stop()


class MultiClient:
    def __init__(self) -> None:
        self.entered: dict[str, threading.Event] = {}
        self.gates: dict[str, threading.Event] = {}
        self.lock = threading.Lock()

    def predict_action(self, state: str) -> LayaAnswer:
        gate = threading.Event()
        with self.lock:
            self.entered[state] = threading.Event()
            self.gates[state] = gate
            self.entered[state].set()
        gate.wait(2.0)
        return LayaAnswer(action="back", action_p=0.9, action_conf=0.9)


def _wait_key(client: MultiClient, key: str, timeout: float = 2.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if key in client.entered:
            return True
        time.sleep(0.01)
    return False


def test_clear_drops_queued_state_too():
    store = PolicyStore()
    client = MultiClient()
    loop = ActionLoop(client, store, ttl_frames=30)
    loop.start()
    try:
        loop.submit("A", 1)
        assert _wait_key(client, "A")
        loop.submit("B", 2)  # A 推理中，B 已在队列
        store.clear()
        client.gates["A"].set()
        assert _wait_key(client, "B")
        client.gates["B"].set()
        time.sleep(0.2)
        p = store.get()
        assert p.action == ""
        assert p.target == "advance_right"
        assert p.source == "rules"
    finally:
        loop.stop()


def test_policy_store_revision_increments():
    store = PolicyStore()
    rev = store.revision
    store.set(Policy(source="laya"))
    assert store.revision == rev + 1
    store.clear()
    assert store.revision == rev + 2
