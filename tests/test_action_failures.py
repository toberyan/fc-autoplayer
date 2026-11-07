import time

from fca.contracts import Policy
from fca.decide.policy import LayaAnswer, PolicyStore
from fca.decide.slow_loop import ActionLoop


class RaisingClient:
    def predict_action(self, state: str) -> LayaAnswer:
        raise RuntimeError("inference down")


def _wait(pred, timeout=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_inference_error_clears_previous_action():
    store = PolicyStore()
    store.set(Policy(target="retreat", action="back", action_p=0.95,
                     action_conf=0.95, source="laya"))
    loop = ActionLoop(RaisingClient(), store, ttl_frames=30)
    loop.start()
    try:
        loop.submit("state", 7)
        assert _wait(lambda: store.get().needs_review)
        p = store.get()
        assert p.action == ""
        assert p.source == "rules"
        assert p.target == "advance_right"
        assert p.expires_frame == 7
    finally:
        loop.stop()
